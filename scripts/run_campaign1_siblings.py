#!/usr/bin/env python3
"""
Campaign 1: Sibling Planet Hunt around Known Multi-Sector K/M-Dwarf Planet Hosts
--------------------------------------------------------------------------------
Astrophysical rationale:
  Compact super-Earth / sub-Neptune systems (Rp <= 6 Re) around K/M-dwarfs (R* <= 0.85 Rsun)
  are tightly coplanar (~1-2 deg mutual inclination), giving a 10x-20x higher geometric
  probability of a second transiting sibling planet than random field stars!
  Many of these hosts have gained 4-25+ fresh TESS Extended Mission sectors since their
  first planet was discovered — lifting smaller or longer-period siblings above threshold.

Method:
  1. Select bright K/M-dwarf hosts with confirmed/PC small planets (Rp <= 6 Re).
  2. Bulk-query MAST for 2-min SPOC sectors; rank by multi-sector coverage & detectability.
  3. Mask EVERY known TOI, CTOI, and confirmed planet transit rigorously (+ harmonic veto).
  4. Run hardened detrending (gap-ramp trim + flare mask + 3-harmonic rotation pre-whiten)
     and dual-mode detection (hybrid BLS/TLS + single-transit scanner).
  5. Full 5-layer vetting (including TPF pixel check + ESA Gaia DR3 + VSX) on all new hits.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from exoplanet_hunter import (
    TargetMetadata,
    detrend_lightcurve,
    fetch_known_catalogs,
    fetch_tic_metadata,
    run_iterative_tls,
    run_single_transit_scan,
    save_periodic_vetting_sheet,
    save_single_transit_sheet,
    vet_periodic_candidate,
    vet_single_transit_candidate,
)
from exoplanet_hunter.catalogs import _parse_tic_int
from exoplanet_hunter.data import bulk_find_tess_lc_urls, fetch_tess_lightcurve_fast
from exoplanet_hunter.detect import run_fast_bls_prescreen, select_longest_contiguous_block

RESULTS_DIR = ROOT / "results" / "campaign1_sibling_planets"
SHEETS_DIR = RESULTS_DIR / "vetting_sheets"
PROGRESS_CSV = RESULTS_DIR / "sweep_progress.csv"
CANDIDATES_CSV = RESULTS_DIR / "candidates.csv"
TARGETS_CSV = RESULTS_DIR / "target_list.csv"


def _to_btjd(t0_val: float) -> float:
    if not np.isfinite(t0_val):
        return np.nan
    return t0_val - 2457000.0 if t0_val > 2400000.0 else t0_val


def _collect_known_ephemerides(tic_id: int, catalogs: dict) -> tuple[list[tuple[float, float, float]], list[float]]:
    """
    Collect all known (period, t0_btjd, duration_days) to mask, plus all known periods
    (including RV/confirmed planets without T0) for harmonic alias rejection.
    """
    ephems: list[tuple[float, float, float]] = []
    known_periods: list[float] = []

    toi_df = catalogs.get("toi", pd.DataFrame())
    if not toi_df.empty:
        sub = toi_df[toi_df["tid"] == int(tic_id)]
        for _, r in sub.iterrows():
            p = float(r["pl_orbper"]) if pd.notna(r.get("pl_orbper")) else np.nan
            t0 = _to_btjd(float(r["pl_tranmid"])) if pd.notna(r.get("pl_tranmid")) else np.nan
            dur_h = float(r["pl_trandurh"]) if pd.notna(r.get("pl_trandurh")) else 2.5
            if np.isfinite(p) and p > 0:
                known_periods.append(p)
                if np.isfinite(t0):
                    ephems.append((p, t0, max(dur_h / 24.0, 0.04)))

    ctoi_df = catalogs.get("ctoi", pd.DataFrame())
    if not ctoi_df.empty:
        tic_col = next((c for c in ctoi_df.columns if c.lower() in ("tic id", "tic_id", "tid")), None)
        if tic_col is not None:
            sub = ctoi_df[ctoi_df[tic_col].map(_parse_tic_int) == int(tic_id)]
            for _, r in sub.iterrows():
                p = float(r["Period (days)"]) if "Period (days)" in r and pd.notna(r["Period (days)"]) else np.nan
                t0 = _to_btjd(float(r["Transit Epoch (BJD)"])) if "Transit Epoch (BJD)" in r and pd.notna(r["Transit Epoch (BJD)"]) else np.nan
                dur_h = float(r["Duration (hrs)"]) if "Duration (hrs)" in r and pd.notna(r["Duration (hrs)"]) else 2.5
                if np.isfinite(p) and p > 0:
                    known_periods.append(p)
                    if np.isfinite(t0):
                        ephems.append((p, t0, max(dur_h / 24.0, 0.04)))

    ps_df = catalogs.get("confirmed", pd.DataFrame())
    if not ps_df.empty and "tic_id" in ps_df.columns:
        sub = ps_df[ps_df["tic_id"].astype(str).str.strip() == f"TIC {int(tic_id)}"]
        for _, r in sub.iterrows():
            p = float(r["pl_orbper"]) if pd.notna(r.get("pl_orbper")) else np.nan
            if np.isfinite(p) and p > 0:
                known_periods.append(p)

    return ephems, known_periods


def _is_known_period_alias(period: float, known_periods: list[float], tol: float = 0.025) -> bool:
    """Reject candidates matching any known planet period or 1/3, 1/2, 2x, 3x harmonic within 2.5%."""
    for kp in known_periods:
        for mult in (1.0 / 3.0, 0.5, 1.0, 2.0, 3.0):
            target = kp * mult
            if target > 0 and abs(period - target) / target < tol:
                return True
    return False


def _mask_known_transits(time: np.ndarray, ephems: list[tuple[float, float, float]]) -> np.ndarray:
    """Return boolean mask (True = KEEP, False = masked known transit)."""
    from transitleastsquares import transit_mask

    keep = np.ones(len(time), dtype=bool)
    for p, t0, dur_d in ephems:
        # Generous 3.0x duration mask to absorb slight ephemeris drift / TTVs over 6+ years!
        width = min(max(3.0 * dur_d, 0.12), 0.35 * p)
        in_known = transit_mask(time, p, width, t0)
        keep &= ~in_known
    return keep


def _build_sibling_target_list(catalogs: dict, limit: int = 80, min_sectors: int = 4) -> pd.DataFrame:
    """Pick the top multi-sector compact K/M-dwarf planet hosts for sibling planet hunting."""
    toi = catalogs["toi"].copy()
    valid = toi[
        toi["tfopwg_disp"].isin(["CP", "KP", "PC"])
        & (toi["st_rad"] > 0.12)
        & (toi["st_rad"] <= 0.85)
        & (toi["st_tmag"] > 6.5)
        & (toi["st_tmag"] <= 12.2)
        & (toi["pl_rade"] > 0.4)
        & (toi["pl_rade"] <= 6.0)
        & toi["pl_orbper"].notna()
        & toi["pl_tranmid"].notna()
    ].copy()

    # Group per star (prefer bright, small stars with 1-2 known planets so there's room for missed siblings!)
    grouped = (
        valid.groupby("tid", as_index=False)
        .agg(
            n_known_tois=("toi", "count"),
            st_tmag=("st_tmag", "first"),
            st_rad=("st_rad", "first"),
            best_disp=("tfopwg_disp", lambda s: "CP" if "CP" in set(s) else ("KP" if "KP" in set(s) else "PC")),
            known_periods=("pl_orbper", lambda s: ";".join(f"{x:.3f}" for x in sorted(s.dropna()))),
        )
    )
    # Exclude TOI-270 (already benchmarked)
    grouped = grouped[grouped["tid"] != 259377017].copy()

    # Pre-rank top 220 by detectability before bulk-checking MAST sector counts
    grouped["base_score"] = (1.0 / (grouped["st_rad"].clip(lower=0.15) ** 2)) * (10.0 ** (-0.2 * (grouped["st_tmag"] - 10.0)))
    grouped.loc[grouped["best_disp"].isin(["CP", "KP"]), "base_score"] *= 1.35
    pool = grouped.sort_values("base_score", ascending=False).head(220).reset_index(drop=True)

    print(f"Bulk-querying MAST SPOC sector counts for top {len(pool)} compact K/M-dwarf planet hosts...")
    url_map = bulk_find_tess_lc_urls(pool["tid"].astype(int).tolist(), batch_size=45)
    pool["n_spoc_sectors"] = pool["tid"].astype(int).map(lambda tid: len(url_map.get(tid, [])))
    pool["max_sector"] = pool["tid"].astype(int).map(lambda tid: url_map[tid][-1][0] if url_map.get(tid) else 0)

    pool = pool[pool["n_spoc_sectors"] >= min_sectors].copy()
    # Final rank boosts multi-sector coverage AND fresh Extended Mission sectors (>55)!
    pool["final_score"] = pool["base_score"] * np.sqrt(pool["n_spoc_sectors"].clip(upper=20)) * np.where(pool["max_sector"] >= 55, 1.25, 1.0)
    pool = pool.sort_values("final_score", ascending=False).head(limit).reset_index(drop=True)
    return pool, url_map


def _process_one_host(task_args: tuple) -> tuple[dict, list[dict]]:
    """Worker function for one known planet host (runs cleanly in its own process)."""
    tic_id, row_dict, sector_uris, ephems, known_periods, cfg = task_args
    t0_star = time.time()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lc = fetch_tess_lightcurve_fast(
            tic_id=tic_id,
            sector_uris=sector_uris,
            max_sectors=cfg["max_sectors"],
            download_workers=4,
        )
        if lc is None or len(lc.sectors) < cfg["min_sectors"]:
            return (
                {
                    "tic_id": tic_id, "status": "SKIPPED_LC", "n_sectors": len(lc.sectors) if lc else 0,
                    "rms_ppm": np.nan, "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
                },
                [],
            )

        meta = fetch_tic_metadata(tic_id)
        if not np.isfinite(meta.r_star):
            meta.r_star = float(row_dict.get("st_rad", 0.5))
        if not np.isfinite(meta.tmag):
            meta.tmag = float(row_dict.get("st_tmag", 11.0))

        # Hardened detrending: gap-ramp trim + flare mask + 3-harmonic rotation pre-whiten!
        flat_t, flat_f, flat_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=0.5, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        # Mask ALL known planets/TOIs/CTOIs on this star!
        keep_sib = _mask_known_transits(flat_t, ephems)
        flat_t, flat_f, flat_fe = flat_t[keep_sib], flat_f[keep_sib], flat_fe[keep_sib]
        if len(flat_t) < 300:
            return (
                {
                    "tic_id": tic_id, "status": "SKIPPED_SHORT", "n_sectors": len(lc.sectors),
                    "rms_ppm": np.nan, "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
                },
                [],
            )

        rms_ppm = float(1.4826 * np.median(np.abs(flat_f - 1.0)) * 1e6)
        if rms_ppm > 15000.0:
            return (
                {
                    "tic_id": tic_id, "status": "SKIPPED_NOISY", "n_sectors": len(lc.sectors),
                    "rms_ppm": round(rms_ppm, 1), "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
                },
                [],
            )

        # Mode 1: Hybrid Multi-Year BLS + Contiguous TLS on masked residual curve
        block_mask = select_longest_contiguous_block(flat_t, max_gap_days=45.0)
        use_full_direct = (lc.baseline_days <= 380.0) or (np.sum(block_mask) > 0.90 * len(flat_t))

        if use_full_direct:
            p_cands, _ = run_iterative_tls(
                tic_id=tic_id, time=flat_t, flux=flat_f, flux_err=flat_fe,
                r_star=meta.r_star, m_star=meta.m_star, u_ld=meta.u_ld, contratio=meta.contratio,
                max_planets=2, sde_threshold=cfg["sde_thresh"], snr_threshold=7.5,
                period_min=0.5, period_max=cfg["period_max"], n_transits_min=2,
                oversampling_factor=2, n_threads=cfg["tls_threads"],
            )
        else:
            bls_hit = run_fast_bls_prescreen(flat_t, flat_f, flat_fe, period_min=0.5, period_max=cfg["period_max"])
            p_cands, _ = run_iterative_tls(
                tic_id=tic_id, time=flat_t[block_mask], flux=flat_f[block_mask], flux_err=flat_fe[block_mask],
                r_star=meta.r_star, m_star=meta.m_star, u_ld=meta.u_ld, contratio=meta.contratio,
                max_planets=2, sde_threshold=cfg["sde_thresh"], snr_threshold=7.5,
                period_min=0.5, period_max=cfg["period_max"], n_transits_min=2,
                oversampling_factor=2, n_threads=cfg["tls_threads"],
            )
            # Filter out known-planet aliases before spending time refining
            p_cands = [c for c in p_cands if not _is_known_period_alias(c.period, known_periods)]
            bls_is_new = np.isfinite(bls_hit["period"]) and not _is_known_period_alias(bls_hit["period"], known_periods)
            if (bls_hit["snr"] >= 8.5 and bls_is_new and not p_cands) or p_cands:
                p_ref = p_cands[0].period if p_cands else bls_hit["period"]
                p_lo = max(0.5, p_ref * 0.94)
                p_hi = min(cfg["period_max"], p_ref * 1.06)
                ref_cands, _ = run_iterative_tls(
                    tic_id=tic_id, time=flat_t, flux=flat_f, flux_err=flat_fe,
                    r_star=meta.r_star, m_star=meta.m_star, u_ld=meta.u_ld, contratio=meta.contratio,
                    max_planets=1, sde_threshold=3.5, snr_threshold=7.5,
                    period_min=p_lo, period_max=p_hi, n_transits_min=2,
                    oversampling_factor=2, n_threads=cfg["tls_threads"],
                )
                if ref_cands:
                    if p_cands:
                        ref_cands[0].sde = max(ref_cands[0].sde, p_cands[0].sde)
                    p_cands = ref_cands

        # Strictly reject any known-planet period / harmonic alias
        p_cands = [c for c in p_cands if not _is_known_period_alias(c.period, known_periods)]

        # Mode 2: Hardened Single-Transit Scan (1.0d window, gap-trimmed, known planets masked!)
        st_t, st_f, st_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=1.0, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        st_keep = _mask_known_transits(st_t, ephems)
        if p_cands:
            from transitleastsquares import transit_mask
            for pc in p_cands:
                st_keep &= ~transit_mask(st_t, pc.period, min(2.0 * pc.duration, 0.4 * pc.period), pc.t0)
        st_t, st_f, st_fe = st_t[st_keep], st_f[st_keep], st_fe[st_keep]
        sec_interp = np.interp(st_t, lc.time, lc.sector_arr).round().astype(int) if len(st_t) > 0 else np.array([], dtype=int)

        s_cands = run_single_transit_scan(
            tic_id=tic_id, time=st_t, flux=st_f, flux_err=st_fe,
            sector_arr=sec_interp, r_star=meta.r_star, contratio=meta.contratio,
            snr_threshold=cfg["single_snr"], max_candidates=2,
        )

        # Vet survivors
        catalogs_local = fetch_known_catalogs()
        cand_rows = []
        for pc in p_cands:
            pre_rep = vet_periodic_candidate(
                pc, lc, flat_t, flat_f, meta,
                run_pixel_check=False, run_catalog_check=True, catalogs_cache=catalogs_local,
            )
            if pre_rep.overall_verdict != "LIKELY FALSE POSITIVE":
                rep = vet_periodic_candidate(
                    pc, lc, flat_t, flat_f, meta,
                    run_pixel_check=True, run_catalog_check=False, catalogs_cache=catalogs_local,
                )
                rep.catalog_check = pre_rep.catalog_check
                if pre_rep.catalog_check is not None:
                    if any("EB" in str(m.get("type", "")) or "EA" in str(m.get("type", "")) or "EW" in str(m.get("type", "")) for m in pre_rep.catalog_check.vsx_matches):
                        if "NEARBY_VSX_EB" not in rep.flags:
                            rep.flags.append("NEARBY_VSX_EB")
                            rep.score = max(0.0, rep.score - 25.0)
                    if np.isfinite(pre_rep.catalog_check.gaia_host_ruwe) and pre_rep.catalog_check.gaia_host_ruwe > 1.4:
                        if "HIGH_GAIA_RUWE" not in rep.flags:
                            rep.flags.append("HIGH_GAIA_RUWE")
                            rep.score = max(0.0, rep.score - 10.0)
                if rep.score < 45.0:
                    rep.overall_verdict = "LIKELY FALSE POSITIVE"
                elif rep.score < 65.0 and rep.overall_verdict in ("STRONG CANDIDATE", "PROMISING"):
                    rep.overall_verdict = "CAUTION"
            else:
                rep = pre_rep

            sheet_path = ""
            if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                sp = SHEETS_DIR / f"SIBLING_PERIODIC_TIC_{tic_id}_sig{pc.rank}.png"
                save_periodic_vetting_sheet(pc, rep, lc, flat_t, flat_f, meta, sp, title_prefix="SIBLING HUNT")
                sheet_path = str(sp)

            cand_rows.append({
                "tic_id": tic_id, "mode": "periodic_sibling", "verdict": rep.overall_verdict, "score": round(rep.score, 1),
                "period_days": round(pc.period, 5), "t0_btjd": round(pc.t0, 5), "duration_hr": round(pc.duration * 24, 2),
                "depth_ppm": round(pc.depth_ppm, 1), "rp_earth": round(pc.rp_earth, 2),
                "sde": round(pc.sde, 2), "snr": round(pc.snr, 2), "n_transits": pc.distinct_transit_count,
                "odd_even_sigma": round(rep.odd_even_sigma, 2) if np.isfinite(rep.odd_even_sigma) else np.nan,
                "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                "pixel_status": rep.layer5_status,
                "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
                "known_periods": row_dict.get("known_periods", ""),
                "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
            })

        for sc_idx, sc in enumerate(s_cands, start=1):
            rep = vet_single_transit_candidate(
                sc, st_t, st_f, meta,
                run_pixel_check=True, run_catalog_check=True, catalogs_cache=catalogs_local,
            )
            sheet_path = ""
            if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                sp = SHEETS_DIR / f"SIBLING_SINGLE_TIC_{tic_id}_ev{sc_idx}.png"
                save_single_transit_sheet(sc, rep, lc, st_t, st_f, meta, sp)
                sheet_path = str(sp)
            cand_rows.append({
                "tic_id": tic_id, "mode": "single_sibling", "verdict": rep.overall_verdict, "score": round(rep.score, 1),
                "period_days": round(sc.duo_dt_days, 4) if sc.duo_dt_days else np.nan,
                "t0_btjd": round(sc.t0, 5), "duration_hr": round(sc.duration_days * 24, 2),
                "depth_ppm": round(sc.depth_ppm, 1), "rp_earth": round(sc.rp_earth, 2),
                "sde": np.nan, "snr": round(sc.snr, 2), "n_transits": 2 if sc.duo_dt_days else 1,
                "odd_even_sigma": np.nan,
                "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                "pixel_status": rep.layer5_status,
                "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
                "known_periods": row_dict.get("known_periods", ""),
                "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
            })

        prog = {
            "tic_id": tic_id, "status": "SCANNED", "n_sectors": len(lc.sectors),
            "rms_ppm": round(rms_ppm, 1), "n_periodic": len(p_cands), "n_single": len(s_cands),
            "elapsed_s": round(time.time() - t0_star, 1),
        }
        return prog, cand_rows


def main():
    parser = argparse.ArgumentParser(description="Campaign 1: Sibling planet hunt around known K/M-dwarf hosts")
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--max-sectors", type=int, default=12)
    parser.add_argument("--min-sectors", type=int, default=4)
    parser.add_argument("--sde-thresh", type=float, default=7.5)
    parser.add_argument("--single-snr", type=float, default=9.0)
    parser.add_argument("--period-max", type=float, default=50.0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--tls-threads", type=int, default=4)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    catalogs = fetch_known_catalogs()
    targets, url_map = _build_sibling_target_list(catalogs, limit=args.limit, min_sectors=args.min_sectors)
    targets.to_csv(TARGETS_CSV, index=False)
    print(f"Selected {len(targets)} high-value multi-sector compact K/M-dwarf hosts -> {TARGETS_CSV}")

    done_tics: set[int] = set()
    progress_rows = pd.read_csv(PROGRESS_CSV).to_dict("records") if PROGRESS_CSV.exists() else []
    cand_rows = pd.read_csv(CANDIDATES_CSV).to_dict("records") if CANDIDATES_CSV.exists() else []
    if progress_rows:
        done_tics = {int(r["tic_id"]) for r in progress_rows}
        print(f"Resuming: {len(done_tics)} hosts already scanned.")

    cfg = {
        "max_sectors": args.max_sectors,
        "min_sectors": args.min_sectors,
        "sde_thresh": args.sde_thresh,
        "single_snr": args.single_snr,
        "period_max": args.period_max,
        "tls_threads": args.tls_threads,
    }

    tasks = []
    for _, row in targets.iterrows():
        tid = int(row["tid"])
        if tid in done_tics:
            continue
        ephems, known_p = _collect_known_ephemerides(tid, catalogs)
        tasks.append((tid, row.to_dict(), url_map.get(tid, []), ephems, known_p, cfg))

    print(f"Launching {len(tasks)} sibling-hunt jobs across {args.workers} parallel workers ({args.tls_threads} TLS threads each)...")
    t_start = time.time()
    completed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_one_host, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            tid = futures[fut]
            completed += 1
            try:
                prog, hits = fut.result()
            except Exception as exc:
                print(f"[{completed}/{len(tasks)}] TIC {tid} ERROR: {exc}")
                prog = {"tic_id": tid, "status": "ERROR", "n_sectors": 0, "rms_ppm": np.nan, "n_periodic": 0, "n_single": 0, "elapsed_s": 0.0}
                hits = []

            progress_rows.append(prog)
            if hits:
                cand_rows.extend(hits)
                for h in hits:
                    print(
                        f"  ★ [{completed}/{len(tasks)}] TIC {tid} {h['mode'].upper()}: "
                        f"P={h['period_days']}d T0={h['t0_btjd']:.2f} Depth={h['depth_ppm']}ppm "
                        f"Rp≈{h['rp_earth']}Re SNR={h['snr']} -> {h['verdict']} ({h['score']}/100) [{h['flags']}]"
                    )
            else:
                if completed % 5 == 0 or completed == len(tasks):
                    print(f"[{completed}/{len(tasks)}] TIC {tid} clean ({prog['n_sectors']} sec, RMS={prog['rms_ppm']} ppm, {prog['elapsed_s']}s)")

            pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
            if cand_rows:
                pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False]).to_csv(CANDIDATES_CSV, index=False)

    print(f"\n{'='*78}")
    print(f"CAMPAIGN 1 COMPLETE in {(time.time() - t_start)/60:.1f} min! ({len(progress_rows)} hosts scanned)")
    if cand_rows:
        cdf = pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False])
        cdf.to_csv(CANDIDATES_CSV, index=False)
        top = cdf[cdf["verdict"].isin(["STRONG CANDIDATE", "PROMISING"])]
        print(f"Total new signals: {len(cdf)} | STRONG/PROMISING: {len(top)}")
        if not top.empty:
            print(top[["tic_id", "mode", "verdict", "score", "period_days", "depth_ppm", "rp_earth", "snr", "pixel_status", "known_periods", "flags"]].to_string(index=False))
    else:
        print("No new sibling candidates above threshold.")


if __name__ == "__main__":
    main()
