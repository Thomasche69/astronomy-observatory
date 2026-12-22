#!/usr/bin/env python3
"""
Campaign 2: Scaled Sweep of 250 Under-Searched Fainter M-Dwarfs & Fresh TESS Sectors
------------------------------------------------------------------------------------
Focuses on the sweet spot between high transit depth and low prior search completeness:
  - Fainter M-dwarfs: Tmag 12.0 - 14.2, R* 0.18 - 0.56 Rsun (avoids ultra-tiny rapid rotators)
  - Clean uncrowded fields: contratio <= 0.15, |eclat| >= 45 deg
  - Prioritizes stars with >= 3 SPOC 2-min sectors and fresh Extended Mission sectors (S60-S98)
  - Strictly excludes ALL known confirmed planets, TOIs, and CTOIs
  - Runs 4 parallel workers x 3 TLS threads (12 cores on M4 Pro) with resumable CSV checkpoints
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from paths import SWEEPS_DIR

from exoplanet_hunter import (
    TargetMetadata,
    detrend_lightcurve,
    fetch_known_catalogs,
    run_iterative_tls,
    run_single_transit_scan,
    save_periodic_vetting_sheet,
    save_single_transit_sheet,
    vet_periodic_candidate,
    vet_single_transit_candidate,
)
from exoplanet_hunter.catalogs import _parse_tic_int
from exoplanet_hunter.data import bulk_find_tess_lc_urls, estimate_tess_limb_darkening, fetch_tess_lightcurve_fast
from exoplanet_hunter.detect import run_fast_bls_prescreen, select_longest_contiguous_block

RESULTS_DIR = SWEEPS_DIR / "campaign2_faint_mdwarfs"
SHEETS_DIR = RESULTS_DIR / "vetting_sheets"
PROGRESS_CSV = RESULTS_DIR / "sweep_progress.csv"
CANDIDATES_CSV = RESULTS_DIR / "candidates.csv"
TARGETS_CSV = RESULTS_DIR / "target_list.csv"


def _build_faint_mdwarf_targets(
    catalogs: dict,
    limit: int = 250,
    min_sectors: int = 3,
    min_tmag: float = 12.0,
    max_tmag: float = 14.2,
) -> tuple[pd.DataFrame, dict[int, list[tuple[int, str]]]]:
    from astroquery.mast import Catalogs

    known_tids: set[int] = set()
    if not catalogs["toi"].empty:
        known_tids.update(int(x) for x in catalogs["toi"]["tid"].dropna().astype(int))
    if not catalogs["confirmed"].empty:
        for val in catalogs["confirmed"]["tic_id"].dropna():
            tid = _parse_tic_int(val)
            if tid is not None:
                known_tids.add(tid)
    if not catalogs["ctoi"].empty:
        tic_col = next((c for c in catalogs["ctoi"].columns if c.lower() in ("tic id", "tic_id", "tid")), None)
        if tic_col is not None:
            for val in catalogs["ctoi"][tic_col].dropna():
                tid = _parse_tic_int(val)
                if tid is not None:
                    known_tids.add(tid)

    # Also exclude the 50 stars already swept in Stage 2
    prev_csv = SWEEPS_DIR / "stage2_mdwarf_cvz" / "sweep_progress.csv"
    if prev_csv.exists():
        prev_df = pd.read_csv(prev_csv)
        if "tic_id" in prev_df.columns:
            known_tids.update(int(x) for x in prev_df["tic_id"].dropna().astype(int))

    print(f"Querying MAST TIC v8 for fainter quiet M-dwarfs (Tmag {min_tmag}-{max_tmag}, R* 0.18-0.56 Rsun)...")
    frames = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for eclat_rng in ([50.0, 90.0], [-90.0, -50.0]):
            try:
                tbl = Catalogs.query_criteria(
                    catalog="Tic",
                    Tmag=[min_tmag, max_tmag],
                    Teff=[2800, 3900],
                    rad=[0.18, 0.56],
                    d=[1.0, 85.0],
                    contratio=[0.0, 0.15],
                    eclat=eclat_rng,
                    lumclass="DWARF",
                )
                if tbl is not None and len(tbl) > 0:
                    cols = [c for c in ["ID", "ra", "dec", "Tmag", "Teff", "rad", "mass", "d", "contratio", "eclat"] if c in tbl.colnames]
                    frames.append(tbl[cols].to_pandas())
            except Exception as exc:
                print(f"Warning: TIC query failed for eclat={eclat_rng}: {exc}")

    if not frames:
        return pd.DataFrame(), {}

    df = pd.concat(frames, ignore_index=True)
    df["ID"] = df["ID"].astype(int)
    df = df.drop_duplicates(subset=["ID"])
    df = df[~df["ID"].isin(known_tids)].copy()

    # Pre-rank top 600 candidates by transit SNR score before bulk-checking SPOC sector counts
    df["base_score"] = (1.0 / (df["rad"].clip(lower=0.18) ** 2)) * (10.0 ** (-0.2 * (df["Tmag"] - 12.0)))
    pool = df.sort_values("base_score", ascending=False).head(650).reset_index(drop=True)

    print(f"Bulk-querying MAST SPOC 2-min coverage across {len(pool)} faint M-dwarfs...")
    url_map = bulk_find_tess_lc_urls(pool["ID"].astype(int).tolist(), batch_size=50)
    pool["n_spoc_sectors"] = pool["ID"].astype(int).map(lambda tid: len(url_map.get(tid, [])))
    pool["max_sector"] = pool["ID"].astype(int).map(lambda tid: url_map[tid][-1][0] if url_map.get(tid) else 0)

    pool = pool[pool["n_spoc_sectors"] >= min_sectors].copy()
    # Favor stars with fresh Extended Mission sectors (>= 60) + deep multi-sector coverage!
    pool["final_score"] = (
        pool["base_score"]
        * np.sqrt(pool["n_spoc_sectors"].clip(upper=16))
        * np.where(pool["max_sector"] >= 70, 1.35, np.where(pool["max_sector"] >= 55, 1.15, 1.0))
    )
    pool = pool.sort_values("final_score", ascending=False).head(limit).reset_index(drop=True)
    return pool, url_map


def _process_one_mdwarf(task_args: tuple) -> tuple[dict, list[dict]]:
    tic_id, row_dict, sector_uris, cfg = task_args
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

        r_s = float(row_dict["rad"]) if pd.notna(row_dict.get("rad")) else 0.35
        m_s = float(row_dict["mass"]) if pd.notna(row_dict.get("mass")) else (r_s ** 1.15)
        teff = float(row_dict["Teff"]) if pd.notna(row_dict.get("Teff")) else 3300.0
        meta = TargetMetadata(
            tic_id=tic_id,
            ra=float(row_dict["ra"]),
            dec=float(row_dict["dec"]),
            tmag=float(row_dict["Tmag"]),
            teff=teff,
            r_star=r_s,
            m_star=m_s,
            rho_star=m_s / (r_s ** 3),
            distance_pc=float(row_dict["d"]) if pd.notna(row_dict.get("d")) else np.nan,
            contratio=float(row_dict["contratio"]) if pd.notna(row_dict.get("contratio")) else 0.0,
            u_ld=estimate_tess_limb_darkening(teff),
            eclat=float(row_dict["eclat"]) if pd.notna(row_dict.get("eclat")) else np.nan,
        )

        flat_t, flat_f, flat_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=0.5, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        if len(flat_t) < 300:
            return (
                {
                    "tic_id": tic_id, "status": "SKIPPED_SHORT", "n_sectors": len(lc.sectors),
                    "rms_ppm": np.nan, "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
                },
                [],
            )

        rms_ppm = float(1.4826 * np.median(np.abs(flat_f - 1.0)) * 1e6)
        if rms_ppm > 20000.0:
            return (
                {
                    "tic_id": tic_id, "status": "SKIPPED_NOISY", "n_sectors": len(lc.sectors),
                    "rms_ppm": round(rms_ppm, 1), "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
                },
                [],
            )

        block_mask = select_longest_contiguous_block(flat_t, max_gap_days=45.0)
        use_full_direct = (lc.baseline_days <= 360.0) or (np.sum(block_mask) > 0.90 * len(flat_t))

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
            if (bls_hit["snr"] >= 8.5 and not p_cands) or p_cands:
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

        # Mode 2: Hardened Single-Transit Scan (gap-ramp trimmed, 1.0d window)
        st_t, st_f, st_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=1.0, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        if p_cands and len(st_t) > 0:
            from transitleastsquares import transit_mask
            st_keep = np.ones(len(st_t), dtype=bool)
            for pc in p_cands:
                st_keep &= ~transit_mask(st_t, pc.period, min(2.0 * pc.duration, 0.4 * pc.period), pc.t0)
            st_t, st_f, st_fe = st_t[st_keep], st_f[st_keep], st_fe[st_keep]
        sec_interp = np.interp(st_t, lc.time, lc.sector_arr).round().astype(int) if len(st_t) > 0 else np.array([], dtype=int)

        s_cands = run_single_transit_scan(
            tic_id=tic_id, time=st_t, flux=st_f, flux_err=st_fe,
            sector_arr=sec_interp, r_star=meta.r_star, contratio=meta.contratio,
            snr_threshold=cfg["single_snr"], max_candidates=2,
        )

        cand_rows = []
        if p_cands or s_cands:
            catalogs_local = fetch_known_catalogs()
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
                    sp = SHEETS_DIR / f"FAINT_PERIODIC_TIC_{tic_id}_sig{pc.rank}.png"
                    save_periodic_vetting_sheet(pc, rep, lc, flat_t, flat_f, meta, sp, title_prefix="FAINT M-DWARF")
                    sheet_path = str(sp)

                cand_rows.append({
                    "tic_id": tic_id, "mode": "periodic", "verdict": rep.overall_verdict, "score": round(rep.score, 1),
                    "period_days": round(pc.period, 5), "t0_btjd": round(pc.t0, 5), "duration_hr": round(pc.duration * 24, 2),
                    "depth_ppm": round(pc.depth_ppm, 1), "rp_earth": round(pc.rp_earth, 2),
                    "sde": round(pc.sde, 2), "snr": round(pc.snr, 2), "n_transits": pc.distinct_transit_count,
                    "odd_even_sigma": round(rep.odd_even_sigma, 2) if np.isfinite(rep.odd_even_sigma) else np.nan,
                    "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                    "pixel_status": rep.layer5_status,
                    "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                    "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
                    "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                    "distance_pc": round(meta.distance_pc, 1), "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
                })

            for sc_idx, sc in enumerate(s_cands, start=1):
                rep = vet_single_transit_candidate(
                    sc, st_t, st_f, meta,
                    run_pixel_check=True, run_catalog_check=True, catalogs_cache=catalogs_local,
                )
                sheet_path = ""
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    sp = SHEETS_DIR / f"FAINT_SINGLE_TIC_{tic_id}_ev{sc_idx}.png"
                    save_single_transit_sheet(sc, rep, lc, st_t, st_f, meta, sp)
                    sheet_path = str(sp)
                cand_rows.append({
                    "tic_id": tic_id, "mode": "single_transit", "verdict": rep.overall_verdict, "score": round(rep.score, 1),
                    "period_days": round(sc.duo_dt_days, 4) if sc.duo_dt_days else np.nan,
                    "t0_btjd": round(sc.t0, 5), "duration_hr": round(sc.duration_days * 24, 2),
                    "depth_ppm": round(sc.depth_ppm, 1), "rp_earth": round(sc.rp_earth, 2),
                    "sde": np.nan, "snr": round(sc.snr, 2), "n_transits": 2 if sc.duo_dt_days else 1,
                    "odd_even_sigma": np.nan,
                    "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                    "pixel_status": rep.layer5_status,
                    "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                    "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
                    "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                    "distance_pc": round(meta.distance_pc, 1), "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
                })

        prog = {
            "tic_id": tic_id, "status": "SCANNED", "n_sectors": len(lc.sectors),
            "rms_ppm": round(rms_ppm, 1), "n_periodic": len(p_cands), "n_single": len(s_cands),
            "elapsed_s": round(time.time() - t0_star, 1),
        }
        return prog, cand_rows


def main():
    parser = argparse.ArgumentParser(description="Campaign 2: Scaled sweep of 250 fainter quiet M-dwarfs")
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--max-sectors", type=int, default=8)
    parser.add_argument("--min-sectors", type=int, default=3)
    parser.add_argument("--sde-thresh", type=float, default=7.8)
    parser.add_argument("--single-snr", type=float, default=9.5)
    parser.add_argument("--period-max", type=float, default=45.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tls-threads", type=int, default=3)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    catalogs = fetch_known_catalogs()
    if TARGETS_CSV.exists():
        targets = pd.read_csv(TARGETS_CSV).head(args.limit)
        print(f"Loaded {len(targets)} cached targets from {TARGETS_CSV}; querying MAST URIs...")
        url_map = bulk_find_tess_lc_urls(targets["ID"].astype(int).tolist(), batch_size=50)
    else:
        targets, url_map = _build_faint_mdwarf_targets(catalogs, limit=args.limit, min_sectors=args.min_sectors)
        targets.to_csv(TARGETS_CSV, index=False)
        print(f"Saved {len(targets)} ranked faint M-dwarfs -> {TARGETS_CSV}")

    progress_rows = pd.read_csv(PROGRESS_CSV).to_dict("records") if PROGRESS_CSV.exists() else []
    cand_rows = pd.read_csv(CANDIDATES_CSV).to_dict("records") if CANDIDATES_CSV.exists() else []
    done_tics = {int(r["tic_id"]) for r in progress_rows}
    if done_tics:
        print(f"Resuming: {len(done_tics)} targets already scanned.")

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
        tid = int(row["ID"])
        if tid in done_tics:
            continue
        tasks.append((tid, row.to_dict(), url_map.get(tid, []), cfg))

    print(f"Launching {len(tasks)} faint M-dwarf jobs across {args.workers} parallel workers ({args.tls_threads} TLS threads each)...")
    t_start = time.time()
    completed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_one_mdwarf, t): t[0] for t in tasks}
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
                if completed % 10 == 0 or completed == len(tasks):
                    rate = completed / max((time.time() - t_start) / 60.0, 0.01)
                    print(f"[{completed}/{len(tasks)}] progress ({rate:.1f} stars/min, latest TIC {tid} RMS={prog['rms_ppm']} ppm)")

            pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
            if cand_rows:
                pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False]).to_csv(CANDIDATES_CSV, index=False)

    print(f"\n{'='*78}")
    print(f"CAMPAIGN 2 COMPLETE in {(time.time() - t_start)/60:.1f} min! ({len(progress_rows)} faint M-dwarfs scanned)")
    if cand_rows:
        cdf = pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False])
        cdf.to_csv(CANDIDATES_CSV, index=False)
        top = cdf[cdf["verdict"].isin(["STRONG CANDIDATE", "PROMISING"])]
        print(f"Total signals: {len(cdf)} | STRONG/PROMISING: {len(top)}")
        if not top.empty:
            print(top[["tic_id", "mode", "verdict", "score", "period_days", "depth_ppm", "rp_earth", "snr", "pixel_status", "flags"]].to_string(index=False))


if __name__ == "__main__":
    main()
