#!/usr/bin/env python3
"""
Stage 2 High-Value Candidate Hunt (Local M4 Pro):
  Targets: Nearby quiet M-dwarfs in the TESS Continuous Viewing Zones (|eclat| >= 65 deg),
           bright (Tmag <= 12.8), low contamination (contratio <= 0.15), NOT already
           confirmed planet hosts, TOIs, or CTOIs!
  Methods:
    1. Stitch all available 2-min SPOC sectors (typically 5 to 20+ sectors!)
    2. Flare-masked wotan biweight detrending
    3. Dual-mode search:
       - Iterative Transit Least Squares (TLS) for small multi-sector periodic planets
       - Single-transit / duo-transit matched-filter scanner for long-period planets
    4. Automated 5-layer vetting (including TPF pixel difference image + centroid shift
       + SIMBAD / AAVSO VSX / Gaia DR3 audit) for every surviving hit!
    5. Checkpointed progress CSV so sweeps can be paused/resumed cleanly.
"""

from __future__ import annotations

import argparse
import sys
import time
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
    query_high_value_mdwarfs,
    run_iterative_tls,
    run_single_transit_scan,
    save_periodic_vetting_sheet,
    save_single_transit_sheet,
    vet_periodic_candidate,
    vet_single_transit_candidate,
)
from exoplanet_hunter.data import bulk_find_tess_lc_urls, estimate_tess_limb_darkening, fetch_tess_lightcurve_fast
from exoplanet_hunter.detect import run_fast_bls_prescreen, select_longest_contiguous_block

RESULTS_DIR = SWEEPS_DIR / "stage2_mdwarf_cvz"
SHEETS_DIR = RESULTS_DIR / "vetting_sheets"
PROGRESS_CSV = RESULTS_DIR / "sweep_progress.csv"
CANDIDATES_CSV = RESULTS_DIR / "candidates.csv"
TARGETS_CSV = RESULTS_DIR / "target_list.csv"


def load_or_build_targets(limit: int, max_tmag: float, max_dist: float, min_eclat: float) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if TARGETS_CSV.exists():
        df = pd.read_csv(TARGETS_CSV)
        if len(df) >= limit:
            return df.head(limit)
    print(f"Querying MAST TIC v8 for top {limit} nearby quiet CVZ M-dwarfs (excluding known TOIs/CTOIs/planets)...")
    df = query_high_value_mdwarfs(
        limit=limit,
        max_tmag=max_tmag,
        max_distance_pc=max_dist,
        max_contratio=0.15,
        min_abs_eclat=min_eclat,
        exclude_known=True,
    )
    df.to_csv(TARGETS_CSV, index=False)
    print(f"Saved {len(df)} ranked high-value targets to {TARGETS_CSV}")
    return df


def main():
    parser = argparse.ArgumentParser(description="High-value CVZ M-dwarf dual-mode exoplanet sweep")
    parser.add_argument("--limit", type=int, default=40, help="Number of top ranked targets to scan")
    parser.add_argument("--max-sectors", type=int, default=12, help="Max TESS 2-min sectors to stitch per star")
    parser.add_argument("--min-sectors", type=int, default=2, help="Skip targets with fewer than this many SPOC sectors")
    parser.add_argument("--max-tmag", type=float, default=12.8)
    parser.add_argument("--max-dist", type=float, default=55.0)
    parser.add_argument("--min-eclat", type=float, default=65.0)
    parser.add_argument("--sde-thresh", type=float, default=7.5)
    parser.add_argument("--single-snr", type=float, default=9.0)
    parser.add_argument("--period-max", type=float, default=45.0)
    parser.add_argument("--threads", type=int, default=10, help="CPU threads for TLS (M4 Pro has 14 cores)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    catalogs = fetch_known_catalogs()
    targets = load_or_build_targets(args.limit, args.max_tmag, args.max_dist, args.min_eclat)
    if targets.empty:
        print("No targets returned from TIC query.")
        return

    done_tics: set[int] = set()
    if PROGRESS_CSV.exists():
        prev = pd.read_csv(PROGRESS_CSV)
        if "tic_id" in prev.columns:
            done_tics = set(prev["tic_id"].astype(int).tolist())
        print(f"Resuming sweep: {len(done_tics)} targets already scanned.")

    progress_rows = []
    cand_rows = []
    if PROGRESS_CSV.exists():
        progress_rows = pd.read_csv(PROGRESS_CSV).to_dict("records")
    if CANDIDATES_CSV.exists():
        cand_rows = pd.read_csv(CANDIDATES_CSV).to_dict("records")

    t_sweep_start = time.time()
    pending_df = targets[~targets["ID"].astype(int).isin(done_tics)].copy()
    print(f"Bulk-querying MAST for 2-min SPOC light curve URIs across {len(pending_df)} pending targets...")
    lc_url_map = bulk_find_tess_lc_urls(pending_df["ID"].astype(int).tolist(), batch_size=40)
    with_data = sum(1 for v in lc_url_map.values() if len(v) >= args.min_sectors)
    print(f"Bulk URI lookup complete in {time.time() - t_sweep_start:.1f}s — {with_data}/{len(pending_df)} targets have >= {args.min_sectors} SPOC sectors!")

    n_total = len(targets)

    for idx, row in targets.iterrows():
        tic_id = int(row["ID"])
        if tic_id in done_tics:
            continue

        t0_star = time.time()
        sector_uris = lc_url_map.get(tic_id, [])
        print(
            f"\n[{idx + 1}/{n_total}] TIC {tic_id} | Tmag={row['Tmag']:.2f} | "
            f"R*={row['rad']:.2f} Rsun | Teff={row['Teff']:.0f} K | d={row['d']:.1f} pc | SPOC sectors avail: {len(sector_uris)}"
        )

        if len(sector_uris) < args.min_sectors:
            print(f"  -> Skipped (only {len(sector_uris)} 2-min SPOC sector(s))")
            progress_rows.append({
                "tic_id": tic_id, "status": "SKIPPED_FEW_SECTORS", "n_sectors": len(sector_uris),
                "rms_ppm": np.nan, "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
            })
            pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
            done_tics.add(tic_id)
            continue

        lc = fetch_tess_lightcurve_fast(
            tic_id=tic_id,
            sector_uris=sector_uris,
            max_sectors=args.max_sectors,
            download_workers=6,
        )
        if lc is None or len(lc.sectors) < args.min_sectors:
            n_sec = len(lc.sectors) if lc is not None else 0
            print(f"  -> Skipped (downloaded {n_sec} usable SPOC sector(s))")
            progress_rows.append({
                "tic_id": tic_id, "status": "SKIPPED_FEW_SECTORS", "n_sectors": n_sec,
                "rms_ppm": np.nan, "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
            })
            pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
            done_tics.add(tic_id)
            continue

        r_s = float(row["rad"]) if pd.notna(row.get("rad")) else np.nan
        m_s = float(row["mass"]) if pd.notna(row.get("mass")) else (r_s ** 1.15 if np.isfinite(r_s) else np.nan)
        teff = float(row["Teff"]) if pd.notna(row.get("Teff")) else np.nan
        meta = TargetMetadata(
            tic_id=tic_id,
            ra=float(row["ra"]),
            dec=float(row["dec"]),
            tmag=float(row["Tmag"]),
            teff=teff,
            r_star=r_s,
            m_star=m_s,
            rho_star=(m_s / (r_s ** 3)) if (np.isfinite(m_s) and np.isfinite(r_s) and r_s > 0) else np.nan,
            distance_pc=float(row["d"]) if pd.notna(row.get("d")) else np.nan,
            contratio=float(row["contratio"]) if pd.notna(row.get("contratio")) else 0.0,
            u_ld=estimate_tess_limb_darkening(teff),
            eclat=float(row["eclat"]) if pd.notna(row.get("eclat")) else np.nan,
        )
        flat_t, flat_f, flat_fe, _ = detrend_lightcurve(lc.time, lc.flux, lc.flux_err, window_length=0.5, mask_flares=True)
        rms_ppm = float(1.4826 * np.median(np.abs(flat_f - 1.0)) * 1e6)
        print(f"  -> Stitched {len(lc.sectors)} sectors ({lc.baseline_days:.0f} d, {len(flat_t):,} pts), RMS = {rms_ppm:.0f} ppm")

        # Skip hyper-active rapidly rotating stars where 0.5d detrending leaves >1.5% residual RMS
        if rms_ppm > 15000.0:
            print(f"  -> Skipped (ultra-noisy/rapid rotator, post-detrend RMS={rms_ppm:.0f} ppm)")
            progress_rows.append({
                "tic_id": tic_id, "status": "SKIPPED_NOISY", "n_sectors": len(lc.sectors),
                "rms_ppm": round(rms_ppm, 1), "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
            })
            pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
            done_tics.add(tic_id)
            continue

        # Mode 1: Hybrid Multi-Year BLS + Full Limb-Darkened TLS!
        # Step 1a: Run full TLS directly on the longest contiguous multi-sector stretch (fast ~5-15s even for 10+ sectors!)
        block_mask = select_longest_contiguous_block(flat_t, max_gap_days=45.0)
        use_full_direct = (lc.baseline_days <= 380.0) or (np.sum(block_mask) > 0.90 * len(flat_t))

        if use_full_direct:
            p_cands, _ = run_iterative_tls(
                tic_id=tic_id,
                time=flat_t,
                flux=flat_f,
                flux_err=flat_fe,
                r_star=meta.r_star,
                m_star=meta.m_star,
                u_ld=meta.u_ld,
                contratio=meta.contratio,
                max_planets=2,
                sde_threshold=args.sde_thresh,
                snr_threshold=7.0,
                period_min=0.5,
                period_max=args.period_max,
                n_transits_min=2,
                oversampling_factor=2,
                n_threads=args.threads,
            )
        else:
            # Multi-year gap detected: run fast full-baseline BLS + contiguous-block TLS!
            bls_hit = run_fast_bls_prescreen(flat_t, flat_f, flat_fe, period_min=0.5, period_max=args.period_max)
            p_cands, _ = run_iterative_tls(
                tic_id=tic_id,
                time=flat_t[block_mask],
                flux=flat_f[block_mask],
                flux_err=flat_fe[block_mask],
                r_star=meta.r_star,
                m_star=meta.m_star,
                u_ld=meta.u_ld,
                contratio=meta.contratio,
                max_planets=2,
                sde_threshold=args.sde_thresh,
                snr_threshold=7.0,
                period_min=0.5,
                period_max=args.period_max,
                n_transits_min=2,
                oversampling_factor=2,
                n_threads=args.threads,
            )
            # If full-baseline BLS found a strong signal OR contiguous TLS found a candidate, refine on FULL multi-year baseline!
            if (bls_hit["snr"] >= 8.5 and not p_cands) or p_cands:
                # Narrow TLS around best periods OR run full multi-year refinement around detected period
                if p_cands:
                    p_ref = p_cands[0].period
                    p_lo = max(0.5, p_ref * 0.96)
                    p_hi = min(args.period_max, p_ref * 1.04)
                else:
                    p_ref = bls_hit["period"]
                    p_lo = max(0.5, p_ref * 0.92)
                    p_hi = min(args.period_max, p_ref * 1.08)
                print(f"  -> Multi-year refinement around P={p_ref:.4f}d (BLS SNR={bls_hit['snr']:.1f})...")
                ref_cands, _ = run_iterative_tls(
                    tic_id=tic_id,
                    time=flat_t,
                    flux=flat_f,
                    flux_err=flat_fe,
                    r_star=meta.r_star,
                    m_star=meta.m_star,
                    u_ld=meta.u_ld,
                    contratio=meta.contratio,
                    max_planets=1,
                    sde_threshold=3.5,
                    snr_threshold=7.5,
                    period_min=p_lo,
                    period_max=p_hi,
                    n_transits_min=2,
                    oversampling_factor=2,
                    n_threads=args.threads,
                )
                if ref_cands:
                    if p_cands:
                        ref_cands[0].sde = max(ref_cands[0].sde, p_cands[0].sde)
                    p_cands = ref_cands

        # Mode 2: Single-Transit / Long-Period Scan (using 1.0-day detrend window so long dips aren't smoothed away!)
        st_t, st_f, st_fe, _ = detrend_lightcurve(lc.time, lc.flux, lc.flux_err, window_length=1.0, mask_flares=True)
        # Map sector array cleanly onto detrended timestamps
        sec_interp = np.interp(st_t, lc.time, lc.sector_arr).round().astype(int)
        # Mask any periodic candidates found in Mode 1 before running single-transit scan
        if p_cands:
            from transitleastsquares import transit_mask
            st_keep = np.ones(len(st_t), dtype=bool)
            for pc in p_cands:
                st_keep &= ~transit_mask(st_t, pc.period, min(2.0 * pc.duration, 0.4 * pc.period), pc.t0)
            st_t, st_f, st_fe, sec_interp = st_t[st_keep], st_f[st_keep], st_fe[st_keep], sec_interp[st_keep]

        s_cands = run_single_transit_scan(
            tic_id=tic_id,
            time=st_t,
            flux=st_f,
            flux_err=st_fe,
            sector_arr=sec_interp,
            r_star=meta.r_star,
            contratio=meta.contratio,
            snr_threshold=args.single_snr,
            max_candidates=2,
        )

        # Vet periodic hits
        for pc in p_cands:
            # First run fast Layers 1-4; run TPF Pixel check (Layer 5) if it isn't already an obvious EB!
            pre_rep = vet_periodic_candidate(
                pc, lc, flat_t, flat_f, meta,
                run_pixel_check=False, run_catalog_check=True, catalogs_cache=catalogs,
            )
            do_pixel = (pre_rep.overall_verdict != "LIKELY FALSE POSITIVE")
            if do_pixel:
                rep = vet_periodic_candidate(
                    pc, lc, flat_t, flat_f, meta,
                    run_pixel_check=True, run_catalog_check=False, catalogs_cache=catalogs,
                )
                rep.catalog_check = pre_rep.catalog_check
                # Re-apply catalog flags cleanly
                if pre_rep.catalog_check is not None:
                    if any("EB" in str(m.get("type", "")) or "EA" in str(m.get("type", "")) or "EW" in str(m.get("type", "")) for m in pre_rep.catalog_check.vsx_matches):
                        if "NEARBY_VSX_EB" not in rep.flags:
                            rep.flags.append("NEARBY_VSX_EB")
                            rep.score = max(0.0, rep.score - 25.0)
                    if np.isfinite(pre_rep.catalog_check.gaia_host_ruwe) and pre_rep.catalog_check.gaia_host_ruwe > 1.4:
                        if "HIGH_GAIA_RUWE" not in rep.flags:
                            rep.flags.append("HIGH_GAIA_RUWE")
                            rep.score = max(0.0, rep.score - 10.0)
                # Keep overall_verdict consistent with updated score
                if rep.score < 45.0:
                    rep.overall_verdict = "LIKELY FALSE POSITIVE"
                elif rep.score < 65.0 and rep.overall_verdict in ("STRONG CANDIDATE", "PROMISING"):
                    rep.overall_verdict = "CAUTION"
            else:
                rep = pre_rep

            sheet_path = ""
            if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                sp = SHEETS_DIR / f"PERIODIC_TIC_{tic_id}_sig{pc.rank}.png"
                save_periodic_vetting_sheet(pc, rep, lc, flat_t, flat_f, meta, sp, title_prefix="CVZ HUNT")
                sheet_path = str(sp)

            print(
                f"  ★ PERIODIC HIT #{pc.rank}: P={pc.period:.4f}d, Depth={pc.depth_ppm:.0f}ppm, "
                f"Rp≈{pc.rp_earth:.2f}Re, SDE={pc.sde:.1f}, SNR={pc.snr:.1f} -> {rep.overall_verdict} ({rep.score:.0f}/100) {rep.flags}"
            )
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
                "simbad_otype": rep.catalog_check.simbad_otype if rep.catalog_check else "",
                "vsx_count": len(rep.catalog_check.vsx_matches) if rep.catalog_check else 0,
                "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                "distance_pc": round(meta.distance_pc, 1), "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
            })

        # Vet single-transit hits
        for sc_idx, sc in enumerate(s_cands, start=1):
            rep = vet_single_transit_candidate(
                sc, st_t, st_f, meta,
                run_pixel_check=True, run_catalog_check=True, catalogs_cache=catalogs,
            )
            sheet_path = ""
            if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                sp = SHEETS_DIR / f"SINGLE_TIC_{tic_id}_ev{sc_idx}.png"
                save_single_transit_sheet(sc, rep, lc, st_t, st_f, meta, sp)
                sheet_path = str(sp)

            print(
                f"  ◆ SINGLE-TRANSIT HIT: T0={sc.t0:.3f} (S{sc.sector}), Dur={sc.duration_days*24:.1f}h, "
                f"Depth={sc.depth_ppm:.0f}ppm, Rp≈{sc.rp_earth:.2f}Re, SNR={sc.snr:.1f} -> {rep.overall_verdict} ({rep.score:.0f}/100) {rep.flags}"
            )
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
                "simbad_otype": rep.catalog_check.simbad_otype if rep.catalog_check else "",
                "vsx_count": len(rep.catalog_check.vsx_matches) if rep.catalog_check else 0,
                "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                "distance_pc": round(meta.distance_pc, 1), "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
            })

        elapsed = round(time.time() - t0_star, 1)
        if not p_cands and not s_cands:
            print(f"  -> Clean (no signals above threshold) in {elapsed:.1f}s")

        progress_rows.append({
            "tic_id": tic_id, "status": "SCANNED", "n_sectors": len(lc.sectors),
            "rms_ppm": round(rms_ppm, 1), "n_periodic": len(p_cands), "n_single": len(s_cands), "elapsed_s": elapsed,
        })
        pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
        if cand_rows:
            pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False]).to_csv(CANDIDATES_CSV, index=False)
        done_tics.add(tic_id)

    print(f"\n{'='*78}")
    print(f"SWEEP COMPLETE in {(time.time() - t_sweep_start)/60:.1f} min!")
    print(f"Progress saved:   {PROGRESS_CSV}")
    if cand_rows:
        cdf = pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False])
        cdf.to_csv(CANDIDATES_CSV, index=False)
        print(f"Candidates saved: {CANDIDATES_CSV} ({len(cdf)} total signals)")
        top = cdf[cdf["verdict"].isin(["STRONG CANDIDATE", "PROMISING"])]
        print(f"STRONG / PROMISING candidates: {len(top)}")
        if not top.empty:
            print(top[["tic_id", "mode", "verdict", "score", "period_days", "depth_ppm", "rp_earth", "snr", "pixel_status", "flags"]].to_string(index=False))
    else:
        print("No candidates above threshold in this batch.")


if __name__ == "__main__":
    main()
