#!/usr/bin/env python3
"""
Stage 1 Benchmark:
  1. Multi-planet recovery + 5-layer vetting on TOI-270 (TIC 259377017)
     [2 sub-Neptunes + 1.25 R_earth rocky super-Earth!]
  2. False-positive rejection test on a real TESS ExoFOP False Positive (EB / BEB)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paths import BENCHMARKS_DIR

from exoplanet_hunter import (
    detrend_lightcurve,
    fetch_known_catalogs,
    fetch_tess_lightcurve,
    fetch_tic_metadata,
    run_iterative_tls,
    save_periodic_vetting_sheet,
    vet_periodic_candidate,
)

RESULTS_DIR = BENCHMARKS_DIR / "stage1_benchmark"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_benchmark_target(
    tic_id: int,
    label: str,
    catalogs: dict,
    max_sectors: int = 4,
    max_planets: int = 4,
):
    t_start = time.time()
    print(f"\n{'='*78}")
    print(f"BENCHMARK: {label} (TIC {tic_id})")
    print(f"{'='*78}")

    meta = fetch_tic_metadata(tic_id)
    print(
        f"TIC Metadata: Tmag={meta.tmag:.2f}, Teff={meta.teff:.0f} K, "
        f"R*={meta.r_star:.3f} Rsun, M*={meta.m_star:.3f} Msun, "
        f"d={meta.distance_pc:.1f} pc, contratio={meta.contratio:.4f}, u={meta.u_ld}"
    )

    lc = fetch_tess_lightcurve(tic_id, author="SPOC", exptime=120, max_sectors=max_sectors)
    if lc is None:
        print(f"ERROR: Could not fetch 2-min SPOC light curve for TIC {tic_id}")
        return []

    print(f"Loaded {lc.n_points:,} cadences across {len(lc.sectors)} sectors {lc.sectors} (baseline {lc.baseline_days:.1f} d)")

    flat_t, flat_f, flat_fe, _ = detrend_lightcurve(lc.time, lc.flux, lc.flux_err, window_length=0.5, mask_flares=True)
    rms_ppm = 1.4826 * np.median(np.abs(flat_f - 1.0)) * 1e6
    print(f"Detrended: {len(flat_t):,} points, robust RMS = {rms_ppm:.0f} ppm")

    cands, _ = run_iterative_tls(
        tic_id=tic_id,
        time=flat_t,
        flux=flat_f,
        flux_err=flat_fe,
        r_star=meta.r_star,
        m_star=meta.m_star,
        u_ld=meta.u_ld,
        contratio=meta.contratio,
        max_planets=max_planets,
        sde_threshold=7.0,
        snr_threshold=6.5,
        period_min=0.5,
        period_max=20.0,
        n_transits_min=2,
    )

    print(f"Found {len(cands)} periodic signal(s) above SDE>=7.0 in {time.time() - t_start:.1f}s:")
    outputs = []
    for cand in cands:
        rep = vet_periodic_candidate(
            cand=cand,
            lc=lc,
            flat_time=flat_t,
            flat_flux=flat_f,
            meta=meta,
            run_pixel_check=True,
            run_catalog_check=True,
            catalogs_cache=catalogs,
        )
        sheet_path = RESULTS_DIR / f"TIC_{tic_id}_sig{cand.rank}_{label.lower().replace(' ', '_')}.png"
        save_periodic_vetting_sheet(cand, rep, lc, flat_t, flat_f, meta, sheet_path, title_prefix=label)

        print(
            f"\n  Signal #{cand.rank}: P = {cand.period:.5f} d | Dur = {cand.duration*24:.2f} hr | "
            f"Depth = {cand.depth_ppm:.0f} ppm | Rp ≈ {cand.rp_earth:.2f} R_earth | "
            f"SDE = {cand.sde:.1f} | SNR = {cand.snr:.1f} | N = {cand.distinct_transit_count}"
        )
        print(f"    VERDICT: {rep.overall_verdict} (Score {rep.score:.0f}/100)  Flags: {rep.flags}")
        print(f"    L1 Signal:    [{rep.layer1_status}] {rep.layer1_note}")
        print(f"    L2 Odd/Even:  [{rep.layer2_status}] {rep.layer2_note}")
        print(f"    L3 Secondary: [{rep.layer3_status}] {rep.layer3_note}")
        print(f"    L4 Physics:   [{rep.layer4_status}] {rep.layer4_note}")
        print(f"    L5 Pixel TPF: [{rep.layer5_status}] {rep.layer5_note}")
        print(f"    Saved sheet:  {sheet_path}")
        outputs.append((cand, rep, sheet_path))

    return outputs


def pick_known_tess_fp(catalogs: dict) -> int:
    """Pick a clean bright known False Positive (eclipsing binary / BEB) from NASA TOI table."""
    toi = catalogs.get("toi")
    if toi is None or toi.empty:
        # Fallback: well-known TESS eclipsing binary false positive TOI-136 / TIC 410153553 etc.
        return 231663901
    fps = toi[
        (toi["tfopwg_disp"] == "FP")
        & (toi["st_tmag"] > 8.0)
        & (toi["st_tmag"] < 11.2)
        & (toi["pl_orbper"] > 1.2)
        & (toi["pl_orbper"] < 5.5)
        & (toi["pl_trandep"] > 3000)
        & (toi["pl_trandep"] < 40000)
    ].copy()
    if fps.empty:
        return 231663901
    # Check first few to ensure 2-min SPOC exists
    import lightkurve as lk
    for tid in fps["tid"].astype(int).head(15):
        try:
            sr = lk.search_lightcurve(f"TIC {tid}", mission="TESS", author="SPOC", exptime=120)
            if sr is not None and len(sr) >= 1:
                return int(tid)
        except Exception:
            continue
    return int(fps["tid"].iloc[0])


def main():
    print("Fetching NASA Exoplanet Archive TOI / Confirmed / CTOI catalogs (cached)...")
    catalogs = fetch_known_catalogs()
    print(
        f"Catalogs loaded: {len(catalogs['confirmed']):,} confirmed planets, "
        f"{len(catalogs['toi']):,} TOIs, {len(catalogs['ctoi']):,} CTOIs"
    )

    # 1. TOI-270 (TIC 259377017): 3 confirmed planets (b: 3.360d 1.25 Re, c: 5.660d 2.42 Re, d: 11.380d 2.13 Re)
    run_benchmark_target(
        tic_id=259377017,
        label="TOI-270",
        catalogs=catalogs,
        max_sectors=5,
        max_planets=4,
    )

    # 2. Known TESS False Positive (EB / BEB) to verify our 5-layer vetting rejects impostors
    fp_tic = pick_known_tess_fp(catalogs)
    run_benchmark_target(
        tic_id=fp_tic,
        label="Known_FP",
        catalogs=catalogs,
        max_sectors=2,
        max_planets=1,
    )


if __name__ == "__main__":
    main()
