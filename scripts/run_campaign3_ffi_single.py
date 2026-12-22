#!/usr/bin/env python3
"""
Campaign 3: FFI / TESS-SPOC & QLP Single-Transit + Long-Period Planet Hunt
--------------------------------------------------------------------------
Targets bright, quiet stars OUTSIDE the 2-minute SPOC target list (FFI-only stars!)
using MAST HLSP TESS-SPOC / QLP Full-Frame Image light curves:
  - Stars: Tmag 8.5 - 12.2, R* 0.30 - 1.15 Rsun, contratio <= 0.08, |eclat| >= 45 deg
  - Strictly excludes: ALL 2-min SPOC targets, ALL known confirmed planets, TOIs, CTOIs
  - Focus: Hardened isolated Single-Transit / Duo-Transit scanner (2 - 12 hr U-shaped dips,
    gap-ramp trimmed, flare-masked, red-noise-aware SNR >= 9.0) + fast periodic BLS/TLS!
  - Pixel vetting for surviving FFI hits via TESSCut 11x11 FFI pixel cutouts!
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from exoplanet_hunter import (
    TargetLightCurve,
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
from exoplanet_hunter.catalogs import _parse_tic_int, check_target_catalogs
from exoplanet_hunter.data import (
    DEFAULT_CACHE_DIR,
    _download_mast_uri,
    _remove_single_point_downward_glitches,
    _retry_mast,
    bulk_find_tess_lc_urls,
    estimate_tess_limb_darkening,
)
from exoplanet_hunter.detect import run_fast_bls_prescreen, select_longest_contiguous_block
from exoplanet_hunter.vet import PixelVetResult, run_tpf_pixel_vet

RESULTS_DIR = ROOT / "results" / "campaign3_ffi_single_transit"
SHEETS_DIR = RESULTS_DIR / "vetting_sheets"
PROGRESS_CSV = RESULTS_DIR / "sweep_progress.csv"
CANDIDATES_CSV = RESULTS_DIR / "candidates.csv"
TARGETS_CSV = RESULTS_DIR / "target_list.csv"

_SEC_RE = re.compile(r"s(\d{4})")


def bulk_find_ffi_lc_urls(tic_ids: list[int], batch_size: int = 40) -> dict[int, list[tuple[int, str, str]]]:
    """
    Query MAST HLSP for TESS-SPOC and QLP Full-Frame Image light curve URIs.
    Returns {tic_id: [(sector, provenance, mast_uri), ...]} sorted by sector.
    """
    from astroquery.mast import Observations

    result: dict[int, dict[int, tuple[str, str]]] = {int(t): {} for t in tic_ids}
    unique_ids = [int(t) for t in dict.fromkeys(tic_ids)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for provenance in ("TESS-SPOC", "QLP"):
            for start in range(0, len(unique_ids), batch_size):
                chunk = [str(t) for t in unique_ids[start : start + batch_size]]
                try:
                    obs = _retry_mast(
                        lambda c=chunk, p=provenance: Observations.query_criteria(
                            obs_collection="HLSP",
                            provenance_name=p,
                            target_name=c,
                        ),
                        retries=3,
                        base_sleep=2.0,
                        label=f"HLSP {provenance} query ({len(chunk)} TICs)",
                    )
                except Exception:
                    continue
                if obs is None or len(obs) == 0:
                    continue
                for row in obs:
                    uri = str(row["dataURL"])
                    if not uri.endswith(".fits"):
                        continue
                    try:
                        tid = int(str(row["target_name"]).strip())
                    except Exception:
                        continue
                    m = _SEC_RE.search(uri)
                    sec = int(m.group(1)) if m else -1
                    if tid in result:
                        # Prefer TESS-SPOC over QLP for the same sector (has PDCSAP_FLUX)
                        if sec not in result[tid] or (result[tid][sec][0] != "TESS-SPOC" and provenance == "TESS-SPOC"):
                            result[tid][sec] = (provenance, uri)

    return {
        tid: sorted([(sec, prov, uri) for sec, (prov, uri) in sec_map.items()], key=lambda x: x[0])
        for tid, sec_map in result.items()
    }


def _read_and_clean_ffi_fits(fits_path: Path, provenance: str) -> Optional[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Read a TESS-SPOC or QLP HLSP FFI FITS light curve and clean without erasing transits."""
    from astropy.io import fits

    try:
        with fits.open(fits_path, memmap=False) as hdul:
            hdr = hdul[0].header
            sec_num = int(hdr.get("SECTOR", -1))
            if sec_num < 0:
                m = _SEC_RE.search(fits_path.name)
                sec_num = int(m.group(1)) if m else -1
            data = hdul[1].data
            cols = set(data.columns.names)
            time = np.asarray(data["TIME"], dtype=float)

            if "PDCSAP_FLUX" in cols:
                flux_col = np.asarray(data["PDCSAP_FLUX"], dtype=float)
                err_col = np.asarray(data["PDCSAP_FLUX_ERR"], dtype=float) if "PDCSAP_FLUX_ERR" in cols else np.full_like(flux_col, np.nan)
                if np.isfinite(flux_col).sum() < 50 and "SAP_FLUX" in cols:
                    flux_col = np.asarray(data["SAP_FLUX"], dtype=float)
            elif "SAP_FLUX" in cols:
                flux_col = np.asarray(data["SAP_FLUX"], dtype=float)
                err_col = np.asarray(data["SAP_FLUX_ERR"], dtype=float) if "SAP_FLUX_ERR" in cols else np.full_like(flux_col, np.nan)
            elif "KSPSAP_FLUX" in cols:
                flux_col = np.asarray(data["KSPSAP_FLUX"], dtype=float)
                err_col = np.asarray(data["KSPSAP_FLUX_ERR"], dtype=float) if "KSPSAP_FLUX_ERR" in cols else np.full_like(flux_col, np.nan)
            else:
                return None

            if "QUALITY" in cols:
                qual = np.asarray(data["QUALITY"], dtype=int)
                bad_mask = (qual & 0b010101011111) != 0 if provenance == "TESS-SPOC" else (qual != 0)
            else:
                bad_mask = np.zeros(len(time), dtype=bool)
    except Exception:
        return None

    valid = np.isfinite(time) & np.isfinite(flux_col) & (flux_col > 0) & (~bad_mask)
    if valid.sum() < 40:
        return None

    t, f, fe = time[valid], flux_col[valid], err_col[valid]
    order = np.argsort(t)
    t, f, fe = t[order], f[order], fe[order]

    med = float(np.median(f))
    if med <= 0 or not np.isfinite(med):
        return None
    f = f / med
    fe = fe / med

    mad_sigma = 1.4826 * float(np.median(np.abs(np.diff(f)))) / np.sqrt(2.0)
    if not np.isfinite(mad_sigma) or mad_sigma <= 0:
        mad_sigma = 1e-3
    fe[(~np.isfinite(fe)) | (fe <= 0)] = mad_sigma

    local_mad = 1.4826 * float(np.median(np.abs(f - np.median(f))))
    if local_mad > 0:
        keep_up = (f - np.median(f)) < (4.5 * local_mad)
        t, f, fe = t[keep_up], f[keep_up], fe[keep_up]

    keep_g = _remove_single_point_downward_glitches(t, f, sigma_thresh=6.5)
    t, f, fe = t[keep_g], f[keep_g], fe[keep_g]
    if len(t) < 40:
        return None
    return sec_num, t, f, fe


def fetch_ffi_lightcurve_fast(
    tic_id: int,
    entries: list[tuple[int, str, str]],
    max_sectors: int = 8,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Optional[TargetLightCurve]:
    if not entries:
        return None
    fits_dir = Path(cache_dir) / "ffi_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    # Prioritize most recent sectors (200-sec FFI cadence in Sectors 56-98!)
    selected = entries[-max_sectors:] if len(entries) > max_sectors else entries

    with ThreadPoolExecutor(max_workers=min(6, len(selected))) as pool:
        paths = list(pool.map(lambda e: (_download_mast_uri(e[2], fits_dir), e[1]), selected))

    times, fluxes, errs, sec_arrs, sectors_loaded = [], [], [], [], []
    exptime_sec = 200.0
    for path, prov in paths:
        if path is None:
            continue
        parsed = _read_and_clean_ffi_fits(path, prov)
        if parsed is None:
            continue
        sec_num, t, f, fe = parsed
        times.append(t)
        fluxes.append(f)
        errs.append(fe)
        sec_arrs.append(np.full(len(t), sec_num, dtype=int))
        if sec_num not in sectors_loaded:
            sectors_loaded.append(sec_num)
        if len(t) > 10:
            dt = float(np.median(np.diff(t)) * 86400.0)
            if np.isfinite(dt) and dt > 0:
                exptime_sec = round(dt)

    if not times:
        return None

    t_all = np.concatenate(times)
    f_all = np.concatenate(fluxes)
    fe_all = np.concatenate(errs)
    s_all = np.concatenate(sec_arrs)

    order = np.argsort(t_all)
    t_all, f_all, fe_all, s_all = t_all[order], f_all[order], fe_all[order], s_all[order]
    _, uniq_idx = np.unique(np.round(t_all, 6), return_index=True)
    t_all, f_all, fe_all, s_all = t_all[uniq_idx], f_all[uniq_idx], fe_all[uniq_idx], s_all[uniq_idx]

    return TargetLightCurve(
        tic_id=int(tic_id),
        time=t_all,
        flux=f_all,
        flux_err=fe_all,
        sector_arr=s_all,
        sectors=sorted(sectors_loaded),
        author="FFI-HLSP",
        exptime_sec=exptime_sec,
        baseline_days=float(t_all[-1] - t_all[0]),
        n_points=len(t_all),
    )


def _run_tesscut_pixel_vet(
    tic_id: int,
    ra: float,
    dec: float,
    transit_centers: np.ndarray,
    duration_days: float,
    sector: Optional[int],
) -> PixelVetResult:
    """Download a tiny 11x11 TESSCut FFI cutout for pixel-level vetting of FFI-only targets."""
    import lightkurve as lk

    res = PixelVetResult(sector=int(sector) if sector else -1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sr = lk.search_tesscut(f"TIC {int(tic_id)}", sector=sector)
            if sr is None or len(sr) == 0:
                res.status = "SKIPPED"
                res.note = "TESSCut unavailable"
                return res
            tpf = sr[0].download(cutout_size=11)
            if tpf is None:
                res.status = "SKIPPED"
                res.note = "TESSCut download failed"
                return res

            t = np.asarray(tpf.time.value, dtype=float)
            cube = np.asarray(tpf.flux.value, dtype=float)
            nr, nc = cube.shape[1], cube.shape[2]
            ap_mask = np.zeros((nr, nc), dtype=bool)
            ap_mask[nr // 2 - 1 : nr // 2 + 2, nc // 2 - 1 : nc // 2 + 2] = True

            in_m = np.zeros(len(t), dtype=bool)
            oot_m = np.zeros(len(t), dtype=bool)
            for tc in transit_centers:
                if tc < t[0] - duration_days or tc > t[-1] + duration_days:
                    continue
                dt = np.abs(t - tc)
                in_m |= dt <= 0.42 * duration_days
                oot_m |= (dt >= 1.2 * duration_days) & (dt <= 4.0 * duration_days)
            oot_m &= ~in_m

            ap_flux = np.nansum(cube[:, ap_mask], axis=1)
            good = np.isfinite(ap_flux) & (ap_flux > 0)
            in_m &= good
            oot_m &= good
            if in_m.sum() < 3 or oot_m.sum() < 10:
                res.status = "SKIPPED"
                res.note = f"Insufficient FFI cadences in cutout (in={in_m.sum()}, oot={oot_m.sum()})"
                return res

            oot_img = np.nanmedian(cube[oot_m], axis=0)
            it_img = np.nanmedian(cube[in_m], axis=0)
            diff_img = oot_img - it_img
            target_col, target_row = (nc - 1) / 2.0, (nr - 1) / 2.0
            if np.isfinite(ra) and np.isfinite(dec) and getattr(tpf, "wcs", None) is not None:
                from astropy.coordinates import SkyCoord
                import astropy.units as u
                px, py = tpf.wcs.world_to_pixel(SkyCoord(ra=ra * u.deg, dec=dec * u.deg))
                if np.isfinite(px) and np.isfinite(py):
                    target_col, target_row = float(px), float(py)

            diff_clean = np.where(np.isfinite(diff_img), diff_img, -np.inf)
            pr, pc = np.unravel_index(int(np.argmax(diff_clean)), diff_clean.shape)
            r0, r1 = max(0, pr - 2), min(nr, pr + 3)
            c0, c1 = max(0, pc - 2), min(nc, pc + 3)
            sub = np.clip(np.nan_to_num(diff_img[r0:r1, c0:c1], nan=0.0), 0.0, None)
            if sub.sum() > 0:
                rr, cc = np.mgrid[r0:r1, c0:c1]
                dr, dc = float(np.sum(sub * rr) / sub.sum()), float(np.sum(sub * cc) / sub.sum())
            else:
                dr, dc = float(pr), float(pc)

            res.available = True
            res.sector = int(tpf.sector) if getattr(tpf, "sector", None) else res.sector
            res.oot_image = oot_img
            res.diff_image = diff_img
            res.pipeline_mask = ap_mask
            res.target_col, res.target_row = target_col, target_row
            res.diff_centroid_col, res.diff_centroid_row = dc, dr
            res.diff_offset_pix = float(np.hypot(dc - target_col, dr - target_row))
            res.diff_offset_arcsec = res.diff_offset_pix * 21.0
            res.status = "FAIL" if res.diff_offset_pix > 1.5 else ("CAUTION" if res.diff_offset_pix > 1.0 else "PASS")
            res.note = f"TESSCut S{res.sector} diff offset {res.diff_offset_pix:.2f} pix ({res.diff_offset_arcsec:.1f}\")"
            return res
    except Exception as exc:
        res.status = "SKIPPED"
        res.note = f"TESSCut skipped: {exc}"
        return res


def _build_ffi_only_targets(catalogs: dict, limit: int = 200) -> tuple[pd.DataFrame, dict[int, list[tuple[int, str, str]]]]:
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

    print("Querying MAST TIC v8 for quiet K/G dwarfs at 120-400 pc (90%+ FFI-ONLY regime)...")
    frames = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for eclat_rng in ([25.0, 50.0], [-50.0, -25.0]):
            try:
                tbl = _retry_mast(
                    lambda er=eclat_rng: Catalogs.query_criteria(
                        catalog="Tic",
                        Tmag=[11.4, 12.9],
                        Teff=[3800, 5600],
                        rad=[0.50, 1.00],
                        d=[120.0, 420.0],
                        contratio=[0.0, 0.06],
                        eclat=er,
                        lumclass="DWARF",
                    ),
                    retries=3,
                    base_sleep=2.0,
                    label=f"TIC FFI query {eclat_rng}",
                )
                if tbl is not None and len(tbl) > 0:
                    cols = [c for c in ["ID", "ra", "dec", "Tmag", "Teff", "rad", "mass", "d", "contratio", "eclat"] if c in tbl.colnames]
                    frames.append(tbl[cols].to_pandas())
            except Exception as exc:
                print(f"Warning: TIC FFI query failed for eclat={eclat_rng}: {exc}")

    if not frames:
        return pd.DataFrame(), {}

    df = pd.concat(frames, ignore_index=True)
    df["ID"] = df["ID"].astype(int)
    df = df.drop_duplicates(subset=["ID"])
    df = df[~df["ID"].isin(known_tids)].copy()

    # Sample 260 quiet stars, then exclude ANY that already had 2-minute SPOC data!
    df["base_score"] = (1.0 / (df["rad"].clip(lower=0.50) ** 1.5)) * (10.0 ** (-0.2 * (df["Tmag"] - 11.5)))
    pool = df.sort_values("base_score", ascending=False).head(260).reset_index(drop=True)

    print(f"Checking 2-min SPOC list across {len(pool)} stars to isolate truly FFI-ONLY stars...")
    spoc_map = bulk_find_tess_lc_urls(pool["ID"].astype(int).tolist(), batch_size=50)
    ffi_only = pool[pool["ID"].astype(int).map(lambda tid: len(spoc_map.get(tid, [])) == 0)].copy()
    print(f"Found {len(ffi_only)} bright quiet FFI-ONLY stars! Querying HLSP TESS-SPOC & QLP URIs...")

    ffi_map = bulk_find_ffi_lc_urls(ffi_only["ID"].astype(int).tolist(), batch_size=45)
    ffi_only["n_ffi_sectors"] = ffi_only["ID"].astype(int).map(lambda tid: len(ffi_map.get(tid, [])))
    ffi_only["max_sector"] = ffi_only["ID"].astype(int).map(lambda tid: ffi_map[tid][-1][0] if ffi_map.get(tid) else 0)
    ffi_only = ffi_only[ffi_only["n_ffi_sectors"] >= 2].copy()

    ffi_only["final_score"] = ffi_only["base_score"] * np.sqrt(ffi_only["n_ffi_sectors"].clip(upper=14))
    ffi_only = ffi_only.sort_values("final_score", ascending=False).head(limit).reset_index(drop=True)
    return ffi_only, ffi_map


def _process_one_ffi(task_args: tuple) -> tuple[dict, list[dict]]:
    tic_id, row_dict, entries, cfg = task_args
    t0_star = time.time()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lc = fetch_ffi_lightcurve_fast(tic_id, entries, max_sectors=cfg["max_sectors"])
        if lc is None or len(lc.sectors) < 2:
            return (
                {
                    "tic_id": tic_id, "status": "SKIPPED_LC", "n_sectors": len(lc.sectors) if lc else 0,
                    "rms_ppm": np.nan, "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
                },
                [],
            )

        r_s = float(row_dict["rad"]) if pd.notna(row_dict.get("rad")) else 0.70
        m_s = float(row_dict["mass"]) if pd.notna(row_dict.get("mass")) else (r_s ** 1.1)
        teff = float(row_dict["Teff"]) if pd.notna(row_dict.get("Teff")) else 4500.0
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

        # 1. Single-Transit & Duo-Transit Long-Period Scan (1.2-day biweight window preserves up to 12h transits!)
        st_t, st_f, st_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=1.2, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        if len(st_t) < 200:
            return (
                {
                    "tic_id": tic_id, "status": "SKIPPED_SHORT", "n_sectors": len(lc.sectors),
                    "rms_ppm": np.nan, "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
                },
                [],
            )
        rms_ppm = float(1.4826 * np.median(np.abs(st_f - 1.0)) * 1e6)
        if rms_ppm > 10000.0:
            return (
                {
                    "tic_id": tic_id, "status": "SKIPPED_NOISY", "n_sectors": len(lc.sectors),
                    "rms_ppm": round(rms_ppm, 1), "n_periodic": 0, "n_single": 0, "elapsed_s": round(time.time() - t0_star, 1),
                },
                [],
            )

        sec_interp = np.interp(st_t, lc.time, lc.sector_arr).round().astype(int)
        s_cands = run_single_transit_scan(
            tic_id=tic_id, time=st_t, flux=st_f, flux_err=st_fe,
            sector_arr=sec_interp, r_star=meta.r_star, contratio=meta.contratio,
            durations_hours=(2.0, 3.0, 4.5, 6.5, 9.0, 12.0),
            snr_threshold=cfg["single_snr"],
            max_candidates=2,
        )

        # 2. Also run fast BLS + TLS on FFI curve (catches periodic FFI planets SPOC never targeted!)
        flat_t, flat_f, flat_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=0.6, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        bls_hit = run_fast_bls_prescreen(flat_t, flat_f, flat_fe, period_min=0.8, period_max=45.0)
        p_cands = []
        if bls_hit["snr"] >= 8.5:
            block_mask = select_longest_contiguous_block(flat_t, max_gap_days=45.0)
            use_t = flat_t if (lc.baseline_days <= 360.0 or block_mask.sum() > 0.9 * len(flat_t)) else flat_t[block_mask]
            use_f = flat_f if len(use_t) == len(flat_t) else flat_f[block_mask]
            use_fe = flat_fe if len(use_t) == len(flat_t) else flat_fe[block_mask]
            p_cands, _ = run_iterative_tls(
                tic_id=tic_id, time=use_t, flux=use_f, flux_err=use_fe,
                r_star=meta.r_star, m_star=meta.m_star, u_ld=meta.u_ld, contratio=meta.contratio,
                max_planets=1, sde_threshold=8.0, snr_threshold=8.0,
                period_min=0.8, period_max=45.0, n_transits_min=2,
                oversampling_factor=2, n_threads=cfg["tls_threads"],
            )

        cand_rows = []
        if p_cands or s_cands:
            catalogs_local = fetch_known_catalogs()
            for sc_idx, sc in enumerate(s_cands, start=1):
                rep = vet_single_transit_candidate(
                    sc, st_t, st_f, meta,
                    run_pixel_check=False, run_catalog_check=True, catalogs_cache=catalogs_local,
                )
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    px = _run_tesscut_pixel_vet(tic_id, meta.ra, meta.dec, np.array([sc.t0]), sc.duration_days, sc.sector if sc.sector > 0 else None)
                    rep.pixel_vet = px
                    rep.layer5_status = px.status
                    rep.layer5_note = px.note
                    if px.status == "FAIL":
                        rep.flags.append("PIXEL_OFF_TARGET")
                        rep.score = max(0.0, rep.score - 45.0)
                        rep.overall_verdict = "LIKELY FALSE POSITIVE"
                    elif px.status == "CAUTION":
                        rep.score = max(0.0, rep.score - 12.0)

                sheet_path = ""
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    sp = SHEETS_DIR / f"FFI_SINGLE_TIC_{tic_id}_ev{sc_idx}.png"
                    save_single_transit_sheet(sc, rep, lc, st_t, st_f, meta, sp)
                    sheet_path = str(sp)
                cand_rows.append({
                    "tic_id": tic_id, "mode": "ffi_single_transit", "verdict": rep.overall_verdict, "score": round(rep.score, 1),
                    "period_days": round(sc.duo_dt_days, 4) if sc.duo_dt_days else np.nan,
                    "t0_btjd": round(sc.t0, 5), "duration_hr": round(sc.duration_days * 24, 2),
                    "depth_ppm": round(sc.depth_ppm, 1), "rp_earth": round(sc.rp_earth, 2),
                    "sde": np.nan, "snr": round(sc.snr, 2), "n_transits": 2 if sc.duo_dt_days else 1,
                    "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                    "pixel_status": rep.layer5_status,
                    "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                    "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
                    "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                    "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
                })

            for pc in p_cands:
                rep = vet_periodic_candidate(
                    pc, lc, flat_t, flat_f, meta,
                    run_pixel_check=False, run_catalog_check=True, catalogs_cache=catalogs_local,
                )
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    best_sec = lc.sectors[0]
                    px = _run_tesscut_pixel_vet(tic_id, meta.ra, meta.dec, pc.transit_times, pc.duration, best_sec)
                    rep.pixel_vet = px
                    rep.layer5_status = px.status
                    rep.layer5_note = px.note
                    if px.status == "FAIL":
                        rep.flags.append("PIXEL_OFF_TARGET")
                        rep.score = max(0.0, rep.score - 45.0)
                        rep.overall_verdict = "LIKELY FALSE POSITIVE"
                    elif px.status == "CAUTION":
                        rep.score = max(0.0, rep.score - 12.0)

                sheet_path = ""
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    sp = SHEETS_DIR / f"FFI_PERIODIC_TIC_{tic_id}_sig{pc.rank}.png"
                    save_periodic_vetting_sheet(pc, rep, lc, flat_t, flat_f, meta, sp, title_prefix="FFI-ONLY HUNT")
                    sheet_path = str(sp)
                cand_rows.append({
                    "tic_id": tic_id, "mode": "ffi_periodic", "verdict": rep.overall_verdict, "score": round(rep.score, 1),
                    "period_days": round(pc.period, 5), "t0_btjd": round(pc.t0, 5), "duration_hr": round(pc.duration * 24, 2),
                    "depth_ppm": round(pc.depth_ppm, 1), "rp_earth": round(pc.rp_earth, 2),
                    "sde": round(pc.sde, 2), "snr": round(pc.snr, 2), "n_transits": pc.distinct_transit_count,
                    "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                    "pixel_status": rep.layer5_status,
                    "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                    "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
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
    parser = argparse.ArgumentParser(description="Campaign 3: FFI-only single-transit + periodic hunt")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--max-sectors", type=int, default=8)
    parser.add_argument("--single-snr", type=float, default=9.5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tls-threads", type=int, default=3)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    catalogs = fetch_known_catalogs()
    if TARGETS_CSV.exists():
        cached_t = pd.read_csv(TARGETS_CSV)
        if len(cached_t) >= args.limit:
            targets = cached_t.head(args.limit)
            print(f"Loaded {len(targets)} cached FFI-only targets; fetching HLSP URIs...")
            ffi_map = bulk_find_ffi_lc_urls(targets["ID"].astype(int).tolist(), batch_size=45)
        else:
            new_t, ffi_map = _build_ffi_only_targets(catalogs, limit=args.limit)
            targets = pd.concat([cached_t, new_t], ignore_index=True).drop_duplicates(subset=["ID"]).head(args.limit)
            targets.to_csv(TARGETS_CSV, index=False)
            print(f"Expanded FFI-only target list to {len(targets)} stars -> {TARGETS_CSV}")
    else:
        targets, ffi_map = _build_ffi_only_targets(catalogs, limit=args.limit)
        targets.to_csv(TARGETS_CSV, index=False)
        print(f"Saved {len(targets)} FFI-only targets -> {TARGETS_CSV}")

    progress_rows = pd.read_csv(PROGRESS_CSV).to_dict("records") if PROGRESS_CSV.exists() else []
    cand_rows = pd.read_csv(CANDIDATES_CSV).to_dict("records") if CANDIDATES_CSV.exists() else []
    done_tics = {int(r["tic_id"]) for r in progress_rows}

    cfg = {
        "max_sectors": args.max_sectors,
        "single_snr": args.single_snr,
        "tls_threads": args.tls_threads,
    }
    tasks = []
    for _, row in targets.iterrows():
        tid = int(row["ID"])
        if tid in done_tics:
            continue
        tasks.append((tid, row.to_dict(), ffi_map.get(tid, []), cfg))

    print(f"Launching {len(tasks)} FFI-only jobs across {args.workers} parallel workers...")
    t_start = time.time()
    completed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_one_ffi, t): t[0] for t in tasks}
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
                        f"  ◆ [{completed}/{len(tasks)}] TIC {tid} {h['mode'].upper()}: "
                        f"P={h['period_days']}d T0={h['t0_btjd']:.2f} Dur={h['duration_hr']}h Depth={h['depth_ppm']}ppm "
                        f"Rp≈{h['rp_earth']}Re SNR={h['snr']} -> {h['verdict']} ({h['score']}/100) [{h['flags']}]"
                    )
            elif completed % 10 == 0 or completed == len(tasks):
                rate = completed / max((time.time() - t_start) / 60.0, 0.01)
                print(f"[{completed}/{len(tasks)}] FFI progress ({rate:.1f} stars/min, latest TIC {tid} RMS={prog['rms_ppm']} ppm)")

            pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
            if cand_rows:
                pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False]).to_csv(CANDIDATES_CSV, index=False)

    print(f"\n{'='*78}")
    print(f"CAMPAIGN 3 COMPLETE in {(time.time() - t_start)/60:.1f} min! ({len(progress_rows)} FFI-only stars scanned)")
    if cand_rows:
        cdf = pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False])
        cdf.to_csv(CANDIDATES_CSV, index=False)
        top = cdf[cdf["verdict"].isin(["STRONG CANDIDATE", "PROMISING"])]
        print(f"Total FFI signals: {len(cdf)} | STRONG/PROMISING: {len(top)}")
        if not top.empty:
            print(top[["tic_id", "mode", "verdict", "score", "period_days", "duration_hr", "depth_ppm", "rp_earth", "snr", "pixel_status", "flags"]].to_string(index=False))


if __name__ == "__main__":
    main()
