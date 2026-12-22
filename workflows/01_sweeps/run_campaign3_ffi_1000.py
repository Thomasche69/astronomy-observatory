#!/usr/bin/env python3
"""
Step 2: 1,000+ True FFI-Only Star Sweep (TESS-SPOC HLSP via Bulk Manifests + AWS S3)
-------------------------------------------------------------------------------------
Zero MAST Portal API hangs!
  1. Downloads official TESS-SPOC FFI sector manifests (Sectors 74-86, 200-sec FFI cadence)
     and 2-min SPOC manifests (to strictly exclude ALL 2-min SPOC targets).
  2. Excludes ALL known Confirmed Planets, TOIs, CTOIs, and previously scanned stars.
  3. Picks multi-sector FFI-only stars (>= 3 overlapping FFI sectors) and streams FITS
     directly from public AWS S3 (`s3://stpubdata/mast/hlsp/tess-spoc/...`, HTTPS fallback).
  4. Filters right from FITS headers to clean quiet dwarf stars (R* <= 1.20 Rsun,
     Tmag <= 13.8, CROWDSAP >= 0.80) until `limit` (1,000+) clean dwarfs are scanned!
  5. Applies full hardened pipeline:
     - Automatic SAP_BKG Earth-shine scattered-light spike mask
     - Gap-edge thermal ramp trim + flare mask + 3-harmonic rotation pre-whitening
     - Dual-mode search: Single-Transit/Duo-Transit scanner + fast BLS -> full TLS
     - 5-layer vetting + TESS-SPOC FFI Target Pixel File (`_tp.fits`) pixel check + raw SAP check!
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import requests

from paths import ARCHIVE_DIR, MANIFESTS_DIR, SWEEPS_DIR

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
from exoplanet_hunter.catalogs import _parse_tic_int
from exoplanet_hunter.data import (
    DEFAULT_CACHE_DIR,
    _mask_sap_bkg_spikes,
    _remove_single_point_downward_glitches,
    estimate_tess_limb_darkening,
)
from exoplanet_hunter.detect import run_fast_bls_prescreen, select_longest_contiguous_block
from exoplanet_hunter.vet import PixelVetResult

RESULTS_DIR = SWEEPS_DIR / "campaign3_ffi_1000"
SHEETS_DIR = RESULTS_DIR / "vetting_sheets"
MANIFEST_CACHE = MANIFESTS_DIR
PROGRESS_CSV = RESULTS_DIR / "sweep_progress.csv"
CANDIDATES_CSV = RESULTS_DIR / "candidates.csv"

_TID_SPOC_RE = re.compile(r"-s(\d{4})-(\d{16})-")
_TID_FFI_RE = re.compile(r"phot_(\d{16})-s(\d{4})_tess_v1_lc\.fits")
_URL_RE = re.compile(r"'(https://mast\.stsci\.edu/[^']+)'")


def _fetch_text_cached(url: str, cache_path: Path, timeout: int = 45) -> str:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 1000:
        return cache_path.read_text(errors="ignore")
    for attempt in range(1, 4):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200 and len(r.text) > 500:
                cache_path.write_text(r.text)
                return r.text
        except Exception:
            time.sleep(1.5 * attempt)
    return ""


def build_ffi_manifest_index(sectors: list[int], min_sectors: int = 3) -> dict[int, list[tuple[int, str]]]:
    """
    Build an instant zero-portal index of multi-sector TESS-SPOC FFI-ONLY stars
    across the requested sectors, excluding all 2-min SPOC targets and known TOIs/CTOIs/planets.
    """
    MANIFEST_CACHE.mkdir(parents=True, exist_ok=True)
    cats = fetch_known_catalogs()

    exclude_tids: set[int] = set()
    if not cats["toi"].empty:
        exclude_tids.update(int(x) for x in cats["toi"]["tid"].dropna().astype(int))
    if not cats["confirmed"].empty:
        for val in cats["confirmed"]["tic_id"].dropna():
            tid = _parse_tic_int(val)
            if tid is not None:
                exclude_tids.add(tid)
    if not cats["ctoi"].empty:
        tic_col = next((c for c in cats["ctoi"].columns if c.lower() in ("tic id", "tic_id", "tid")), None)
        if tic_col is not None:
            for val in cats["ctoi"][tic_col].dropna():
                tid = _parse_tic_int(val)
                if tid is not None:
                    exclude_tids.add(tid)

    # Also exclude already-scanned Campaign 3 pilot stars
    old_c3 = ARCHIVE_DIR / "campaigns" / "campaign3_ffi_single_v1" / "sweep_progress.csv"
    if old_c3.exists():
        odf = pd.read_csv(old_c3)
        if "tic_id" in odf.columns:
            exclude_tids.update(int(x) for x in odf["tic_id"].dropna().astype(int))

    # 1. Fetch 2-min SPOC manifests to exclude ALL 2-min SPOC targets
    def _get_spoc_tids(sec: int) -> set[int]:
        url = f"https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sec}_lc.sh"
        txt = _fetch_text_cached(url, MANIFEST_CACHE / f"spoc_s{sec:04d}.sh")
        return {int(m.group(2)) for m in _TID_SPOC_RE.finditer(txt)}

    # 2. Fetch TESS-SPOC FFI manifests
    def _get_ffi_entries(sec: int) -> list[tuple[int, int, str]]:
        url = f"https://archive.stsci.edu/hlsps/tess-spoc/download_scripts/hlsp_tess-spoc_tess_phot_s{sec:04d}_tess_v1_dl-lc.sh"
        txt = _fetch_text_cached(url, MANIFEST_CACHE / f"tess_spoc_ffi_s{sec:04d}.sh")
        out = []
        for line in txt.splitlines():
            m = _TID_FFI_RE.search(line)
            if not m:
                continue
            tid = int(m.group(1))
            um = _URL_RE.search(line)
            dl_url = um.group(1) if um else ""
            if dl_url:
                out.append((tid, sec, dl_url))
        return out

    t0 = time.time()
    print(f"Downloading official TESS-SPOC FFI + 2-min SPOC manifests for Sectors {sectors}...")
    with ThreadPoolExecutor(max_workers=8) as pool:
        spoc_sets = list(pool.map(_get_spoc_tids, sectors))
        ffi_lists = list(pool.map(_get_ffi_entries, sectors))

    spoc_all: set[int] = set().union(*spoc_sets) if spoc_sets else set()
    exclude_tids.update(spoc_all)

    ffi_map: dict[int, list[tuple[int, str]]] = {}
    for entries in ffi_lists:
        for tid, sec, dl_url in entries:
            if tid in exclude_tids:
                continue
            ffi_map.setdefault(tid, []).append((sec, dl_url))

    # Keep only multi-sector FFI-only stars (>= min_sectors)
    multi = {
        tid: sorted(secs, key=lambda x: x[0])
        for tid, secs in ffi_map.items()
        if len(secs) >= min_sectors
    }
    print(
        f"Manifest index built in {time.time() - t0:.1f}s! "
        f"Excluded {len(spoc_all):,} 2-min SPOC stars; found {len(multi):,} multi-sector (>= {min_sectors} sec) FFI-ONLY stars!"
    )
    return multi


def _s3_path_from_tid_sector(tic_id: int, sector: int, suffix: str = "lc") -> str:
    s16 = f"{int(tic_id):016d}"
    return (
        f"stpubdata/mast/hlsp/tess-spoc/s{int(sector):04d}/target/"
        f"{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/"
        f"hlsp_tess-spoc_tess_phot_{s16}-s{int(sector):04d}_tess_v1_{suffix}.fits"
    )


def _peek_s3_primary_header(tic_id: int, sector: int, fs) -> Optional[tuple[float, float]]:
    """Read ONLY the first 11.5 KB of a FITS file from AWS S3 to check (RADIUS, TESSMAG) in ~50 ms!"""
    if fs is None or sector > 81:
        return None
    s3_path = _s3_path_from_tid_sector(tic_id, sector, suffix="lc")
    try:
        raw_hdr = fs.cat_file(s3_path, start=0, end=11520)
        txt = raw_hdr.decode("ascii", errors="ignore")
        r_m = re.search(r"RADIUS\s*=\s*([0-9.eE+-]+)", txt)
        t_m = re.search(r"TESSMAG\s*=\s*([0-9.eE+-]+)", txt)
        r_val = float(r_m.group(1)) if r_m else np.nan
        t_val = float(t_m.group(1)) if t_m else np.nan
        return r_val, t_val
    except Exception:
        return None


def _fetch_fits_bytes(tic_id: int, sector: int, https_url: str, fs) -> Optional[bytes]:
    """Stream FITS directly from AWS S3 (fastest, zero MAST load!), fallback to HTTPS."""
    if fs is not None and sector <= 81:
        s3_path = _s3_path_from_tid_sector(tic_id, sector, suffix="lc")
        try:
            with fs.open(s3_path, "rb") as fh:
                data = fh.read()
                if len(data) > 10_000:
                    return data
        except Exception:
            pass
    if https_url:
        for attempt in range(1, 3):
            try:
                r = requests.get(https_url, timeout=30)
                if r.status_code == 200 and len(r.content) > 10_000:
                    return r.content
            except Exception:
                time.sleep(0.8 * attempt)
    return None


def _parse_tess_spoc_ffi_bytes(raw_bytes: bytes) -> Optional[tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Parse TESS-SPOC FFI FITS from memory.
    Returns (hdr_info, time, flux, flux_err, raw_sap_norm, qual_arr) with automatic SAP_BKG Earth-shine mask!
    """
    from astropy.io import fits

    try:
        with fits.open(io.BytesIO(raw_bytes), memmap=False) as hdul:
            h0 = hdul[0].header
            h1 = hdul[1].header
            hdr_info = {
                "sector": int(h0.get("SECTOR", -1)),
                "ra": float(h0.get("RA_OBJ", np.nan)),
                "dec": float(h0.get("DEC_OBJ", np.nan)),
                "tmag": float(h0.get("TESSMAG", np.nan)),
                "teff": float(h0.get("TEFF", np.nan)) if h0.get("TEFF") is not None else np.nan,
                "r_star": float(h0.get("RADIUS", np.nan)) if h0.get("RADIUS") is not None else np.nan,
                "logg": float(h0.get("LOGG", np.nan)) if h0.get("LOGG") is not None else np.nan,
                "crowdsap": float(h1.get("CROWDSAP", 1.0)) if h1.get("CROWDSAP") is not None else 1.0,
            }
            data = hdul[1].data
            cols = set(data.columns.names)
            time = np.asarray(data["TIME"], dtype=float)
            pdc = np.asarray(data["PDCSAP_FLUX"], dtype=float) if "PDCSAP_FLUX" in cols else np.asarray(data["SAP_FLUX"], dtype=float)
            pdc_err = np.asarray(data["PDCSAP_FLUX_ERR"], dtype=float) if "PDCSAP_FLUX_ERR" in cols else np.full_like(pdc, np.nan)
            sap = np.asarray(data["SAP_FLUX"], dtype=float) if "SAP_FLUX" in cols else pdc
            qual = np.asarray(data["QUALITY"], dtype=int) if "QUALITY" in cols else np.zeros(len(time), dtype=int)
            bkg = np.asarray(data["SAP_BKG"], dtype=float) if "SAP_BKG" in cols else None
    except Exception:
        return None

    bad_q = (qual & 0b010101011111) != 0
    valid = np.isfinite(time) & np.isfinite(pdc) & (pdc > 0) & (~bad_q)
    # CRITICAL: Automatic SAP_BKG Earth-shine scattered-light spike mask!
    bkg_bad = _mask_sap_bkg_spikes(time, bkg, valid)
    valid &= ~bkg_bad

    if valid.sum() < 100:
        return None

    t = time[valid]
    f = pdc[valid]
    fe = pdc_err[valid]
    s_raw = sap[valid]
    q_v = qual[valid]

    order = np.argsort(t)
    t, f, fe, s_raw, q_v = t[order], f[order], fe[order], s_raw[order], q_v[order]

    med = float(np.median(f))
    if med <= 0 or not np.isfinite(med):
        return None
    f = f / med
    fe = fe / med
    s_med = float(np.nanmedian(s_raw))
    s_norm = (s_raw / s_med) if (np.isfinite(s_med) and s_med > 0) else f.copy()

    mad_sig = 1.4826 * float(np.median(np.abs(np.diff(f)))) / np.sqrt(2.0)
    if not np.isfinite(mad_sig) or mad_sig <= 0:
        mad_sig = 1e-3
    fe[(~np.isfinite(fe)) | (fe <= 0)] = mad_sig

    # Upward flare clip only
    lmad = 1.4826 * float(np.median(np.abs(f - np.median(f))))
    if lmad > 0:
        keep_up = (f - np.median(f)) < (4.5 * lmad)
        t, f, fe, s_norm, q_v = t[keep_up], f[keep_up], fe[keep_up], s_norm[keep_up], q_v[keep_up]

    keep_g = _remove_single_point_downward_glitches(t, f, sigma_thresh=6.5)
    t, f, fe, s_norm, q_v = t[keep_g], f[keep_g], fe[keep_g], s_norm[keep_g], q_v[keep_g]
    if len(t) < 80:
        return None
    return hdr_info, t, f, fe, s_norm, q_v


def _run_ffi_tpf_pixel_vet(
    tic_id: int,
    ra: float,
    dec: float,
    transit_centers: np.ndarray,
    duration_days: float,
    sector: int,
    https_lc_url: str,
    fs,
) -> PixelVetResult:
    """Fast pixel-level vetting using the exact matching TESS-SPOC FFI `_tp.fits` from S3/HTTPS!"""
    import lightkurve as lk
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    res = PixelVetResult(sector=int(sector))
    tp_bytes = None
    if fs is not None and sector <= 81:
        s3_tp = _s3_path_from_tid_sector(tic_id, sector, suffix="tp")
        try:
            with fs.open(s3_tp, "rb") as fh:
                tp_bytes = fh.read()
        except Exception:
            tp_bytes = None
    if tp_bytes is None and https_lc_url:
        tp_url = https_lc_url.replace("_lc.fits", "_tp.fits")
        try:
            r = requests.get(tp_url, timeout=35)
            if r.status_code == 200 and len(r.content) > 10_000:
                tp_bytes = r.content
        except Exception:
            tp_bytes = None

    if tp_bytes is None:
        res.status = "SKIPPED"
        res.note = "TESS-SPOC FFI _tp.fits unavailable"
        return res

    tmp_tp = DEFAULT_CACHE_DIR / "ffi_tp_tmp" / f"tic_{tic_id}_s{sector:04d}_tp.fits"
    tmp_tp.parent.mkdir(parents=True, exist_ok=True)
    tmp_tp.write_bytes(tp_bytes)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tpf = lk.read(str(tmp_tp), quality_bitmask="default")
            t = np.asarray(tpf.time.value, dtype=float)
            cube = np.asarray(tpf.flux.value, dtype=float)
            ap_mask = np.asarray(tpf.pipeline_mask, dtype=bool)
            nr, nc = cube.shape[1], cube.shape[2]
            if ap_mask.sum() == 0:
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
            if in_m.sum() < 4 or oot_m.sum() < 12:
                res.status = "SKIPPED"
                res.note = f"Few TPF cadences in S{sector} (in={in_m.sum()}, oot={oot_m.sum()})"
                return res

            oot_img = np.nanmedian(cube[oot_m], axis=0)
            it_img = np.nanmedian(cube[in_m], axis=0)
            diff_img = oot_img - it_img

            target_col, target_row = (nc - 1) / 2.0, (nr - 1) / 2.0
            if np.isfinite(ra) and np.isfinite(dec) and getattr(tpf, "wcs", None) is not None:
                px, py = tpf.wcs.world_to_pixel(SkyCoord(ra=ra * u.deg, dec=dec * u.deg))
                if np.isfinite(px) and np.isfinite(py):
                    target_col, target_row = float(px), float(py)

            # Check for spacecraft pointing dipole (strong negative pixel immediately adjacent to positive peak!)
            diff_clean = np.where(np.isfinite(diff_img), diff_img, -np.inf)
            pr, pc = np.unravel_index(int(np.argmax(diff_clean)), diff_clean.shape)
            pos_peak = float(diff_img[pr, pc])
            r0, r1 = max(0, pr - 2), min(nr, pr + 3)
            c0, c1 = max(0, pc - 2), min(nc, pc + 3)
            local_min = float(np.nanmin(diff_img[r0:r1, c0:c1]))
            is_dipole = (pos_peak > 0) and (local_min < -0.60 * pos_peak)

            sub = np.clip(np.nan_to_num(diff_img[r0:r1, c0:c1], nan=0.0), 0.0, None)
            if sub.sum() > 0:
                rr, cc = np.mgrid[r0:r1, c0:c1]
                dr, dc = float(np.sum(sub * rr) / sub.sum()), float(np.sum(sub * cc) / sub.sum())
            else:
                dr, dc = float(pr), float(pc)

            res.available = True
            res.oot_image = oot_img
            res.diff_image = diff_img
            res.pipeline_mask = ap_mask
            res.target_col, res.target_row = target_col, target_row
            res.diff_centroid_col, res.diff_centroid_row = dc, dr
            res.diff_offset_pix = float(np.hypot(dc - target_col, dr - target_row))
            res.diff_offset_arcsec = res.diff_offset_pix * 21.0

            if res.diff_offset_pix > 1.5:
                res.status = "FAIL"
                res.note = f"S{sector} FFI TPF off-target {res.diff_offset_pix:.2f} pix ({res.diff_offset_arcsec:.1f}\") — likely BEB"
            elif is_dipole:
                res.status = "FAIL"
                res.note = f"S{sector} FFI TPF antisymmetric dipole (min/max={local_min/pos_peak:.2f}) — pointing jitter artifact"
            elif res.diff_offset_pix > 1.0:
                res.status = "CAUTION"
                res.note = f"S{sector} FFI TPF mild offset {res.diff_offset_pix:.2f} pix ({res.diff_offset_arcsec:.1f}\")"
            else:
                res.status = "PASS"
                res.note = f"S{sector} FFI TPF on-target ({res.diff_offset_pix:.2f} pix / {res.diff_offset_arcsec:.1f}\")"
            return res
    except Exception as exc:
        res.status = "SKIPPED"
        res.note = f"FFI TPF error: {exc}"
        return res
    finally:
        try:
            tmp_tp.unlink(missing_ok=True)
        except Exception:
            pass


# Process-level S3 filesystem handle (one per worker process)
_WORKER_FS = None


def _get_worker_fs():
    global _WORKER_FS
    if _WORKER_FS is None:
        import s3fs
        _WORKER_FS = s3fs.S3FileSystem(anon=True)
    return _WORKER_FS


def _process_one_ffi_star(task_args: tuple) -> tuple[dict, list[dict]]:
    tic_id, sec_urls, cfg = task_args
    t0_star = time.time()
    fs = _get_worker_fs()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 0. Ultra-fast 11.5 KB AWS S3 header peek to reject giants/faint stars in ~50 ms!
        sec0, url0 = sec_urls[0]
        peek = _peek_s3_primary_header(tic_id, sec0, fs)
        if peek is not None:
            r_peek, t_peek = peek
            if (not np.isfinite(r_peek)) or r_peek > cfg["max_rstar"] or r_peek < 0.12 or (np.isfinite(t_peek) and t_peek > cfg["max_tmag"]):
                return {
                    "tic_id": tic_id, "status": "SKIPPED_FILTER", "n_sectors": len(sec_urls),
                    "tmag": round(t_peek, 2) if np.isfinite(t_peek) else np.nan,
                    "r_star": round(r_peek, 2) if np.isfinite(r_peek) else np.nan,
                    "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 2),
                }, []

        # 1. Read the first sector full FITS to check CROWDSAP & clean light curve
        b0 = _fetch_fits_bytes(tic_id, sec0, url0, fs)
        if b0 is None:
            return {"tic_id": tic_id, "status": "SKIPPED_DL", "n_sectors": 0, "tmag": np.nan, "r_star": np.nan, "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1)}, []

        p0 = _parse_tess_spoc_ffi_bytes(b0)
        if p0 is None:
            return {"tic_id": tic_id, "status": "SKIPPED_PARSE", "n_sectors": 0, "tmag": np.nan, "r_star": np.nan, "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1)}, []

        hdr0, t0_a, f0_a, fe0_a, s0_a, q0_a = p0
        r_star = hdr0["r_star"]
        tmag = hdr0["tmag"]
        crowdsap = hdr0["crowdsap"]

        # Filter to clean dwarf stars (R* <= 1.25 Rsun, Tmag <= 13.8, uncrowded CROWDSAP >= 0.80)
        if (not np.isfinite(r_star)) or r_star > cfg["max_rstar"] or r_star < 0.12 or (np.isfinite(tmag) and tmag > cfg["max_tmag"]) or crowdsap < 0.80:
            return {
                "tic_id": tic_id, "status": "SKIPPED_FILTER", "n_sectors": len(sec_urls),
                "tmag": round(tmag, 2) if np.isfinite(tmag) else np.nan,
                "r_star": round(r_star, 2) if np.isfinite(r_star) else np.nan,
                "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1),
            }, []

        # 2. Fetch remaining sectors (up to max_sectors)
        selected_rest = sec_urls[1 : cfg["max_sectors"]]
        times, fluxes, errs, saps, sec_arrs, loaded_secs = [t0_a], [f0_a], [fe0_a], [s0_a], [np.full(len(t0_a), hdr0["sector"], dtype=int)], [hdr0["sector"]]
        sec_url_lookup = {sec0: url0}

        for sec_i, url_i in selected_rest:
            sec_url_lookup[sec_i] = url_i
            bi = _fetch_fits_bytes(tic_id, sec_i, url_i, fs)
            if bi is None:
                continue
            pi = _parse_tess_spoc_ffi_bytes(bi)
            if pi is None:
                continue
            hi, ti, fi, fei, si, _ = pi
            times.append(ti)
            fluxes.append(fi)
            errs.append(fei)
            saps.append(si)
            sec_arrs.append(np.full(len(ti), hi["sector"], dtype=int))
            loaded_secs.append(hi["sector"])

        if len(loaded_secs) < 2:
            return {"tic_id": tic_id, "status": "SKIPPED_FEW_SEC", "n_sectors": len(loaded_secs), "tmag": round(tmag, 2), "r_star": round(r_star, 2), "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1)}, []

        t_all = np.concatenate(times)
        f_all = np.concatenate(fluxes)
        fe_all = np.concatenate(errs)
        sap_all = np.concatenate(saps)
        s_all = np.concatenate(sec_arrs)
        order = np.argsort(t_all)
        t_all, f_all, fe_all, sap_all, s_all = t_all[order], f_all[order], fe_all[order], sap_all[order], s_all[order]
        _, uidx = np.unique(np.round(t_all, 6), return_index=True)
        t_all, f_all, fe_all, sap_all, s_all = t_all[uidx], f_all[uidx], fe_all[uidx], sap_all[uidx], s_all[uidx]

        lc = TargetLightCurve(
            tic_id=tic_id, time=t_all, flux=f_all, flux_err=fe_all,
            sector_arr=s_all, sectors=sorted(set(loaded_secs)),
            author="TESS-SPOC-FFI", exptime_sec=200.0,
            baseline_days=float(t_all[-1] - t_all[0]), n_points=len(t_all),
        )
        teff = hdr0["teff"] if np.isfinite(hdr0["teff"]) else 4800.0
        m_star = r_star ** 1.08
        contratio = max(0.0, (1.0 / max(crowdsap, 0.1)) - 1.0)
        meta = TargetMetadata(
            tic_id=tic_id, ra=hdr0["ra"], dec=hdr0["dec"], tmag=tmag, teff=teff,
            r_star=r_star, m_star=m_star, rho_star=m_star / (r_star ** 3),
            contratio=contratio, u_ld=estimate_tess_limb_darkening(teff),
        )

        # 3. Hardened detrending (gap-ramp trim + flare mask + 3-harmonic rotation pre-whiten)
        flat_t, flat_f, flat_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=0.6, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        if len(flat_t) < 250:
            return {"tic_id": tic_id, "status": "SKIPPED_SHORT", "n_sectors": len(lc.sectors), "tmag": round(tmag, 2), "r_star": round(r_star, 2), "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1)}, []

        rms_ppm = float(1.4826 * np.median(np.abs(flat_f - 1.0)) * 1e6)
        if rms_ppm > 12000.0:
            return {"tic_id": tic_id, "status": "SKIPPED_NOISY", "n_sectors": len(lc.sectors), "tmag": round(tmag, 2), "r_star": round(r_star, 2), "rms_ppm": round(rms_ppm, 1), "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1)}, []

        # 4. Mode A: Fast BLS pre-screen -> full TLS ONLY on stars with BLS SNR >= 8.2! (makes 1,000 stars fly!)
        bls_hit = run_fast_bls_prescreen(flat_t, flat_f, flat_fe, period_min=0.7, period_max=45.0)
        p_cands = []
        if bls_hit["snr"] >= 8.2:
            block_mask = select_longest_contiguous_block(flat_t, max_gap_days=45.0)
            use_full = (lc.baseline_days <= 300.0) or (block_mask.sum() > 0.88 * len(flat_t))
            ut, uf, ufe = (flat_t, flat_f, flat_fe) if use_full else (flat_t[block_mask], flat_f[block_mask], flat_fe[block_mask])
            p_cands, _ = run_iterative_tls(
                tic_id=tic_id, time=ut, flux=uf, flux_err=ufe,
                r_star=meta.r_star, m_star=meta.m_star, u_ld=meta.u_ld, contratio=meta.contratio,
                max_planets=1, sde_threshold=8.0, snr_threshold=8.0,
                period_min=0.7, period_max=45.0, n_transits_min=2,
                oversampling_factor=2, n_threads=cfg["tls_threads"],
            )

        # 5. Mode B: Hardened Single-Transit / Duo-Transit Scanner (1.2d window, preserves 2-12h transits!)
        st_t, st_f, st_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=1.2, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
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
            durations_hours=(2.0, 3.0, 4.5, 6.5, 9.0, 12.0),
            snr_threshold=cfg["single_snr"], max_candidates=2,
        )

        # Raw SAP step guard for single transits (catches TOI-2134-style momentum-dump steps automatically!)
        clean_s_cands = []
        for sc in s_cands:
            dur_d = sc.duration_days
            ml = (lc.time >= sc.t0 - 2.5 * dur_d) & (lc.time <= sc.t0 - 0.8 * dur_d)
            mr = (lc.time >= sc.t0 + 0.8 * dur_d) & (lc.time <= sc.t0 + 2.5 * dur_d)
            mi = np.abs(lc.time - sc.t0) <= 0.45 * dur_d
            if ml.sum() >= 6 and mr.sum() >= 6 and mi.sum() >= 5:
                sap_l = float(np.median(sap_all[ml]))
                sap_r = float(np.median(sap_all[mr]))
                sap_i = float(np.mean(sap_all[mi]))
                sap_base = 0.5 * (sap_l + sap_r)
                sap_dip = (sap_base - sap_i) * 1e6
                sap_step = abs(sap_l - sap_r) * 1e6
                # Reject if raw SAP shows no dip (<30% of PDC dip) OR has a giant step jump (>1.1x dip depth)
                if sap_dip < 0.30 * sc.depth_ppm or sap_step > 1.1 * max(sc.depth_ppm, 1.0):
                    continue
            clean_s_cands.append(sc)
        s_cands = clean_s_cands

        # 6. Vet all surviving hits (5-layer + TESS-SPOC FFI _tp.fits pixel check + dipole check!)
        cand_rows = []
        if p_cands or s_cands:
            cats_local = fetch_known_catalogs()
            for pc in p_cands:
                rep = vet_periodic_candidate(
                    pc, lc, flat_t, flat_f, meta,
                    run_pixel_check=False, run_catalog_check=True, catalogs_cache=cats_local,
                )
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    best_sec = lc.sectors[0]
                    # Pick sector with most transits
                    best_cnt = -1
                    for s_i in lc.sectors:
                        st_s = lc.time[lc.sector_arr == s_i]
                        cnt = int(np.sum((pc.transit_times >= st_s[0]) & (pc.transit_times <= st_s[-1])))
                        if cnt > best_cnt:
                            best_cnt, best_sec = cnt, s_i
                    px = _run_ffi_tpf_pixel_vet(
                        tic_id, meta.ra, meta.dec, pc.transit_times, pc.duration,
                        best_sec, sec_url_lookup.get(best_sec, ""), fs,
                    )
                    rep.pixel_vet = px
                    rep.layer5_status = px.status
                    rep.layer5_note = px.note
                    if px.status == "FAIL":
                        rep.flags.append("PIXEL_FAIL")
                        rep.score = max(0.0, rep.score - 45.0)
                        rep.overall_verdict = "LIKELY FALSE POSITIVE"
                    elif px.status == "CAUTION":
                        rep.score = max(0.0, rep.score - 12.0)
                        if rep.score < 65.0 and rep.overall_verdict in ("STRONG CANDIDATE", "PROMISING"):
                            rep.overall_verdict = "CAUTION"

                sheet_path = ""
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    sp = SHEETS_DIR / f"FFI1000_PERIODIC_TIC_{tic_id}_sig{pc.rank}.png"
                    save_periodic_vetting_sheet(pc, rep, lc, flat_t, flat_f, meta, sp, title_prefix="FFI-1000")
                    sheet_path = str(sp)
                cand_rows.append({
                    "tic_id": tic_id, "mode": "ffi_periodic", "verdict": rep.overall_verdict, "score": round(rep.score, 1),
                    "period_days": round(pc.period, 5), "t0_btjd": round(pc.t0, 5), "duration_hr": round(pc.duration * 24, 2),
                    "depth_ppm": round(pc.depth_ppm, 1), "rp_earth": round(pc.rp_earth, 2),
                    "sde": round(pc.sde, 2), "snr": round(pc.snr, 2), "n_transits": pc.distinct_transit_count,
                    "odd_even_sigma": round(rep.odd_even_sigma, 2) if np.isfinite(rep.odd_even_sigma) else np.nan,
                    "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                    "pixel_status": rep.layer5_status,
                    "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                    "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
                    "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                    "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
                })

            for sc_idx, sc in enumerate(s_cands, start=1):
                rep = vet_single_transit_candidate(
                    sc, st_t, st_f, meta,
                    run_pixel_check=False, run_catalog_check=True, catalogs_cache=cats_local,
                )
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    sec_s = sc.sector if sc.sector > 0 else lc.sectors[0]
                    px = _run_ffi_tpf_pixel_vet(
                        tic_id, meta.ra, meta.dec, np.array([sc.t0]), sc.duration_days,
                        sec_s, sec_url_lookup.get(sec_s, ""), fs,
                    )
                    rep.pixel_vet = px
                    rep.layer5_status = px.status
                    rep.layer5_note = px.note
                    if px.status == "FAIL":
                        rep.flags.append("PIXEL_FAIL")
                        rep.score = max(0.0, rep.score - 45.0)
                        rep.overall_verdict = "LIKELY FALSE POSITIVE"
                    elif px.status == "CAUTION":
                        rep.score = max(0.0, rep.score - 12.0)

                sheet_path = ""
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    sp = SHEETS_DIR / f"FFI1000_SINGLE_TIC_{tic_id}_ev{sc_idx}.png"
                    save_single_transit_sheet(sc, rep, lc, st_t, st_f, meta, sp)
                    sheet_path = str(sp)
                cand_rows.append({
                    "tic_id": tic_id, "mode": "ffi_single_transit", "verdict": rep.overall_verdict, "score": round(rep.score, 1),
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
                    "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
                })

        prog = {
            "tic_id": tic_id, "status": "SCANNED", "n_sectors": len(lc.sectors),
            "tmag": round(tmag, 2), "r_star": round(r_star, 2), "rms_ppm": round(rms_ppm, 1),
            "n_hits": len(cand_rows), "elapsed_s": round(time.time() - t0_star, 1),
        }
        return prog, cand_rows


def main():
    parser = argparse.ArgumentParser(description="1,000+ FFI-only sweep via TESS-SPOC manifests + AWS S3")
    parser.add_argument("--target-scanned", type=int, default=1000, help="Target number of clean dwarf FFI stars to scan")
    parser.add_argument("--sectors", type=str, default="75,76,77,78,79,80,81", help="Comma-separated TESS-SPOC sectors on AWS S3")
    parser.add_argument("--min-sectors", type=int, default=3)
    parser.add_argument("--max-sectors", type=int, default=6)
    parser.add_argument("--max-rstar", type=float, default=1.25)
    parser.add_argument("--max-tmag", type=float, default=13.8)
    parser.add_argument("--single-snr", type=float, default=9.5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--tls-threads", type=int, default=2)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    sectors = [int(s.strip()) for s in args.sectors.split(",") if s.strip()]

    ffi_map = build_ffi_manifest_index(sectors, min_sectors=args.min_sectors)
    if not ffi_map:
        print("No multi-sector FFI-only stars found.")
        return

    progress_rows = pd.read_csv(PROGRESS_CSV).to_dict("records") if PROGRESS_CSV.exists() else []
    cand_rows = pd.read_csv(CANDIDATES_CSV).to_dict("records") if CANDIDATES_CSV.exists() else []
    done_tics = {int(r["tic_id"]) for r in progress_rows}
    n_scanned = sum(1 for r in progress_rows if r.get("status") == "SCANNED")
    if done_tics:
        print(f"Resuming: {len(done_tics)} checked, {n_scanned} clean dwarfs scanned so far.")

    # Sort candidates by number of overlapping sectors (most sectors first -> longest baseline & best SNR!)
    ordered_tids = sorted(
        [tid for tid in ffi_map.keys() if tid not in done_tics],
        key=lambda tid: (-len(ffi_map[tid]), tid),
    )

    cfg = {
        "max_sectors": args.max_sectors,
        "max_rstar": args.max_rstar,
        "max_tmag": args.max_tmag,
        "single_snr": args.single_snr,
        "tls_threads": args.tls_threads,
    }

    t_start = time.time()
    print(f"Streaming multi-sector FFI-only stars from AWS S3 across {args.workers} workers until {args.target_scanned} clean dwarfs scanned...")

    batch_size = 80
    cursor = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while n_scanned < args.target_scanned and cursor < len(ordered_tids):
            batch_tids = ordered_tids[cursor : cursor + batch_size]
            cursor += len(batch_tids)
            tasks = [(tid, ffi_map[tid], cfg) for tid in batch_tids]
            futures = {pool.submit(_process_one_ffi_star, t): t[0] for t in tasks}

            for fut in as_completed(futures):
                tid = futures[fut]
                try:
                    prog, hits = fut.result()
                except Exception as exc:
                    prog = {"tic_id": tid, "status": "ERROR", "n_sectors": 0, "tmag": np.nan, "r_star": np.nan, "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": 0.0}
                    hits = []

                progress_rows.append(prog)
                if prog.get("status") == "SCANNED":
                    n_scanned += 1
                if hits:
                    cand_rows.extend(hits)
                    for h in hits:
                        if h["verdict"] != "LIKELY FALSE POSITIVE":
                            print(
                                f"  ★ [{n_scanned}/{args.target_scanned}] TIC {tid} {h['mode'].upper()}: "
                                f"P={h['period_days']}d T0={h['t0_btjd']:.2f} Dur={h['duration_hr']}h Depth={h['depth_ppm']}ppm "
                                f"Rp≈{h['rp_earth']}Re SNR={h['snr']} -> {h['verdict']} ({h['score']}/100) [px={h['pixel_status']}] {h['flags']}"
                            )

                if len(progress_rows) % 25 == 0:
                    rate = n_scanned / max((time.time() - t_start) / 60.0, 0.01)
                    print(f"Progress: {n_scanned}/{args.target_scanned} clean dwarfs scanned ({len(progress_rows)} checked, {rate:.1f} dwarfs/min, {len(cand_rows)} raw hits)")
                    pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
                    if cand_rows:
                        pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False]).to_csv(CANDIDATES_CSV, index=False)

    pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
    print(f"\n{'='*78}")
    print(f"FFI-1000 SWEEP COMPLETE in {(time.time() - t_start)/60:.1f} min! ({n_scanned} clean dwarf FFI-only stars scanned / {len(progress_rows)} checked)")
    if cand_rows:
        cdf = pd.DataFrame(cand_rows).sort_values(["score", "snr"], ascending=[False, False])
        cdf.to_csv(CANDIDATES_CSV, index=False)
        top = cdf[cdf["verdict"].isin(["STRONG CANDIDATE", "PROMISING"])]
        print(f"Total signals: {len(cdf)} | STRONG/PROMISING: {len(top)}")
        if not top.empty:
            print(top[["tic_id", "mode", "verdict", "score", "period_days", "duration_hr", "depth_ppm", "rp_earth", "snr", "pixel_status", "flags"]].head(25).to_string(index=False))
    else:
        print("No candidates above threshold.")


if __name__ == "__main__":
    main()
