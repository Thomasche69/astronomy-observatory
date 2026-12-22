"""TESS light curve downloading, cleaning, stitching, and TIC metadata fetching."""

from __future__ import annotations

import logging
import re
import time as _time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import requests

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("/Users/xiaomeiwang/Desktop/Astronomy/cache")


def _retry_mast(fn, retries: int = 4, base_sleep: float = 2.0, label: str = "MAST request"):
    """Retry transient MAST HTTP/RemoteDisconnected hiccups with exponential backoff."""
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt == retries:
                break
            sleep_s = base_sleep * (2 ** (attempt - 1))
            logger.warning("%s failed (attempt %d/%d): %s — retrying in %.1fs", label, attempt, retries, exc, sleep_s)
            _time.sleep(sleep_s)
    raise last_exc


@dataclass
class TargetMetadata:
    tic_id: int
    ra: float = np.nan
    dec: float = np.nan
    tmag: float = np.nan
    teff: float = np.nan
    r_star: float = np.nan       # solar radii
    m_star: float = np.nan       # solar masses
    rho_star: float = np.nan     # solar densities
    logg: float = np.nan
    distance_pc: float = np.nan
    contratio: float = 0.0       # TIC contamination ratio
    gaia_id: Optional[str] = None
    u_ld: tuple[float, float] = (0.4, 0.25)  # quadratic limb darkening (TESS band)
    eclat: float = np.nan
    eclong: float = np.nan


@dataclass
class TargetLightCurve:
    tic_id: int
    time: np.ndarray              # BTJD (days)
    flux: np.ndarray              # normalized flux (median ~ 1.0)
    flux_err: np.ndarray          # normalized flux uncertainty
    sector_arr: np.ndarray        # sector number per cadence
    sectors: list[int] = field(default_factory=list)
    author: str = "SPOC"
    exptime_sec: float = 120.0
    baseline_days: float = 0.0
    n_points: int = 0


def _safe_float(val, default: float = np.nan) -> float:
    try:
        if val is None or np.ma.is_masked(val):
            return default
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def estimate_tess_limb_darkening(teff: float) -> tuple[float, float]:
    """Approximate quadratic TESS limb-darkening coefficients (u1, u2) from Teff."""
    if not np.isfinite(teff):
        return (0.40, 0.25)
    if teff < 3500:
        return (0.20, 0.42)
    if teff < 4200:
        return (0.30, 0.36)
    if teff < 5200:
        return (0.42, 0.24)
    if teff < 6200:
        return (0.34, 0.27)
    return (0.25, 0.28)


def fetch_tic_metadata(tic_id: int) -> TargetMetadata:
    """Fetch stellar parameters from MAST TIC v8."""
    from astroquery.mast import Catalogs

    meta = TargetMetadata(tic_id=int(tic_id))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tbl = Catalogs.query_criteria(catalog="Tic", ID=int(tic_id))
        except Exception as exc:
            logger.warning("TIC query failed for TIC %s: %s", tic_id, exc)
            return meta

    if tbl is None or len(tbl) == 0:
        return meta

    row = tbl[0]
    meta.ra = _safe_float(row["ra"])
    meta.dec = _safe_float(row["dec"])
    meta.tmag = _safe_float(row["Tmag"])
    meta.teff = _safe_float(row["Teff"])
    meta.r_star = _safe_float(row["rad"])
    meta.m_star = _safe_float(row["mass"])
    meta.rho_star = _safe_float(row["rho"])
    meta.logg = _safe_float(row["logg"])
    meta.distance_pc = _safe_float(row["d"])
    meta.contratio = _safe_float(row["contratio"], default=0.0)
    meta.eclat = _safe_float(row["eclat"]) if "eclat" in tbl.colnames else np.nan
    meta.eclong = _safe_float(row["eclong"]) if "eclong" in tbl.colnames else np.nan

    gaia_raw = row["GAIA"] if "GAIA" in tbl.colnames else None
    if gaia_raw is not None and not np.ma.is_masked(gaia_raw):
        s = str(gaia_raw).strip()
        if s and s.lower() != "nan":
            meta.gaia_id = s

    # Fallback mass/radius estimates for M-dwarfs if one is missing
    if not np.isfinite(meta.r_star) and np.isfinite(meta.m_star):
        meta.r_star = meta.m_star ** 0.85
    if not np.isfinite(meta.m_star) and np.isfinite(meta.r_star):
        meta.m_star = meta.r_star ** 1.15
    if not np.isfinite(meta.rho_star) and np.isfinite(meta.r_star) and np.isfinite(meta.m_star) and meta.r_star > 0:
        meta.rho_star = meta.m_star / (meta.r_star ** 3)

    # Try exact Claret TESS limb darkening via transitleastsquares if available
    try:
        from transitleastsquares import catalog_info

        ab, _, _, _, _ = catalog_info(TIC_ID=int(tic_id))
        if ab is not None and len(ab) == 2 and all(np.isfinite(ab)):
            meta.u_ld = (float(ab[0]), float(ab[1]))
        else:
            meta.u_ld = estimate_tess_limb_darkening(meta.teff)
    except Exception:
        meta.u_ld = estimate_tess_limb_darkening(meta.teff)

    return meta


def _remove_single_point_downward_glitches(time: np.ndarray, flux: np.ndarray, sigma_thresh: float = 6.0) -> np.ndarray:
    """Mask isolated single-cadence downward glitches without touching multi-cadence transits."""
    n = len(flux)
    keep = np.ones(n, dtype=bool)
    if n < 5:
        return keep

    # Local median of immediate neighbors (i-2, i-1, i+1, i+2)
    neighbors = np.vstack([
        np.roll(flux, 2),
        np.roll(flux, 1),
        np.roll(flux, -1),
        np.roll(flux, -2),
    ])
    local_med = np.median(neighbors, axis=0)
    diff = flux - local_med
    mad = np.median(np.abs(diff))
    sigma = 1.4826 * mad
    if sigma <= 0:
        return keep

    # Only drop a point if BOTH immediate neighbors are near local_med (so it's truly a 1-point glitch)
    prev_ok = np.abs(np.roll(flux, 1) - local_med) < 3.0 * sigma
    next_ok = np.abs(np.roll(flux, -1) - local_med) < 3.0 * sigma
    isolated_drop = (diff < -sigma_thresh * sigma) & prev_ok & next_ok
    isolated_drop[:2] = False
    isolated_drop[-2:] = False
    keep &= ~isolated_drop
    return keep


def _clean_single_sector(lc) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract, clean, and normalize one sector's light curve without erasing transits."""
    # Prefer PDCSAP_FLUX when present
    if hasattr(lc, "pdcsap_flux") and lc.pdcsap_flux is not None:
        flux_col = np.asarray(lc.pdcsap_flux.value, dtype=float)
        if np.isfinite(flux_col).sum() > 100:
            err_col = np.asarray(lc.pdcsap_flux_err.value, dtype=float) if hasattr(lc, "pdcsap_flux_err") and lc.pdcsap_flux_err is not None else np.asarray(lc.flux_err.value, dtype=float)
        else:
            flux_col = np.asarray(lc.flux.value, dtype=float)
            err_col = np.asarray(lc.flux_err.value, dtype=float)
    else:
        flux_col = np.asarray(lc.flux.value, dtype=float)
        err_col = np.asarray(lc.flux_err.value, dtype=float)

    time = np.asarray(lc.time.value, dtype=float)

    # Filter quality flags if column present
    if hasattr(lc, "quality") and lc.quality is not None:
        qual = np.asarray(lc.quality.value, dtype=int)
        # Standard TESS default bitmask (175: attitude tweak, safe mode, coarse point,
        # earth point, argabrightening, desat/momentum dump, manual exclude, etc.)
        bad_mask = (qual & 0b010101011111) != 0
    else:
        bad_mask = np.zeros(len(time), dtype=bool)

    valid = np.isfinite(time) & np.isfinite(flux_col) & (flux_col > 0) & (~bad_mask)
    if valid.sum() < 50:
        return None

    t = time[valid]
    f = flux_col[valid]
    fe = err_col[valid]

    # Sort by time
    order = np.argsort(t)
    t, f, fe = t[order], f[order], fe[order]

    # Normalize per sector using robust median
    med = np.median(f)
    if med <= 0 or not np.isfinite(med):
        return None
    f = f / med
    fe = fe / med

    # Replace invalid flux_err with MAD-based estimate
    mad_sigma = 1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2.0)
    if not np.isfinite(mad_sigma) or mad_sigma <= 0:
        mad_sigma = 1e-3
    bad_err = (~np.isfinite(fe)) | (fe <= 0)
    fe[bad_err] = mad_sigma

    # Clip upward flares aggressively (sigma_upper=4.5) while keeping real deep transits intact!
    local_mad = 1.4826 * np.median(np.abs(f - np.median(f)))
    if local_mad > 0:
        keep_up = (f - np.median(f)) < (4.5 * local_mad)
        t, f, fe = t[keep_up], f[keep_up], fe[keep_up]

    # Drop isolated 1-point downward cosmic-ray/bad-pixel artifacts only
    keep_glitch = _remove_single_point_downward_glitches(t, f, sigma_thresh=6.5)
    t, f, fe = t[keep_glitch], f[keep_glitch], fe[keep_glitch]

    if len(t) < 50:
        return None

    return t, f, fe


def fetch_tess_lightcurve(
    tic_id: int,
    author: str = "SPOC",
    exptime: Optional[int] = 120,
    max_sectors: Optional[int] = None,
    allow_ffi_fallback: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Optional[TargetLightCurve]:
    """Download, clean, and stitch TESS light curves for a TIC target."""
    import lightkurve as lk

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sr = _retry_mast(
                lambda: lk.search_lightcurve(f"TIC {int(tic_id)}", mission="TESS", author=author, exptime=exptime),
                label=f"search_lightcurve TIC {tic_id}",
            )
        except Exception as exc:
            logger.warning("MAST search_lightcurve failed for TIC %s: %s", tic_id, exc)
            return None
        used_author = author
        if (sr is None or len(sr) == 0) and allow_ffi_fallback:
            for alt_author in ("TESS-SPOC", "QLP"):
                try:
                    sr = _retry_mast(
                        lambda a=alt_author: lk.search_lightcurve(f"TIC {int(tic_id)}", mission="TESS", author=a),
                        label=f"search_lightcurve {alt_author} TIC {tic_id}",
                    )
                except Exception:
                    sr = None
                if sr is not None and len(sr) > 0:
                    used_author = alt_author
                    break

    if sr is None or len(sr) == 0:
        return None

    if max_sectors is not None and len(sr) > max_sectors:
        sr = sr[:max_sectors]

    times, fluxes, errs, sec_arrs, sectors_loaded = [], [], [], [], []
    exptime_sec = float(exptime) if exptime else 120.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(len(sr)):
            try:
                lc = _retry_mast(
                    lambda idx=i: sr[idx].download(download_dir=str(cache_dir), quality_bitmask="default"),
                    retries=3,
                    base_sleep=1.5,
                    label=f"download LC TIC {tic_id} [{i}]",
                )
            except Exception as exc:
                logger.warning("Download failed for TIC %s entry %d: %s", tic_id, i, exc)
                continue
            if lc is None:
                continue

            cleaned = _clean_single_sector(lc)
            if cleaned is None:
                continue
            t, f, fe = cleaned
            sec_num = int(lc.meta.get("SECTOR", -1)) if hasattr(lc, "meta") else -1
            times.append(t)
            fluxes.append(f)
            errs.append(fe)
            sec_arrs.append(np.full(len(t), sec_num, dtype=int))
            if sec_num not in sectors_loaded:
                sectors_loaded.append(sec_num)

            if len(t) > 10:
                dt = np.median(np.diff(t)) * 86400.0
                if np.isfinite(dt) and dt > 0:
                    exptime_sec = float(round(dt))

    if not times:
        return None

    t_all = np.concatenate(times)
    f_all = np.concatenate(fluxes)
    fe_all = np.concatenate(errs)
    s_all = np.concatenate(sec_arrs)

    order = np.argsort(t_all)
    t_all, f_all, fe_all, s_all = t_all[order], f_all[order], fe_all[order], s_all[order]

    # Deduplicate any overlapping timestamps across products
    _, uniq_idx = np.unique(np.round(t_all, 6), return_index=True)
    t_all, f_all, fe_all, s_all = t_all[uniq_idx], f_all[uniq_idx], fe_all[uniq_idx], s_all[uniq_idx]

    return TargetLightCurve(
        tic_id=int(tic_id),
        time=t_all,
        flux=f_all,
        flux_err=fe_all,
        sector_arr=s_all,
        sectors=sorted(sectors_loaded),
        author=used_author,
        exptime_sec=exptime_sec,
        baseline_days=float(t_all[-1] - t_all[0]),
        n_points=len(t_all),
    )


_SECTOR_RE = re.compile(r"-s(\d{4})-")


def bulk_find_tess_lc_urls(tic_ids: list[int], batch_size: int = 40) -> dict[int, list[tuple[int, str]]]:
    """
    Query MAST in bulk for all 2-min SPOC *_lc.fits URIs across a list of TIC IDs.
    Returns {tic_id: [(sector, mast_uri), ...]} sorted by sector.
    Avoids lightkurve's slow per-star Observations.get_product_list calls (15-20x speedup!).
    """
    from astroquery.mast import Observations

    result: dict[int, dict[int, str]] = {int(t): {} for t in tic_ids}
    unique_ids = [int(t) for t in dict.fromkeys(tic_ids)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for start in range(0, len(unique_ids), batch_size):
            chunk = [str(t) for t in unique_ids[start : start + batch_size]]
            try:
                obs = _retry_mast(
                    lambda c=chunk: Observations.query_criteria(
                        obs_collection="TESS",
                        dataproduct_type="timeseries",
                        target_name=c,
                        t_exptime=[110, 130],
                    ),
                    retries=3,
                    base_sleep=2.0,
                    label=f"bulk MAST query ({len(chunk)} TICs)",
                )
            except Exception as exc:
                logger.warning("Bulk MAST query failed for batch starting %d: %s", start, exc)
                continue

            if obs is None or len(obs) == 0:
                continue

            for row in obs:
                uri = str(row["dataURL"])
                if not uri.endswith("_lc.fits"):
                    continue
                try:
                    tid = int(str(row["target_name"]).strip())
                except Exception:
                    continue
                m = _SECTOR_RE.search(uri)
                sec = int(m.group(1)) if m else -1
                if tid in result:
                    # Prefer higher/newer URI alphabetically if duplicate sector exists
                    if sec not in result[tid] or uri > result[tid][sec]:
                        result[tid][sec] = uri

    return {tid: sorted(sec_map.items(), key=lambda x: x[0]) for tid, sec_map in result.items()}


def _download_mast_uri(uri: str, dest_dir: Path, timeout: int = 35) -> Optional[Path]:
    """Download a single MAST URI directly via HTTPS into local cache."""
    fname = uri.split("/")[-1]
    out_path = dest_dir / fname
    if out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path

    url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + uri
    tmp_path = out_path.with_suffix(".tmp")
    for attempt in range(1, 4):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 10_000:
                tmp_path.write_bytes(r.content)
                tmp_path.replace(out_path)
                return out_path
        except Exception:
            pass
        _time.sleep(1.0 * attempt)
    return None


def _mask_sap_bkg_spikes(time: np.ndarray, bkg: Optional[np.ndarray], valid: np.ndarray) -> np.ndarray:
    """
    Mask TESS Earth-shine / scattered-light spikes where SAP_BKG jumps far above sector baseline.
    Eliminates perigee scattered-light artifacts (like Sectors 95-97) cleanly before detrending.
    """
    if bkg is None or len(bkg) != len(time):
        return np.zeros(len(time), dtype=bool)
    ok = valid & np.isfinite(bkg)
    if ok.sum() < 50:
        return np.zeros(len(time), dtype=bool)
    med_b = float(np.median(bkg[ok]))
    mad_b = 1.4826 * float(np.median(np.abs(bkg[ok] - med_b)))
    if not np.isfinite(med_b):
        return np.zeros(len(time), dtype=bool)
    thresh = max(med_b * 2.2, med_b + 8.0 * max(mad_b, 50.0))
    spike = np.isfinite(bkg) & (bkg > thresh)
    if not np.any(spike):
        return spike
    # Expand severe background spikes by +/- 45 min (0.03 d) to trim ramp edges
    bad = spike.copy()
    spike_t = time[spike]
    # Fast vectorized expansion via searchsorted
    if len(spike_t) > 0:
        idx_l = np.searchsorted(time, spike_t - 0.03, side="left")
        idx_r = np.searchsorted(time, spike_t + 0.03, side="right")
        for il, ir in zip(idx_l, idx_r):
            bad[il:ir] = True
    return bad


def _read_and_clean_fits_lc(fits_path: Path) -> Optional[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Read a TESS SPOC *_lc.fits directly via astropy.io.fits and clean without erasing transits."""
    from astropy.io import fits

    try:
        with fits.open(fits_path, memmap=False) as hdul:
            hdr = hdul[0].header
            sec_num = int(hdr.get("SECTOR", -1))
            data = hdul[1].data
            cols = set(data.columns.names)
            time = np.asarray(data["TIME"], dtype=float)
            if "PDCSAP_FLUX" in cols:
                flux_col = np.asarray(data["PDCSAP_FLUX"], dtype=float)
                err_col = np.asarray(data["PDCSAP_FLUX_ERR"], dtype=float)
                if np.isfinite(flux_col).sum() < 100 and "SAP_FLUX" in cols:
                    flux_col = np.asarray(data["SAP_FLUX"], dtype=float)
                    err_col = np.asarray(data["SAP_FLUX_ERR"], dtype=float)
            else:
                flux_col = np.asarray(data["SAP_FLUX"], dtype=float)
                err_col = np.asarray(data["SAP_FLUX_ERR"], dtype=float)
            qual = np.asarray(data["QUALITY"], dtype=int) if "QUALITY" in cols else np.zeros(len(time), dtype=int)
            bkg = np.asarray(data["SAP_BKG"], dtype=float) if "SAP_BKG" in cols else None
    except Exception as exc:
        logger.warning("Failed reading FITS %s: %s", fits_path.name, exc)
        return None

    bad_mask = (qual & 0b010101011111) != 0
    valid = np.isfinite(time) & np.isfinite(flux_col) & (flux_col > 0) & (~bad_mask)
    bkg_bad = _mask_sap_bkg_spikes(time, bkg, valid)
    valid &= ~bkg_bad
    if valid.sum() < 50:
        return None

    t = time[valid]
    f = flux_col[valid]
    fe = err_col[valid]

    order = np.argsort(t)
    t, f, fe = t[order], f[order], fe[order]

    med = np.median(f)
    if med <= 0 or not np.isfinite(med):
        return None
    f = f / med
    fe = fe / med

    mad_sigma = 1.4826 * np.median(np.abs(np.diff(f))) / np.sqrt(2.0)
    if not np.isfinite(mad_sigma) or mad_sigma <= 0:
        mad_sigma = 1e-3
    bad_err = (~np.isfinite(fe)) | (fe <= 0)
    fe[bad_err] = mad_sigma

    # Upward flare clip ONLY (never clip downward transits!)
    local_mad = 1.4826 * np.median(np.abs(f - np.median(f)))
    if local_mad > 0:
        keep_up = (f - np.median(f)) < (4.5 * local_mad)
        t, f, fe = t[keep_up], f[keep_up], fe[keep_up]

    keep_glitch = _remove_single_point_downward_glitches(t, f, sigma_thresh=6.5)
    t, f, fe = t[keep_glitch], f[keep_glitch], fe[keep_glitch]
    if len(t) < 50:
        return None

    return sec_num, t, f, fe


def _select_best_sectors(sector_uris: list[tuple[int, str]], max_sectors: int) -> list[tuple[int, str]]:
    """
    Pick up to max_sectors prioritizing the most recent contiguous TESS sectors
    (extended-mission sectors are less thoroughly searched + contiguous blocks keep TLS blazing fast!).
    """
    if len(sector_uris) <= max_sectors:
        return sector_uris

    # Group into contiguous clusters (gap <= 2 sectors)
    clusters: list[list[tuple[int, str]]] = []
    for item in sector_uris:
        if not clusters or item[0] - clusters[-1][-1][0] > 2:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    # Prefer the largest contiguous cluster, breaking ties toward the most recent sectors
    best_cluster = max(clusters, key=lambda c: (len(c), c[-1][0]))
    if len(best_cluster) >= max_sectors:
        return best_cluster[-max_sectors:]

    # Fill remaining budget with most recent sectors outside the main cluster
    chosen = list(best_cluster)
    chosen_secs = {s for s, _ in chosen}
    extras = [item for item in reversed(sector_uris) if item[0] not in chosen_secs]
    chosen.extend(extras[: max_sectors - len(chosen)])
    return sorted(chosen, key=lambda x: x[0])


def fetch_tess_lightcurve_fast(
    tic_id: int,
    sector_uris: list[tuple[int, str]],
    max_sectors: int = 12,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    download_workers: int = 6,
) -> Optional[TargetLightCurve]:
    """Download in parallel and stitch TESS 2-min SPOC light curves directly from MAST URIs."""
    if not sector_uris:
        return None

    fits_dir = Path(cache_dir) / "tess_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)
    selected = _select_best_sectors(sector_uris, max_sectors)

    with ThreadPoolExecutor(max_workers=min(download_workers, len(selected))) as pool:
        paths = list(pool.map(lambda item: _download_mast_uri(item[1], fits_dir), selected))

    times, fluxes, errs, sec_arrs, sectors_loaded = [], [], [], [], []
    for path in paths:
        if path is None:
            continue
        parsed = _read_and_clean_fits_lc(path)
        if parsed is None:
            continue
        sec_num, t, f, fe = parsed
        times.append(t)
        fluxes.append(f)
        errs.append(fe)
        sec_arrs.append(np.full(len(t), sec_num, dtype=int))
        if sec_num not in sectors_loaded:
            sectors_loaded.append(sec_num)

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
        author="SPOC",
        exptime_sec=120.0,
        baseline_days=float(t_all[-1] - t_all[0]),
        n_points=len(t_all),
    )


def fetch_tpf(
    tic_id: int,
    sector: Optional[int] = None,
    author: str = "SPOC",
    cache_dir: Path = DEFAULT_CACHE_DIR,
):
    """Download a TESS Target Pixel File (TPF) using fast direct URI lookup first, falling back to lightkurve."""
    import lightkurve as lk

    cache_dir = Path(cache_dir)
    fits_dir = cache_dir / "tess_fits"
    fits_dir.mkdir(parents=True, exist_ok=True)

    # Fast path: derive exact _tp.fits URI from bulk_find_tess_lc_urls (avoids MAST get_product_list hangs!)
    try:
        lc_map = bulk_find_tess_lc_urls([int(tic_id)])
        entries = lc_map.get(int(tic_id), [])
        if entries:
            chosen_uri = None
            if sector is not None:
                for s, u in entries:
                    if s == int(sector):
                        chosen_uri = u
                        break
            if chosen_uri is None:
                chosen_uri = entries[0][1]
            tp_uri = chosen_uri.replace("_lc.fits", "_tp.fits")
            tp_path = _download_mast_uri(tp_uri, fits_dir, timeout=45)
            if tp_path is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return lk.open(str(tp_path), quality_bitmask="default")
    except Exception as exc:
        logger.debug("Fast TPF download fallback for TIC %s: %s", tic_id, exc)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sr = _retry_mast(
                lambda: lk.search_targetpixelfile(
                    f"TIC {int(tic_id)}",
                    mission="TESS",
                    author=author,
                    sector=sector,
                ),
                retries=3,
                base_sleep=1.5,
                label=f"search_tpf TIC {tic_id} S{sector}",
            )
            if sr is None or len(sr) == 0:
                return None
            return _retry_mast(
                lambda: sr[0].download(download_dir=str(cache_dir), quality_bitmask="default"),
                retries=3,
                base_sleep=1.5,
                label=f"download TPF TIC {tic_id} S{sector}",
            )
        except Exception as exc:
            logger.warning("TPF download failed for TIC %s sector %s: %s", tic_id, sector, exc)
            return None
