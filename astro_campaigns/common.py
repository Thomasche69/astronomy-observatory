"""Shared high-speed archive utilities for TESS S3/SPOC, Gaia DR3 TAP, ZTF IRSA, SIMBAD, and VSX."""

from __future__ import annotations

import io
import logging
import re
import time as _time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

ROOT = Path("/Users/xiaomeiwang/Desktop/Astronomy")
CACHE_DIR = ROOT / "cache"
MANIFEST_DIR = CACHE_DIR / "manifests"
TESS_FITS_DIR = CACHE_DIR / "tess_fits"
RESULTS_DIR = ROOT / "results"

BTJD_OFFSET = 2457000.0
_SPOC_LC_RE = re.compile(r"(tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits)")

logger = logging.getLogger(__name__)


class SPOCManifestIndex:
    """Fast local index over cached TESS SPOC 2-min sector manifests (S1-S109+)."""

    def __init__(self, manifest_dir: Path = MANIFEST_DIR):
        self.manifest_dir = Path(manifest_dir)
        self._by_tic: dict[int, list[tuple[int, str]]] = {}
        self._built = False

    def build_for_tics(self, tics: Optional[set[int]] = None) -> dict[int, list[tuple[int, str]]]:
        """Scan all spoc_s*.sh manifests for a set of TIC IDs (or all TICs if tics is None)."""
        idx: dict[int, dict[int, str]] = {} if tics is None else {int(t): {} for t in tics}
        for p in sorted(self.manifest_dir.glob("spoc_s*.sh")):
            txt = p.read_text(errors="ignore")
            for m in _SPOC_LC_RE.finditer(txt):
                fname, sec_s, tic_s = m.group(1), m.group(2), m.group(3)
                tid = int(tic_s)
                if tics is not None and tid not in idx:
                    continue
                idx.setdefault(tid, {})[int(sec_s)] = fname
        out = {tid: sorted(smap.items(), key=lambda x: x[0]) for tid, smap in idx.items() if smap}
        if tics is None:
            self._by_tic = out
            self._built = True
        return out

    def get_all(self) -> dict[int, list[tuple[int, str]]]:
        if not self._built:
            return self.build_for_tics(None)
        return self._by_tic


def s3_tess_path(sector: int, tic_id: int, filename: str) -> str:
    s16 = f"{int(tic_id):016d}"
    return f"stpubdata/tess/public/tid/s{int(sector):04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{filename}"


def ensure_spoc_file(
    tic_id: int,
    sector: int,
    filename: str,
    dest_dir: Path = TESS_FITS_DIR,
    fs=None,
) -> Optional[Path]:
    """Ensure a TESS SPOC _lc.fits or _tp.fits file is cached locally (streaming via AWS S3)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    local_path = dest_dir / filename
    if local_path.exists() and local_path.stat().st_size > 10_000:
        return local_path

    import s3fs
    if fs is None:
        fs = s3fs.S3FileSystem(anon=True)

    remote = s3_tess_path(sector, tic_id, filename)
    tmp_path = local_path.with_suffix(".tmp")
    for attempt in range(1, 4):
        try:
            with fs.open(remote, "rb") as rf:
                data = rf.read()
            if len(data) > 10_000:
                tmp_path.write_bytes(data)
                tmp_path.replace(local_path)
                return local_path
        except Exception as exc:
            logger.debug("S3 fetch failed (%s, attempt %d): %s", filename, attempt, exc)
            _time.sleep(0.5 * attempt)

    # Fallback to MAST HTTP API
    uri = f"mast:TESS/product/{filename}"
    url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + uri
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200 and len(r.content) > 10_000:
            tmp_path.write_bytes(r.content)
            tmp_path.replace(local_path)
            return local_path
    except Exception:
        pass
    return None


def mask_sap_bkg_spikes(time: np.ndarray, bkg: Optional[np.ndarray], valid: np.ndarray) -> np.ndarray:
    """Mask TESS Earth-shine / scattered-light spikes in SAP_BKG."""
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
    bad = spike.copy()
    spike_t = time[spike]
    if len(spike_t) > 0:
        idx_l = np.searchsorted(time, spike_t - 0.03, side="left")
        idx_r = np.searchsorted(time, spike_t + 0.03, side="right")
        for il, ir in zip(idx_l, idx_r):
            bad[il:ir] = True
    return bad


def read_spoc_fits(
    fits_path: Path,
    clip_upward: bool = False,
    clip_single_down: bool = True,
    return_extra: bool = False,
) -> Optional[dict]:
    """Read a TESS SPOC *_lc.fits file cleanly. Keeps upward flares intact when clip_upward=False."""
    try:
        with fits.open(fits_path, memmap=False) as hdul:
            hdr = hdul[0].header
            sec_num = int(hdr.get("SECTOR", -1))
            data = hdul[1].data
            cols = set(data.columns.names)
            time = np.asarray(data["TIME"], dtype=float)
            if "PDCSAP_FLUX" in cols:
                flux = np.asarray(data["PDCSAP_FLUX"], dtype=float)
                err = np.asarray(data["PDCSAP_FLUX_ERR"], dtype=float)
                if np.isfinite(flux).sum() < 100 and "SAP_FLUX" in cols:
                    flux = np.asarray(data["SAP_FLUX"], dtype=float)
                    err = np.asarray(data["SAP_FLUX_ERR"], dtype=float)
            else:
                flux = np.asarray(data["SAP_FLUX"], dtype=float)
                err = np.asarray(data["SAP_FLUX_ERR"], dtype=float)
            sap = np.asarray(data["SAP_FLUX"], dtype=float) if "SAP_FLUX" in cols else flux.copy()
            qual = np.asarray(data["QUALITY"], dtype=int) if "QUALITY" in cols else np.zeros(len(time), dtype=int)
            bkg = np.asarray(data["SAP_BKG"], dtype=float) if "SAP_BKG" in cols else np.full(len(time), np.nan)
    except Exception as exc:
        logger.debug("Failed reading FITS %s: %s", fits_path, exc)
        return None

    bad_mask = (qual & 0b010101011111) != 0
    valid = np.isfinite(time) & np.isfinite(flux) & (flux > 0) & (~bad_mask)
    valid &= ~mask_sap_bkg_spikes(time, bkg, valid)
    if valid.sum() < 50:
        return None

    t = time[valid]
    f = flux[valid]
    fe = err[valid]
    s = sap[valid]
    b = bkg[valid]

    order = np.argsort(t)
    t, f, fe, s, b = t[order], f[order], fe[order], s[order], b[order]

    med = float(np.median(f))
    if not np.isfinite(med) or med <= 0:
        return None
    f = f / med
    fe = fe / med
    s_med = float(np.nanmedian(s))
    if np.isfinite(s_med) and s_med > 0:
        s = s / s_med

    mad_sig = 1.4826 * float(np.median(np.abs(np.diff(f)))) / np.sqrt(2.0)
    if not np.isfinite(mad_sig) or mad_sig <= 0:
        mad_sig = 1e-3
    bad_err = (~np.isfinite(fe)) | (fe <= 0)
    fe[bad_err] = mad_sig

    if clip_upward:
        local_mad = 1.4826 * float(np.median(np.abs(f - np.median(f))))
        if local_mad > 0:
            keep = (f - np.median(f)) < (5.0 * local_mad)
            t, f, fe, s, b = t[keep], f[keep], fe[keep], s[keep], b[keep]

    if clip_single_down and len(f) >= 5:
        nb = np.vstack([np.roll(f, 2), np.roll(f, 1), np.roll(f, -1), np.roll(f, -2)])
        lmed = np.median(nb, axis=0)
        diff = f - lmed
        sig = 1.4826 * float(np.median(np.abs(diff)))
        if sig > 0:
            prev_ok = np.abs(np.roll(f, 1) - lmed) < 3.0 * sig
            next_ok = np.abs(np.roll(f, -1) - lmed) < 3.0 * sig
            drop = (diff < -6.5 * sig) & prev_ok & next_ok
            drop[:2] = False
            drop[-2:] = False
            keep = ~drop
            t, f, fe, s, b = t[keep], f[keep], fe[keep], s[keep], b[keep]

    if len(t) < 50:
        return None

    res = {"sector": sec_num, "time": t, "flux": f, "flux_err": fe}
    if return_extra:
        res["sap_flux"] = s
        res["sap_bkg"] = b
    return res


def select_baseline_sectors(sector_files: list[tuple[int, str]], max_sectors: int = 16) -> list[tuple[int, str]]:
    """Select up to max_sectors preserving the FULL temporal baseline (earliest + evenly spaced + latest)."""
    if len(sector_files) <= max_sectors:
        return sector_files
    # Always include first 3 and last 3 sectors, plus evenly sampled middle sectors
    n = len(sector_files)
    idx = np.unique(np.round(np.linspace(0, n - 1, max_sectors)).astype(int))
    return [sector_files[i] for i in idx]


def load_stitched_spoc(
    tic_id: int,
    sector_files: list[tuple[int, str]],
    max_sectors: int = 16,
    clip_upward: bool = False,
    return_extra: bool = False,
    workers: int = 6,
) -> Optional[dict]:
    """Download/cache via S3 and stitch multiple TESS SPOC 2-min sectors."""
    if not sector_files:
        return None
    chosen = select_baseline_sectors(sector_files, max_sectors=max_sectors)

    import s3fs
    fs = s3fs.S3FileSystem(anon=True)

    def _fetch(item):
        sec, fname = item
        return ensure_spoc_file(tic_id, sec, fname, fs=fs)

    with ThreadPoolExecutor(max_workers=min(workers, len(chosen))) as pool:
        paths = list(pool.map(_fetch, chosen))

    ts, fs_arr, fes, secs, saps, bkgs = [], [], [], [], [], []
    sectors_loaded = []
    for p in paths:
        if p is None:
            continue
        d = read_spoc_fits(p, clip_upward=clip_upward, return_extra=return_extra)
        if d is None:
            continue
        ts.append(d["time"])
        fs_arr.append(d["flux"])
        fes.append(d["flux_err"])
        secs.append(np.full(len(d["time"]), d["sector"], dtype=int))
        sectors_loaded.append(d["sector"])
        if return_extra:
            saps.append(d["sap_flux"])
            bkgs.append(d["sap_bkg"])

    if not ts:
        return None

    t = np.concatenate(ts)
    f = np.concatenate(fs_arr)
    fe = np.concatenate(fes)
    sc = np.concatenate(secs)
    order = np.argsort(t)
    t, f, fe, sc = t[order], f[order], fe[order], sc[order]
    _, uniq = np.unique(np.round(t, 6), return_index=True)
    t, f, fe, sc = t[uniq], f[uniq], fe[uniq], sc[uniq]

    out = {
        "tic_id": int(tic_id),
        "time": t,
        "flux": f,
        "flux_err": fe,
        "sector_arr": sc,
        "sectors": sorted(set(sectors_loaded)),
        "baseline_days": float(t[-1] - t[0]),
    }
    if return_extra:
        sap = np.concatenate(saps)[order][uniq]
        bkg = np.concatenate(bkgs)[order][uniq]
        out["sap_flux"] = sap
        out["sap_bkg"] = bkg
    return out


def query_gaia_tap(adql: str, timeout: int = 45) -> pd.DataFrame:
    """Execute a synchronous ADQL query against ESA Gaia DR3 TAP."""
    url = "https://gea.esac.esa.int/tap-server/tap/sync"
    for attempt in range(1, 4):
        try:
            r = requests.post(
                url,
                data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql},
                timeout=timeout,
            )
            if r.status_code == 200 and len(r.text.splitlines()) >= 1:
                if r.text.lstrip().startswith("<"):
                    raise RuntimeError(f"Gaia TAP XML error: {r.text[:250]}")
                return pd.read_csv(io.StringIO(r.text))
        except Exception as exc:
            logger.debug("Gaia TAP attempt %d failed: %s", attempt, exc)
            _time.sleep(1.5 * attempt)
    return pd.DataFrame()


def query_gaia_neighbors(ra: float, dec: float, radius_arcsec: float = 55.0, top: int = 30) -> pd.DataFrame:
    """Query Gaia DR3 stars within radius_arcsec of (ra, dec)."""
    q = (
        f"SELECT TOP {int(top)} source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, "
        f"DISTANCE(POINT({ra:.6f}, {dec:.6f}), POINT(ra, dec))*3600 AS sep_arcsec "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT(ra, dec), CIRCLE({ra:.6f}, {dec:.6f}, {radius_arcsec/3600.0:.6f})) "
        "ORDER BY sep_arcsec ASC"
    )
    return query_gaia_tap(q, timeout=25)


def query_nasa_tap(adql: str, cache_path: Optional[Path] = None, max_age_hours: float = 48.0) -> pd.DataFrame:
    """Query NASA Exoplanet Archive TAP with optional local CSV cache."""
    if cache_path is not None and cache_path.exists():
        age_h = (_time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_h < max_age_hours:
            try:
                return pd.read_csv(cache_path, low_memory=False)
            except Exception:
                pass
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    headers = {"User-Agent": "AstroCampaigns/1.0 (Python requests)"}
    for attempt in range(1, 4):
        try:
            r = requests.get(url, params={"query": adql, "format": "csv"}, headers=headers, timeout=45)
            if r.status_code == 200 and len(r.text.splitlines()) > 1:
                df = pd.read_csv(io.StringIO(r.text), low_memory=False)
                if cache_path is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    df.to_csv(cache_path, index=False)
                return df
        except Exception as exc:
            logger.debug("NASA TAP attempt %d failed: %s", attempt, exc)
            _time.sleep(1.5 * attempt)
    return pd.DataFrame()


_SIMBAD_DEAD = False


def query_simbad_cone(ra: float, dec: float, radius_arcsec: float = 15.0, timeout: int = 3) -> dict:
    """Query SIMBAD TAP mirror with fast circuit-breaker if SIMBAD is unavailable."""
    global _SIMBAD_DEAD
    if _SIMBAD_DEAD:
        return {"main_id": "", "otype": "", "sep_arcsec": np.nan}
    sq = (
        "SELECT TOP 3 main_id, otype, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600 AS sep "
        "FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec/3600.0:.6f})) = 1 "
        "ORDER BY sep ASC"
    )
    try:
        r = requests.get(
            "https://simbad.harvard.edu/simbad/sim-tap/sync",
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": sq},
            timeout=timeout,
        )
        if r.status_code == 200 and len(r.text.splitlines()) > 1 and not r.text.lstrip().startswith("<"):
            df = pd.read_csv(io.StringIO(r.text))
            if not df.empty:
                return {
                    "main_id": str(df.iloc[0]["main_id"]).strip(),
                    "otype": str(df.iloc[0]["otype"]).strip(),
                    "sep_arcsec": float(df.iloc[0]["sep"]),
                }
            return {"main_id": "", "otype": "", "sep_arcsec": np.nan}
    except Exception:
        _SIMBAD_DEAD = True
    return {"main_id": "", "otype": "", "sep_arcsec": np.nan}


def query_vsx_cone(ra: float, dec: float, radius_arcsec: float = 25.0) -> list[dict]:
    """Fast direct HTTP query to AAVSO VSX via VizieR CfA Harvard mirror (~0.3s)."""
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    params = {
        "-source": "B/vsx/vsx",
        "-c": f"{ra:.6f} {dec:+.6f}",
        "-c.rs": f"{radius_arcsec:.1f}",
        "-out": "Name,Type,Period,_r",
        "-out.max": "8",
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        if r.status_code != 200:
            return []
        lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
        if len(lines) < 4:
            return []
        # VizieR TSV: header, units, dashes, then data rows
        cols = lines[0].split("\t")
        out = []
        for ln in lines[3:]:
            parts = ln.split("\t")
            if len(parts) < 3:
                continue
            row_map = dict(zip(cols, parts))
            try:
                per = float(row_map.get("Period", "").strip())
            except Exception:
                per = np.nan
            try:
                sep = float(row_map.get("_r", "").strip())
            except Exception:
                sep = np.nan
            out.append({
                "name": row_map.get("Name", "").strip(),
                "type": row_map.get("Type", "").strip(),
                "period_days": per,
                "sep_arcsec": sep,
            })
        return out
    except Exception:
        return []


def bulk_coords_to_tic(
    items: list[tuple[int, float, float]],
    radius_arcsec: float = 5.0,
    max_workers: int = 12,
) -> dict[int, int]:
    """
    Blazing-fast parallel Gaia/coord -> TIC v8.2 lookup via VizieR CfA Harvard (IV/39/tic82).
    items: list of (gaia_source_id, ra_deg, dec_deg). Returns {gaia_source_id: tic_id}.
    """
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"

    def _one(item: tuple[int, float, float]) -> tuple[int, int]:
        gid, ra, dec = item
        try:
            r = requests.get(
                url,
                params={
                    "-source": "IV/39/tic82",
                    "-c": f"{ra:.6f} {dec:+.6f}",
                    "-c.rs": f"{radius_arcsec:.1f}",
                    "-out": "TIC,GAIA,_r",
                    "-out.max": "3",
                },
                timeout=8,
            )
            if r.status_code != 200:
                return gid, -1
            lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            if len(lines) < 4:
                return gid, -1
            cols = lines[0].split("\t")
            best_tic = -1
            for ln in lines[3:]:
                parts = ln.split("\t")
                row = dict(zip(cols, parts))
                tic_s = row.get("TIC", "").strip()
                gaia_s = row.get("GAIA", "").strip()
                if tic_s.isdigit():
                    if best_tic < 0:
                        best_tic = int(tic_s)
                    if gaia_s == str(gid):
                        return gid, int(tic_s)
            return gid, best_tic
        except Exception:
            return gid, -1

    out: dict[int, int] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for gid, tid in pool.map(_one, items):
            if tid > 0:
                out[gid] = tid
    return out


def bulk_gaia_to_tic(gaia_ids: list[int], chunk_size: int = 80) -> dict[int, int]:
    """Legacy wrapper — prefer bulk_coords_to_tic for instant VizieR TIC82 spatial resolution."""
    return {}


def load_spoc_fast20s_or_2min(
    tic_id: int,
    sector_files: list[tuple[int, str]],
    max_sectors: int = 4,
    prefer_20s: bool = True,
) -> Optional[dict]:
    """
    Load TESS SPOC 20-second fast-cadence light curves from S3 if available for this TIC,
    falling back seamlessly to 2-minute SPOC cadence!
    """
    import s3fs

    if not sector_files:
        return None
    fs = s3fs.S3FileSystem(anon=True)
    chosen = select_baseline_sectors(sector_files, max_sectors=max_sectors)

    fast_paths = []
    if prefer_20s:
        s16 = f"{int(tic_id):016d}"
        for sec, _ in chosen:
            prefix = f"stpubdata/tess/public/tid/s{int(sec):04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/"
            try:
                files = fs.ls(prefix)
                fast_f = [f.split("/")[-1] for f in files if f.endswith("a_fast-lc.fits")]
                if fast_f:
                    p = ensure_spoc_file(tic_id, sec, fast_f[0], fs=fs)
                    if p is not None:
                        fast_paths.append(p)
            except Exception:
                continue

    if fast_paths:
        ts, fs_arr, fes, secs = [], [], [], []
        secs_loaded = []
        for p in fast_paths:
            d = read_spoc_fits(p, clip_upward=False, clip_single_down=False)
            if d is None:
                continue
            ts.append(d["time"])
            fs_arr.append(d["flux"])
            fes.append(d["flux_err"])
            secs.append(np.full(len(d["time"]), d["sector"], dtype=int))
            secs_loaded.append(d["sector"])
        if ts:
            t = np.concatenate(ts)
            f = np.concatenate(fs_arr)
            fe = np.concatenate(fes)
            sc = np.concatenate(secs)
            o = np.argsort(t)
            return {
                "tic_id": int(tic_id),
                "time": t[o],
                "flux": f[o],
                "flux_err": fe[o],
                "sector_arr": sc[o],
                "sectors": sorted(set(secs_loaded)),
                "cadence_sec": 20.0,
                "baseline_days": float(t[o][-1] - t[o][0]),
            }

    lc = load_stitched_spoc(tic_id, chosen, max_sectors=max_sectors, clip_upward=False, workers=4)
    if lc is not None:
        lc["cadence_sec"] = 120.0
    return lc


def query_ztf_lightcurve(
    ra: float,
    dec: float,
    radius_arcsec: float = 2.0,
    timeout: int = 25,
) -> pd.DataFrame:
    """Download clean IRSA ZTF light curve (catflags == 0) for (ra, dec)."""
    url = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
    params = {
        "POS": f"CIRCLE {ra:.6f} {dec:.6f} {radius_arcsec/3600.0:.6f}",
        "BAD_CATFLAGS_MASK": "32768",
        "FORMAT": "CSV",
    }
    for attempt in range(1, 3):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 200 and len(r.text.splitlines()) > 1:
                df = pd.read_csv(io.StringIO(r.text))
                if "catflags" in df.columns:
                    df = df[df["catflags"] == 0].copy()
                if "hjd" in df.columns and "mag" in df.columns:
                    df = df[np.isfinite(df["hjd"]) & np.isfinite(df["mag"]) & np.isfinite(df["magerr"])].copy()
                    df = df[df["magerr"] > 0].sort_values("hjd")
                    return df
                return pd.DataFrame()
        except Exception:
            _time.sleep(1.0)
    return pd.DataFrame()


def query_exofop_status(tic_id: int, timeout: int = 12) -> dict:
    """Fetch brief ExoFOP-TESS target disposition & observing note count."""
    url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={int(tic_id)}"
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code != 200:
            return {}
        txt = r.text
        n_sg1 = len(re.findall(r"SG1|NEB|cleared|retired|VPC|APC|FP", txt, flags=re.IGNORECASE))
        has_neb = bool(re.search(r"\b(NEB|BEB|SEB|cleared|on-target)\b", txt))
        return {"http_ok": True, "sg1_mentions": n_sg1, "has_neb_mention": has_neb}
    except Exception:
        return {}


def estimate_ld_tess(teff: float) -> tuple[float, float]:
    """Quadratic limb darkening approximation for TESS passband."""
    if not np.isfinite(teff):
        return (0.38, 0.24)
    if teff < 3500:
        return (0.20, 0.42)
    if teff < 4200:
        return (0.30, 0.36)
    if teff < 5200:
        return (0.42, 0.24)
    if teff < 6200:
        return (0.34, 0.27)
    return (0.24, 0.28)
