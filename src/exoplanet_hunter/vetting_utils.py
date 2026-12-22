"""Shared TESS SPOC/HLSP S3, Gaia DR3, and TPF pixel-level vetting utilities.

Extracted from earlier submission/diagnostic scripts so active workflows in
`workflows/02_vetting/` and `workflows/03_submission/` share one clean library.
"""

from __future__ import annotations

import concurrent.futures
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from paths import MANIFESTS_DIR

_SPOC_RE = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits")


def load_spoc_index(tics: set[int], manifest_dir: Path = MANIFESTS_DIR) -> dict[int, list[tuple[int, str]]]:
    """Scan local SPOC manifest scripts for all (sector, filename) pairs matching `tics`."""
    idx: dict[int, dict[int, str]] = {int(t): {} for t in tics}
    for p in sorted(Path(manifest_dir).glob("*.sh")):
        txt = p.read_text(errors="ignore")
        for m in _SPOC_RE.finditer(txt):
            tid = int(m.group(2))
            if tid in idx:
                idx[tid][int(m.group(1))] = m.group(0)
    return {tid: sorted(smap.items()) for tid, smap in idx.items()}


def s3_path(sec: int, tic_id: int, fname: str) -> str:
    """Build the AWS S3 public STScI key for a TESS SPOC 2-min light curve or TPF."""
    s16 = f"{int(tic_id):016d}"
    return f"stpubdata/tess/public/tid/s{int(sec):04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{fname}"


def find_hlsp_files_s3(fs, pipe: str, tic_id: int, max_sec: int = 108) -> list[tuple[int, str]]:
    """Discover all available HLSP (e.g., `qlp` or `tess-spoc`) light curves for `tic_id` on AWS S3."""
    s16 = f"{int(tic_id):016d}"
    base = f"stpubdata/mast/hlsp/{pipe}"
    sec_dirs = [p.split("/")[-1] for p in fs.ls(base)]
    secs = sorted(
        int(sd[1:])
        for sd in sec_dirs
        if sd.startswith("s") and sd[1:].isdigit() and int(sd[1:]) <= max_sec
    )

    def check_sec(sec: int):
        d = f"{base}/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}"
        try:
            if fs.exists(d):
                files = [p for p in fs.ls(d) if p.endswith("_lc.fits") or p.endswith("_llc.fits")]
                if files:
                    return (sec, files[0])
        except Exception:
            pass
        return None

    found = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for r in ex.map(check_sec, secs):
            if r is not None:
                found.append(r)
    return sorted(found)


def mask_ephems(time: np.ndarray, ephems: list[tuple[float, float, float]]) -> np.ndarray:
    """Return a boolean keep-mask excluding transits of known sibling ephemerides (P, T0, dur_hr)."""
    keep = np.ones(len(time), dtype=bool)
    for p, t0, dur_h in ephems:
        dur_d = max(dur_h / 24.0, 0.05)
        ph = ((time - t0 + 0.5 * p) % p) - 0.5 * p
        keep &= np.abs(ph) > 0.80 * dur_d
    return keep


def query_gaia_exact(ra: float, dec: float, radius_arcsec: float = 55.0) -> list[dict]:
    """Query Gaia DR3 sources within `radius_arcsec` of (ra, dec) via ESA TAP."""
    gq = (
        "SELECT TOP 30 source_id, ra, dec, phot_g_mean_mag, ruwe, "
        f"DISTANCE(POINT({ra:.6f}, {dec:.6f}), POINT(ra, dec))*3600 AS sep_arcsec "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT(ra, dec), CIRCLE({ra:.6f}, {dec:.6f}, {radius_arcsec/3600.0:.6f})) "
        "ORDER BY sep_arcsec ASC"
    )
    r = requests.get(
        "https://gea.esac.esa.int/tap-server/tap/sync",
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": gq},
        timeout=20,
    )
    if r.status_code != 200 or len(r.text.splitlines()) <= 1:
        return []
    df = pd.read_csv(io.StringIO(r.text))
    host_g = float(df.iloc[0]["phot_g_mean_mag"])
    out = []
    for i, row in df.iterrows():
        g = float(row["phot_g_mean_mag"]) if pd.notna(row["phot_g_mean_mag"]) else np.nan
        dg = g - host_g if np.isfinite(g) else np.nan
        out.append({
            "is_host": (i == 0),
            "ra": float(row["ra"]),
            "dec": float(row["dec"]),
            "sep_arcsec": float(row["sep_arcsec"]),
            "gmag": g,
            "delta_g": dg,
        })
    return out


def detrend_per_transit_cube(t: np.ndarray, cube: np.ndarray, period: float, t0: float, dur_d: float):
    """Per-transit local linear detrending on a TPF flux cube to form stacked difference & SNR images."""
    H, W = cube.shape[1], cube.shape[2]
    k_min = int(np.floor((t.min() - t0) / period))
    k_max = int(np.ceil((t.max() - t0) / period))
    in_resids, oot_resids, all_dt, all_resid_cube = [], [], [], []
    n_ep = 0
    for k in range(k_min, k_max + 1):
        tc = t0 + k * period
        dt = t - tc
        win = np.abs(dt) <= 3.2 * dur_d
        if np.sum(win) < 15:
            continue
        dt_w, c_w = dt[win], cube[win]
        in_m = np.abs(dt_w) <= 0.45 * dur_d
        oot_m = (np.abs(dt_w) >= 1.15 * dur_d) & (np.abs(dt_w) <= 3.2 * dur_d)
        if np.sum(in_m) < 4 or np.sum(oot_m & (dt_w < 0)) < 5 or np.sum(oot_m & (dt_w > 0)) < 5:
            continue
        x_oot = dt_w[oot_m]
        Y_oot = c_w[oot_m].reshape(len(x_oot), -1)
        pix_med = np.nanmedian(Y_oot, axis=0)
        Y_oot = np.where(~np.isfinite(Y_oot), pix_med[None, :], Y_oot)
        xm = np.mean(x_oot)
        dx = x_oot - xm
        ym = np.mean(Y_oot, axis=0)
        b = (dx @ (Y_oot - ym[None, :])) / max(float(np.sum(dx * dx)), 1e-12)
        a = ym - b * xm
        Y_all = c_w.reshape(len(dt_w), -1)
        resid = (Y_all - (a[None, :] + dt_w[:, None] * b[None, :])).reshape(len(dt_w), H, W)
        in_resids.append(resid[in_m])
        oot_resids.append(resid[oot_m])
        all_dt.append(dt_w)
        all_resid_cube.append(resid)
        n_ep += 1
    if not n_ep:
        return None
    in_stack = np.concatenate(in_resids, axis=0)
    oot_stack = np.concatenate(oot_resids, axis=0)
    diff_img = -np.nanmean(in_stack, axis=0)
    stderr = np.nanstd(oot_stack, axis=0) / np.sqrt(max(1, in_stack.shape[0]))
    return {
        "diff_img": diff_img,
        "snr_img": np.where(stderr > 0, diff_img / stderr, 0.0),
        "oot_img": np.nanmedian(cube, axis=0),
        "n_epochs": n_ep,
        "dt": np.concatenate(all_dt),
        "resid_cube": np.concatenate(all_resid_cube, axis=0),
    }


def compute_centroid_in_box(img: np.ndarray, cx: int, cy: int, half: int = 2) -> tuple[float, float]:
    """Positive-flux-weighted centroid in a `(2*half+1)` square centered on `(cx, cy)`."""
    H, W = img.shape
    y0, y1 = max(0, cy - half), min(H, cy + half + 1)
    x0, x1 = max(0, cx - half), min(W, cx + half + 1)
    sub = np.clip(img[y0:y1, x0:x1], 0.0, None)
    s = np.nansum(sub)
    if s <= 0:
        return np.nan, np.nan
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float(np.nansum(xx * sub) / s), float(np.nansum(yy * sub) / s)
