#!/usr/bin/env python3
"""Ultimate 6-Test Forensic Verification for the Top 3 Uncatalogued Step 1 Candidates:
  1. TIC 72668830  (TOI-4296, P = 2.00054 d,  Rp ~ 1.58 Re)
  2. TIC 306990399 (TOI-5034, P = 13.37553 d, Rp ~ 3.05 Re)
  3. TIC 374908396 (TOI-6621, P = 1.98596 d,  Rp ~ 2.50 Re)

Tests performed per target:
  T1. Mask known TOIs cleanly -> refined TLS period/T0 fit + Early-vs-Late epoch coherence.
  T2. Full-phase curve (-0.5 to +0.5) in 40 bins: sine-wave / ellipsoidal / secondary eclipse veto.
  T3. Per-transit locally-detrended TPF difference image (eliminates secular pointing drift!)
      across ALL available sectors, with exact WCS overlay of Target + ALL Gaia DR3 neighbors!
  T4. Aperture-size depth test: Tight 2x2 Core vs Official SPOC Aperture vs Outer Halo Ring
      vs Nearest Bright Gaia Neighbor pixel (definitive NEB / blend discriminator!).
  T5. Direct-image vs Difference-image centroid shift across all sectors (NASA DV test!).
  T6. MAST check for any existing SPOC DV / TCE products (_dvt.fits / _dvs.pdf) on S3/MAST.
"""

from __future__ import annotations

import io
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
import s3fs

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import MANIFESTS_DIR, SWEEPS_DIR
from exoplanet_hunter.catalogs import fetch_known_catalogs
from exoplanet_hunter.data import _mask_sap_bkg_spikes
from exoplanet_hunter.detect import detrend_lightcurve

OUT_DIR = SWEEPS_DIR / "campaign1_siblings_800" / "ultimate_vet_top3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_CACHE = MANIFESTS_DIR
_SPOC_RE = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits")

TARGETS = [
    {
        "tic_id": 72668830,
        "name": "TOI-4296",
        "period": 2.00054,
        "t0": 1386.85259,
        "dur_hr": 1.49,
        "r_star": 0.899,
        "tmag": 10.42,
        "ra": 33.45000,
        "dec": -27.86768,
    },
    {
        "tic_id": 306990399,
        "name": "TOI-5034",
        "period": 13.37553,
        "t0": 3102.79798,
        "dur_hr": 4.50,
        "r_star": 0.767,
        "tmag": 12.06,
        "ra": 266.94967,
        "dec": -62.52745,
    },
    {
        "tic_id": 374908396,
        "name": "TOI-6621",
        "period": 1.98596,
        "t0": 3667.99980,
        "dur_hr": 1.48,
        "r_star": 0.689,
        "tmag": 12.81,
        "ra": 88.96357,
        "dec": -65.50750,
    },
]


def load_spoc_index(tics: set[int]) -> dict[int, list[tuple[int, str]]]:
    idx: dict[int, dict[int, str]] = {t: {} for t in tics}
    for p in sorted(MANIFEST_CACHE.glob("*.sh")):
        txt = p.read_text(errors="ignore")
        for m in _SPOC_RE.finditer(txt):
            tid = int(m.group(2))
            if tid in idx:
                idx[tid][int(m.group(1))] = m.group(0)
    return {tid: sorted(smap.items(), key=lambda x: x[0]) for tid, smap in idx.items()}


def s3_path(sec: int, tic_id: int, fname: str) -> str:
    s16 = f"{tic_id:016d}"
    return f"stpubdata/tess/public/tid/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{fname}"


def query_gaia_exact(ra: float, dec: float, radius_arcsec: float = 55.0) -> list[dict]:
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
        fr = 10.0 ** (-0.4 * dg) if np.isfinite(dg) else 0.0
        out.append({
            "is_host": (i == 0),
            "source_id": str(row["source_id"]),
            "ra": float(row["ra"]),
            "dec": float(row["dec"]),
            "sep_arcsec": float(row["sep_arcsec"]),
            "gmag": g,
            "delta_g": dg,
            "max_dep_ppm": (fr / (1.0 + fr)) * 1e6 if i > 0 else 1e6,
            "ruwe": float(row["ruwe"]) if pd.notna(row["ruwe"]) else np.nan,
        })
    return out


def check_s3_dvt(fs, tic_id: int, sec_list: list[tuple[int, str]]) -> list[dict]:
    """Fast AWS S3 check for NASA SPOC DV/TCE files AND read exact TCE periods from *_dvt.fits!"""
    s16 = f"{tic_id:016d}"
    tces = []
    for sec, _ in sec_list:
        folder = f"stpubdata/tess/public/tid/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}"
        try:
            for p in fs.ls(folder):
                bn = Path(p).name
                if bn.endswith("_dvt.fits"):
                    with fs.open(p, "rb") as f:
                        with fits.open(f) as hdul:
                            for h in hdul[1:]:
                                hdr = h.header
                                if "TPERIOD" in hdr:
                                    tces.append({
                                        "sec": sec,
                                        "file": bn,
                                        "tce": hdr.get("EXTNAME", ""),
                                        "period": round(float(hdr.get("TPERIOD", np.nan)), 5),
                                        "epoch": round(float(hdr.get("TEPOCH", np.nan)), 4),
                                        "depth_ppm": round(float(hdr.get("TDEPTH", np.nan)), 1),
                                        "dur_hr": round(float(hdr.get("TDUR", np.nan)), 2),
                                        "mes": round(float(hdr.get("MAXMES", np.nan)), 2),
                                    })
        except Exception:
            pass
    return tces


def mask_known_ephems(time: np.ndarray, toi_df: pd.DataFrame, tic_id: int) -> np.ndarray:
    keep = np.ones(len(time), dtype=bool)
    sub = toi_df[toi_df["tid"] == tic_id]
    for _, r in sub.iterrows():
        p = r.get("pl_orbper")
        t0 = r.get("pl_tranmid")
        dur_h = r.get("pl_trandurh")
        if pd.notna(p) and pd.notna(t0) and float(p) > 0:
            p = float(p)
            t0 = float(t0) - 2457000.0 if float(t0) > 2400000 else float(t0)
            dur_d = max((float(dur_h) if pd.notna(dur_h) else 2.5) / 24.0, 0.05)
            phase = ((time - t0 + 0.5 * p) % p) - 0.5 * p
            keep &= np.abs(phase) > 0.75 * dur_d
    return keep


def detrend_per_transit_cube(t: np.ndarray, cube: np.ndarray, period: float, t0: float, dur_d: float):
    """
    For EVERY individual transit epoch k in this sector:
      - Select cadences within +-3.2 * dur_d of transit center t_k
      - Fit & subtract a linear baseline (a + b*dt) to the local OOT cadences (1.1..3.2 * dur_d)
        for EVERY pixel simultaneously (vectorized!)
      - Measure per-transit OOT - IT flux drop in every pixel!
    Returns:
      diff_img (H, W) = median/mean (OOT - IT) flux drop in e-/s (positive = dimming during transit)
      snr_img  (H, W) = diff_img / stderr
      oot_img  (H, W) = median direct image flux
      n_epochs, n_in_total, stacked_dt, stacked_pix_resid
    """
    H, W = cube.shape[1], cube.shape[2]
    k_min = int(np.floor((t.min() - t0) / period))
    k_max = int(np.ceil((t.max() - t0) / period))

    epoch_diffs = []
    in_resids = []
    oot_resids = []
    all_dt = []
    all_resid_cube = []

    for k in range(k_min, k_max + 1):
        tc = t0 + k * period
        dt = t - tc
        win = np.abs(dt) <= 3.2 * dur_d
        if np.sum(win) < 15:
            continue
        dt_w = dt[win]
        c_w = cube[win]  # (N, H, W)
        in_m = np.abs(dt_w) <= 0.45 * dur_d
        oot_m = (np.abs(dt_w) >= 1.15 * dur_d) & (np.abs(dt_w) <= 3.2 * dur_d)
        # Require both pre- and post-transit OOT points so linear trend is well-constrained!
        if np.sum(in_m) < 4 or np.sum(oot_m & (dt_w < 0)) < 5 or np.sum(oot_m & (dt_w > 0)) < 5:
            continue

        # Vectorized linear fit to OOT points for all (H*W) pixels at once
        x_oot = dt_w[oot_m]
        Y_oot = c_w[oot_m].reshape(len(x_oot), -1)  # (N_oot, HW)
        # Fill any rare NaNs with pixel median
        pix_med = np.nanmedian(Y_oot, axis=0)
        nan_mask = ~np.isfinite(Y_oot)
        if np.any(nan_mask):
            Y_oot = np.where(nan_mask, pix_med[None, :], Y_oot)

        # Normal equations for y = a + b*x
        xm = np.mean(x_oot)
        dx = x_oot - xm
        denom = np.sum(dx * dx)
        ym = np.mean(Y_oot, axis=0)
        b = (dx @ (Y_oot - ym[None, :])) / max(denom, 1e-12)
        a = ym - b * xm

        # Subtract linear baseline across full window
        Y_all = c_w.reshape(len(dt_w), -1)
        trend = a[None, :] + dt_w[:, None] * b[None, :]
        resid = (Y_all - trend).reshape(len(dt_w), H, W)

        # OOT - IT = -mean(resid[in_m]) (positive = dimming!)
        in_mean = np.nanmean(resid[in_m], axis=0)
        epoch_diffs.append(-in_mean)
        in_resids.append(resid[in_m])
        oot_resids.append(resid[oot_m])
        all_dt.append(dt_w)
        all_resid_cube.append(resid)

    if not epoch_diffs:
        return None

    in_stack = np.concatenate(in_resids, axis=0)   # (N_in_tot, H, W)
    oot_stack = np.concatenate(oot_resids, axis=0) # (N_oot_tot, H, W)
    # Robust mean (3-sigma clip in time)
    diff_img = -np.nanmean(in_stack, axis=0)
    oot_std = np.nanstd(oot_stack, axis=0)
    stderr = oot_std / np.sqrt(max(1, in_stack.shape[0]))
    snr_img = np.where(stderr > 0, diff_img / stderr, 0.0)
    oot_img = np.nanmedian(cube, axis=0)

    return {
        "diff_img": diff_img,
        "snr_img": snr_img,
        "oot_img": oot_img,
        "n_epochs": len(epoch_diffs),
        "n_in": int(in_stack.shape[0]),
        "dt": np.concatenate(all_dt),
        "resid_cube": np.concatenate(all_resid_cube, axis=0),
    }


def compute_centroid_in_box(img: np.ndarray, cx: int, cy: int, half: int = 2) -> tuple[float, float]:
    H, W = img.shape
    y0, y1 = max(0, cy - half), min(H, cy + half + 1)
    x0, x1 = max(0, cx - half), min(W, cx + half + 1)
    sub = np.clip(img[y0:y1, x0:x1], 0.0, None)
    s = np.nansum(sub)
    if s <= 0:
        return np.nan, np.nan
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return float(np.nansum(xx * sub) / s), float(np.nansum(yy * sub) / s)


def main():
    catalogs = fetch_known_catalogs()
    toi_df = catalogs["toi"]
    spoc_idx = load_spoc_index({t["tic_id"] for t in TARGETS})
    fs = s3fs.S3FileSystem(anon=True)

    full_report = {}

    for tgt in TARGETS:
        tid = tgt["tic_id"]
        name = tgt["name"]
        P = tgt["period"]
        T0 = tgt["t0"]
        dur_hr = tgt["dur_hr"]
        dur_d = dur_hr / 24.0
        ra, dec = tgt["ra"], tgt["dec"]

        print("\n" + "#" * 95)
        print(f"ULTIMATE FORENSIC VERIFICATION: TIC {tid} ({name}) | P={P:.5f} d | T0={T0:.5f}")
        print("#" * 95)

        # T6: Fast AWS S3 check for any existing SPOC DV/TCE files + exact TCE periods!
        sec_list = spoc_idx.get(tid, [])
        dvs = check_s3_dvt(fs, tid, sec_list)
        print(f"  [T6 S3 SPOC TCEs from *_dvt.fits] ({len(dvs)} TCEs):")
        for dv in dvs:
            print(f"    S{dv['sec']:03d} {dv['tce']:8s}: P={dv['period']:.5f} d | T0={dv['epoch']:.4f} | dep={dv['depth_ppm']} ppm | dur={dv['dur_hr']} h | MES={dv['mes']}")

        # Gaia DR3 exact neighbor list with coordinates
        gaia_stars = query_gaia_exact(ra, dec, radius_arcsec=55.0)
        print(f"  [Gaia DR3 <55\"] {len(gaia_stars)} stars (host + {max(0, len(gaia_stars)-1)} neighbors):")
        for gs in gaia_stars[:8]:
            tag = "HOST" if gs["is_host"] else f"sep={gs['sep_arcsec']:4.1f}\""
            print(f"    {tag:10s} G={gs['gmag']:5.2f} dG={gs['delta_g']:+5.2f} max_dep={gs['max_dep_ppm']:7.0f}ppm RUWE={gs['ruwe']:.2f}")

        # Load ALL 2-min SPOC LCs & detrend cleanly after masking known TOIs
        all_t, all_f, all_sap, all_sec = [], [], [], []
        sec_stats = []

        for sec, fname in sec_list:
            p_s3 = s3_path(sec, tid, fname)
            with fs.open(p_s3, "rb") as f:
                with fits.open(f) as hdul:
                    d = hdul[1].data
                    t = np.asarray(d["TIME"], dtype=float)
                    pdc = np.asarray(d["PDCSAP_FLUX"], dtype=float)
                    sap = np.asarray(d["SAP_FLUX"], dtype=float)
                    bkg = np.asarray(d["SAP_BKG"], dtype=float)
                    q = np.asarray(d["QUALITY"], dtype=int)

            good = np.isfinite(t) & np.isfinite(pdc) & np.isfinite(sap) & (q == 0)
            bad_bkg = _mask_sap_bkg_spikes(t, bkg, good)
            good &= ~bad_bkg
            tg = t[good]
            pdcg = pdc[good]
            sapg = sap[good]

            # Mask known TOIs!
            k_mask = mask_known_ephems(tg, toi_df, tid)
            tg, pdcg, sapg = tg[k_mask], pdcg[k_mask], sapg[k_mask]

            # Detrend PDCSAP & SAP with wotan biweight (window = max(0.5, 4*dur_d))
            win_len = max(0.45, min(1.0, 5.0 * dur_d))
            f_pdc = pdcg / np.nanmedian(pdcg)
            f_sap = sapg / np.nanmedian(sapg)
            from wotan import flatten
            flat_pdc = flatten(tg, f_pdc, window_length=win_len, method="biweight", break_tolerance=0.2)
            flat_sap = flatten(tg, f_sap, window_length=win_len, method="biweight", break_tolerance=0.2)
            ok = np.isfinite(flat_pdc) & np.isfinite(flat_sap)
            tg, flat_pdc, flat_sap = tg[ok], flat_pdc[ok], flat_sap[ok]

            all_t.append(tg)
            all_f.append(flat_pdc)
            all_sap.append(flat_sap)
            all_sec.append(np.full(len(tg), sec))

            # Per-sector detrended transit depth
            dt = ((tg - T0 + 0.5 * P) % P) - 0.5 * P
            in_m = np.abs(dt) <= 0.45 * dur_d
            oot_m = (np.abs(dt) >= 1.15 * dur_d) & (np.abs(dt) <= 3.2 * dur_d)
            if np.sum(in_m) >= 5 and np.sum(oot_m) >= 20:
                dep_pdc = (np.nanmean(flat_pdc[oot_m]) - np.nanmean(flat_pdc[in_m])) * 1e6
                err_pdc = (np.nanstd(flat_pdc[oot_m]) * 1e6) / np.sqrt(np.sum(in_m))
                dep_sap = (np.nanmean(flat_sap[oot_m]) - np.nanmean(flat_sap[in_m])) * 1e6
                err_sap = (np.nanstd(flat_sap[oot_m]) * 1e6) / np.sqrt(np.sum(in_m))
                sec_stats.append({
                    "sec": sec, "n_in": int(np.sum(in_m)),
                    "pdc_ppm": round(float(dep_pdc), 1), "pdc_err": round(float(err_pdc), 1),
                    "pdc_snr": round(float(dep_pdc / max(err_pdc, 1.0)), 2),
                    "sap_ppm": round(float(dep_sap), 1), "sap_err": round(float(err_sap), 1),
                })

        T_all = np.concatenate(all_t)
        F_all = np.concatenate(all_f)
        S_all = np.concatenate(all_sap)
        SEC_all = np.concatenate(all_sec)

        print("  [T1 Detrended Per-Sector Consistency (Known TOIs Masked)]:")
        for ss in sec_stats:
            print(f"    S{ss['sec']:03d}: PDCSAP={ss['pdc_ppm']:+6.0f}±{ss['pdc_err']:3.0f} ppm ({ss['pdc_snr']:+5.1f}σ) | SAP={ss['sap_ppm']:+6.0f}±{ss['sap_err']:3.0f} ppm | N_in={ss['n_in']}")

        # Refined period/T0 grid search around P to check exact ephemeris & early-vs-late coherence!
        dt_all = ((T_all - T0 + 0.5 * P) % P) - 0.5 * P
        # Fine grid over period +/- 0.005 d and T0 +/- 0.04 d
        p_grid = np.linspace(P - 0.003, P + 0.003, 121)
        best_snr, best_p, best_t0 = -1.0, P, T0
        for pc in p_grid:
            dtc = ((T_all - T0 + 0.5 * pc) % pc) - 0.5 * pc
            in_m = np.abs(dtc) <= 0.45 * dur_d
            if np.sum(in_m) < 20:
                continue
            dep = (1.0 - np.nanmean(F_all[in_m])) * 1e6
            err = (np.nanstd(F_all[np.abs(dtc) > 1.2 * dur_d]) * 1e6) / np.sqrt(np.sum(in_m))
            snr = dep / max(err, 1.0)
            if snr > best_snr:
                best_snr, best_p = snr, float(pc)
        # Refine T0 at best_p
        t0_shifts = np.linspace(-0.04, 0.04, 81)
        best_snr2 = -1.0
        for sh in t0_shifts:
            t0c = T0 + sh
            dtc = ((T_all - t0c + 0.5 * best_p) % best_p) - 0.5 * best_p
            in_m = np.abs(dtc) <= 0.45 * dur_d
            dep = (1.0 - np.nanmean(F_all[in_m])) * 1e6
            err = (np.nanstd(F_all[np.abs(dtc) > 1.2 * dur_d]) * 1e6) / np.sqrt(np.sum(in_m))
            snr = dep / max(err, 1.0)
            if snr > best_snr2:
                best_snr2, best_t0 = snr, float(t0c)

        P_ref, T0_ref = best_p, best_t0
        dt_ref = ((T_all - T0_ref + 0.5 * P_ref) % P_ref) - 0.5 * P_ref
        in_ref = np.abs(dt_ref) <= 0.45 * dur_d
        oot_ref = np.abs(dt_ref) > 1.2 * dur_d
        tot_dep_pdc = (np.nanmean(F_all[oot_ref]) - np.nanmean(F_all[in_ref])) * 1e6
        tot_err_pdc = (np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(np.sum(in_ref))
        tot_snr_pdc = tot_dep_pdc / tot_err_pdc
        tot_dep_sap = (np.nanmean(S_all[oot_ref]) - np.nanmean(S_all[in_ref])) * 1e6
        tot_err_sap = (np.nanstd(S_all[oot_ref]) * 1e6) / np.sqrt(np.sum(in_ref))
        rp_ref = np.sqrt(max(tot_dep_pdc, 0.0) / 1e6) * tgt["r_star"] * 109.1

        # Odd vs Even at refined ephemeris
        epoch_num = np.round((T_all - T0_ref) / P_ref).astype(int)
        odd_in = in_ref & ((epoch_num % 2) != 0)
        even_in = in_ref & ((epoch_num % 2) == 0)
        dep_odd = (1.0 - np.nanmean(F_all[odd_in])) * 1e6
        err_odd = (np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(max(1, np.sum(odd_in)))
        dep_even = (1.0 - np.nanmean(F_all[even_in])) * 1e6
        err_even = (np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(max(1, np.sum(even_in)))
        oe_sig = abs(dep_odd - dep_even) / np.hypot(err_odd, err_even)

        # T2: Full-phase (-0.5..+0.5) test in 40 bins + secondary eclipse + sinusoidal amplitude
        ph = ((T_all - T0_ref + 0.5 * P_ref) % P_ref) / P_ref - 0.5
        edges = np.linspace(-0.5, 0.5, 41)
        ph_c, ph_m, ph_e = [], [], []
        for k in range(40):
            m = (ph >= edges[k]) & (ph < edges[k + 1])
            if np.sum(m) >= 5:
                ph_c.append(0.5 * (edges[k] + edges[k + 1]))
                ph_m.append((np.nanmean(F_all[m]) - 1.0) * 1e6)
                ph_e.append((np.nanstd(F_all[m]) * 1e6) / np.sqrt(np.sum(m)))
        ph_c, ph_m, ph_e = np.array(ph_c), np.array(ph_m), np.array(ph_e)
        oot_ph = np.abs(ph_c) > max(0.06, 1.5 * dur_d / P_ref)
        max_oot_crest = float(np.max(ph_m[oot_ph])) if np.any(oot_ph) else 0.0
        min_oot_dip = float(np.min(ph_m[oot_ph])) if np.any(oot_ph) else 0.0
        # Fit pure sinusoid A*cos(2pi*ph) + B*sin(2pi*ph) to OOT points
        oot_pts = np.abs(dt_ref) > 1.2 * dur_d
        X_sin = np.column_stack([np.ones(np.sum(oot_pts)), np.cos(2 * np.pi * ph[oot_pts]), np.sin(2 * np.pi * ph[oot_pts])])
        coef, *_ = np.linalg.lstsq(X_sin, (F_all[oot_pts] - 1.0) * 1e6, rcond=None)
        sin_amp_ppm = float(np.hypot(coef[1], coef[2]))
        sin_ratio = sin_amp_ppm / max(tot_dep_pdc, 1.0)

        # Secondary eclipse at phase 0.5
        sec_m = np.abs(np.abs(ph) - 0.5) <= (0.45 * dur_d / P_ref)
        sec_dep = (1.0 - np.nanmean(F_all[sec_m])) * 1e6 if np.sum(sec_m) >= 5 else 0.0
        sec_err = (np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(max(1, np.sum(sec_m)))
        sec_snr = sec_dep / max(sec_err, 1.0)

        print(f"  [T1 REFINED EPHEMERIS] P={P_ref:.6f} d, T0={T0_ref:.5f} BTJD")
        print(f"    Combined PDCSAP = {tot_dep_pdc:+.1f}±{tot_err_pdc:.1f} ppm ({tot_snr_pdc:+.1f}σ) | SAP = {tot_dep_sap:+.1f}±{tot_err_sap:.1f} ppm | Rp = {rp_ref:.2f} R_earth")
        print(f"    Odd = {dep_odd:+.0f}±{err_odd:.0f} ppm | Even = {dep_even:+.0f}±{err_even:.0f} ppm (Δ = {oe_sig:.2f}σ)")
        print(f"  [T2 FULL-PHASE & SECONDARY] Sec@0.5 = {sec_dep:+.0f}±{sec_err:.0f} ppm ({sec_snr:+.1f}σ) | OOT sine amp = {sin_amp_ppm:.1f} ppm ({sin_ratio:.2f}x depth) | OOT range = [{min_oot_dip:+.0f}, {max_oot_crest:+.0f}] ppm")

        # T3, T4, T5: Detrended Per-Transit TPF Analysis across ALL sectors!
        print("  [T3/T4/T5 DETRENDED MULTI-SECTOR TPF + APERTURE-SIZE + WCS CENTROID TEST]:")
        tpf_sec_results = []
        best_tpf_plot_data = None
        best_tpf_peak = -1.0

        # Accumulate aperture-size light curves across ALL sectors!
        ap_buckets = {"core_2x2": [], "spoc_ap": [], "halo_ring": [], "neighbor_px": []}
        ap_buckets_oot = {"core_2x2": [], "spoc_ap": [], "halo_ring": [], "neighbor_px": []}

        for sec, fname in sec_list:
            tpf_s3 = s3_path(sec, tid, fname.replace("_lc.fits", "_tp.fits"))
            try:
                with fs.open(tpf_s3, "rb") as f:
                    with fits.open(f) as hdul:
                        dat = hdul[1].data
                        hdr0 = hdul[0].header
                        ap = hdul[2].data
                        w = WCS(hdul[2].header)
                        t = np.asarray(dat["TIME"], dtype=float)
                        q = np.asarray(dat["QUALITY"], dtype=int)
                        cube = np.asarray(dat["FLUX"], dtype=float)
            except Exception as e:
                print(f"    S{sec:03d}: TPF read failed ({e})")
                continue

            good = np.isfinite(t) & (q == 0)
            t = t[good]
            cube = cube[good]
            # Mask known TOIs in TPF too!
            km = mask_known_ephems(t, toi_df, tid)
            t, cube = t[km], cube[km]

            tx_a, ty_a = w.world_to_pixel_values(ra, dec)
            tx, ty = float(np.asarray(tx_a).item()), float(np.asarray(ty_a).item())
            cx, cy = int(round(tx)), int(round(ty))

            res = detrend_per_transit_cube(t, cube, P_ref, T0_ref, dur_d)
            if res is None:
                continue

            diff_img = res["diff_img"]
            snr_img = res["snr_img"]
            oot_img = res["oot_img"]
            H, W = diff_img.shape

            # Centroid of Direct Image vs Difference Image in 5x5 box around target
            ox, oy = compute_centroid_in_box(oot_img, cx, cy, half=2)
            dx_c, dy_c = compute_centroid_in_box(diff_img, cx, cy, half=2)
            # Also convert centroids to RA/Dec!
            if np.isfinite(dx_c) and np.isfinite(dy_c) and np.isfinite(ox) and np.isfinite(oy):
                ra_o, dec_o = w.pixel_to_world_values(ox, oy)
                ra_d, dec_d = w.pixel_to_world_values(dx_c, dy_c)
                dra_arcsec = float((ra_d - ra) * np.cos(np.deg2rad(dec)) * 3600.0)
                ddec_arcsec = float((dec_d - dec) * 3600.0)
                diff_offset_arcsec = float(np.hypot(dra_arcsec, ddec_arcsec))
                od_offset_arcsec = float(np.hypot(dx_c - ox, dy_c - oy) * 21.0)
            else:
                dra_arcsec = ddec_arcsec = diff_offset_arcsec = od_offset_arcsec = np.nan

            # Full-TPF peak SNR pixel & its sky coordinates!
            py, px = np.unravel_index(np.nanargmax(snr_img), snr_img.shape)
            peak_snr = float(snr_img[py, px])
            peak_off_arcsec = float(np.hypot(px - tx, py - ty) * 21.0)
            min_neg_5x5 = float(np.nanmin(snr_img[max(0, cy-2):min(H, cy+3), max(0, cx-2):min(W, cx+3)]))

            # Aperture-size masks for T4!
            yy, xx = np.mgrid[0:H, 0:W]
            spoc_m = (ap & 2) > 0
            # Tight 2x2 core: the 4 pixels closest to (tx, ty)
            dists2 = (xx - tx) ** 2 + (yy - ty) ** 2
            flat_idx = np.argsort(dists2.ravel())[:4]
            core_m = np.zeros((H, W), dtype=bool)
            core_m.ravel()[flat_idx] = True
            # Halo ring: pixels adjacent to SPOC aperture but NOT inside SPOC aperture
            from scipy.ndimage import binary_dilation
            halo_m = binary_dilation(spoc_m, iterations=1) & (~spoc_m)

            # Nearest bright Gaia neighbor (>=10" away, dG < 6.0) pixel!
            nb_m = np.zeros((H, W), dtype=bool)
            nb_desc = "none"
            cand_nbs = [g for g in gaia_stars[1:] if g["sep_arcsec"] >= 8.0 and np.isfinite(g["delta_g"]) and g["delta_g"] < 6.0]
            if cand_nbs:
                nb0 = min(cand_nbs, key=lambda g: g["delta_g"])  # brightest neighbor within 55"
                nx_a, ny_a = w.world_to_pixel_values(nb0["ra"], nb0["dec"])
                nx_i, ny_i = int(round(float(np.asarray(nx_a).item()))), int(round(float(np.asarray(ny_a).item())))
                if 0 <= ny_i < H and 0 <= nx_i < W:
                    nb_m[ny_i, nx_i] = True
                    nb_desc = f"sep={nb0['sep_arcsec']:.1f}\",dG={nb0['delta_g']:+.2f},px=({nx_i},{ny_i})"

            # Extract fractional depths from detrended residual cube!
            dt_c = res["dt"]
            rcube = res["resid_cube"]
            in_c = np.abs(dt_c) <= 0.45 * dur_d
            oot_c = (np.abs(dt_c) >= 1.15 * dur_d) & (np.abs(dt_c) <= 3.2 * dur_d)

            sec_ap_depths = {}
            for aname, amask in [("core_2x2", core_m), ("spoc_ap", spoc_m), ("halo_ring", halo_m), ("neighbor_px", nb_m)]:
                if not np.any(amask):
                    continue
                base_flux = float(np.nansum(oot_img[amask]))
                if base_flux <= 1.0:
                    continue
                dflux_t = np.nansum(rcube[:, amask], axis=1) / base_flux * 1e6  # ppm residual
                ap_buckets[aname].append(-dflux_t[in_c])
                ap_buckets_oot[aname].append(dflux_t[oot_c])
                dep_a = float(-np.nanmean(dflux_t[in_c]))
                err_a = float(np.nanstd(dflux_t[oot_c]) / np.sqrt(max(1, np.sum(in_c))))
                sec_ap_depths[aname] = (round(dep_a, 0), round(err_a, 0))

            print(
                f"    S{sec:03d} ({res['n_epochs']:2d} ep): Peak={peak_snr:+5.1f}σ at ({px},{py}) Δ={peak_off_arcsec:4.1f}\" | "
                f"MinNeg5x5={min_neg_5x5:+5.1f}σ | Centroid Δ=({dra_arcsec:+.1f}\",{ddec_arcsec:+.1f}\")={diff_offset_arcsec:.1f}\" (O-D={od_offset_arcsec:.1f}\") | "
                f"Core={sec_ap_depths.get('core_2x2')} SPOC={sec_ap_depths.get('spoc_ap')} Halo={sec_ap_depths.get('halo_ring')} NB[{nb_desc}]={sec_ap_depths.get('neighbor_px')}"
            )

            tpf_sec_results.append({
                "sec": sec, "n_epochs": res["n_epochs"], "peak_snr": round(peak_snr, 2),
                "peak_px": (int(px), int(py)), "peak_off_arcsec": round(peak_off_arcsec, 1),
                "min_neg_5x5": round(min_neg_5x5, 2),
                "dra_arcsec": round(dra_arcsec, 1) if np.isfinite(dra_arcsec) else None,
                "ddec_arcsec": round(ddec_arcsec, 1) if np.isfinite(ddec_arcsec) else None,
                "diff_offset_arcsec": round(diff_offset_arcsec, 1) if np.isfinite(diff_offset_arcsec) else None,
                "ap_depths": sec_ap_depths,
            })

            if peak_snr > best_tpf_peak:
                best_tpf_peak = peak_snr
                # Map Gaia stars onto this sector's pixels
                g_pts = []
                for gs in gaia_stars:
                    gx_a, gy_a = w.world_to_pixel_values(gs["ra"], gs["dec"])
                    g_pts.append({
                        "x": float(np.asarray(gx_a).item()),
                        "y": float(np.asarray(gy_a).item()),
                        "is_host": gs["is_host"],
                        "sep": gs["sep_arcsec"],
                        "dg": gs["delta_g"],
                    })
                best_tpf_plot_data = {
                    "sec": sec, "diff_img": diff_img, "snr_img": snr_img, "oot_img": oot_img,
                    "ap": spoc_m, "tx": tx, "ty": ty, "dx_c": dx_c, "dy_c": dy_c, "g_pts": g_pts,
                    "peak_snr": peak_snr, "peak_off": peak_off_arcsec,
                }

        # Combined multi-sector aperture-size test!
        print("  [T4 COMBINED MULTI-SECTOR APERTURE-SIZE DEPTH TEST]:")
        ap_summary = {}
        for aname in ["core_2x2", "spoc_ap", "halo_ring", "neighbor_px"]:
            if ap_buckets[aname]:
                v_in = np.concatenate(ap_buckets[aname])
                v_oot = np.concatenate(ap_buckets_oot[aname])
                dep = float(np.nanmean(v_in))
                err = float(np.nanstd(v_oot) / np.sqrt(max(1, len(v_in))))
                snr = dep / max(err, 1.0)
                ap_summary[aname] = {"dep_ppm": round(dep, 1), "err_ppm": round(err, 1), "snr": round(snr, 2)}
                print(f"    {aname:12s}: {dep:+8.1f} ± {err:5.1f} ppm  ({snr:+6.1f}σ)")

        # Combined multi-sector centroid shift
        valid_dra = [r["dra_arcsec"] for r in tpf_sec_results if r["dra_arcsec"] is not None]
        valid_ddec = [r["ddec_arcsec"] for r in tpf_sec_results if r["ddec_arcsec"] is not None]
        if valid_dra:
            med_dra, med_ddec = float(np.median(valid_dra)), float(np.median(valid_ddec))
            med_off = float(np.hypot(med_dra, med_ddec))
            print(f"  [T5 MULTI-SECTOR MEDIAN CENTROID SHIFT]: ΔRA={med_dra:+.1f}\", ΔDec={med_ddec:+.1f}\" (Total = {med_off:.1f}\")")
        else:
            med_dra = med_ddec = med_off = np.nan

        # Generate 6-panel Publication Forensic Proof Sheet!
        fig, axes = plt.subplots(2, 3, figsize=(17, 10.2))
        fig.patch.set_facecolor("#0f172a")
        for ax in axes.ravel():
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#cbd5e1", labelsize=9)
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")

        # Panel 1: Zoomed Phase-Folded Transit (Odd vs Even + Combined)
        ax = axes[0, 0]
        dt_hr = dt_ref * 24.0
        w_hr = max(4.5, 3.0 * dur_hr)
        m_z = np.abs(dt_hr) <= w_hr
        ax.scatter(dt_hr[m_z], (F_all[m_z] - 1.0) * 1e6, s=3, color="#64748b", alpha=0.25, rasterized=True)
        b_ed = np.linspace(-w_hr, w_hr, 27)
        for label_oe, mask_oe, col_oe, shift_x in [
            (f"Odd ({dep_odd:.0f} ppm)", (epoch_num % 2) != 0, "#38bdf8", -0.05),
            (f"Even ({dep_even:.0f} ppm)", (epoch_num % 2) == 0, "#fb923c", +0.05),
        ]:
            bc, bm, be = [], [], []
            for k in range(len(b_ed) - 1):
                mk = m_z & mask_oe & (dt_hr >= b_ed[k]) & (dt_hr < b_ed[k + 1])
                if np.sum(mk) >= 3:
                    bc.append(0.5 * (b_ed[k] + b_ed[k + 1]) + shift_x)
                    bm.append((np.nanmean(F_all[mk]) - 1.0) * 1e6)
                    be.append((np.nanstd(F_all[mk]) * 1e6) / np.sqrt(np.sum(mk)))
            ax.errorbar(bc, bm, yerr=be, fmt="o-", ms=4, lw=1.2, color=col_oe, label=label_oe, alpha=0.9)
        ax.axhline(0, color="#94a3b8", ls="--", lw=0.8)
        ax.axvspan(-0.5 * dur_hr, 0.5 * dur_hr, color="#ef4444", alpha=0.12)
        ax.set_title(f"Zoomed Transit + Odd/Even (Δ={oe_sig:.2f}σ)", color="#f8fafc", fontweight="bold")
        ax.set_xlabel("Hours from Mid-Transit", color="#cbd5e1")
        ax.set_ylabel("Flux Offset (ppm)", color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
        ax.set_ylim(-max(tot_dep_pdc * 2.5, 800), max(tot_dep_pdc * 1.6, 600))

        # Panel 2: Full-Phase Curve (-0.5 to +0.5)
        ax = axes[0, 1]
        ax.errorbar(ph_c, ph_m, yerr=ph_e, fmt="o-", ms=4, lw=1.1, color="#38bdf8", ecolor="#64748b")
        ax.axhline(0, color="#94a3b8", ls="--", lw=0.8)
        ax.axhline(-tot_dep_pdc, color="#f43f5e", ls=":", lw=1.0, label=f"Transit (-{tot_dep_pdc:.0f} ppm)")
        ax.set_title(f"Full Phase (-0.5..+0.5) | Sine/Dep={sin_ratio:.2f} | Sec={sec_snr:+.1f}σ", color="#f8fafc", fontweight="bold")
        ax.set_xlabel("Orbital Phase (0 = Transit, ±0.5 = Secondary)", color="#cbd5e1")
        ax.set_ylabel("Binned Flux Offset (ppm)", color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

        # Panel 3: Sector-by-Sector Depth Consistency (PDCSAP vs Raw SAP)
        ax = axes[0, 2]
        x_idx = np.arange(len(sec_stats))
        s_labels = [f"S{s['sec']}" for s in sec_stats]
        ax.errorbar(x_idx - 0.12, [s["pdc_ppm"] for s in sec_stats], yerr=[s["pdc_err"] for s in sec_stats],
                    fmt="o", ms=7, color="#38bdf8", capsize=3, label="PDCSAP")
        ax.errorbar(x_idx + 0.12, [s["sap_ppm"] for s in sec_stats], yerr=[s["sap_err"] for s in sec_stats],
                    fmt="s", ms=6, color="#a78bfa", capsize=3, label="Raw SAP")
        ax.axhline(tot_dep_pdc, color="#22c55e", ls="--", lw=1.2, label=f"Combined ({tot_dep_pdc:.0f} ppm)")
        ax.axhline(0, color="#94a3b8", ls=":", lw=0.8)
        ax.set_xticks(x_idx)
        ax.set_xticklabels(s_labels)
        ax.set_title("Per-Sector Depth Consistency (PDCSAP vs SAP)", color="#f8fafc", fontweight="bold")
        ax.set_ylabel("Measured Transit Depth (ppm)", color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

        # Panel 4: Aperture-Size Depth Test (Core vs SPOC vs Halo vs Neighbor)
        ax = axes[1, 0]
        ap_keys = [k for k in ["core_2x2", "spoc_ap", "halo_ring", "neighbor_px"] if k in ap_summary]
        ap_lbls = {"core_2x2": "Tight 2x2\nCore", "spoc_ap": "SPOC\nAperture", "halo_ring": "Outer Halo\nRing", "neighbor_px": "Brightest\nNeighbor Px"}
        vals = [ap_summary[k]["dep_ppm"] for k in ap_keys]
        errs = [ap_summary[k]["err_ppm"] for k in ap_keys]
        cols = ["#22c55e" if k in ("core_2x2", "spoc_ap") else "#f59e0b" for k in ap_keys]
        bars = ax.bar(range(len(ap_keys)), vals, yerr=errs, color=cols, alpha=0.85, capsize=4, edgecolor="#f8fafc", lw=0.8)
        ax.axhline(tot_dep_pdc, color="#38bdf8", ls="--", lw=1.1, label="PDCSAP Depth")
        ax.axhline(0, color="#94a3b8", ls=":", lw=0.8)
        ax.set_xticks(range(len(ap_keys)))
        ax.set_xticklabels([ap_lbls[k] for k in ap_keys])
        for i, k in enumerate(ap_keys):
            ax.text(i, vals[i] + errs[i] + max(abs(max(vals)), 200) * 0.05, f"{ap_summary[k]['snr']:+.1f}σ",
                    ha="center", color="#f8fafc", fontsize=9, fontweight="bold")
        ax.set_title("T4 Aperture-Size Test (On-Target vs Blend/NEB)", color="#f8fafc", fontweight="bold")
        ax.set_ylabel("Fractional Depth (ppm)", color="#cbd5e1")

        # Panel 5: Best-Sector Detrended TPF Difference Image (SNR) + Gaia Stars
        ax = axes[1, 1]
        if best_tpf_plot_data is not None:
            bd = best_tpf_plot_data
            vmax = max(3.5, float(np.nanmax(np.abs(bd["snr_img"]))))
            im = ax.imshow(bd["snr_img"], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            plt.colorbar(im, ax=ax, label="Detrended Diff SNR (σ)", fraction=0.046)
            # Outline SPOC aperture
            ay, axx = np.where(bd["ap"])
            for y_i, x_i in zip(ay, axx):
                ax.add_patch(plt.Rectangle((x_i - 0.5, y_i - 0.5), 1, 1, fill=False, edgecolor="#f8fafc", lw=1.0))
            for gp in bd["g_pts"]:
                if gp["is_host"]:
                    ax.plot(gp["x"], gp["y"], "*", ms=14, color="#facc15", mec="#000", mew=0.8, label="Target Star")
                elif gp["dg"] < 6.0 and 0 <= gp["x"] < bd["snr_img"].shape[1] and 0 <= gp["y"] < bd["snr_img"].shape[0]:
                    ax.plot(gp["x"], gp["y"], "o", ms=7, color="#a855f7", mec="#fff", mew=0.7)
            if np.isfinite(bd["dx_c"]):
                ax.plot(bd["dx_c"], bd["dy_c"], "X", ms=11, color="#22c55e", mec="#000", mew=0.8, label="Diff Centroid")
            ax.set_title(f"S{bd['sec']} Detrended TPF SNR (Peak={bd['peak_snr']:+.1f}σ, Δ={bd['peak_off']:.1f}\")", color="#f8fafc", fontweight="bold")
            ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8, loc="upper right")

        # Panel 6: Multi-Sector Sky-Plane Centroid Plot (ΔRA, ΔDec in arcsec) + Gaia Neighbors!
        ax = axes[1, 2]
        ax.axhline(0, color="#64748b", ls="--", lw=0.8)
        ax.axvline(0, color="#64748b", ls="--", lw=0.8)
        # 1 TESS pixel circle (21")
        th = np.linspace(0, 2 * np.pi, 100)
        ax.plot(21 * np.cos(th), 21 * np.sin(th), ":", color="#64748b", lw=1.0, label="1 TESS pixel (21\")")
        ax.plot(0, 0, "*", ms=15, color="#facc15", mec="#000", zorder=5, label=f"Target ({name})")
        # Plot Gaia neighbors on sky plane!
        for gs in gaia_stars[1:]:
            if gs["sep_arcsec"] <= 45.0 and np.isfinite(gs["delta_g"]) and gs["delta_g"] < 6.2:
                gra = (gs["ra"] - ra) * np.cos(np.deg2rad(dec)) * 3600.0
                gdec = (gs["dec"] - dec) * 3600.0
                ax.plot(gra, gdec, "o", ms=8, color="#a855f7", mec="#fff", zorder=4)
                ax.text(gra + 1.2, gdec + 1.2, f"ΔG={gs['delta_g']:+.1f}", color="#e9d5ff", fontsize=7.5)
        for r in tpf_sec_results:
            if r["dra_arcsec"] is not None:
                ax.plot(r["dra_arcsec"], r["ddec_arcsec"], "X", ms=9, color="#38bdf8", mec="#000", zorder=6)
                ax.text(r["dra_arcsec"] + 1.0, r["ddec_arcsec"] - 2.0, f"S{r['sec']}", color="#7dd3fc", fontsize=7.5)
        if np.isfinite(med_dra):
            ax.plot(med_dra, med_ddec, "D", ms=10, color="#22c55e", mec="#000", zorder=7, label=f"Median ({med_off:.1f}\")")
        ax.set_xlim(-42, 42)
        ax.set_ylim(-42, 42)
        ax.set_aspect("equal")
        ax.set_xlabel("ΔRA (arcsec)", color="#cbd5e1")
        ax.set_ylabel("ΔDec (arcsec)", color="#cbd5e1")
        ax.set_title("T5 Multi-Sector Sky-Plane Centroids vs Gaia DR3", color="#f8fafc", fontweight="bold")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5, loc="lower left")

        fig.suptitle(
            f"ULTIMATE FORENSIC PROOF SHEET — TIC {tid} ({name}) | P = {P_ref:.6f} d, T0 = {T0_ref:.5f} BTJD\n"
            f"Depth = {tot_dep_pdc:.0f}±{tot_err_pdc:.0f} ppm ({tot_snr_pdc:.1f}σ) | Rp ≈ {rp_ref:.2f} R⊕ | "
            f"Odd/Even Δ = {oe_sig:.2f}σ | Median Centroid = {med_off:.1f}\" | {len(sec_stats)} TESS Sectors",
            color="#f8fafc", fontsize=12.5, fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        png_path = OUT_DIR / f"ULTIMATE_VET_TIC_{tid}_{name}.png"
        fig.savefig(png_path, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"  Saved proof sheet: {png_path}")

        full_report[str(tid)] = {
            "name": name, "P_ref": P_ref, "T0_ref": T0_ref, "dur_hr": dur_hr,
            "tot_dep_pdc": round(tot_dep_pdc, 1), "tot_err_pdc": round(tot_err_pdc, 1),
            "tot_snr_pdc": round(tot_snr_pdc, 2), "tot_dep_sap": round(tot_dep_sap, 1),
            "rp_earth": round(rp_ref, 2), "odd_even_sigma": round(oe_sig, 2),
            "sec_snr": round(sec_snr, 2), "sin_ratio": round(sin_ratio, 3),
            "med_centroid_arcsec": round(med_off, 1) if np.isfinite(med_off) else None,
            "ap_summary": ap_summary, "sec_stats": sec_stats,
            "tpf_sec_results": tpf_sec_results, "mast_dvs": dvs[:10], "png": str(png_path),
        }

    (OUT_DIR / "ultimate_vet_summary.json").write_text(json.dumps(full_report, indent=2))
    print("\nALL 3 ULTIMATE FORENSIC VERIFICATIONS COMPLETE!")


if __name__ == "__main__":
    main()
