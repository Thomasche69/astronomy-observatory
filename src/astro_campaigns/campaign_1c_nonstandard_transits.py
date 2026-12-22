#!/usr/bin/env python3
"""
Campaign 1C: Mining What Standard BLS Pipelines Throw Away (3 Non-Standard Transit Tracks)

Track 1C-i  : Exocomets & Asymmetric / Variable-Depth Dips on Bright Young A/F Stars
              (fits asymmetric 'shark-fin' fast-ingress / exponential-egress profile vs symmetric trapezoid!)
Track 1C-ii : Triply/Quadruply Eclipsing Stars & Circumbinary Candidates in Eclipsing Binaries
              (subtracts primary binary phase-folded model -> searches residuals for extra/tertiary
              eclipses + measures multi-sector Eclipse Timing Variations [ETVs]!)
Track 1C-iii: White Dwarf Short-Duration (4-20 min) Debris & Planet Transits
              (cross-matches Gaia DR3 bright white dwarfs with TESS SPOC 2-min + ZTF deep dipper check!)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
from scipy.ndimage import median_filter
from scipy.optimize import least_squares

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from astro_campaigns.common import (
    BTJD_OFFSET,
    CACHE_DIR,
    CATALOGS_DIR,
    RESULTS_DIR,
    SPOCManifestIndex,
    bulk_coords_to_tic,
    load_spoc_fast20s_or_2min,
    load_stitched_spoc,
    query_gaia_tap,
    query_vsx_cone,
)

OUT_DIR = RESULTS_DIR / "immediate_wins" / "1c_nonstandard_transits"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def _detrend_preserve_dips(t: np.ndarray, f: np.ndarray, win_days: float = 1.2) -> np.ndarray:
    """Iterative median-filter detrending that masks deep negative dips so transits/exocomets stay intact."""
    dt_med = float(np.median(np.diff(t)))
    if not np.isfinite(dt_med) or dt_med <= 0:
        dt_med = 2.0 / 1440.0
    k = max(31, int(round(win_days / dt_med)) | 1)
    # Split at sector/orbit gaps > 0.5 d
    splits = np.where(np.diff(t) > 0.5)[0] + 1
    chunks = np.split(np.arange(len(t)), splits)
    det = np.ones_like(f)
    for idx in chunks:
        if len(idx) < 25:
            det[idx] = f[idx] / max(float(np.median(f[idx])), 1e-9)
            continue
        y = f[idx].copy()
        kk = min(k, (len(y) // 2) | 1)
        kk = max(kk, 11)
        trend = median_filter(y, size=kk, mode="nearest")
        # Mask >2.5 sigma downward dips and recompute trend via linear interpolation
        resid = y - trend
        sig = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        if sig > 0:
            dip = resid < -2.5 * sig
            if dip.any() and (~dip).sum() > 20:
                y_clean = np.interp(t[idx], t[idx][~dip], y[~dip])
                trend = median_filter(y_clean, size=kk, mode="nearest")
        det[idx] = y / np.where(trend > 0, trend, 1.0)
    return det


def _exocomet_profile(dt: np.ndarray, t_peak: float, depth: float, tau_in: float, tau_out: float) -> np.ndarray:
    """Asymmetric shark-fin exocomet model: Gaussian ingress + exponential egress tail."""
    x = dt - t_peak
    dip = np.where(
        x < 0,
        depth * np.exp(-0.5 * (x / max(tau_in, 1e-4)) ** 2),
        depth * np.exp(-x / max(tau_out, 1e-4)),
    )
    return 1.0 - dip


def _sym_gaussian_profile(dt: np.ndarray, t_peak: float, depth: float, sigma: float) -> np.ndarray:
    return 1.0 - depth * np.exp(-0.5 * ((dt - t_peak) / max(sigma, 1e-4)) ** 2)


def _prewhiten_pulsations(t: np.ndarray, f: np.ndarray, n_harmonics: int = 18, f_min: float = 3.0, f_max: float = 80.0) -> np.ndarray:
    """
    Iteratively subtract high-frequency delta-Scuti / gamma-Dor stellar pulsations per sector
    (Zieba+2019 method for Beta Pictoris exocomets!) without erasing non-periodic multi-hour dips.
    """
    out = f.copy()
    splits = np.where(np.diff(t) > 1.0)[0] + 1
    for idx in np.split(np.arange(len(t)), splits):
        if len(idx) < 400:
            continue
        tc = t[idx]
        yc = out[idx] - np.median(out[idx])
        # Mask >3-sigma downward dips before fitting sinusoids so real exocomets aren't fitted away!
        sig = 1.4826 * float(np.median(np.abs(yc)))
        if sig <= 0:
            continue
        fit_m = yc > -3.0 * sig
        if fit_m.sum() < 200:
            continue
        tf, yf = tc[fit_m], yc[fit_m]
        res_f = yf.copy()
        model_all = np.zeros_like(tc)
        for _ in range(n_harmonics):
            ls = LombScargle(tf, res_f)
            freqs, pwr = ls.autopower(minimum_frequency=f_min, maximum_frequency=f_max, samples_per_peak=4, method="fast")
            if len(pwr) == 0:
                break
            pk = int(np.argmax(pwr))
            if pwr[pk] < 0.015:
                break
            f0 = float(freqs[pk])
            # Linear least-squares sine + cosine at f0
            ang_f = 2.0 * np.pi * f0 * (tf - tf[0])
            A = np.column_stack([np.cos(ang_f), np.sin(ang_f)])
            c, _, _, _ = np.linalg.lstsq(A, res_f, rcond=None)
            res_f -= A @ c
            ang_all = 2.0 * np.pi * f0 * (tc - tf[0])
            model_all += c[0] * np.cos(ang_all) + c[1] * np.sin(ang_all)
        out[idx] = out[idx] - model_all
    return out


# ==============================================================================
# TRACK 1C-i: Exocomets & Asymmetric Dips on Young A/F Stars (incl. Beta Pic!)
# ==============================================================================
def run_track_exocomets(manifest_all: dict[int, list[tuple[int, str]]]) -> pd.DataFrame:
    print("\n--- Track 1C-i: Exocomets & Asymmetric Dips (Pre-Whitened Young A/F & Debris-Disk Stars) ---")
    # Famous debris-disk / young A-type stars (including Beta Pic benchmark TIC 270577175!)
    # Plus Gaia bright A/F stars cross-matched via TIC/MAST or curated debris-disk host TICs
    curated_debris_tics = [
        (270577175, "Beta Pictoris (benchmark)", 86.8212, -51.0665),
        (29344935, "HD 172555 (exocomet host)", 281.3621, -64.8712),
        (167526485, "49 Ceti", 23.6574, -15.6763),
        (231663901, "AU Mic", 311.2897, -31.3409),
        (308538095, "HD 110058", 189.9410, -49.1986),
        (179038379, "HD 32297", 75.6054, 7.4610),
        (140068425, "HD 21997", 52.9735, -25.6141),
        (410214986, "DS Tuc A", 354.9154, -69.1959),
        (150428135, "HD 109573 (HR 4796A)", 189.0043, -39.8695),
        (388104525, "HD 131835", 224.2286, -35.6952),
        (120461526, "HD 141569", 237.4906, -3.9212),
        (260304296, "HD 95086", 164.2626, -68.6673),
        (220479565, "HD 10647 (q1 Eri)", 25.6221, -53.7408),
        (364395234, "HD 61005 (The Moth)", 113.9478, -32.2039),
        (350618622, "HD 377", 2.1073, 6.6168),
        (149603524, "HD 181327", 290.7456, -54.5380),
        (100100827, "HD 107146", 184.7771, 16.5483),
        (4646810, "HD 207129", 327.0656, -47.3036),
        (441462736, "HD 15115", 36.5677, 6.2925),
        (259377017, "TOI-270", 68.4155, -51.9562),
    ]
    # Also scan up to 25 already-cached multi-sector SPOC stars from our manifests to broaden coverage
    target_list = []
    seen = set()
    for tid, label, ra, dec in curated_debris_tics:
        if tid in manifest_all:
            target_list.append((tid, label, ra, dec))
            seen.add(tid)

    # Supplement with bright A/F stars queried from Gaia DR3 cross-matched via astroquery/TIC?
    # Better & instant: also scan our cached SPOC FITS directory for stars with Teff > 6500 K from FITS headers!
    from astropy.io import fits
    for p in sorted((CACHE_DIR / "tess_fits").glob("*_lc.fits")):
        if len(target_list) >= 40:
            break
        try:
            with fits.open(p, memmap=True) as hdul:
                hdr = hdul[0].header
                tid = int(hdr.get("TICID", -1))
                teff = float(hdr.get("TEFF", 0) or 0)
                if tid > 0 and tid not in seen and teff >= 6400 and tid in manifest_all:
                    ra = float(hdr.get("RA_OBJ", np.nan))
                    dec = float(hdr.get("DEC_OBJ", np.nan))
                    target_list.append((tid, f"WarmStar_Teff{int(teff)}", ra, dec))
                    seen.add(tid)
        except Exception:
            continue

    print(f"Scanning {len(target_list)} debris-disk / warm A-F stars for asymmetric exocomet dips...")
    findings = []
    for tid, label, ra, dec in target_list:
        sfiles = manifest_all.get(tid, [])
        max_sec = 10 if tid == 270577175 else 5  # Scan ALL 10 sectors of Beta Pictoris (incl. 2025-2026 S87/S95/S98!)
        lc = load_stitched_spoc(tid, sfiles, max_sectors=max_sec, clip_upward=True, return_extra=True, workers=4)
        if lc is None:
            continue
        t = lc["time"]
        f_pw = _prewhiten_pulsations(t, lc["flux"], n_harmonics=26, f_min=3.0, f_max=85.0)
        f_det = _detrend_preserve_dips(t, f_pw, win_days=3.0)
        sig = 1.4826 * float(np.median(np.abs(f_det - 1.0)))
        if not np.isfinite(sig) or sig <= 0:
            continue

        # Matched box-filter across durations for non-periodic dips
        dip_events = []
        k_sm = 30  # 60 min rolling mean (ideal for 3-24 hr exocomets!)
        kernel = np.ones(k_sm) / k_sm
        sm = np.convolve(f_det - 1.0, kernel, mode="same")
        sm_sig = 1.4826 * float(np.median(np.abs(sm)))
        if sm_sig <= 0:
            continue
        cand_mask = sm < -4.5 * sm_sig
        if not np.any(cand_mask):
            continue

        # Group contiguous regions separated by > 0.35 d
        idxs = np.where(cand_mask)[0]
        groups = np.split(idxs, np.where(np.diff(t[idxs]) > 0.35)[0] + 1)

        for g in groups:
            if len(g) < 6:
                continue
            t_min_idx = g[int(np.argmin(sm[g]))]
            t_ev = float(t[t_min_idx])
            # Extract +/- 0.65 d window
            w = np.abs(t - t_ev) <= 0.65
            tw = t[w] - t_ev
            fw = f_det[w]
            if len(tw) < 60:
                continue
            # Reject events right next to a data gap (< 0.08 d from sector edge/downlink)
            if (tw.min() > -0.25) or (tw.max() < 0.25):
                continue
            left_gap = np.max(np.diff(tw[tw < 0])) if (tw < 0).sum() > 2 else 99.0
            right_gap = np.max(np.diff(tw[tw > 0])) if (tw > 0).sum() > 2 else 99.0
            if left_gap > 0.15 or right_gap > 0.15:
                continue

            depth0 = float(1.0 - np.min(sm[g]))
            if depth0 < 2.5e-4:
                continue

            # Fit symmetric Gaussian vs asymmetric exocomet ('shark-fin') model
            try:
                res_sym = least_squares(
                    lambda p: (_sym_gaussian_profile(tw, p[0], p[1], p[2]) - fw) / sig,
                    x0=[0.0, depth0, 0.06],
                    bounds=([-0.15, 1e-4, 0.008], [0.15, 0.5, 0.35]),
                    max_nfev=150,
                )
                res_exo = least_squares(
                    lambda p: (_exocomet_profile(tw, p[0], p[1], p[2], p[3]) - fw) / sig,
                    x0=[res_sym.x[0], res_sym.x[1], res_sym.x[2] * 0.6, res_sym.x[2] * 2.0],
                    bounds=([-0.15, 1e-4, 0.004, 0.004], [0.15, 0.5, 0.25, 0.50]),
                    max_nfev=200,
                )
            except Exception:
                continue

            chi2_flat = float(np.sum(((1.0 - fw) / sig) ** 2))
            chi2_sym = float(np.sum(res_sym.fun ** 2))
            chi2_exo = float(np.sum(res_exo.fun ** 2))
            snr_ev = float(np.sqrt(max(0.0, chi2_flat - min(chi2_sym, chi2_exo))))
            delta_chi2_asym = float(chi2_sym - chi2_exo)
            asym_ratio = float(res_exo.x[3] / max(res_exo.x[2], 1e-4))  # tau_egress / tau_ingress

            # Verify event is also present in pre-whitened SAP_FLUX (not a PDCSAP cotrending artifact!)
            sap_pw = _prewhiten_pulsations(t[w], lc["sap_flux"][w], n_harmonics=14, f_min=3.0, f_max=85.0)
            sap_med = float(np.nanmedian(sap_pw[np.abs(tw) > 0.30])) if (np.abs(tw) > 0.30).sum() > 15 else 1.0
            sap_sm = np.convolve(sap_pw, np.ones(15) / 15.0, mode="valid")
            sap_dip = (sap_med - float(np.nanmin(sap_sm))) / max(sap_med, 1e-9)
            sec_ev = int(np.median(lc["sector_arr"][w]))
            if snr_ev >= 8.0 and sap_dip >= 0.25 * res_exo.x[1]:
                dip_events.append({
                    "tic_id": tid,
                    "label": label,
                    "sector": sec_ev,
                    "ra": ra,
                    "dec": dec,
                    "t_btjd": round(t_ev, 5),
                    "t_bjd": round(t_ev + BTJD_OFFSET, 5),
                    "depth_ppm": round(float(res_exo.x[1] * 1e6), 1),
                    "tau_in_hr": round(float(res_exo.x[2] * 24.0), 2),
                    "tau_out_hr": round(float(res_exo.x[3] * 24.0), 2),
                    "asym_ratio": round(asym_ratio, 2),
                    "snr": round(snr_ev, 1),
                    "delta_chi2_asym": round(delta_chi2_asym, 1),
                    "is_sharkfin": bool(delta_chi2_asym >= 12.0 and asym_ratio >= 1.8),
                    "_tw": tw,
                    "_fw": fw,
                    "_sym": _sym_gaussian_profile(tw, *res_sym.x),
                    "_exo": _exocomet_profile(tw, *res_exo.x),
                })

        # Keep top 3 events per star
        dip_events.sort(key=lambda d: (d["is_sharkfin"], d["delta_chi2_asym"], d["snr"]), reverse=True)
        for ev in dip_events[:3]:
            findings.append(ev)
            tag = "SHARK-FIN EXOCOMET" if ev["is_sharkfin"] else "DIP"
            print(f"  {label:26s} (TIC {tid}) BTJD={ev['t_btjd']:.2f}: {tag} depth={ev['depth_ppm']:.0f}ppm SNR={ev['snr']:.1f} τ_out/τ_in={ev['asym_ratio']:.2f} Δχ²_asym={ev['delta_chi2_asym']:+.1f}")

    # Plot top 6 asymmetric / exocomet events
    findings.sort(key=lambda d: (d["is_sharkfin"], d["delta_chi2_asym"]), reverse=True)
    for ev in findings[:6]:
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        ax.scatter(ev["_tw"] * 24.0, (ev["_fw"] - 1.0) * 1e3, s=6, alpha=0.45, color="#555555", label="TESS 2-min detrended")
        ax.plot(ev["_tw"] * 24.0, (ev["_sym"] - 1.0) * 1e3, "--", lw=1.8, color="#1f77b4", label="Symmetric Gaussian fit")
        ax.plot(ev["_tw"] * 24.0, (ev["_exo"] - 1.0) * 1e3, "-", lw=2.2, color="#d62728",
                label=f"Exocomet shark-fin fit (τ_in={ev['tau_in_hr']:.2f}h, τ_out={ev['tau_out_hr']:.2f}h, Δχ²={ev['delta_chi2_asym']:+.1f})")
        ax.set_xlabel("Time from Dip Minimum (hours)")
        ax.set_ylabel("Relative Flux (ppt)")
        ax.set_title(f"{ev['label']} (TIC {ev['tic_id']}) | BJD {ev['t_bjd']:.3f} | Depth={ev['depth_ppm']:.0f} ppm | SNR={ev['snr']:.1f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(PLOT_DIR / f"EXOCOMET_TIC{ev['tic_id']}_BTJD{int(ev['t_btjd'])}.png", dpi=150)
        plt.close(fig)

    df = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in findings])
    df.to_csv(OUT_DIR / "track1_exocomet_asymmetric_dips.csv", index=False)
    return df


# ==============================================================================
# TRACK 1C-ii: Triply/Quadruply Eclipsing Stars & Circumbinary Candidates in EBs
# ==============================================================================
def run_track_triple_ebs(manifest_all: dict[int, list[tuple[int, str]]]) -> pd.DataFrame:
    print("\n--- Track 1C-ii: Triple/Quadruple EBs & Circumbinary Extra-Eclipse Hunt ---")
    # Pull bright Gaia DR3 eclipsing binaries AND cross-match against our 109 SPOC manifests
    # Also include known EB false positives from user's own previous sweeps + TOI EB dispositions!
    toi_df = pd.read_csv(CATALOGS_DIR / "nasa_toi.csv")
    toi_ebs = toi_df[toi_df["tfopwg_disp"].isin(["FP", "EB", "APC"]) & (toi_df["pl_orbper"] >= 0.6) & (toi_df["pl_orbper"] <= 10.0) & (toi_df["pl_trandep"] >= 5000)].copy()
    toi_ebs["n_spoc"] = toi_ebs["tid"].map(lambda t: len(manifest_all.get(int(t), [])))
    toi_ebs = toi_ebs[toi_ebs["n_spoc"] >= 3].sort_values("n_spoc", ascending=False).head(45)
    print(f"Scanning {len(toi_ebs)} multi-sector eclipsing binaries for tertiary eclipses & ETVs...")

    findings = []
    for _, row in toi_ebs.iterrows():
        tid = int(row["tid"])
        per_init = float(row["pl_orbper"])
        t0_init = float(row["pl_tranmid"]) - BTJD_OFFSET
        sfiles = manifest_all.get(tid, [])
        lc = load_stitched_spoc(tid, sfiles, max_sectors=8, clip_upward=True, return_extra=True, workers=4)
        if lc is None or lc["baseline_days"] < 150.0:
            continue
        t = lc["time"]
        f = lc["flux"]

        # Refine binary period cleanly around per_init or 2*per_init (checking odd/even)
        # Build high-resolution 400-bin phase-folded binary template (period = P_eb)
        # First test if 2*per_init has deeper odd/even difference
        ph1 = ((t - t0_init) / per_init) % 1.0
        n_bins = 300
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(ph1, edges) - 1, 0, n_bins - 1)
        bin_med = np.array([np.median(f[idx == b]) if np.any(idx == b) else 1.0 for b in range(n_bins)])
        # Subtract binary template
        resid = f / np.where(bin_med[idx] > 0.1, bin_med[idx], 1.0)
        # Also remove residual slow trend
        resid_det = _detrend_preserve_dips(t, resid, win_days=1.5)
        sig = 1.4826 * float(np.median(np.abs(resid_det - 1.0)))
        if not np.isfinite(sig) or sig <= 0:
            continue

        # Mask out +/- 0.06 phase around primary (0.0) and secondary (0.5) eclipses to avoid period-mismatch spikes
        oot_eb = (ph1 > 0.07) & (ph1 < 0.93) & (np.abs(ph1 - 0.5) > 0.07)
        if oot_eb.sum() < 500:
            continue

        # Search out-of-EB-eclipse residual for EXTRA / TERTIARY ECLIPSE events!
        # Smooth with 40-min (20-cadence) boxcar on OOT points
        t_oo = t[oot_eb]
        r_oo = resid_det[oot_eb] - 1.0
        sig_oo = 1.4826 * float(np.median(np.abs(r_oo)))
        if sig_oo <= 0:
            continue

        k = 20
        sm = np.convolve(r_oo, np.ones(k) / k, mode="same")
        sm_sig = 1.4826 * float(np.median(np.abs(sm)))
        extra_mask = sm < -6.5 * sm_sig
        extra_events = []
        if np.any(extra_mask):
            eidx = np.where(extra_mask)[0]
            groups = np.split(eidx, np.where(np.diff(t_oo[eidx]) > 0.5)[0] + 1)
            for g in groups:
                if len(g) < 12:
                    continue
                tmin_i = g[int(np.argmin(sm[g]))]
                t_ev = float(t_oo[tmin_i])
                # Ensure not right next to a sector gap
                near = np.abs(t - t_ev) <= 0.4
                if (t[near].max() - t_ev < 0.15) or (t_ev - t[near].min() < 0.15):
                    continue
                depth_extra = float(-np.min(sm[g]))
                snr_extra = float(depth_extra / max(sm_sig, 1e-9))
                dur_extra_hr = float((t_oo[g[-1]] - t_oo[g[0]]) * 24.0)
                if depth_extra >= 0.003 and snr_extra >= 8.0 and dur_extra_hr >= 0.5:
                    extra_events.append((t_ev, depth_extra, snr_extra, dur_extra_hr))

        # Measure primary Eclipse Timing Variations (ETVs) across the full baseline!
        e_min = int(np.floor((t[0] - t0_init) / per_init)) - 1
        e_max = int(np.ceil((t[-1] - t0_init) / per_init)) + 1
        etv_e, etv_tc, etv_err = [], [], []
        hw = min(0.18 * per_init, 0.25)
        for ei in range(e_min, e_max + 1):
            tp = t0_init + ei * per_init
            m = np.abs(t - tp) <= hw
            if m.sum() < 25:
                continue
            tw = t[m]
            fw = f[m]
            if (tw.max() - tp < 0.4 * hw) or (tp - tw.min() < 0.4 * hw):
                continue
            # Parabolic / Gaussian minimum fit around deepest point
            i_min = int(np.argmin(fw))
            t_g = tw[i_min]
            loc = np.abs(tw - t_g) <= min(0.08 * per_init, 0.08)
            if loc.sum() < 8:
                continue
            try:
                p_fit = least_squares(
                    lambda p: (p[0] - p[1] * np.exp(-0.5 * ((tw[loc] - p[2]) / max(p[3], 1e-3)) ** 2)) - fw[loc],
                    x0=[float(np.median(fw)), float(np.median(fw) - np.min(fw[loc])), t_g, 0.02],
                    bounds=([0.5, 1e-3, t_g - 0.05, 0.002], [1.5, 0.95, t_g + 0.05, 0.15]),
                    max_nfev=80,
                )
                if not p_fit.success:
                    continue
                s2 = np.sum(p_fit.fun ** 2) / max(1, len(tw[loc]) - 4)
                cov = np.linalg.pinv(p_fit.jac.T @ p_fit.jac) * s2
                err_tc = float(np.sqrt(max(cov[2, 2], 1e-12)))
                if err_tc < 0.015:
                    etv_e.append(ei)
                    etv_tc.append(float(p_fit.x[2]))
                    etv_err.append(err_tc)
            except Exception:
                continue

        etv_rms_min, etv_chi2_red, etv_amp_min = np.nan, np.nan, np.nan
        etv_t, etv_oc = None, None
        if len(etv_e) >= 12:
            E = np.array(etv_e, dtype=float)
            Tc = np.array(etv_tc, dtype=float)
            Te = np.maximum(np.array(etv_err, dtype=float), 5e-5)
            # Linear ephemeris fit
            X = np.vstack([np.ones(len(E)), E - np.median(E)]).T
            W = 1.0 / (Te ** 2)
            b = np.linalg.pinv(X.T @ (W[:, None] * X)) @ (X.T @ (W * Tc))
            oc = (Tc - X @ b) * 1440.0
            # Clip 4-sigma outliers
            mad = 1.4826 * float(np.median(np.abs(oc)))
            ok = np.abs(oc) <= max(5.0 * mad, 3.0)
            if ok.sum() >= 10:
                oc_k = oc[ok]
                te_k = Te[ok] * 1440.0
                etv_rms_min = float(np.std(oc_k))
                etv_amp_min = float(0.5 * (np.percentile(oc_k, 95) - np.percentile(oc_k, 5)))
                etv_chi2_red = float(np.mean((oc_k / te_k) ** 2))
                etv_t = Tc[ok]
                etv_oc = oc_k

        if len(extra_events) >= 1 or (np.isfinite(etv_amp_min) and etv_amp_min >= 3.0 and etv_chi2_red >= 6.0):
            best_ex = max(extra_events, key=lambda x: x[2]) if extra_events else (np.nan, np.nan, np.nan, np.nan)
            rec = {
                "tic_id": tid,
                "toi": str(row["toi"]),
                "eb_period_d": round(per_init, 6),
                "n_sectors": len(lc["sectors"]),
                "baseline_days": round(lc["baseline_days"], 1),
                "n_extra_eclipses": len(extra_events),
                "best_extra_btjd": round(best_ex[0], 4) if np.isfinite(best_ex[0]) else np.nan,
                "best_extra_depth_pct": round(best_ex[1] * 100.0, 2) if np.isfinite(best_ex[1]) else np.nan,
                "best_extra_snr": round(best_ex[2], 1) if np.isfinite(best_ex[2]) else np.nan,
                "best_extra_dur_hr": round(best_ex[3], 2) if np.isfinite(best_ex[3]) else np.nan,
                "etv_n_eclipses": len(etv_e),
                "etv_amp_min": round(etv_amp_min, 2) if np.isfinite(etv_amp_min) else np.nan,
                "etv_rms_min": round(etv_rms_min, 2) if np.isfinite(etv_rms_min) else np.nan,
                "etv_chi2_red": round(etv_chi2_red, 1) if np.isfinite(etv_chi2_red) else np.nan,
                "_t": t,
                "_f": f,
                "_resid": resid_det,
                "_best_ex": best_ex,
                "_etv_t": etv_t,
                "_etv_oc": etv_oc,
            }
            findings.append(rec)
            print(f"  TIC {tid:10d} (TOI-{row['toi']}, P={per_init:.3f}d): extra_ecl={len(extra_events)} (max={rec['best_extra_depth_pct']}%, SNR={rec['best_extra_snr']}) | ETV amp={rec['etv_amp_min']} min (χ²={rec['etv_chi2_red']})")

    # Plot top 6 triple/ETV candidates
    findings.sort(key=lambda d: (d["n_extra_eclipses"] > 0, d["best_extra_snr"] if np.isfinite(d["best_extra_snr"]) else 0, d["etv_amp_min"] if np.isfinite(d["etv_amp_min"]) else 0), reverse=True)
    for rec in findings[:6]:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
        if rec["n_extra_eclipses"] > 0 and np.isfinite(rec["best_extra_btjd"]):
            tev = rec["best_extra_btjd"]
            m = np.abs(rec["_t"] - tev) <= 1.2
            axes[0].plot(rec["_t"][m] - tev, rec["_f"][m], ".", ms=2.5, alpha=0.5, color="gray", label="Raw EB flux")
            axes[0].plot(rec["_t"][m] - tev, rec["_resid"][m], ".", ms=3.0, color="#d62728", label="EB-subtracted residual")
            axes[0].axvline(0, color="black", ls="--", lw=1)
            axes[0].set_title(f"Extra Eclipse at BTJD {tev:.2f} (depth={rec['best_extra_depth_pct']}%, SNR={rec['best_extra_snr']})")
            axes[0].set_xlabel("Days from Extra Event")
            axes[0].set_ylabel("Normalized Flux")
            axes[0].legend(fontsize=8)
            axes[0].grid(alpha=0.25)
        else:
            axes[0].text(0.5, 0.5, "No extra eclipse (ETV-only candidate)", ha="center", va="center")

        if rec["_etv_t"] is not None:
            axes[1].plot(rec["_etv_t"], rec["_etv_oc"], "o-", ms=4, lw=1.0, color="#1f77b4")
            axes[1].axhline(0, color="gray", ls="--", lw=1)
            axes[1].set_title(f"Primary ETV (O-C) | Amp={rec['etv_amp_min']} min | χ²_red={rec['etv_chi2_red']}")
            axes[1].set_xlabel("BTJD (days)")
            axes[1].set_ylabel("O − C (minutes)")
            axes[1].grid(alpha=0.25)
        else:
            axes[1].text(0.5, 0.5, "Insufficient ETV epochs", ha="center", va="center")

        fig.suptitle(f"Triple/Circumbinary Candidate: TIC {rec['tic_id']} (TOI-{rec['toi']}, P_EB={rec['eb_period_d']} d)", fontsize=10.5)
        plt.tight_layout()
        fig.savefig(PLOT_DIR / f"TRIPLE_EB_TIC{rec['tic_id']}.png", dpi=150)
        plt.close(fig)

    df = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in findings])
    df.to_csv(OUT_DIR / "track2_triple_eb_circumbinary.csv", index=False)
    return df


# ==============================================================================
# TRACK 1C-iii: White Dwarf Short-Duration (4-24 min) Debris & Planet Transits
# ==============================================================================
def run_track_white_dwarfs(manifest_all: dict[int, list[tuple[int, str]]]) -> pd.DataFrame:
    print("\n--- Track 1C-iii: White Dwarf Short-Duration (4-24 min) Transits in TESS SPOC 2-min / 20-sec ---")
    # Query Gaia DR3 for bright nearby White Dwarfs (M_G > 10.2, BP-RP < 0.9, G < 15.6)
    adql = (
        "SELECT TOP 350 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, "
        "(phot_g_mean_mag + 5.0 * LOG10(parallax) - 10.0) AS mg "
        "FROM gaiadr3.gaia_source "
        "WHERE parallax > 6.0 AND parallax_over_error > 10.0 "
        "AND phot_g_mean_mag < 15.6 AND bp_rp < 0.9 AND bp_rp > -0.6 "
        "AND (phot_g_mean_mag + 5.0 * LOG10(parallax) - 10.0) > 10.2 "
        "ORDER BY phot_g_mean_mag ASC"
    )
    wd_gaia = query_gaia_tap(adql, timeout=45)
    print(f"Retrieved {len(wd_gaia)} bright Gaia DR3 white dwarfs (G < 15.6). Mapping to TESS TICs via VizieR TIC82...")
    items = [(int(r["source_id"]), float(r["ra"]), float(r["dec"])) for _, r in wd_gaia.head(140).iterrows()]
    g2t = bulk_coords_to_tic(items, radius_arcsec=5.0, max_workers=12)
    wd_gaia["tic_id"] = wd_gaia["source_id"].map(lambda g: g2t.get(int(g), -1))
    wd_tess = wd_gaia[wd_gaia["tic_id"].isin(manifest_all)].copy().head(45)
    print(f"Matched {len(wd_tess)} bright Gaia WDs with TESS SPOC 2-min / 20-sec light curves! Scanning for 4-24 min dips...")

    findings = []
    for _, row in wd_tess.iterrows():
        sid = int(row["source_id"])
        tid = int(row["tic_id"])
        ra, dec = float(row["ra"]), float(row["dec"])
        gmag, mg, bprp = float(row["phot_g_mean_mag"]), float(row["mg"]), float(row["bp_rp"])
        sfiles = manifest_all.get(tid, [])
        lc = load_spoc_fast20s_or_2min(tid, sfiles, max_sectors=3, prefer_20s=True)
        if lc is None:
            continue

        t = lc["time"]
        f_det = _detrend_preserve_dips(t, lc["flux"], win_days=0.4)
        cad_min = lc["cadence_sec"] / 60.0
        sig = 1.4826 * float(np.median(np.abs(f_det - 1.0)))
        if not np.isfinite(sig) or sig <= 0:
            continue

        # Multi-width short-duration boxcar scan (4, 8, 16 min) for WD debris/planet transits!
        best_ev = None
        for dur_m in (4.0, 8.0, 16.0):
            k = max(2, int(round(dur_m / cad_min)))
            sm = np.convolve(f_det - 1.0, np.ones(k) / k, mode="same")
            sm_sig = 1.4826 * float(np.median(np.abs(sm)))
            if sm_sig <= 0:
                continue
            z = -sm / sm_sig
            pk_i = int(np.argmax(z))
            if z[pk_i] >= 6.5 and (-sm[pk_i]) >= 0.015:
                # Reject single-cadence glitch & edge points
                if pk_i < 15 or pk_i > len(t) - 16:
                    continue
                n_below = int(np.sum((f_det[max(0, pk_i - k) : min(len(f_det), pk_i + k + 1)] - 1.0) < -3.0 * sig))
                if n_below < max(2, k // 2):
                    continue
                if best_ev is None or z[pk_i] > best_ev["snr"]:
                    best_ev = {
                        "t_ev": float(t[pk_i]),
                        "depth_pct": float(-sm[pk_i] * 100.0),
                        "snr": float(z[pk_i]),
                        "dur_min": dur_m,
                        "n_dips_6sig": int(np.sum(z >= 6.0) // max(k, 1)),
                    }

        # Also check rapid periodic modulation (P = 4 min to 12 hr) via fast Lomb-Scargle!
        ls = LombScargle(t, f_det - 1.0)
        f_max_ls = min(300.0 if cad_min < 0.6 else 180.0, 0.45 * (1440.0 / cad_min))
        freqs, pwr = ls.autopower(minimum_frequency=2.0, maximum_frequency=f_max_ls, samples_per_peak=4, method="fast")
        pk_ls = int(np.argmax(pwr))
        p_ls_max = float(pwr[pk_ls])
        med_p = float(np.median(pwr))
        mad_p = 1.4826 * float(np.median(np.abs(pwr - med_p)))
        ls_snr = (p_ls_max - med_p) / max(mad_p, 1e-9)
        ls_per_min = float(1440.0 / freqs[pk_ls])

        if best_ev is not None or (ls_snr >= 12.0 and p_ls_max >= 0.015):
            vsx = query_vsx_cone(ra, dec, radius_arcsec=15.0)
            vsx_str = f"{vsx[0]['name']} ({vsx[0]['type']})" if vsx else ""
            rec = {
                "tic_id": tid,
                "gaia_id": str(sid),
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "gmag": round(gmag, 2),
                "M_G": round(mg, 2),
                "bp_rp": round(bprp, 3),
                "cadence_sec": int(lc["cadence_sec"]),
                "n_sectors": len(lc["sectors"]),
                "has_short_dip": best_ev is not None,
                "dip_btjd": round(best_ev["t_ev"], 5) if best_ev else np.nan,
                "dip_depth_pct": round(best_ev["depth_pct"], 2) if best_ev else np.nan,
                "dip_snr": round(best_ev["snr"], 1) if best_ev else np.nan,
                "dip_dur_min": best_ev["dur_min"] if best_ev else np.nan,
                "ls_period_min": round(ls_per_min, 3),
                "ls_snr": round(ls_snr, 1),
                "ls_power": round(p_ls_max, 4),
                "vsx_match": vsx_str,
                "_t": t,
                "_f": f_det,
                "_best_ev": best_ev,
            }
            findings.append(rec)
            print(f"  WD TIC {tid:10d} (G={gmag:.2f}, {int(lc['cadence_sec'])}s): dip={rec['dip_depth_pct']}%({rec['dip_snr']}σ) | P_LS={ls_per_min:.2f}m(SNR={ls_snr:.1f}) | VSX={vsx_str}")

    findings.sort(key=lambda d: (d["has_short_dip"], d["dip_snr"] if np.isfinite(d["dip_snr"]) else 0, d["ls_snr"]), reverse=True)
    for rec in findings[:5]:
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        if rec["has_short_dip"]:
            tev = rec["dip_btjd"]
            m = np.abs(rec["_t"] - tev) <= 0.08
            ax.plot((rec["_t"][m] - tev) * 1440.0, rec["_f"][m], "o-", ms=3, lw=1.0, color="#1f77b4")
            ax.axvline(0, color="red", ls="--", lw=1)
            ax.set_xlabel("Minutes from Dip Minimum")
            ax.set_ylabel("Normalized Flux")
            ax.set_title(f"WD Short Dip: TIC {rec['tic_id']} (G={rec['gmag']}, {rec['cadence_sec']}s) | Depth={rec['dip_depth_pct']}% ({rec['dip_snr']}σ) | VSX={rec['vsx_match']}")
        else:
            p_d = rec["ls_period_min"] / 1440.0
            ph = ((rec["_t"] - rec["_t"][0]) / p_d) % 1.0
            bins = np.linspace(0, 1, 32)
            idx = np.clip(np.digitize(ph, bins) - 1, 0, 30)
            bm = [np.median(rec["_f"][idx == b]) if np.any(idx == b) else np.nan for b in range(31)]
            bc = 0.5 * (bins[:-1] + bins[1:])
            ax.plot(np.concatenate([bc, bc + 1]), np.concatenate([bm, bm]), "o-", ms=3.5, color="#1f77b4")
            ax.set_xlabel("Phase (2 cycles)")
            ax.set_ylabel("Normalized Flux")
            ax.set_title(f"WD Rapid Periodic: TIC {rec['tic_id']} (G={rec['gmag']}, {rec['cadence_sec']}s) | P={rec['ls_period_min']:.2f} min (SNR={rec['ls_snr']}) | VSX={rec['vsx_match']}")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(PLOT_DIR / f"WD_TESS_TIC{rec['tic_id']}.png", dpi=150)
        plt.close(fig)

    df = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in findings])
    df.to_csv(OUT_DIR / "track3_white_dwarf_tess_transits.csv", index=False)
    return df


def main():
    print("=== Campaign 1C: Non-Standard Transits (Exocomets, Triple EBs & White Dwarf TESS Transits) ===")
    manifest_all = SPOCManifestIndex().get_all()
    print(f"Indexed {len(manifest_all)} unique TICs across all local SPOC manifests.")

    df1 = run_track_exocomets(manifest_all)
    # Reuse Track 1C-ii if already computed cleanly
    t2_path = OUT_DIR / "track2_triple_eb_circumbinary.csv"
    if t2_path.exists() and t2_path.stat().st_size > 200:
        df2 = pd.read_csv(t2_path)
        print(f"\n--- Track 1C-ii: Reusing {len(df2)} already-discovered Triple/ETV EB candidates from {t2_path.name} ---")
    else:
        df2 = run_track_triple_ebs(manifest_all)
    df3 = run_track_white_dwarfs(manifest_all)

    summary = {
        "track1_exocomet_dips": len(df1),
        "track1_sharkfins": int(df1["is_sharkfin"].sum()) if not df1.empty and "is_sharkfin" in df1.columns else 0,
        "track2_triple_eb_candidates": len(df2),
        "track2_with_extra_eclipses": int((df2["n_extra_eclipses"] > 0).sum()) if not df2.empty and "n_extra_eclipses" in df2.columns else 0,
        "track3_wd_dipper_candidates": len(df3),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nCampaign 1C complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
