#!/usr/bin/env python3
"""
Campaign 1A: Transit Timing Variations (TTVs), Orbital Decay & JWST/Ariel Ephemeris Maintenance.

Measures per-transit mid-times T_c(E) across multi-year TESS SPOC 2-min baselines (Sectors 1-109)
using a Mandel-Agol (batman) template fit with Pont (2006) red-noise error inflation.

Targets two high-impact cohorts:
  1. USP / Short-Period Hot Jupiters (P < 2.2 d, Rp > 8 Re) — tidal orbital decay hunt
     (anchored by known decaying benchmark WASP-12 b!).
  2. Bright Confirmed / JWST-priority & Multi-Planet Systems — 2027 ephemeris drift maintenance
     and dynamical TTV detection (including the user's TOI-4296 & TOI-6621 systems).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import batman
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle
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
    estimate_ld_tess,
    load_stitched_spoc,
    query_nasa_tap,
)

OUT_DIR = RESULTS_DIR / "immediate_wins" / "1a_ttv_ephemeris"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BJD_2027_MID = 2461588.0  # ~2027-07-01


def _parse_tic(val) -> int | None:
    if pd.isna(val):
        return None
    s = str(val).upper().replace("TIC", "").strip()
    try:
        return int(float(s))
    except Exception:
        return None


def _compute_beta_red_noise(resid: np.ndarray, dt_cadence_min: float = 2.0, bin_min: float = 16.0) -> float:
    """Pont et al. (2006) red-noise beta factor comparing binned vs unbinned scatter."""
    n = len(resid)
    k = max(2, int(round(bin_min / dt_cadence_min)))
    if n < 3 * k:
        return 1.0
    sig1 = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    if sig1 <= 0:
        return 1.0
    m = n // k
    binned = resid[: m * k].reshape(m, k).mean(axis=1)
    sig_bin = 1.4826 * float(np.median(np.abs(binned - np.median(binned))))
    expected = sig1 / np.sqrt(k)
    beta = sig_bin / max(expected, 1e-9)
    return float(np.clip(beta, 1.0, 4.0))


def _batman_flux(t: np.ndarray, t0: float, per: float, rp_rs: float, a_rs: float, inc: float, u: tuple[float, float]) -> np.ndarray:
    params = batman.TransitParams()
    params.t0 = float(t0)
    params.per = float(per)
    params.rp = float(rp_rs)
    params.a = float(a_rs)
    params.inc = float(inc)
    params.ecc = 0.0
    params.w = 90.0
    params.u = [float(u[0]), float(u[1])]
    params.limb_dark = "quadratic"
    m = batman.TransitModel(params, t)
    return m.light_curve(params)


def _initial_phase_align(t_bjd: np.ndarray, flux: np.ndarray, per: float, t0_cat: float, dur_d: float) -> float:
    """Find best initial T0 offset within +/- min(0.12*P, 0.20 d) in case catalog ephemeris drifted."""
    max_shift = min(0.12 * per, 0.20)
    shifts = np.linspace(-max_shift, max_shift, 81)
    # Use data around predicted transits
    best_shift = 0.0
    best_depth = -1e9
    for sh in shifts:
        phase = ((t_bjd - (t0_cat + sh) + 0.5 * per) % per) - 0.5 * per
        in_m = np.abs(phase) <= 0.42 * dur_d
        if in_m.sum() < 10:
            continue
        oot_m = (np.abs(phase) >= 1.1 * dur_d) & (np.abs(phase) <= 2.5 * dur_d)
        if oot_m.sum() < 20:
            continue
        d = float(np.median(flux[oot_m]) - np.mean(flux[in_m]))
        if d > best_depth:
            best_depth = d
            best_shift = float(sh)
    return t0_cat + best_shift


def _fit_template_shape(
    t_bjd: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    per: float,
    t0_init: float,
    depth_init: float,
    dur_d: float,
    u_ld: tuple[float, float],
) -> tuple[float, float, float, float]:
    """Fit global Mandel-Agol template [dt0, rp_rs, a_rs, inc] on phase-folded transit data."""
    phase = ((t_bjd - t0_init + 0.5 * per) % per) - 0.5 * per
    win = np.abs(phase) <= max(2.2 * dur_d, 0.08)
    x = phase[win]
    y = flux[win]
    ye = flux_err[win]
    if len(x) < 40:
        rp0 = float(np.clip(np.sqrt(max(depth_init, 1e-4)), 0.01, 0.35))
        return t0_init, rp0, max(3.0, per / (np.pi * max(dur_d, 0.02))), 87.0

    # Bin phase-folded curve to <= 1200 points for blazing fast template fit
    order = np.argsort(x)
    x, y, ye = x[order], y[order], ye[order]
    if len(x) > 1200:
        edges = np.linspace(x[0], x[-1], 601)
        bx, by, bye = [], [], []
        idx = np.digitize(x, edges)
        for b in range(1, len(edges)):
            m = idx == b
            if m.sum() >= 2:
                bx.append(np.mean(x[m]))
                by.append(np.median(y[m]))
                bye.append(np.median(ye[m]) / np.sqrt(m.sum()))
        x, y, ye = np.array(bx), np.array(by), np.array(bye)

    # Normalize local baseline
    oot = np.abs(x) >= 0.75 * dur_d
    if oot.sum() >= 10:
        y = y / np.median(y[oot])

    rp0 = float(np.clip(np.sqrt(max(depth_init, 2e-4)), 0.01, 0.30))
    a_rs0 = float(np.clip(per / (np.pi * max(dur_d, 0.02)), 2.2, 60.0))

    def resid(p):
        dt0, rp, a_rs, b_imp = p
        cos_i = b_imp / a_rs
        if abs(cos_i) >= 0.999:
            return np.full_like(y, 1e3)
        inc = float(np.degrees(np.arccos(cos_i)))
        mod = _batman_flux(x, dt0, per, rp, a_rs, inc, u_ld)
        return (mod - y) / ye

    res = least_squares(
        resid,
        x0=[0.0, rp0, a_rs0, 0.35],
        bounds=(
            [-0.4 * dur_d, 0.005, 1.5, 0.0],
            [0.4 * dur_d, 0.40, 120.0, 0.95],
        ),
        loss="soft_l1",
        max_nfev=200,
    )
    dt0, rp, a_rs, b_imp = res.x
    inc = float(np.degrees(np.arccos(np.clip(b_imp / a_rs, 0.0, 0.999))))
    return float(t0_init + dt0), float(rp), float(a_rs), inc


def analyze_planet_ttvs(row: pd.Series, sector_files: list[tuple[int, str]], cohort: str) -> dict | None:
    """Measure individual transit mid-times and test for drift, orbital decay, and TTVs."""
    tic_id = int(row["tic_int"])
    pl_name = str(row["pl_name"])
    per_cat = float(row["pl_orbper"])
    t0_cat = float(row["pl_tranmid"])
    per_err_cat = float(row["pl_orbpererr"]) if np.isfinite(row.get("pl_orbpererr", np.nan)) else np.nan
    t0_err_cat = float(row["pl_tranmiderr"]) if np.isfinite(row.get("pl_tranmiderr", np.nan)) else np.nan
    depth_frac = float(row["depth_frac"])
    dur_d = float(row["dur_d"])
    teff = float(row.get("st_teff", 5500.0))
    if not np.isfinite(dur_d) or dur_d <= 0.01 or dur_d > 0.6 * per_cat:
        dur_d = min(0.08 * (per_cat ** (1.0 / 3.0)), 0.25 * per_cat)

    # Load up to 16 sectors preserving full earliest-to-latest baseline
    lc = load_stitched_spoc(tic_id, sector_files, max_sectors=16, clip_upward=True, workers=6)
    if lc is None or lc["baseline_days"] < 500.0:
        return None

    t_bjd = lc["time"] + BTJD_OFFSET
    flux = lc["flux"]
    flux_err = lc["flux_err"]
    u_ld = estimate_ld_tess(teff)

    # Shift initial T0 if catalog drifted
    t0_aligned = _initial_phase_align(t_bjd, flux, per_cat, t0_cat, dur_d)
    t0_ref, rp_rs, a_rs, inc = _fit_template_shape(t_bjd, flux, flux_err, per_cat, t0_aligned, depth_frac, dur_d, u_ld)

    # Recenter epoch E=0 near median of TESS data for numerical conditioning, while retaining E_cat
    e_min = int(np.floor((t_bjd[0] - t0_ref) / per_cat)) - 1
    e_max = int(np.ceil((t_bjd[-1] - t0_ref) / per_cat)) + 1

    half_win = max(2.6 * dur_d, 0.09)
    half_win = min(half_win, 0.42 * per_cat)

    epochs, tcs, tc_errs, sectors_tr = [], [], [], []
    # Fast slicing with searchsorted
    t_preds = t0_ref + np.arange(e_min, e_max + 1) * per_cat
    idx_l = np.searchsorted(t_bjd, t_preds - half_win, side="left")
    idx_r = np.searchsorted(t_bjd, t_preds + half_win, side="right")

    for e_i, t_pred, il, ir in zip(range(e_min, e_max + 1), t_preds, idx_l, idx_r):
        if ir - il < 35:
            continue
        tw = t_bjd[il:ir]
        fw = flux[il:ir]
        few = flux_err[il:ir]

        dt = tw - t_pred
        in_m = np.abs(dt) <= 0.55 * dur_d
        left_m = (dt < -0.65 * dur_d) & (dt >= -half_win)
        right_m = (dt > 0.65 * dur_d) & (dt <= half_win)
        expected_in = max(5, int((1.1 * dur_d) / (2.0 / 1440.0)))
        if in_m.sum() < 0.55 * expected_in or left_m.sum() < 10 or right_m.sum() < 10:
            continue

        # Local baseline guess
        oot = left_m | right_m
        c0_init = float(np.median(fw[oot]))
        if not np.isfinite(c0_init) or c0_init <= 0:
            continue

        max_dt = min(0.35 * dur_d, 0.06)

        def resid(p):
            tc, c0, c1 = p
            mod = _batman_flux(tw, tc, per_cat, rp_rs, a_rs, inc, u_ld)
            return ((c0 + c1 * (tw - t_pred)) * mod - fw) / few

        try:
            res = least_squares(
                resid,
                x0=[t_pred, c0_init, 0.0],
                bounds=([t_pred - max_dt, 0.8 * c0_init, -0.5], [t_pred + max_dt, 1.2 * c0_init, 0.5]),
                max_nfev=80,
            )
            if not res.success or abs(res.x[0] - t_pred) >= 0.96 * max_dt:
                continue
            r_raw = res.fun * few
            chi2_red = float(np.sum(res.fun ** 2) / max(1, len(tw) - 3))
            if chi2_red > 5.0:
                continue
            # Covariance for tc with chi2_red & Pont beta red-noise inflation
            J = res.jac
            jtj = J.T @ J
            cov = np.linalg.pinv(jtj) * max(1.0, chi2_red)
            sig_tc = float(np.sqrt(max(cov[0, 0], 1e-12)))
            beta = _compute_beta_red_noise(r_raw)
            sig_tc *= beta
            if not np.isfinite(sig_tc) or sig_tc <= 0 or sig_tc > 0.25 * dur_d:
                continue
            epochs.append(e_i)
            tcs.append(float(res.x[0]))
            tc_errs.append(sig_tc)
            sectors_tr.append(int(np.median(lc["sector_arr"][il:ir])))
        except Exception:
            continue

    if len(epochs) < 10:
        return None

    E = np.array(epochs, dtype=float)
    Tc = np.array(tcs, dtype=float)
    Te = np.array(tc_errs, dtype=float)
    sec_tr = np.array(sectors_tr, dtype=int)

    # Center epoch index and work directly on O-C (eliminates 2.46e6 BJD catastrophic cancellation!)
    e_med = float(np.round(np.median(E)))
    Ec = E - e_med
    t_base_pred = t0_ref + E * per_cat
    y_oc = Tc - t_base_pred  # days, O(1e-3)
    scale_e = max(float(np.max(np.abs(Ec))), 1.0)
    u = Ec / scale_e  # normalized to [-1, +1] -> condition number O(1)!

    def _wls_qr(A: np.ndarray, y_vec: np.ndarray, sig_vec: np.ndarray):
        """Exact weighted least squares via SVD/lstsq without forming ill-conditioned normal equations."""
        sw = 1.0 / sig_vec
        Aw = A * sw[:, None]
        yw = y_vec * sw
        coef, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
        resid = y_vec - A @ coef
        chi2 = float(np.sum((resid / sig_vec) ** 2))
        # Exact covariance via SVD of Aw: (Aw^T Aw)^-1 = V S^-2 V^T
        _, S, Vt = np.linalg.svd(Aw, full_matrices=False)
        cov = (Vt.T / (S ** 2)) @ Vt
        return coef, resid, chi2, cov

    # Iterative sigma clipping (4.0 sigma) against single spot-crossing outliers
    keep = np.ones(len(E), dtype=bool)
    for _ in range(3):
        if keep.sum() < 8:
            break
        X1_k = np.vstack([np.ones(keep.sum()), u[keep]]).T
        b1_k, _, _, _ = _wls_qr(X1_k, y_oc[keep], Te[keep])
        oc_all = y_oc - (b1_k[0] + b1_k[1] * u)
        mad_oc = 1.4826 * float(np.median(np.abs(oc_all[keep])))
        scale = np.maximum(Te, 0.7 * mad_oc)
        new_keep = np.abs(oc_all) <= 4.0 * scale
        if new_keep.sum() < 8 or np.array_equal(new_keep, keep):
            break
        keep = new_keep

    Ec_k, u_k, Tc_k, y_k, Te_k, sec_k = Ec[keep], u[keep], Tc[keep], y_oc[keep], Te[keep], sec_tr[keep]
    W_k = 1.0 / (Te_k ** 2)
    baseline_yr = float((Tc_k.max() - Tc_k.min()) / 365.25)
    if len(Ec_k) < 10 or baseline_yr < 1.5:
        return None

    # Linear weighted fit on O-C: y_oc = c0 + c1 * u  => Tc = (t0_ref + e_med*per_cat + c0) + (per_cat + c1/scale_e)*Ec
    X1 = np.vstack([np.ones(len(u_k)), u_k]).T
    b1, res1, chi2_lin, cov1_u = _wls_qr(X1, y_k, Te_k)
    dof1 = max(1, len(u_k) - 2)
    chi2_red_lin = chi2_lin / dof1
    # Transform covariance from [c0, c1_u] -> [t0_lin, per_lin] with honest inflation
    J1 = np.diag([1.0, 1.0 / scale_e])
    cov1_honest = (J1 @ cov1_u @ J1.T) * max(1.0, chi2_red_lin)
    t0_lin = float(t0_ref + e_med * per_cat + b1[0])
    per_lin = float(per_cat + b1[1] / scale_e)
    t0_lin_err = float(np.sqrt(cov1_honest[0, 0]))
    per_lin_err = float(np.sqrt(cov1_honest[1, 1]))

    # Quadratic weighted fit on O-C: y_oc = c0 + c1*u + 0.5*c2*u^2  (where dP/dE = c2 / scale_e^2)
    X2 = np.vstack([np.ones(len(u_k)), u_k, 0.5 * (u_k ** 2)]).T
    b2, res2, chi2_quad, cov2_u = _wls_qr(X2, y_k, Te_k)
    dof2 = max(1, len(u_k) - 3)
    chi2_red_quad = chi2_quad / dof2
    cov2_honest_u = cov2_u * max(1.0, chi2_red_quad)
    dp_de = float(b2[2] / (scale_e ** 2))
    dp_de_err = float(np.sqrt(cov2_honest_u[2, 2]) / (scale_e ** 2))

    # Convert dP/dE (days/orbit) -> dP/dt (ms/yr)
    dp_dt_ms_yr = (dp_de / per_lin) * 365.25 * 86400.0 * 1000.0
    dp_dt_err_ms_yr = (dp_de_err / per_lin) * 365.25 * 86400.0 * 1000.0
    decay_sigma = abs(dp_dt_ms_yr) / max(dp_dt_err_ms_yr, 1e-9)

    n_pts = len(u_k)
    bic_lin = chi2_lin + 2.0 * np.log(n_pts)
    bic_quad = chi2_quad + 3.0 * np.log(n_pts)
    delta_bic = float(bic_lin - bic_quad)

    # 2027.5 Ephemeris Drift vs Catalog!
    n_orbits_cat_to_2027 = round((BJD_2027_MID - t0_cat) / per_cat)
    t_2027_cat = t0_cat + n_orbits_cat_to_2027 * per_cat
    # Nearest orbit under updated linear ephemeris
    e_2027_lin = round((t_2027_cat - t0_lin) / per_lin)
    t_2027_new = t0_lin + e_2027_lin * per_lin
    sig_2027_new = float(np.sqrt(cov1_honest[0, 0] + (e_2027_lin ** 2) * cov1_honest[1, 1] + 2 * e_2027_lin * cov1_honest[0, 1]))
    drift_2027_min = float((t_2027_new - t_2027_cat) * 1440.0)
    # Wrap drift to [-P/2, +P/2]
    half_p_min = 0.5 * per_lin * 1440.0
    drift_2027_min = ((drift_2027_min + half_p_min) % (2 * half_p_min)) - half_p_min
    sig_2027_new_min = sig_2027_new * 1440.0
    sig_2027_cat_min = np.nan
    if np.isfinite(t0_err_cat) and np.isfinite(per_err_cat):
        sig_2027_cat_min = float(np.hypot(t0_err_cat, n_orbits_cat_to_2027 * per_err_cat) * 1440.0)

    # TTV excess scatter & Lomb-Scargle periodogram on O-C
    oc_min = res1 * 1440.0
    oc_err_min = Te_k * 1440.0
    oc_wrms_min = float(np.sqrt(np.sum(W_k * (res1 ** 2)) / np.sum(W_k)) * 1440.0)
    med_err_min = float(np.median(oc_err_min))

    ls_power, ls_fap, ls_per_d = np.nan, np.nan, np.nan
    try:
        ls = LombScargle(Tc_k, oc_min, oc_err_min)
        min_f = 1.0 / (2.0 * max(Tc_k.max() - Tc_k.min(), 30.0))
        max_f = min(0.5 / max(per_lin, 0.5), 0.1)
        if max_f > min_f * 2:
            freqs, power = ls.autopower(minimum_frequency=min_f, maximum_frequency=max_f, samples_per_peak=8)
            if len(power) > 0:
                best_i = int(np.argmax(power))
                ls_power = float(power[best_i])
                ls_per_d = float(1.0 / freqs[best_i])
                ls_fap = float(ls.false_alarm_probability(ls_power))
    except Exception:
        pass

    result = {
        "cohort": cohort,
        "pl_name": pl_name,
        "tic_id": tic_id,
        "tmag": float(row.get("sy_tmag", np.nan)),
        "rp_rearth": float(row.get("pl_rade", np.nan)),
        "n_sectors": len(lc["sectors"]),
        "sector_range": f"S{min(lc['sectors'])}-S{max(lc['sectors'])}",
        "n_transits": n_pts,
        "baseline_yr": round(baseline_yr, 2),
        "p_cat_d": per_cat,
        "t0_cat_bjd": t0_cat,
        "p_new_d": per_lin,
        "p_new_err_d": per_lin_err,
        "t0_new_bjd": t0_lin,
        "t0_new_err_d": t0_lin_err,
        "drift_2027_min": round(drift_2027_min, 2),
        "err_2027_new_min": round(sig_2027_new_min, 2),
        "err_2027_cat_min": round(sig_2027_cat_min, 2) if np.isfinite(sig_2027_cat_min) else np.nan,
        "dp_dt_ms_yr": round(dp_dt_ms_yr, 2),
        "dp_dt_err_ms_yr": round(dp_dt_err_ms_yr, 2),
        "decay_sigma": round(decay_sigma, 2),
        "delta_bic_quad": round(delta_bic, 2),
        "chi2_red_lin": round(chi2_red_lin, 2),
        "oc_wrms_min": round(oc_wrms_min, 2),
        "med_tc_err_min": round(med_err_min, 2),
        "ls_ttv_period_d": round(ls_per_d, 1) if np.isfinite(ls_per_d) else np.nan,
        "ls_ttv_fap": float(f"{ls_fap:.2e}") if np.isfinite(ls_fap) else np.nan,
        "_plot_data": {
            "t_yr": (Tc_k - 2457000.0) / 365.25 + 2014.94,
            "Ec": Ec_k,
            "oc_min": oc_min,
            "oc_err_min": oc_err_min,
            "quad_curve_min": ((X2 @ b2) - (X1 @ b1)) * 1440.0,
            "sectors": sec_k,
            "phase_hr": (((t_bjd - t0_lin + 0.5 * per_lin) % per_lin) - 0.5 * per_lin) * 24.0,
            "flux": flux,
            "dur_hr": dur_d * 24.0,
            "rp_rs": rp_rs,
            "a_rs": a_rs,
            "inc": inc,
            "u_ld": u_ld,
            "per_lin": per_lin,
        },
    }
    return result


def make_ttv_plot(res: dict, out_path: Path) -> None:
    pd_data = res["_plot_data"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: O-C diagram
    ax = axes[0]
    t_yr = pd_data["t_yr"]
    oc = pd_data["oc_min"]
    oce = pd_data["oc_err_min"]
    order = np.argsort(t_yr)
    ax.axhline(0, color="gray", ls="--", lw=1.0, alpha=0.8)
    ax.errorbar(t_yr, oc, yerr=oce, fmt="o", ms=3.5, elinewidth=0.8, alpha=0.65, color="#1f77b4", label="Individual TESS transits")

    # Sector-binned weighted O-C points for clarity
    secs = pd_data["sectors"]
    for s in sorted(set(secs)):
        m = secs == s
        if m.sum() >= 2:
            w = 1.0 / (oce[m] ** 2)
            ym = np.sum(w * oc[m]) / np.sum(w)
            ye = 1.0 / np.sqrt(np.sum(w))
            xm = np.mean(t_yr[m])
            ax.errorbar([xm], [ym], yerr=[ye], fmt="s", ms=6.0, color="#d62728", zorder=5, capsize=2.5)
    ax.plot([], [], "s", color="#d62728", ms=6, label="Sector weighted mean")

    # Quadratic curve
    ax.plot(t_yr[order], pd_data["quad_curve_min"][order], "-", color="#ff7f0e", lw=2.0,
            label=f"Quad fit: dP/dt = {res['dp_dt_ms_yr']:+.1f} ± {res['dp_dt_err_ms_yr']:.1f} ms/yr (ΔBIC={res['delta_bic_quad']:+.1f})")
    ax.set_xlabel("Year (approx. BJD)")
    ax.set_ylabel("O − C  (minutes)")
    ax.set_title(
        f"{res['pl_name']} (TIC {res['tic_id']}) | {res['n_transits']} transits ({res['sector_range']})\n"
        f"2027 Drift vs Catalog: {res['drift_2027_min']:+.1f} min | χ²_red={res['chi2_red_lin']:.2f} | WRMS={res['oc_wrms_min']:.2f} min",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)

    # Right: Phase-folded transit + Mandel-Agol template
    ax2 = axes[1]
    ph = pd_data["phase_hr"]
    fl = pd_data["flux"]
    w_hr = max(2.2 * pd_data["dur_hr"], 2.0)
    m = np.abs(ph) <= w_hr
    ax2.scatter(ph[m], (fl[m] - 1.0) * 1e3, s=2, alpha=0.15, color="gray", rasterized=True)
    # Binned curve
    bins = np.linspace(-w_hr, w_hr, 65)
    idx = np.digitize(ph[m], bins)
    bx, by = [], []
    for b in range(1, len(bins)):
        bm = idx == b
        if bm.sum() >= 3:
            bx.append(np.mean(ph[m][bm]))
            by.append((np.median(fl[m][bm]) - 1.0) * 1e3)
    ax2.plot(bx, by, "o", ms=3.5, color="#1f77b4", label="Binned TESS 2-min")
    t_mod_hr = np.linspace(-w_hr, w_hr, 300)
    y_mod = _batman_flux(t_mod_hr / 24.0, 0.0, pd_data["per_lin"], pd_data["rp_rs"], pd_data["a_rs"], pd_data["inc"], pd_data["u_ld"])
    ax2.plot(t_mod_hr, (y_mod - 1.0) * 1e3, "-", color="#d62728", lw=2.0, label="Mandel-Agol template")
    ax2.set_xlabel("Time from Mid-Transit (hours)")
    ax2.set_ylabel("Relative Flux (ppt)")
    ax2.set_title(f"P = {res['p_new_d']:.7f} d (Tmag {res['tmag']:.2f})", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("=== Campaign 1A: TTVs, Orbital Decay & JWST/Ariel Ephemeris Maintenance ===")
    q = (
        "select tic_id, pl_name, pl_orbper, pl_orbpererr1, pl_tranmid, pl_tranmiderr1, "
        "pl_trandep, pl_trandur, pl_rade, sy_tmag, st_teff, sy_pnum "
        "from pscomppars "
        "where tran_flag = 1 and tic_id is not null and pl_orbper is not null and pl_tranmid is not null"
    )
    ps = query_nasa_tap(q, cache_path=CATALOGS_DIR / "nasa_ps_transiting.csv")
    if ps.empty:
        print("ERROR: NASA Exoplanet Archive query returned empty.")
        return

    ps["tic_int"] = ps["tic_id"].map(_parse_tic)
    ps = ps[ps["tic_int"].notna()].copy()
    ps["tic_int"] = ps["tic_int"].astype(int)
    # NASA pscomppars: pl_trandep is in PERCENT, pl_trandur is in HOURS
    ps["depth_frac"] = ps["pl_trandep"] / 100.0
    ps["dur_d"] = ps["pl_trandur"] / 24.0
    ps["pl_orbpererr"] = ps["pl_orbpererr1"].abs()
    ps["pl_tranmiderr"] = ps["pl_tranmiderr1"].abs()

    # Cross-match against our 109 local SPOC manifests!
    print("Indexing 109 TESS SPOC manifests for transiting confirmed planets...")
    manifest_idx = SPOCManifestIndex().build_for_tics(set(ps["tic_int"].unique()))
    ps["n_spoc_sec"] = ps["tic_int"].map(lambda t: len(manifest_idx.get(t, [])))
    ps["sec_span"] = ps["tic_int"].map(lambda t: (manifest_idx[t][-1][0] - manifest_idx[t][0][0]) if t in manifest_idx else 0)
    print(f"Found {(ps['n_spoc_sec'] >= 3).sum()} confirmed planets with >=3 SPOC sectors, {(ps['sec_span'] >= 40).sum()} spanning >=3 yrs.")

    # Cohort 1: USP / Short-Period Hot Jupiters (orbital decay candidates, guaranteed WASP-12 b benchmark)
    hj = ps[
        (ps["pl_orbper"] <= 2.3)
        & (ps["pl_rade"] >= 8.0)
        & (ps["depth_frac"] >= 0.002)
        & (ps["sy_tmag"] <= 12.8)
        & (ps["n_spoc_sec"] >= 3)
        & (ps["sec_span"] >= 35)
    ].sort_values(["pl_orbper", "sy_tmag"]).head(25).copy()
    hj["cohort"] = "USP_HotJupiter_Decay"

    # Cohort 2: High-priority bright / multi-planet / older-ephemeris systems (JWST ephemeris drift & TTVs)
    ephem = ps[
        (~ps["pl_name"].isin(hj["pl_name"]))
        & (ps["pl_orbper"] <= 12.0)
        & (ps["depth_frac"] >= 0.0015)
        & (ps["sy_tmag"] <= 11.8)
        & (ps["n_spoc_sec"] >= 4)
        & (ps["sec_span"] >= 50)
        & ((ps["sy_pnum"] >= 2) | (ps["pl_tranmid"] < 2459000.0))
    ].sort_values(["sy_pnum", "pl_tranmid"], ascending=[False, True]).head(25).copy()
    ephem["cohort"] = "Ephemeris_and_TTV"

    # Also add user's own TOI-4296.02 & TOI-6621.01 to check TTVs on known siblings!
    user_rows = pd.DataFrame([
        {
            "tic_int": 72668830, "pl_name": "TOI-4296.02", "pl_orbper": 5.09593,
            "pl_tranmid": 2458388.42, "depth_frac": 0.00055, "dur_d": 2.6 / 24.0,
            "pl_rade": 2.3, "sy_tmag": 10.42, "st_teff": 5250.0, "cohort": "User_MultiPlanet",
            "pl_orbpererr": np.nan, "pl_tranmiderr": np.nan,
        },
        {
            "tic_int": 374908396, "pl_name": "TOI-6621.01", "pl_orbper": 4.28078,
            "pl_tranmid": 2460757.0, "depth_frac": 0.0012, "dur_d": 2.2 / 24.0,
            "pl_rade": 2.4, "sy_tmag": 12.81, "st_teff": 4800.0, "cohort": "User_MultiPlanet",
            "pl_orbpererr": np.nan, "pl_tranmiderr": np.nan,
        },
    ])
    # Refresh exact T0 for user TOIs from cache/nasa_toi.csv
    toi_df = pd.read_csv(CATALOGS_DIR / "nasa_toi.csv")
    for idx_u, urow in user_rows.iterrows():
        m = toi_df[toi_df["toi"].astype(str) == urow["pl_name"].replace("TOI-", "")]
        if not m.empty:
            user_rows.at[idx_u, "pl_tranmid"] = float(m.iloc[0]["pl_tranmid"])
            user_rows.at[idx_u, "pl_orbper"] = float(m.iloc[0]["pl_orbper"])
            user_rows.at[idx_u, "depth_frac"] = float(m.iloc[0]["pl_trandep"]) / 1e6
            user_rows.at[idx_u, "dur_d"] = float(m.iloc[0]["pl_trandurh"]) / 24.0

    # Ensure WASP-12 b is explicitly present in hj if in manifests
    wasp12 = ps[ps["pl_name"].str.contains("WASP-12 b", case=False, na=False)]
    if not wasp12.empty and not hj["pl_name"].str.contains("WASP-12 b", case=False).any():
        w12 = wasp12.iloc[:1].copy()
        w12["cohort"] = "USP_HotJupiter_Decay"
        hj = pd.concat([w12, hj], ignore_index=True)

    targets = pd.concat([hj, ephem, user_rows], ignore_index=True).drop_duplicates(subset=["pl_name"])
    # Ensure manifests for user_rows too
    extra_idx = SPOCManifestIndex().build_for_tics(set(targets["tic_int"].unique()))
    manifest_idx.update(extra_idx)

    print(f"Running per-transit Mandel-Agol timing analysis on {len(targets)} targets...")
    results = []
    for i, (_, row) in enumerate(targets.iterrows(), 1):
        tid = int(row["tic_int"])
        sfiles = manifest_idx.get(tid, [])
        if len(sfiles) < 2:
            continue
        res = analyze_planet_ttvs(row, sfiles, cohort=str(row["cohort"]))
        if res is None:
            continue
        results.append(res)
        flag = []
        if res["delta_bic_quad"] >= 6.0 and res["decay_sigma"] >= 3.0:
            flag.append(f"QUAD_SIG({res['dp_dt_ms_yr']:+.1f}±{res['dp_dt_err_ms_yr']:.1f}ms/yr,ΔBIC={res['delta_bic_quad']:+.1f})")
        if abs(res["drift_2027_min"]) >= 10.0:
            flag.append(f"DRIFT2027({res['drift_2027_min']:+.1f}m)")
        if res["chi2_red_lin"] >= 2.2 and (np.isfinite(res["ls_ttv_fap"]) and res["ls_ttv_fap"] < 0.01):
            flag.append(f"TTV(FAP={res['ls_ttv_fap']:.1e})")
        fstr = " | ".join(flag) if flag else "stable"
        print(f"  [{i:02d}/{len(targets)}] {res['pl_name']:14s} (TIC {tid:10d}, {res['n_transits']:3d} tr, {res['baseline_yr']:.1f}yr): {fstr}")

    if not results:
        print("No timing results obtained.")
        return

    # Save clean catalog CSV
    df_out = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    df_out = df_out.sort_values(["delta_bic_quad", "drift_2027_min"], ascending=[False, False])
    csv_path = OUT_DIR / "ttv_ephemeris_catalog.csv"
    df_out.to_csv(csv_path, index=False)

    # Save ExoClock / ExoFOP updated ephemerides for all targets with |drift_2027_min| >= 5 min
    drifting = df_out[df_out["drift_2027_min"].abs() >= 5.0].sort_values(
        by="drift_2027_min", key=lambda s: s.abs(), ascending=False
    )
    drifting.to_csv(OUT_DIR / "jwst_ephemeris_drift_updates.csv", index=False)

    # Generate diagnostic plots for top decaying, top drifting, and top TTV systems
    plotted = set()
    to_plot = (
        sorted(results, key=lambda r: r["delta_bic_quad"], reverse=True)[:6]
        + sorted(results, key=lambda r: abs(r["drift_2027_min"]), reverse=True)[:6]
        + sorted(results, key=lambda r: r["chi2_red_lin"], reverse=True)[:4]
    )
    for r in to_plot:
        if r["pl_name"] in plotted:
            continue
        plotted.add(r["pl_name"])
        safe = r["pl_name"].replace(" ", "_").replace("/", "_")
        make_ttv_plot(r, PLOT_DIR / f"TTV_{safe}_TIC{r['tic_id']}.png")

    summary = {
        "n_analyzed": len(results),
        "n_decay_or_quad_dbic_ge_6": int((df_out["delta_bic_quad"] >= 6.0).sum()),
        "n_drift_ge_10min_2027": int((df_out["drift_2027_min"].abs() >= 10.0).sum()),
        "n_drift_ge_5min_2027": int((df_out["drift_2027_min"].abs() >= 5.0).sum()),
        "n_ttv_excess_chi2_ge_2": int((df_out["chi2_red_lin"] >= 2.0).sum()),
        "top_quad": df_out.head(5)[["pl_name", "tic_id", "dp_dt_ms_yr", "dp_dt_err_ms_yr", "delta_bic_quad", "baseline_yr"]].to_dict("records"),
        "top_drift": drifting.head(8)[["pl_name", "tic_id", "drift_2027_min", "err_2027_new_min", "p_new_d", "t0_new_bjd"]].to_dict("records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {len(results)} timing solutions -> {csv_path}")
    print(f"Drifting (>=5 min by 2027): {len(drifting)} | Quadratic (ΔBIC>=6): {summary['n_decay_or_quad_dbic_ge_6']} | Plots: {len(plotted)}")


if __name__ == "__main__":
    main()
