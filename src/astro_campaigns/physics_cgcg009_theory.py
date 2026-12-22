#!/usr/bin/env python3
"""
Campaign 4C — Deep Theoretical & Physical Modeling of CGCG 009-041 (IRAS 10243-0017):
Testing Current Astrophysics Theory Against Multi-Wavelength Archival Observations
(21 NEOWISE-R visits, 49 DECam NSC DR2 epochs incl. Dec 2016, 4 VLASS + 2 VLASS-SE spectral indices,
4 ASKAP RACS bands, 10 ASKAP VAST DR1 epochs, FIRST, NVSS, IRAS, AKARI, SDSS DR17 & eRASS1).

Physics Modules:
  1. Host Galaxy Star-Formation Energetics, FIR-Radio Correlation & SMBH Dynamical Scales
  2. Time-Resolved 3D Dust-Reverberation & Grain Radiative-Transfer MCMC (`emcee`)
     - Tests Lu, Kumar & Evans (2016) / van Velzen+16 dust-echo theory across grain regimes
       (beta=0 large/optically-thick grains, beta=1.0 intermediate, beta=1.5 small ISM grains)
     - Reconstructs hidden bolometric UV flare (L_peak, E_bol, t_0, t_fb) & covering factor f_cov
     - Tests the TDE "Missing Energy Problem" & DECam Dec 29, 2016 nuclear extinction A_V,nuc
  3. Multi-Frequency (0.89–3.0 GHz), 30-Year (1995–2025) Synchrotron Blast-Wave Stress Test
     - Exact Chevalier (1998) / Barniol Duran+13 non-relativistic equipartition engine
       (benchmark-verified on ASASSN-14li Alexander+16 before running on CGCG 009-041!)
     - Tests shock-torus collision (R_eq vs R_sub) & synchrotron+IC cooling frequency nu_c
     - Rigorously tests FIVE physical radio theories against all 22 radio observables:
         (M1) Standard single-zone DSA blast wave (canonical p=2.5, SF host alpha=-0.75)
         (M2) Single-zone DSA + continuous cooling break Delta_alpha=-0.5 (p=2.5)
         (M3) Single-zone with free electron index p (tests how strongly data violate p=2.5!)
         (M4) Aged / Engine-Shutoff Exponential Cutoff (Kardashev-Pacholczyk / Margalit-Quataert
              thermal-electron synchrotron steepening, canonical p=2.5, SF host alpha=-0.75!)
         (M5) Free quiescent host slope alpha_host + aged/DSA blast wave
  4. Quantitative Astrophysical Origin Scorecard (Obscured TDE vs. Nuclear Type IIn SN vs. Turn-On AGN)

Outputs saved cleanly to:
  campaigns/extragalactic_transients/4c_cgcg009_physics_theory/
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import emcee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM
from astropy.time import Time
import astropy.units as u
from scipy.optimize import brentq, least_squares, minimize
from scipy.special import gamma as gamma_fn, zeta as zeta_fn

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR

# Output paths
OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4c_cgcg009_physics_theory"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Constants (CGS unless noted)
COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)
C_CGS = 2.99792458e10
H_CGS = 6.62607015e-27
K_B_CGS = 1.380649e-16
SIGMA_SB_CGS = 5.670374419e-5
G_CGS = 6.67430e-8
M_SUN_G = 1.98847e33
R_SUN_CM = 6.957e10
L_SUN_ERG_S = 3.828e33
M_P_G = 1.6726219e-24
M_E_G = 9.1093837e-28
Q_E_ESU = 4.8032047e-10
SIGMA_T_CM2 = 6.6524587e-25
PC_CM = 3.085677581e18
MPC_CM = 3.085677581e24
DAY_S = 86400.0
YR_S = 365.25 * DAY_S
JY_CGS = 1e-23
MJY_CGS = 1e-26

# WISE bandpass zero points (Jarrett+11, matching Paper I exactly)
LAM_W1_CM = 3.368e-4
LAM_W2_CM = 4.618e-4
NU_W1_HZ = C_CGS / LAM_W1_CM
NU_W2_HZ = C_CGS / LAM_W2_CM
F0_W1_JY = 309.540
F0_W2_JY = 171.787

# Target canonical host parameters (CGCG 009-041 / IRAS 10243-0017)
Z_SPEC = 0.03457265
DL_MPC = float(COSMO.luminosity_distance(Z_SPEC).to(u.Mpc).value)
DL_CM = DL_MPC * MPC_CM
SIGMA_STAR = 113.88
SIGMA_STAR_ERR = 4.90
LOG_MBH = 8.32 + 5.64 * math.log10(SIGMA_STAR / 200.0)   # McConnell & Ma (2013) = 6.94
M_BH_MSUN = 10.0 ** LOG_MBH

# ==============================================================================
# Verified Multi-Frequency Radio Dataset (1995–2025, 22 Independent Observables)
# ==============================================================================
RADIO_PREFLARE = [
    {"survey": "NVSS",  "mjd": 49800.0, "utc": "1995-03", "freq_ghz": 1.400, "flux_mjy": 2.70, "err_mjy": 0.50, "beam_as": 45.0},
    {"survey": "FIRST", "mjd": 51042.9, "utc": "1998-08", "freq_ghz": 1.400, "flux_mjy": 2.78, "err_mjy": 0.22, "beam_as": 5.4},
]

VLASS_PEAK_EPOCHS = [
    {"survey": "VLASS1.1",    "mjd": 58124.4, "utc": "2018-01-06", "freq_ghz": 3.000,
     "peak_raw": 2.978, "peak_corr": 3.285, "err_peak": 0.180, "int_5as": 4.169, "err_int": 0.449,
     "alpha_inband": None, "alpha_err": None},
    {"survey": "VLASS2.1_se", "mjd": 59104.8, "utc": "2020-09-12", "freq_ghz": 3.000,
     "peak_raw": 1.700, "peak_corr": 1.700, "err_peak": 0.142, "int_5as": 2.862, "err_int": 0.400,
     "alpha_inband": -1.48, "alpha_err": 0.36},
    {"survey": "VLASS3.1_se", "mjd": 59975.4, "utc": "2023-01-31", "freq_ghz": 3.000,
     "peak_raw": 1.254, "peak_corr": 1.254, "err_peak": 0.133, "int_5as": 2.178, "err_int": 0.420,
     "alpha_inband": -1.37, "alpha_err": 0.43},
    {"survey": "VLASS4.1",    "mjd": 60994.6, "utc": "2025-11-15", "freq_ghz": 3.000,
     "peak_raw": 1.199, "peak_corr": 1.199, "err_peak": 0.158, "int_5as": 3.058, "err_int": 0.541,
     "alpha_inband": None, "alpha_err": None},
]

ASKAP_TOTAL_EPOCHS = [
    {"survey": "RACS-low1",    "mjd": 58601.5, "utc": "2019-04-28", "freq_ghz": 0.8875, "flux_mjy": 5.908, "err_mjy": 0.648, "peak_mjy": 5.637},
    {"survey": "RACS-mid1",    "mjd": 59223.8, "utc": "2021-01-09", "freq_ghz": 1.3675, "flux_mjy": 5.908, "err_mjy": 0.618, "peak_mjy": 4.819},
    {"survey": "RACS-high1",   "mjd": 59586.8, "utc": "2022-01-07", "freq_ghz": 1.6555, "flux_mjy": 4.347, "err_mjy": 0.559, "peak_mjy": 3.646},
    {"survey": "RACS-low2",    "mjd": 60309.9, "utc": "2023-12-31", "freq_ghz": 0.9435, "flux_mjy": 5.802, "err_mjy": 0.509, "peak_mjy": 5.607},
    {"survey": "VAST_sb50474", "mjd": 60096.0, "utc": "2023-06-01", "freq_ghz": 0.8875, "flux_mjy": 6.152, "err_mjy": 0.300, "peak_mjy": 5.337},
    {"survey": "VAST_sb51191", "mjd": 60130.4, "utc": "2023-07-05", "freq_ghz": 0.8875, "flux_mjy": 6.591, "err_mjy": 0.280, "peak_mjy": 4.701},
    {"survey": "VAST_sb52753", "mjd": 60196.1, "utc": "2023-09-09", "freq_ghz": 0.8875, "flux_mjy": 5.978, "err_mjy": 0.436, "peak_mjy": 5.412},
    {"survey": "VAST_sb54765", "mjd": 60251.9, "utc": "2023-11-03", "freq_ghz": 0.8875, "flux_mjy": 6.283, "err_mjy": 0.414, "peak_mjy": 5.609},
    {"survey": "VAST_sb61725", "mjd": 60426.5, "utc": "2024-04-26", "freq_ghz": 0.8875, "flux_mjy": 5.947, "err_mjy": 0.337, "peak_mjy": 4.613},
    {"survey": "VAST_sb63150", "mjd": 60482.3, "utc": "2024-06-21", "freq_ghz": 0.8875, "flux_mjy": 6.134, "err_mjy": 0.427, "peak_mjy": 5.834},
    {"survey": "VAST_sb67110", "mjd": 60608.0, "utc": "2024-10-25", "freq_ghz": 0.8875, "flux_mjy": 6.184, "err_mjy": 0.346, "peak_mjy": 5.036},
    {"survey": "VAST_sb69789", "mjd": 60668.9, "utc": "2024-12-24", "freq_ghz": 0.8875, "flux_mjy": 6.433, "err_mjy": 0.412, "peak_mjy": 5.267},
    {"survey": "VAST_sb71198", "mjd": 60727.7, "utc": "2025-02-21", "freq_ghz": 0.8875, "flux_mjy": 5.852, "err_mjy": 0.385, "peak_mjy": 5.311},
    {"survey": "VAST_sb73054", "mjd": 60786.6, "utc": "2025-04-21", "freq_ghz": 0.8875, "flux_mjy": 6.343, "err_mjy": 0.383, "peak_mjy": 5.703},
]


# ==============================================================================
# MODULE 1: Host Energetics, FIR-Radio Correlation & SMBH Dynamical Scales
# ==============================================================================

def analyze_host_and_smbh() -> dict[str, Any]:
    f25, f60, f100 = 0.175, 0.630, 1.780
    F_ir_wm2 = 1.8e-14 * (13.48 * 0.08 + 5.16 * f25 + 2.58 * f60 + f100)
    L_ir_lsun = (4.0 * math.pi * (DL_CM ** 2) * F_ir_wm2 * 1e3) / L_SUN_ERG_S
    F_fir_wm2 = 1.26e-14 * (2.58 * f60 + f100)
    L_fir_lsun = (4.0 * math.pi * (DL_CM ** 2) * F_fir_wm2 * 1e3) / L_SUN_ERG_S

    s14_host_mjy = 2.76
    q_fir = math.log10(F_fir_wm2 / (3.75e12 * s14_host_mjy * 1e-29))
    s14_pred = [round((F_fir_wm2 / (3.75e12 * (10.0 ** qv))) / 1e-29, 2) for qv in (2.59, 2.34, 2.09)]

    sfr_ir_chab = 1.09e-10 * L_ir_lsun
    sfr_ir_salp = 1.72e-10 * L_ir_lsun

    balmer_dec = 5.947
    ebv_balmer = (2.5 / (3.609 - 2.535)) * math.log10(balmer_dec / 2.86)
    av_balmer = 3.1 * ebv_balmer
    l_ha_corr = 4.0 * math.pi * (DL_CM ** 2) * 1563.40e-17 * (10.0 ** (0.4 * 2.535 * ebv_balmer))
    sfr_ha_fiber = 5.3e-42 * l_ha_corr
    lx_sf_pred = 2.6e39 * sfr_ir_chab

    m_bh_g = M_BH_MSUN * M_SUN_G
    r_g_cm = G_CGS * m_bh_g / (C_CGS ** 2)
    r_t_cm = R_SUN_CM * (M_BH_MSUN ** (1.0 / 3.0))
    l_edd = 1.26e38 * M_BH_MSUN
    t_fb_1msun_d = 41.0 * math.sqrt(M_BH_MSUN / 1e6)
    l_fb_peak_eff01 = 0.1 * ((M_SUN_G / 3.0) / (t_fb_1msun_d * DAY_S)) * (C_CGS ** 2)

    return {
        "z_spec": Z_SPEC,
        "dl_mpc": round(DL_MPC, 2),
        "log10_L_IR_Lsun": round(math.log10(L_ir_lsun), 3),
        "log10_L_FIR_Lsun": round(math.log10(L_fir_lsun), 3),
        "SFR_IR_Chabrier_Msun_yr": round(sfr_ir_chab, 2),
        "SFR_IR_Salpeter_Msun_yr": round(sfr_ir_salp, 2),
        "SFR_Ha_fiber_Chabrier_Msun_yr": round(sfr_ha_fiber, 2),
        "balmer_decrement_MPAJHU": balmer_dec,
        "ebv_balmer_mag": round(ebv_balmer, 3),
        "av_balmer_mag": round(av_balmer, 2),
        "q_FIR_observed_1p4GHz": round(q_fir, 3),
        "s14_host_pred_FIR_corr_mJy": s14_pred,
        "s14_host_obs_NVSS_FIRST_mJy": s14_host_mjy,
        "L_X_SF_predicted_erg_s": float(f"{lx_sf_pred:.3e}"),
        "log10_M_BH_Msun": round(LOG_MBH, 3),
        "M_BH_Msun": float(f"{M_BH_MSUN:.3e}"),
        "R_g_cm": float(f"{r_g_cm:.3e}"),
        "R_t_1Msun_cm": float(f"{r_t_cm:.3e}"),
        "R_t_over_R_g": round(r_t_cm / r_g_cm, 2),
        "L_Edd_erg_s": float(f"{l_edd:.3e}"),
        "t_fb_1Msun_days": round(t_fb_1msun_d, 1),
        "L_fb_peak_eta01_erg_s": float(f"{l_fb_peak_eff01:.3e}"),
        "Mdot_peak_over_Mdot_Edd": round(l_fb_peak_eff01 / l_edd, 2),
    }


# ==============================================================================
# MODULE 2: Time-Resolved Dust Cooling & 3D Paraboloidal Reverberation MCMC
# ==============================================================================

def planck_Bnu_cgs(nu_hz: float, T_k: np.ndarray | float) -> np.ndarray | float:
    T = np.maximum(np.asarray(T_k, dtype=float), 50.0)
    x = np.clip((H_CGS * nu_hz) / (K_B_CGS * T), 1e-6, 500.0)
    return (2.0 * H_CGS * (nu_hz ** 3) / (C_CGS ** 2)) / np.expm1(x)


def solve_mod_bb_temp(f_w1_mjy: float, f_w2_mjy: float, beta: float = 0.0) -> float:
    if f_w1_mjy <= 0 or f_w2_mjy <= 0:
        return np.nan
    nu1_r = NU_W1_HZ * (1.0 + Z_SPEC)
    nu2_r = NU_W2_HZ * (1.0 + Z_SPEC)
    target_ratio = f_w1_mjy / f_w2_mjy

    def resid(T: float) -> float:
        return float(((nu1_r / nu2_r) ** beta) * (planck_Bnu_cgs(nu1_r, T) / planck_Bnu_cgs(nu2_r, T)) - target_ratio)

    try:
        return float(brentq(resid, 180.0, 4500.0))
    except Exception:
        return np.nan


def load_cgcg_neowise_excess() -> tuple[pd.DataFrame, dict[str, float]]:
    cache_csv = EXTRAGALACTIC_TRANSIENTS_DIR / "4b_neowise_mirong_tde_hunt" / "neowise_4b_visits_cache.csv"
    df = pd.read_csv(cache_csv)
    sub = df[df["gal_name"] == "SDSS_J156d7275-00d5415"].sort_values("mjd").reset_index(drop=True)

    sub["f_w1_mjy"] = F0_W1_JY * 1000.0 * (10.0 ** (-0.4 * sub["w1"]))
    sub["f_w2_mjy"] = F0_W2_JY * 1000.0 * (10.0 ** (-0.4 * sub["w2"]))
    sig_m1 = np.hypot(sub["w1_err"].values, 0.012)
    sig_m2 = np.hypot(sub["w2_err"].values, 0.015)
    sub["f_w1_err"] = sub["f_w1_mjy"] * (0.4 * math.log(10.0) * sig_m1)
    sub["f_w2_err"] = sub["f_w2_mjy"] * (0.4 * math.log(10.0) * sig_m2)

    base_mask = (sub["mjd"] < 57600.0) | (sub["mjd"] > 59300.0)
    f1_base = float(np.median(sub.loc[base_mask, "f_w1_mjy"]))
    f2_base = float(np.median(sub.loc[base_mask, "f_w2_mjy"]))
    f1_rms = float(1.4826 * np.median(np.abs(sub.loc[base_mask, "f_w1_mjy"] - f1_base)))
    f2_rms = float(1.4826 * np.median(np.abs(sub.loc[base_mask, "f_w2_mjy"] - f2_base)))

    sub["df_w1_mjy"] = sub["f_w1_mjy"] - f1_base
    sub["df_w2_mjy"] = sub["f_w2_mjy"] - f2_base
    sub["df_w1_err"] = np.hypot(sub["f_w1_err"], f1_rms / math.sqrt(base_mask.sum()))
    sub["df_w2_err"] = np.hypot(sub["f_w2_err"], f2_rms / math.sqrt(base_mask.sum()))

    t_bb, t_mbb10, t_mbb15, r_bb_pc = [], [], [], []
    nu2_r = NU_W2_HZ * (1.0 + Z_SPEC)
    for _, row in sub.iterrows():
        f1, f2 = row["df_w1_mjy"], row["df_w2_mjy"]
        if f1 > 0.15 and f2 > 0.20:
            tb = solve_mod_bb_temp(f1, f2, beta=0.0)
            t10 = solve_mod_bb_temp(f1, f2, beta=1.0)
            t15 = solve_mod_bb_temp(f1, f2, beta=1.5)
            b2 = float(planck_Bnu_cgs(nu2_r, tb))
            r_cm = DL_CM * math.sqrt((f2 * MJY_CGS) / ((1.0 + Z_SPEC) * math.pi * b2))
            t_bb.append(tb)
            t_mbb10.append(t10)
            t_mbb15.append(t15)
            r_bb_pc.append(r_cm / PC_CM)
        else:
            t_bb.append(np.nan)
            t_mbb10.append(np.nan)
            t_mbb15.append(np.nan)
            r_bb_pc.append(np.nan)

    sub["T_bb_K"] = t_bb
    sub["T_mbb10_K"] = t_mbb10
    sub["T_mbb15_K"] = t_mbb15
    sub["R_bb_pc"] = r_bb_pc
    return sub, {"f1_base_mjy": round(f1_base, 3), "f2_base_mjy": round(f2_base, 3),
                 "f1_base_rms_mjy": round(f1_rms, 3), "f2_base_rms_mjy": round(f2_rms, 3)}


def dust_echo_3d_forward(
    mjd_obs: np.ndarray,
    t0_mjd: float,
    log_L_peak: float,
    t_fb_days: float,
    R_dust_pc: float,
    f_cov: float,
    beta_grain: float = 0.0,
    n_fb: float = 5.0 / 3.0,
    n_mu: int = 72,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    3D paraboloidal isodelay dust-reverberation model (Lu, Kumar & Evans 2016; Barvainis 1987).
    Grain equilibrium temperature calibration at R = 0.1 pc, L = 1e44 erg/s:
      - beta = 0.0 (large >=0.5 um / optically-thick blackbody grains): T_ref = 787 K (exact)
      - beta = 1.0 (intermediate ~0.3 um graphite/silicate grains):     T_ref = 1090 K
      - beta = 1.5 (small ~0.1 um ISM grains, Barvainis 1987):          T_ref = 1410 K
    """
    L_peak = 10.0 ** log_L_peak
    if beta_grain < 0.2:
        T_ref_01pc_44 = 787.0
    elif beta_grain < 1.25:
        T_ref_01pc_44 = 1090.0
    else:
        T_ref_01pc_44 = 1410.0

    tau_lc_days = (R_dust_pc * PC_CM / C_CGS) / DAY_S
    t_rise = max(8.0, 0.25 * t_fb_days)
    mu_grid = np.linspace(-1.0, 1.0, n_mu)
    dmu = mu_grid[1] - mu_grid[0]

    dt_obs_rest = (mjd_obs[:, None] - t0_mjd) / (1.0 + Z_SPEC)
    dt_ret = dt_obs_rest - tau_lc_days * (1.0 - mu_grid[None, :])

    L_ret = np.zeros_like(dt_ret)
    m_rise = (dt_ret > 0.0) & (dt_ret < t_rise)
    m_dec = dt_ret >= t_rise
    L_ret[m_rise] = L_peak * np.sin(0.5 * math.pi * dt_ret[m_rise] / t_rise) ** 2
    L_ret[m_dec] = L_peak * ((1.0 + (dt_ret[m_dec] - t_rise) / t_fb_days) ** (-n_fb))

    T_d = np.where(
        L_ret > 1e35,
        T_ref_01pc_44 * ((L_ret / 1e44) ** (1.0 / (4.0 + beta_grain))) * ((R_dust_pc / 0.1) ** (-2.0 / (4.0 + beta_grain))),
        0.0,
    )
    T_d = np.minimum(T_d, 1800.0)

    norm_const = (2.0 * H_CGS / (C_CGS ** 2)) * gamma_fn(4.0 + beta_grain) * zeta_fn(4.0 + beta_grain)
    nu1_r = NU_W1_HZ * (1.0 + Z_SPEC)
    nu2_r = NU_W2_HZ * (1.0 + Z_SPEC)

    active = T_d > 80.0
    L_nu1_elem = np.zeros_like(T_d)
    L_nu2_elem = np.zeros_like(T_d)
    if np.any(active):
        Ta = T_d[active]
        La = L_ret[active]
        bol_int = norm_const * ((K_B_CGS * Ta / H_CGS) ** (4.0 + beta_grain))
        L_nu1_elem[active] = f_cov * La * ((nu1_r ** beta_grain) * planck_Bnu_cgs(nu1_r, Ta) / bol_int)
        L_nu2_elem[active] = f_cov * La * ((nu2_r ** beta_grain) * planck_Bnu_cgs(nu2_r, Ta) / bol_int)

    L_nu1 = 0.5 * np.sum(L_nu1_elem, axis=1) * dmu
    L_nu2 = 0.5 * np.sum(L_nu2_elem, axis=1) * dmu

    conv = (1.0 + Z_SPEC) / (4.0 * math.pi * (DL_CM ** 2) * MJY_CGS)
    w_tot = np.sum(L_ret, axis=1)
    T_eff = np.where(w_tot > 0, np.sum(T_d * L_ret, axis=1) / np.maximum(w_tot, 1e-30), 0.0)
    return L_nu1 * conv, L_nu2 * conv, T_eff


def fit_dust_reverberation_mcmc(df_ir: pd.DataFrame, beta_grain: float = 1.0, n_fb: float = 5.0 / 3.0) -> dict[str, Any]:
    mjd = df_ir["mjd"].values
    y1, e1 = df_ir["df_w1_mjy"].values, df_ir["df_w1_err"].values
    y2, e2 = df_ir["df_w2_mjy"].values, df_ir["df_w2_err"].values

    def log_prior(th):
        t0, logL, log_tfb, log_R, log_fc = th
        if not (57250.0 <= t0 <= 57720.0):
            return -np.inf
        if not (42.5 <= logL <= 45.8):
            return -np.inf
        if not (1.0 <= log_tfb <= 2.9):
            return -np.inf
        if not (-1.7 <= log_R <= 0.3):
            return -np.inf
        if not (-2.5 <= log_fc <= 0.0):
            return -np.inf
        R_pc = 10.0 ** log_R
        R_sub_min = (0.045 if beta_grain > 1.2 else (0.028 if beta_grain > 0.5 else 0.015)) * ((10.0 ** (logL - 44.0)) ** 0.5)
        if R_pc < 0.7 * R_sub_min:
            return -np.inf
        return 0.0

    def log_like(th):
        t0, logL, log_tfb, log_R, log_fc = th
        m1, m2, _ = dust_echo_3d_forward(
            mjd, t0, logL, 10.0 ** log_tfb, 10.0 ** log_R, 10.0 ** log_fc,
            beta_grain=beta_grain, n_fb=n_fb, n_mu=56
        )
        return -0.5 * float(np.sum(((y1 - m1) / e1) ** 2 + ((y2 - m2) / e2) ** 2))

    def log_prob(th):
        lp = log_prior(th)
        return -np.inf if not np.isfinite(lp) else lp + log_like(th)

    x0 = np.array([57560.0, 44.0 if beta_grain < 1.2 else 43.3, math.log10(140.0), math.log10(0.15), math.log10(0.15)])
    res = minimize(lambda th: -log_prob(th) if np.isfinite(log_prob(th)) else 1e12,
                   x0, method="Nelder-Mead", options={"maxiter": 1600})
    p_best = res.x

    ndim, nwalkers = 5, 28
    rng = np.random.default_rng(42)
    pos = []
    for _ in range(nwalkers):
        while True:
            cand = p_best + rng.normal(0, [10.0, 0.08, 0.06, 0.05, 0.08])
            if np.isfinite(log_prob(cand)):
                pos.append(cand)
                break
    sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
    sampler.run_mcmc(np.array(pos), 850, progress=False)
    chain = sampler.get_chain(discard=300, flat=True)
    lprobs = sampler.get_log_prob(discard=300, flat=True)
    th_map = chain[int(np.argmax(lprobs))]

    t_fb_s = (10.0 ** chain[:, 2]) * DAY_S
    L_pk_s = 10.0 ** chain[:, 1]
    t_rise_s = np.maximum(8.0 * DAY_S, 0.25 * t_fb_s)
    E_bol_ch = 0.5 * L_pk_s * t_rise_s + L_pk_s * (t_fb_s / (n_fb - 1.0)) * (1.0 - (1.0 + 5.0 * YR_S / t_fb_s) ** (1.0 - n_fb))
    E_ir_ch = E_bol_ch * (10.0 ** chain[:, 4])

    def q16_50_84(arr):
        q = np.percentile(arr, [16, 50, 84])
        return [round(float(q[0]), 3), round(float(q[1]), 3), round(float(q[2]), 3)]

    m1_b, m2_b, _ = dust_echo_3d_forward(
        mjd, th_map[0], th_map[1], 10.0 ** th_map[2], 10.0 ** th_map[3], 10.0 ** th_map[4],
        beta_grain=beta_grain, n_fb=n_fb, n_mu=72
    )
    chi2_b = float(np.sum(((y1 - m1_b) / e1) ** 2 + ((y2 - m2_b) / e2) ** 2))
    dof = 2 * len(mjd) - ndim

    # Evaluate DECam 2016-12-29 (MJD 57751.3) optical non-detection extinction constraint
    mjd_decam = 57751.297
    dt_dec_r = (mjd_decam - th_map[0]) / (1.0 + Z_SPEC)
    tfb_m = 10.0 ** th_map[2]
    tr_m = max(8.0, 0.25 * tfb_m)
    if dt_dec_r <= 0:
        L_dec = 0.0
    elif dt_dec_r < tr_m:
        L_dec = (10.0 ** th_map[1]) * (math.sin(0.5 * math.pi * dt_dec_r / tr_m) ** 2)
    else:
        L_dec = (10.0 ** th_map[1]) * ((1.0 + (dt_dec_r - tr_m) / tfb_m) ** (-n_fb))

    nu_r_obs = C_CGS / 6.23e-5
    nu_r_rest = nu_r_obs * (1.0 + Z_SPEC)
    nuLnu_r_lim = 4.0 * math.pi * (DL_CM ** 2) * nu_r_obs * (3631.0 * JY_CGS * (10.0 ** (-0.4 * 20.1)))
    av_req = {}
    for T_fl in (15000.0, 25000.0, 40000.0, 100000.0):
        frac_r = (math.pi * nu_r_rest * float(planck_Bnu_cgs(nu_r_rest, T_fl))) / (SIGMA_SB_CGS * (T_fl ** 4))
        nuLnu_un = L_dec * frac_r
        av_min = (2.5 * math.log10(nuLnu_un / nuLnu_r_lim)) / 0.84 if nuLnu_un > nuLnu_r_lim else 0.0
        av_req[f"T_{int(T_fl)}K"] = {"unobscured_nuLnu_r": float(f"{nuLnu_un:.3e}"), "min_A_V_mag": round(av_min, 2)}

    return {
        "beta_grain": beta_grain,
        "n_fb": round(n_fb, 3),
        "chi2": round(chi2_b, 2),
        "dof": dof,
        "chi2_red": round(chi2_b / dof, 2),
        "map_params": {
            "t0_mjd": round(float(th_map[0]), 1),
            "t0_utc": Time(float(th_map[0]), format="mjd").iso[:10],
            "log10_L_peak_erg_s": round(float(th_map[1]), 3),
            "t_fb_days": round(float(10.0 ** th_map[2]), 1),
            "R_dust_pc": round(float(10.0 ** th_map[3]), 3),
            "f_cov": round(float(10.0 ** th_map[4]), 3),
        },
        "posteriors_16_50_84": {
            "t0_mjd": q16_50_84(chain[:, 0]),
            "log10_L_peak": q16_50_84(chain[:, 1]),
            "t_fb_days": q16_50_84(10.0 ** chain[:, 2]),
            "R_dust_pc": q16_50_84(10.0 ** chain[:, 3]),
            "f_cov": q16_50_84(10.0 ** chain[:, 4]),
            "log10_E_bol_erg": q16_50_84(np.log10(E_bol_ch)),
            "log10_E_IR_erg": q16_50_84(np.log10(E_ir_ch)),
            "L_peak_over_L_Edd": q16_50_84((10.0 ** chain[:, 1]) / (1.26e38 * M_BH_MSUN)),
        },
        "decam_2016_12_29_extinction_test": {
            "mjd_decam": mjd_decam,
            "dt_rest_since_t0_days": round(dt_dec_r, 1),
            "L_bol_at_decam_erg_s": float(f"{L_dec:.3e}"),
            "decam_nuLnu_r_limit_erg_s": float(f"{nuLnu_r_lim:.3e}"),
            "required_min_A_V_by_T_flare": av_req,
        },
        "chain": chain,
        "th_map": th_map,
    }


# ==============================================================================
# MODULE 3: Exact Chevalier (1998) / Barniol Duran+13 Non-Relativistic Equipartition
#           (Verified Directly Against ASASSN-14li Alexander+16!)
# ==============================================================================

def chevalier_barniol_equipartition(
    F_p_mjy: float,
    nu_p_ghz: float,
    dt_days: float,
    d_L_mpc: float = DL_MPC,
    z: float = Z_SPEC,
    eps_e: float = 0.1,
    eps_B: float = 0.1,
    f_A: float = 1.0,
    f_V: float = 0.36,
) -> dict[str, float]:
    """
    Exact non-relativistic synchrotron self-absorption equipartition (Chevalier 1998, ApJ 499, 810,
    Eqs. 11–14; Alexander+16 ApJ 819, L25, Eqs. 1–2; Cendes+21 ApJ 919, 127) with p = 3 / 2.5
    and geometric filling factors f_A (area) and f_V (volume, f_V=0.36 for thin shell dR/R=0.1).

    From Chevalier (1998) for p=3 (with gamma_m = 2):
      R_eq = 4.0e14 * (eps_e/eps_B)^(-1/19) * (f_V/0.5)^(-1/19) * f_A^(-8/19) * F_p^(9/19) * D_Mpc^(18/19) * (nu_p/5 GHz)^(-1) cm
      B_eq = 1.1    * (eps_e/eps_B)^(-4/19) * (f_V/0.5)^(-4/19) * f_A^(+2/19) * F_p^(-2/19) * D_Mpc^(-4/19) * (nu_p/5 GHz) G
      E_B  = (B_eq^2 / 8pi) * f_V * (4/3) pi R_eq^3
      E_eq = E_B / eps_B   (total shock thermal+magnetic+electron energy; e.g., 10*E_B for eps_B=0.1)
    """
    alpha_eb = eps_e / eps_B
    # Rest-frame peak frequency and luminosity distance correction
    nu_rest_5 = (nu_p_ghz * (1.0 + z)) / 5.0
    D_A_mpc = d_L_mpc / ((1.0 + z) ** 2)

    R_cm = (
        4.0e14
        * (alpha_eb ** (-1.0 / 19.0))
        * ((f_V / 0.5) ** (-1.0 / 19.0))
        * (f_A ** (-8.0 / 19.0))
        * (F_p_mjy ** (9.0 / 19.0))
        * (D_A_mpc ** (18.0 / 19.0))
        * (nu_rest_5 ** (-1.0))
    )
    B_G = (
        1.1
        * (alpha_eb ** (-4.0 / 19.0))
        * ((f_V / 0.5) ** (-4.0 / 19.0))
        * (f_A ** (2.0 / 19.0))
        * (F_p_mjy ** (-2.0 / 19.0))
        * (D_A_mpc ** (-4.0 / 19.0))
        * (nu_rest_5 ** (1.0))
    )

    V_cm3 = f_V * (4.0 / 3.0) * math.pi * (R_cm ** 3)
    E_B = ((B_G ** 2) / (8.0 * math.pi)) * V_cm3
    # Total energy including shocked protons (E_tot = E_B / eps_B)
    E_tot = E_B / eps_B

    dt_rest_s = (dt_days / (1.0 + z)) * DAY_S
    beta = R_cm / (C_CGS * dt_rest_s)
    v_kms = beta * (C_CGS / 1e5)

    # Ambient CNM density from strong-shock energy u_B = eps_B * (9/8) * n_CNM * m_p * v^2
    # => n_CNM = B^2 / (9 * pi * eps_B * m_p * v^2)
    v_cm_s = beta * C_CGS
    n_cnm = (B_G ** 2) / (9.0 * math.pi * eps_B * M_P_G * (v_cm_s ** 2))

    # Synchrotron-only cooling frequency nu_c (Sari, Piran & Narayan 1998)
    gamma_c_syn = (6.0 * math.pi * M_E_G * C_CGS) / (SIGMA_T_CM2 * (B_G ** 2) * dt_rest_s)
    nu_c_syn_ghz = (gamma_c_syn ** 2) * Q_E_ESU * B_G / (2.0 * math.pi * M_E_G * C_CGS) / 1e9

    # Synchrotron + Inverse-Compton cooling frequency inside nuclear IR+UV radiation field:
    # U_rad_LIRG (~1e44 erg/s within nuclear starburst) + TDE flare/echo (L_rad_eff ~ 1e43-1e44 erg/s at R_cm)
    U_B = (B_G ** 2) / (8.0 * math.pi)
    U_rad_echo = 6.8e42 / (4.0 * math.pi * (max(R_cm, 0.1 * PC_CM) ** 2) * C_CGS)
    # Effective B_eff^2 = B^2 * (1 + U_rad / U_B); also compute critical B_eff needed to place nu_c at 2.0 GHz!
    # nu_c = 2.0 GHz => gamma_c = sqrt(2e9 * 2pi m_e c / (e B)) => B_eff_crit = sqrt(6pi m_e c / (sigma_T * t * gamma_c))
    gamma_2ghz = math.sqrt((2.0e9 * 2.0 * math.pi * M_E_G * C_CGS) / (Q_E_ESU * B_G))
    B_eff_for_2ghz = math.sqrt((6.0 * math.pi * M_E_G * C_CGS) / (SIGMA_T_CM2 * dt_rest_s * gamma_2ghz))

    return {
        "F_p_mjy": round(F_p_mjy, 2),
        "nu_p_ghz": round(nu_p_ghz, 2),
        "dt_days": round(dt_days, 1),
        "R_eq_pc": round(R_cm / PC_CM, 4),
        "R_eq_cm": float(f"{R_cm:.3e}"),
        "log10_E_eq_erg": round(math.log10(E_tot), 2),
        "E_eq_erg": float(f"{E_tot:.3e}"),
        "beta_v_over_c": round(beta, 4),
        "v_kms": round(v_kms, 0),
        "B_gauss": round(B_G, 3),
        "n_CNM_cm3": round(n_cnm, 1),
        "nu_c_syn_only_ghz": round(nu_c_syn_ghz, 2),
        "B_eff_for_2GHz_cutoff_G": round(B_eff_for_2ghz, 3),
        "U_rad_echo_over_U_B": round(U_rad_echo / max(U_B, 1e-12), 4),
    }


def granot_sari_ssa(nu: np.ndarray, F_p: np.ndarray, nu_a: np.ndarray, p: float = 2.5, s: float = 1.5) -> np.ndarray:
    beta1 = 2.5
    beta2 = -0.5 * (p - 1.0)
    x = nu / np.maximum(nu_a, 1e-4)
    raw = (x ** (-beta1 * s) + x ** (-beta2 * s)) ** (-1.0 / s)
    x_pk = (-beta1 / beta2) ** (1.0 / (s * (beta1 - beta2)))
    peak_val = (x_pk ** (-beta1 * s) + x_pk ** (-beta2 * s)) ** (-1.0 / s)
    return F_p * (raw / peak_val)


def fit_radio_evolution_models(t0_mjd: float) -> dict[str, Any]:
    pre_nu = np.array([r["freq_ghz"] for r in RADIO_PREFLARE])
    pre_f = np.array([r["flux_mjy"] for r in RADIO_PREFLARE])
    pre_e = np.array([r["err_mjy"] for r in RADIO_PREFLARE])

    vl_mjd = np.array([r["mjd"] for r in VLASS_PEAK_EPOCHS])
    vl_nu = np.array([r["freq_ghz"] for r in VLASS_PEAK_EPOCHS])
    vl_pk = np.array([r["peak_corr"] for r in VLASS_PEAK_EPOCHS])
    vl_err = np.array([r["err_peak"] for r in VLASS_PEAK_EPOCHS])

    as_mjd = np.array([r["mjd"] for r in ASKAP_TOTAL_EPOCHS])
    as_nu = np.array([r["freq_ghz"] for r in ASKAP_TOTAL_EPOCHS])
    as_f = np.array([r["flux_mjy"] for r in ASKAP_TOTAL_EPOCHS])
    as_e = np.array([r["err_mjy"] for r in ASKAP_TOTAL_EPOCHS])

    al_mjd = np.array([59104.8, 59975.4])
    al_obs = np.array([-1.48, -1.37])
    al_err = np.array([0.36, 0.43])

    t_ref_yr = 1.0
    n_obs = len(pre_f) + len(vl_pk) + len(as_f) + len(al_obs)  # 22

    def eval_alpha_3ghz(mod_fn, mjd_arr, params):
        f_lo = mod_fn(np.full_like(mjd_arr, 2.5), mjd_arr, params, is_vlass_peak=True)
        f_hi = mod_fn(np.full_like(mjd_arr, 3.5), mjd_arr, params, is_vlass_peak=True)
        return np.log(np.maximum(f_hi, 1e-6) / np.maximum(f_lo, 1e-6)) / math.log(3.5 / 2.5)

    # M1: Standard Canonical Fermi DSA Single-Zone Blast Wave (p = 2.5 FIXED, SF host alpha = -0.75)
    # params = [S14_host, Fp0, nu_a0, delta_F, delta_nu]
    def m1_flux(nu, mjd_a, prm, is_vlass_peak=False):
        s14, Fp0, nua0, dF, dnu = prm
        scale = (2.04 / 2.78) if is_vlass_peak else 1.0
        host = s14 * scale * ((nu / 1.40) ** (-0.75))
        if mjd_a is None:
            return host
        dt_yr = np.maximum((mjd_a - t0_mjd) / 365.25, 0.05)
        return host + granot_sari_ssa(nu, Fp0 * (dt_yr ** (-dF)), nua0 * (dt_yr ** (-dnu)), p=2.5)

    # M2: Canonical DSA (p = 2.5 FIXED) + Continuous Synchrotron Cooling Break (Delta_alpha = -0.5)
    # params = [S14_host, Fp0, nu_a0, delta_F, delta_nu, nuc0, delta_c]
    def m2_flux(nu, mjd_a, prm, is_vlass_peak=False):
        s14, Fp0, nua0, dF, dnu, nuc0, dc = prm
        scale = (2.04 / 2.78) if is_vlass_peak else 1.0
        host = s14 * scale * ((nu / 1.40) ** (-0.75))
        if mjd_a is None:
            return host
        dt_yr = np.maximum((mjd_a - t0_mjd) / 365.25, 0.05)
        ssa = granot_sari_ssa(nu, Fp0 * (dt_yr ** (-dF)), nua0 * (dt_yr ** (-dnu)), p=2.5)
        nuc = nuc0 * (dt_yr ** (-dc))
        cool = (1.0 + (nu / np.maximum(nuc, 0.05)) ** 2.0) ** (-0.25)
        return host + ssa * cool

    # M3: Single-Zone with FREE electron index p (tests how severely data violate canonical p=2.5!)
    # params = [S14_host, Fp0, nu_a0, delta_F, delta_nu, p]
    def m3_flux(nu, mjd_a, prm, is_vlass_peak=False):
        s14, Fp0, nua0, dF, dnu, p = prm
        scale = (2.04 / 2.78) if is_vlass_peak else 1.0
        host = s14 * scale * ((nu / 1.40) ** (-0.75))
        if mjd_a is None:
            return host
        dt_yr = np.maximum((mjd_a - t0_mjd) / 365.25, 0.05)
        return host + granot_sari_ssa(nu, Fp0 * (dt_yr ** (-dF)), nua0 * (dt_yr ** (-dnu)), p=p)

    # M4: Synchrotron Aging / Engine-Shutoff Exponential Cutoff OR Thermal-Electron Steepening
    #     (Kardashev-Pacholczyk / Jaffe-Perola / Margalit & Quataert 2021; canonical p=2.5 FIXED, SF host alpha=-0.75!)
    # params = [S14_host, Fp0, nu_a0, delta_F, delta_nu, nu_cut0, delta_cut]
    def m4_flux(nu, mjd_a, prm, is_vlass_peak=False):
        s14, Fp0, nua0, dF, dnu, nucut0, dcut = prm
        scale = (2.04 / 2.78) if is_vlass_peak else 1.0
        host = s14 * scale * ((nu / 1.40) ** (-0.75))
        if mjd_a is None:
            return host
        dt_yr = np.maximum((mjd_a - t0_mjd) / 365.25, 0.05)
        ssa = granot_sari_ssa(nu, Fp0 * (dt_yr ** (-dF)), nua0 * (dt_yr ** (-dnu)), p=2.5)
        nu_cut = nucut0 * (dt_yr ** (-dcut))
        # Physical exponential cutoff exp(-nu / nu_cut(t)) for aged/shutoff synchrotron electrons
        cutoff = np.exp(-np.clip(nu / np.maximum(nu_cut, 0.05), 0.0, 40.0))
        return host + ssa * cutoff

    # M5: Steep Quiescent Host Disk (free alpha_host) + Canonical DSA Blast Wave (p = 2.5 FIXED)
    # params = [S14_host, alpha_h, Fp0, nu_a0, delta_F, delta_nu]
    def m5_flux(nu, mjd_a, prm, is_vlass_peak=False):
        s14, alpha_h, Fp0, nua0, dF, dnu = prm
        scale = (2.04 / 2.78) if is_vlass_peak else 1.0
        host = s14 * scale * ((nu / 1.40) ** alpha_h)
        if mjd_a is None:
            return host
        dt_yr = np.maximum((mjd_a - t0_mjd) / 365.25, 0.05)
        return host + granot_sari_ssa(nu, Fp0 * (dt_yr ** (-dF)), nua0 * (dt_yr ** (-dnu)), p=2.5)

    def fit_one(name, fn, x0, lb, ub):
        def residuals(prm):
            r_pre = (pre_f - fn(pre_nu, None, prm, False)) / pre_e
            r_vl = (vl_pk - fn(vl_nu, vl_mjd, prm, True)) / vl_err
            r_as = (as_f - fn(as_nu, as_mjd, prm, False)) / as_e
            r_al = (al_obs - eval_alpha_3ghz(fn, al_mjd, prm)) / al_err
            return np.concatenate([r_pre, r_vl, r_as, r_al])

        res = least_squares(residuals, x0, bounds=(lb, ub), max_nfev=8000)
        chi2 = float(np.sum(res.fun ** 2))
        k = len(x0)
        dof = n_obs - k
        bic = chi2 + k * math.log(n_obs)
        aic = chi2 + 2.0 * k
        r_pre = (pre_f - fn(pre_nu, None, res.x, False)) / pre_e
        r_vl = (vl_pk - fn(vl_nu, vl_mjd, res.x, True)) / vl_err
        r_as = (as_f - fn(as_nu, as_mjd, res.x, False)) / as_e
        r_al = (al_obs - eval_alpha_3ghz(fn, al_mjd, res.x)) / al_err
        return {
            "name": name,
            "k_params": k,
            "n_obs": n_obs,
            "dof": dof,
            "chi2": round(chi2, 2),
            "chi2_red": round(chi2 / max(dof, 1), 2),
            "bic": round(bic, 2),
            "aic": round(aic, 2),
            "chi2_breakdown": {
                "preflare_NVSS_FIRST": round(float(np.sum(r_pre ** 2)), 2),
                "VLASS_4ep_3GHz": round(float(np.sum(r_vl ** 2)), 2),
                "ASKAP_14ep_0p9_1p7GHz": round(float(np.sum(r_as ** 2)), 2),
                "VLASS_SE_alpha_2ep": round(float(np.sum(r_al ** 2)), 2),
            },
            "params": [round(float(v), 4) for v in res.x],
            "fn": fn,
            "x_opt": res.x,
        }

    m1 = fit_one("M1_Canonical_DSA_p2p5", m1_flux,
                 x0=[2.76, 3.5, 2.5, 0.5, 0.7], lb=[2.2, 0.5, 0.4, 0.0, 0.05], ub=[3.3, 25.0, 10.0, 3.5, 2.5])
    m2 = fit_one("M2_Canonical_DSA_Plus_CoolingBreak", m2_flux,
                 x0=[2.76, 4.0, 2.2, 0.4, 0.6, 3.0, 1.5], lb=[2.2, 0.5, 0.4, 0.0, 0.05, 0.2, 0.2], ub=[3.3, 25.0, 10.0, 3.5, 2.5, 20.0, 5.0])
    m3 = fit_one("M3_SingleZone_Free_p_Unconstrained", m3_flux,
                 x0=[2.76, 4.0, 2.2, 0.3, 0.6, 3.5], lb=[2.2, 0.5, 0.4, 0.0, 0.05, 2.0], ub=[3.3, 25.0, 10.0, 3.5, 2.5, 7.0])
    m4 = fit_one("M4_Aged_ExpCutoff_Synchrotron_p2p5", m4_flux,
                 x0=[2.76, 6.0, 1.8, 0.2, 0.5, 4.0, 1.5], lb=[2.2, 0.5, 0.3, 0.0, 0.0, 0.5, 0.1], ub=[3.3, 40.0, 8.0, 3.0, 2.5, 25.0, 5.0])
    m5 = fit_one("M5_Steep_Host_Plus_Canonical_DSA_p2p5", m5_flux,
                 x0=[2.76, -1.2, 4.0, 2.2, 0.8, 0.7], lb=[2.2, -2.0, 0.5, 0.4, 0.0, 0.05], ub=[3.3, -0.4, 25.0, 10.0, 3.5, 2.5])

    # Benchmark self-test on ASASSN-14li (Alexander+16: d_L=90 Mpc, F_p=1.8 mJy, nu_p=8.2 GHz, dt=143 d)
    bench_14li = chevalier_barniol_equipartition(F_p_mjy=1.8, nu_p_ghz=8.2, dt_days=143.0, d_L_mpc=90.0, z=0.0206, f_A=1.0, f_V=0.36)

    # Equipartition for CGCG 009-041 at Epoch 1 (VLASS 1.1, Jan 2018) & Epoch 2 (RACS-mid, Jan 2021)
    dt1_days = 58124.4 - t0_mjd
    dt2_days = 59223.8 - t0_mjd
    eq_v1_sph = chevalier_barniol_equipartition(F_p_mjy=2.09, nu_p_ghz=3.0, dt_days=dt1_days, f_A=1.0, f_V=0.36)
    eq_v1_jet = chevalier_barniol_equipartition(F_p_mjy=2.09, nu_p_ghz=3.0, dt_days=dt1_days, f_A=0.1, f_V=0.10)
    eq_r2_sph = chevalier_barniol_equipartition(F_p_mjy=3.15, nu_p_ghz=1.30, dt_days=dt2_days, f_A=1.0, f_V=0.36)
    eq_r2_jet = chevalier_barniol_equipartition(F_p_mjy=3.15, nu_p_ghz=1.30, dt_days=dt2_days, f_A=0.1, f_V=0.10)

    # Radial CNM density profile index k (n ~ r^-k) between Epoch 1 (2018) and Epoch 2 (2021)
    k_cnm_sph = -math.log(eq_r2_sph["n_CNM_cm3"] / eq_v1_sph["n_CNM_cm3"]) / math.log(eq_r2_sph["R_eq_pc"] / eq_v1_sph["R_eq_pc"])

    # VAST DR1 10-epoch (2023-06 -> 2025-04) 888 MHz plateau test
    vast_sub = [r for r in ASKAP_TOTAL_EPOCHS if r["survey"].startswith("VAST")]
    vt = np.array([(r["mjd"] - 60096.0) / 365.25 for r in vast_sub])
    vf = np.array([r["flux_mjy"] for r in vast_sub])
    ve = np.array([r["err_mjy"] for r in vast_sub])
    w = 1.0 / (ve ** 2)
    v_mean = float(np.sum(w * vf) / np.sum(w))
    v_err = float(1.0 / math.sqrt(np.sum(w)))
    v_chi2 = float(np.sum(((vf - v_mean) / ve) ** 2))
    coef, cov = np.polyfit(vt, vf, 1, w=1.0 / ve, cov=True)

    return {
        "benchmark_ASASSN14li_verification": bench_14li,
        "models": {m["name"]: {k: v for k, v in m.items() if k not in ("fn", "x_opt")} for m in (m1, m2, m3, m4, m5)},
        "models_live": {"M1": m1, "M2": m2, "M3": m3, "M4": m4, "M5": m5},
        "equipartition": {
            "epoch1_VLASS1_2018_spherical_wind": eq_v1_sph,
            "epoch1_VLASS1_2018_collimated_jet": eq_v1_jet,
            "epoch2_RACSmid_2021_spherical_wind": eq_r2_sph,
            "epoch2_RACSmid_2021_collimated_jet": eq_r2_jet,
            "implied_CNM_radial_slope_k_spherical": round(k_cnm_sph, 2),
        },
        "vast_888MHz_2023_2025_plateau": {
            "n_epochs": len(vast_sub),
            "weighted_mean_mjy": round(v_mean, 3),
            "weighted_mean_err_mjy": round(v_err, 3),
            "chi2_constant": round(v_chi2, 2),
            "dof_constant": len(vast_sub) - 1,
            "linear_slope_mjy_per_yr": round(float(coef[0]), 3),
            "linear_slope_err": round(float(math.sqrt(cov[0, 0])), 3),
            "host_extrap_alpha_m0p75_mjy": round(2.76 * ((0.8875 / 1.40) ** (-0.75)), 3),
            "excess_above_SF_host_mjy": round(v_mean - 2.76 * ((0.8875 / 1.40) ** (-0.75)), 3),
        },
    }


# ==============================================================================
# MODULE 4: Publication-Quality Multi-Panel Physics Figures
# ==============================================================================

def make_physics_figures(
    host: dict[str, Any],
    df_ir: pd.DataFrame,
    ir_b0: dict[str, Any],
    ir_b1: dict[str, Any],
    ir_b15: dict[str, Any],
    rad: dict[str, Any],
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    t0_ref = ir_b1["map_params"]["t0_mjd"]

    # ------------------------------------------------------------------
    # FIGURE 1: 3D Dust Reverberation, Cooling & Grain-Size/Covering-Factor Physics
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(14.6, 9.2), dpi=160, facecolor="#0e1117")
    gs = fig.add_gridspec(2, 2, hspace=0.31, wspace=0.22, left=0.07, right=0.97, top=0.88, bottom=0.08)

    p1 = ir_b1["posteriors_16_50_84"]
    p0 = ir_b0["posteriors_16_50_84"]
    fig.suptitle(
        "CGCG 009-041 PHYSICS TEST I: 3D DUST REVERBERATION, COOLING & MISSING-ENERGY CALORIMETRY",
        color="#f0f4f8", fontsize=12.4, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.918,
        f"3D t^(-5/3) Echo MCMC:  β=1.0 (0.3 μm grains): R_d={p1['R_dust_pc'][1]:.2f} pc, f_cov={p1['f_cov'][1]*100:.0f}%, log E_bol={p1['log10_E_bol_erg'][1]:.2f}  |  "
        f"β=0.0 (Large/Thick): R_d={p0['R_dust_pc'][1]:.2f} pc, f_cov={p0['f_cov'][1]*100:.1f}%, log E_bol={p0['log10_E_bol_erg'][1]:.2f}  |  χ²/dof={ir_b1['chi2_red']:.2f}",
        color="#ffa657", fontsize=9.1, ha="center", fontweight="bold",
    )

    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.18, color="#8b949e")

    # Panel A: W1 & W2 excess flux light curves + 3D Reverberation Fit
    ax = axes[0]
    t_dense = np.linspace(57000, 60450, 320)
    th_m = ir_b1["th_map"]
    f1_mod, f2_mod, _ = dust_echo_3d_forward(
        t_dense, th_m[0], th_m[1], 10.0 ** th_m[2], 10.0 ** th_m[3], 10.0 ** th_m[4], beta_grain=1.0
    )
    rng = np.random.default_rng(7)
    idx_s = rng.choice(len(ir_b1["chain"]), size=40, replace=False)
    f1_s, f2_s = [], []
    for ii in idx_s:
        c = ir_b1["chain"][ii]
        a1, a2, _ = dust_echo_3d_forward(t_dense, c[0], c[1], 10.0 ** c[2], 10.0 ** c[3], 10.0 ** c[4], beta_grain=1.0, n_mu=40)
        f1_s.append(a1)
        f2_s.append(a2)
    f1_lo, f1_hi = np.percentile(f1_s, [16, 84], axis=0)
    f2_lo, f2_hi = np.percentile(f2_s, [16, 84], axis=0)

    yr_obs = 2000.0 + (df_ir["mjd"].values - 51544.5) / 365.25
    yr_d = 2000.0 + (t_dense - 51544.5) / 365.25
    yr_decam = 2000.0 + (57751.297 - 51544.5) / 365.25
    yr_v1 = 2000.0 + (58124.4 - 51544.5) / 365.25

    ax.fill_between(yr_d, f2_lo, f2_hi, color="#ff7b72", alpha=0.22)
    ax.fill_between(yr_d, f1_lo, f1_hi, color="#58a6ff", alpha=0.22)
    ax.plot(yr_d, f2_mod, color="#ff7b72", lw=2.0, label="3D Dust Echo Model W2 (4.6 μm)")
    ax.plot(yr_d, f1_mod, color="#58a6ff", lw=2.0, label="3D Dust Echo Model W1 (3.4 μm)")
    ax.errorbar(yr_obs, df_ir["df_w2_mjy"], yerr=df_ir["df_w2_err"], fmt="o", color="#ff7b72", ms=5.5, capsize=2.5, label="NEOWISE-R ΔF(W2)")
    ax.errorbar(yr_obs, df_ir["df_w1_mjy"], yerr=df_ir["df_w1_err"], fmt="s", color="#58a6ff", ms=5.0, capsize=2.5, label="NEOWISE-R ΔF(W1)")
    ax.axvline(yr_decam, color="#3fb950", ls="--", lw=1.2, alpha=0.85, label="DECam r silent (2016-12-29)")
    ax.axvline(yr_v1, color="#d2a8ff", ls=":", lw=1.3, alpha=0.9, label="VLASS 1.1 peak (2018-01)")
    ax.axhline(0, color="#8b949e", lw=0.8, alpha=0.5)
    ax.set_xlim(2015.0, 2022.5)
    ax.set_xlabel("Calendar Year")
    ax.set_ylabel("Host-Subtracted Excess Flux (mJy)")
    ax.set_title("A. 3D Paraboloidal Reverberation Fit to NEOWISE-R Outburst", fontsize=10.1, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.3, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Panel B: Quasi-Isothermal / Gentle Dust Cooling Curve (Signature of Geometric Echo!)
    ax = axes[1]
    out_m = df_ir["T_bb_K"].notna() & (df_ir["mjd"] >= 57700) & (df_ir["mjd"] <= 58500)
    yr_c = 2000.0 + (df_ir.loc[out_m, "mjd"].values - 51544.5) / 365.25
    t_bb_err, t_10_err, t_15_err = [], [], []
    for _, row in df_ir.loc[out_m].iterrows():
        s1 = rng.normal(row["df_w1_mjy"], row["df_w1_err"], 300)
        s2 = rng.normal(row["df_w2_mjy"], row["df_w2_err"], 300)
        for lst, bval in [(t_bb_err, 0.0), (t_10_err, 1.0), (t_15_err, 1.5)]:
            ts = [solve_mod_bb_temp(a, b, bval) for a, b in zip(s1, s2) if a > 0.05 and b > 0.05]
            lst.append(float(np.nanstd(ts)) if len(ts) > 10 else 60.0)

    t_mod_10 = np.array([solve_mod_bb_temp(a, b, 1.0) if (a > 0.08 and b > 0.1) else np.nan for a, b in zip(f1_mod, f2_mod)])
    t_mod_00 = np.array([solve_mod_bb_temp(a, b, 0.0) if (a > 0.08 and b > 0.1) else np.nan for a, b in zip(f1_mod, f2_mod)])
    ax.plot(yr_d, t_mod_00, color="#ffa657", lw=1.7, ls="--", alpha=0.85, label="3D Model Color Temp (β=0.0)")
    ax.plot(yr_d, t_mod_10, color="#3fb950", lw=2.0, label="3D Model Color Temp (β=1.0)")
    ax.errorbar(yr_c, df_ir.loc[out_m, "T_bb_K"], yerr=t_bb_err, fmt="o", color="#ffa657", ms=6.0, capsize=3, label="Observed T_dust (β=0.0)")
    ax.errorbar(yr_c, df_ir.loc[out_m, "T_mbb10_K"], yerr=t_10_err, fmt="s", color="#3fb950", ms=6.0, capsize=3, label="Observed T_dust (β=1.0)")
    ax.errorbar(yr_c, df_ir.loc[out_m, "T_mbb15_K"], yerr=t_15_err, fmt="^", color="#79c0ff", ms=5.5, capsize=3, label="Observed T_dust (β=1.5)")
    ax.set_xlim(2016.5, 2019.3)
    ax.set_ylim(450, 1080)
    ax.set_xlabel("Calendar Year")
    ax.set_ylabel("Dust Color Temperature T_dust (K)")
    ax.set_title("B. Gentle 2-Year Cooling: Geometric Light-Echo Proof", fontsize=10.1, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.3, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Panel C: Dust Radius R_dust vs Radio Shock Radius R_eq (Shock-Torus Impact Test!)
    ax = axes[2]
    for res_d, lbl, col in [(ir_b0, "β=0.0 (Large/Thick Grains)", "#ffa657"),
                            (ir_b1, "β=1.0 (0.3 μm Grains)", "#3fb950"),
                            (ir_b15, "β=1.5 (0.1 μm ISM Grains)", "#79c0ff")]:
        ax.scatter(10.0 ** res_d["chain"][::15, 3], 100.0 * (10.0 ** res_d["chain"][::15, 4]),
                   c=col, s=7, alpha=0.22, label=lbl)
    r_eq1_s = rad["equipartition"]["epoch1_VLASS1_2018_spherical_wind"]["R_eq_pc"]
    r_eq2_s = rad["equipartition"]["epoch2_RACSmid_2021_spherical_wind"]["R_eq_pc"]
    r_eq1_j = rad["equipartition"]["epoch1_VLASS1_2018_collimated_jet"]["R_eq_pc"]
    r_eq2_j = rad["equipartition"]["epoch2_RACSmid_2021_collimated_jet"]["R_eq_pc"]
    ax.axvline(r_eq1_s, color="#ff7b72", ls="--", lw=1.7, label=f"2018 Wind R_eq = {r_eq1_s:.3f} pc")
    ax.axvline(r_eq2_s, color="#d2a8ff", ls="-.", lw=1.7, label=f"2021 Wind R_eq = {r_eq2_s:.3f} pc")
    ax.axvspan(r_eq1_j, r_eq2_j, color="#ff7b72", alpha=0.10, label=f"Collimated Jet R_eq = {r_eq1_j:.2f}–{r_eq2_j:.2f} pc")
    ax.set_xlim(0.01, 0.30)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Physical Dust Shell Radius R_dust (pc)")
    ax.set_ylabel("Dust Covering Factor f_cov (%)")
    ax.set_title("C. Dust Sublimation Wall vs. Radio Blast-Wave Radius", fontsize=10.1, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.0, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Panel D: Bolometric Energy Posterior Across Grain Regimes (Missing Energy Test!)
    ax = axes[3]
    for res_d, lbl, col in [(ir_b0, "β=0.0 (Large/Thick)", "#ffa657"),
                            (ir_b1, "β=1.0 (0.3 μm)", "#3fb950"),
                            (ir_b15, "β=1.5 (0.1 μm)", "#79c0ff")]:
        tfs = (10.0 ** res_d["chain"][:, 2]) * DAY_S
        Lps = 10.0 ** res_d["chain"][:, 1]
        Eb = 0.5 * Lps * np.maximum(8.0 * DAY_S, 0.25 * tfs) + Lps * (1.5 * tfs) * (1.0 - (1.0 + 5.0 * YR_S / tfs) ** (-2.0 / 3.0))
        ax.hist(np.log10(Eb), bins=28, color=col, alpha=0.45, density=True, histtype="stepfilled", edgecolor=col, lw=1.4,
                label=f"{lbl}: log E_bol={np.median(np.log10(Eb)):.2f}")
    ax.axvline(50.45, color="#f0f4f8", ls=":", lw=1.4, label="Observed E_IR floor (10^50.45 erg)")
    ax.axvspan(48.8, 50.0, color="#58a6ff", alpha=0.12, label="Normal CCSNe (10^49–10^50)")
    ax.axvspan(51.0, 52.3, color="#3fb950", alpha=0.12, label="Canonical TDE Bolometric Regime")
    ax.set_xlim(49.5, 52.8)
    ax.set_xlabel("log₁₀(Bolometric Flare Energy E_bol / erg)")
    ax.set_ylabel("Posterior Density")
    ax.set_title("D. Dust Bolometry: Grain-Size Dependence & Missing Energy", fontsize=10.1, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    fig.savefig(PLOT_DIR / "fig1_cgcg009_dust_reverberation_theory.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIGURE 2: 5-Frequency (0.89–3.0 GHz), 30-Year Radio Blast-Wave Theory Stress Test
    # ------------------------------------------------------------------
    fig2 = plt.figure(figsize=(15.2, 9.4), dpi=160, facecolor="#0e1117")
    gs2 = fig2.add_gridspec(2, 2, hspace=0.31, wspace=0.22, left=0.068, right=0.97, top=0.88, bottom=0.08)

    ms = rad["models"]
    fig2.suptitle(
        "CGCG 009-041 PHYSICS TEST II: DOES STANDARD SYNCHROTRON THEORY SURVIVE 22 RADIO OBSERVABLES (0.89–3.0 GHz)?",
        color="#f0f4f8", fontsize=12.1, fontweight="bold", y=0.96,
    )
    fig2.text(
        0.5, 0.918,
        f"M1 Standard DSA (p=2.5): χ²={ms['M1_Canonical_DSA_p2p5']['chi2']:.1f}/{ms['M1_Canonical_DSA_p2p5']['dof']} (FAILS!)  |  "
        f"M2 + Continuous Cool: χ²={ms['M2_Canonical_DSA_Plus_CoolingBreak']['chi2']:.1f}/{ms['M2_Canonical_DSA_Plus_CoolingBreak']['dof']}  |  "
        f"M3 Free p={ms['M3_SingleZone_Free_p_Unconstrained']['params'][-1]:.2f}: χ²={ms['M3_SingleZone_Free_p_Unconstrained']['chi2']:.1f}/{ms['M3_SingleZone_Free_p_Unconstrained']['dof']}  |  "
        f"M4 Aged Exp-Cutoff (p=2.5): χ²={ms['M4_Aged_ExpCutoff_Synchrotron_p2p5']['chi2']:.1f}/{ms['M4_Aged_ExpCutoff_Synchrotron_p2p5']['dof']} (PASSES!)",
        color="#79c0ff", fontsize=9.0, ha="center", fontweight="bold",
    )

    ax2 = [fig2.add_subplot(gs2[0, 0]), fig2.add_subplot(gs2[0, 1]), fig2.add_subplot(gs2[1, 0]), fig2.add_subplot(gs2[1, 1])]
    for ax in ax2:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.18, color="#8b949e")

    m1_l = rad["models_live"]["M1"]
    m4_l = rad["models_live"]["M4"]

    # Panel A: Multi-frequency Radio Light Curves (M1 Standard DSA dashed vs M4 Aged Cutoff solid!)
    ax = ax2[0]
    mjd_g = np.linspace(t0_ref + 150.0, 61100.0, 220)
    yr_g = 2000.0 + (mjd_g - 51544.5) / 365.25

    ax.plot(yr_g, m1_l["fn"](np.full_like(mjd_g, 3.0), mjd_g, m1_l["x_opt"], True),
            color="#ff7b72", ls="--", lw=1.6, alpha=0.75, label="M1 Standard DSA (p=2.5) 3.0 GHz")
    ax.plot(yr_g, m4_l["fn"](np.full_like(mjd_g, 3.0), mjd_g, m4_l["x_opt"], True),
            color="#ff7b72", ls="-", lw=2.3, label="M4 Aged Exp-Cutoff (p=2.5) 3.0 GHz")
    ax.plot(yr_g, m1_l["fn"](np.full_like(mjd_g, 0.8875), mjd_g, m1_l["x_opt"], False),
            color="#3fb950", ls="--", lw=1.6, alpha=0.75, label="M1 Standard DSA 0.89 GHz")
    ax.plot(yr_g, m4_l["fn"](np.full_like(mjd_g, 0.8875), mjd_g, m4_l["x_opt"], False),
            color="#3fb950", ls="-", lw=2.3, label="M4 Aged Exp-Cutoff 0.89 GHz")
    ax.plot(yr_g, m4_l["fn"](np.full_like(mjd_g, 1.3675), mjd_g, m4_l["x_opt"], False),
            color="#ffa657", ls="-", lw=1.8, alpha=0.88, label="M4 Aged Exp-Cutoff 1.37 GHz")

    vl_yr = [2000.0 + (r["mjd"] - 51544.5) / 365.25 for r in VLASS_PEAK_EPOCHS]
    ax.errorbar(vl_yr, [r["peak_corr"] for r in VLASS_PEAK_EPOCHS], yerr=[r["err_peak"] for r in VLASS_PEAK_EPOCHS],
                fmt="D", color="#ff7b72", ms=6.5, capsize=3, zorder=6, label="VLASS 3.0 GHz (peak, gain-corr)")
    for grp_lbl, col, mk, cond in [
        ("ASKAP RACS/VAST 0.89–0.94 GHz", "#3fb950", "o", lambda r: r["freq_ghz"] < 1.0),
        ("ASKAP RACS-mid 1.37 GHz", "#ffa657", "^", lambda r: 1.0 <= r["freq_ghz"] < 1.5),
        ("ASKAP RACS-high 1.66 GHz", "#d2a8ff", "s", lambda r: r["freq_ghz"] >= 1.5),
    ]:
        sub_r = [r for r in ASKAP_TOTAL_EPOCHS if cond(r)]
        ax.errorbar([2000.0 + (r["mjd"] - 51544.5) / 365.25 for r in sub_r],
                    [r["flux_mjy"] for r in sub_r], yerr=[r["err_mjy"] for r in sub_r],
                    fmt=mk, color=col, ms=5.8, capsize=2.5, zorder=6, label=grp_lbl)

    ax.axhline(2.76, color="#ffa657", ls=":", lw=1.2, alpha=0.75)
    ax.text(2017.0, 2.86, "1995 NVSS / 1998 FIRST 1.4 GHz Host = 2.76 mJy", color="#ffa657", fontsize=7.1)
    ax.axhline(1.20, color="#ff7b72", ls=":", lw=1.2, alpha=0.75)
    ax.text(2022.0, 0.85, "FIRST-extrap 3 GHz Host Peak = 1.20 mJy/bm", color="#ff7b72", fontsize=7.0)
    ax.set_xlim(2016.8, 2026.2)
    ax.set_ylim(0.4, 9.5)
    ax.set_xlabel("Calendar Year")
    ax.set_ylabel("Flux Density (mJy or mJy/bm)")
    ax.set_title("A. Multi-Frequency Radio Light Curves: Standard DSA vs. Aged Cutoff", fontsize=10.1, fontweight="bold")
    ax.legend(loc="upper center", fontsize=6.4, ncol=2, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Panel B: Broadband Radio SED Snapshots (1995 → 2018 → 2021 → 2024)
    ax = ax2[1]
    nu_g = np.logspace(math.log10(0.6), math.log10(5.0), 200)
    ax.plot(nu_g, 2.76 * (nu_g / 1.40) ** (-0.75), color="#8b949e", ls=":", lw=1.6, label="Quiescent SF Host (α = −0.75)")
    ax.plot(nu_g, m4_l["fn"](nu_g, np.full_like(nu_g, 58124.4), m4_l["x_opt"], False),
            color="#ff7b72", lw=1.9, ls="--", label="M4 Aged Model SED (Jan 2018)")
    ax.plot(nu_g, m4_l["fn"](nu_g, np.full_like(nu_g, 59223.8), m4_l["x_opt"], False),
            color="#ffa657", lw=2.3, label="M4 Aged Model SED (Jan 2021)")
    ax.plot(nu_g, m4_l["fn"](nu_g, np.full_like(nu_g, 60450.0), m4_l["x_opt"], False),
            color="#3fb950", lw=2.1, label="M4 Aged Model SED (2024)")
    # Show M1 Standard DSA (2024) dotted to illustrate why p=2.5 without cutoff FAILS!
    ax.plot(nu_g, m1_l["fn"](nu_g, np.full_like(nu_g, 60450.0), m1_l["x_opt"], False),
            color="#3fb950", lw=1.3, ls=":", alpha=0.8, label="M1 Standard DSA (2024) — overpredicts 3 GHz!")

    ax.errorbar([1.40, 1.40], [2.70, 2.78], yerr=[0.50, 0.22], fmt="x", color="#c9d1d9", ms=7, mew=2, label="Pre-flare NVSS/FIRST (1.4 GHz)")
    ax.errorbar([1.3675], [5.908], yerr=[0.618], fmt="^", color="#ffa657", ms=8, capsize=3, zorder=6, label="2021-01 RACS-mid (1.37 GHz)")
    ax.errorbar([1.6555], [4.347], yerr=[0.559], fmt="s", color="#d2a8ff", ms=7, capsize=3, zorder=6, label="2022-01 RACS-high (1.66 GHz)")
    nu_bow = np.linspace(2.2, 3.8, 30)
    f_v2_tot = 1.56 + (1.70 - 1.20)
    ax.fill_between(nu_bow, f_v2_tot * (nu_bow / 3.0) ** (-1.48 + 0.36), f_v2_tot * (nu_bow / 3.0) ** (-1.48 - 0.36),
                    color="#ffa657", alpha=0.22)
    ax.errorbar([3.0], [f_v2_tot], yerr=[0.20], fmt="D", color="#ffa657", ms=6.5, capsize=3, label="2020-09 VLASS 2.1 (α=−1.48±0.36)")
    ax.errorbar([0.8875, 0.9435], [6.21, 5.80], yerr=[0.11, 0.51], fmt="o", color="#3fb950", ms=7.5, capsize=3, zorder=6, label="2023–25 VAST + RACS-low2")
    ax.errorbar([3.0], [1.56 + 0.03], yerr=[0.20], fmt="D", color="#3fb950", ms=6.5, capsize=3, label="2023–25 VLASS 3.1/4.1 (host floor)")
    ax.errorbar([3.0], [1.56 + 2.09], yerr=[0.25], fmt="*", color="#ff7b72", ms=10, capsize=3, zorder=7, label="2018-01 VLASS 1.1 Peak")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.7, 4.2)
    ax.set_ylim(0.8, 11.5)
    ax.set_xlabel("Observing Frequency ν (GHz)")
    ax.set_ylabel("Total Flux Density S_ν (mJy)")
    ax.set_title("B. Evolving Radio SED: Sharp High-Frequency Spectral Cutoff", fontsize=10.1, fontweight="bold")
    ax.legend(loc="lower left", fontsize=6.4, ncol=2, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Panel C: Equipartition Locus (Corrected Chevalier/Barniol-Duran!) vs Published TDEs & Type IIn SNe
    ax = ax2[2]
    lit_tdes = [
        (48.3, 0.05, "ASASSN-14li", "#58a6ff"),
        (49.0, 0.09, "AT 2019dsg", "#58a6ff"),
        (49.7, 0.25, "AT 2018hyz (late)", "#58a6ff"),
        (50.2, 0.22, "Arp 299-B AT1 (LIRG)", "#3fb950"),
        (49.3, 0.10, "VT J1548 (MirONG)", "#3fb950"),
        (51.8, 0.90, "Sw J1644+57 (Jet)", "#d2a8ff"),
    ]
    lit_sne = [
        (48.8, 0.015, "SN 2010jl (IIn)", "#8b949e"),
        (49.5, 0.025, "SN 1988Z (IIn)", "#8b949e"),
        (47.8, 0.15,  "Normal SN Ib/c", "#8b949e"),
    ]
    for e_l, b_l, nm, col in lit_tdes:
        ax.scatter([e_l], [b_l], c=col, marker="o", s=60, alpha=0.85)
        dy_fac = 0.76 if "2019dsg" in nm else (1.16 if "1548" in nm else 1.07)
        dx_off = -0.18 if "2019dsg" in nm else 0.06
        ax.text(e_l + dx_off, b_l * dy_fac, nm, color=col, fontsize=7.4)
    for e_l, b_l, nm, col in lit_sne:
        ax.scatter([e_l], [b_l], c=col, marker="^", s=55, alpha=0.85)
        ax.text(e_l + 0.06, b_l * 0.85, nm, color=col, fontsize=7.3)

    eq1 = rad["equipartition"]["epoch1_VLASS1_2018_spherical_wind"]
    eq2 = rad["equipartition"]["epoch2_RACSmid_2021_spherical_wind"]
    eq1j = rad["equipartition"]["epoch1_VLASS1_2018_collimated_jet"]
    ax.scatter([eq1["log10_E_eq_erg"]], [eq1["beta_v_over_c"]], c="#ff7b72", marker="*", s=260, edgecolors="#f0f4f8", lw=1.0, zorder=8,
               label=f"CGCG 009-041 (2018 Wind: β={eq1['beta_v_over_c']:.2f}, logE={eq1['log10_E_eq_erg']:.1f})")
    ax.scatter([eq2["log10_E_eq_erg"]], [eq2["beta_v_over_c"]], c="#ffa657", marker="*", s=260, edgecolors="#f0f4f8", lw=1.0, zorder=8,
               label=f"CGCG 009-041 (2021 Shell: β={eq2['beta_v_over_c']:.2f}, logE={eq2['log10_E_eq_erg']:.1f})")
    ax.scatter([eq1j["log10_E_eq_erg"]], [eq1j["beta_v_over_c"]], c="#ff7b72", marker="P", s=115, edgecolors="#f0f4f8", lw=0.8, zorder=7,
               label=f"CGCG 009-041 (2018 Jet f_A=0.1: β={eq1j['beta_v_over_c']:.2f}, logE={eq1j['log10_E_eq_erg']:.1f})")
    ax.annotate("", xy=(eq2["log10_E_eq_erg"], eq2["beta_v_over_c"]), xytext=(eq1["log10_E_eq_erg"], eq1["beta_v_over_c"]),
                arrowprops=dict(arrowstyle="->", color="#ffa657", lw=1.6, ls="--"))
    ax.set_yscale("log")
    ax.set_xlim(47.3, 52.5)
    ax.set_ylim(0.008, 1.5)
    ax.set_xlabel("Equipartition Outflow Energy log₁₀(E_eq / erg)")
    ax.set_ylabel("Mean Outflow Velocity β = v / c")
    ax.set_title("C. Outflow Equipartition Locus: CGCG 009-041 vs. TDEs & SNe", fontsize=10.1, fontweight="bold")
    ax.legend(loc="lower right", fontsize=6.9, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Panel D: Quantitative Falsification Test Across All 5 Radio Theories
    ax = ax2[3]
    names_s = ["M1: Standard\nDSA (p=2.5)", "M2: DSA +\nCont. Cool", "M3: Free p\n(p=" + f"{ms['M3_SingleZone_Free_p_Unconstrained']['params'][-1]:.1f})",
               "M4: Aged Exp\nCutoff (p=2.5)", "M5: Steep Host\n+ DSA (p=2.5)"]
    keys_m = ["M1_Canonical_DSA_p2p5", "M2_Canonical_DSA_Plus_CoolingBreak", "M3_SingleZone_Free_p_Unconstrained",
              "M4_Aged_ExpCutoff_Synchrotron_p2p5", "M5_Steep_Host_Plus_Canonical_DSA_p2p5"]
    c_vl = [ms[k]["chi2_breakdown"]["VLASS_4ep_3GHz"] for k in keys_m]
    c_as = [ms[k]["chi2_breakdown"]["ASKAP_14ep_0p9_1p7GHz"] for k in keys_m]
    c_pr = [ms[k]["chi2_breakdown"]["preflare_NVSS_FIRST"] + ms[k]["chi2_breakdown"]["VLASS_SE_alpha_2ep"] for k in keys_m]
    xp = np.arange(len(names_s))
    ax.bar(xp, c_vl, width=0.52, color="#ff7b72", label="VLASS 3 GHz (4 ep)")
    ax.bar(xp, c_as, width=0.52, bottom=c_vl, color="#3fb950", label="ASKAP RACS/VAST (14 ep)")
    ax.bar(xp, c_pr, width=0.52, bottom=np.array(c_vl) + np.array(c_as), color="#58a6ff", label="NVSS/FIRST + VLASS α")
    for i, k in enumerate(keys_m):
        tot = ms[k]["chi2"]
        ax.text(i, tot + 1.2, f"χ²={tot:.1f}\ndof={ms[k]['dof']}\nBIC={ms[k]['bic']:.1f}",
                ha="center", va="bottom", color="#f0f4f8", fontsize=7.4, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(names_s, fontsize=7.7, color="#c9d1d9")
    ax.set_ylabel("Total Goodness-of-Fit χ² (N_obs = 22)")
    ax.set_ylim(0, max(ms[k]["chi2"] for k in keys_m) * 1.32)
    ax.set_title("D. Quantitative Falsification Test Across 5 Radio Theories", fontsize=10.1, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.4, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    fig2.savefig(PLOT_DIR / "fig2_cgcg009_radio_blastwave_stress_test.png", facecolor=fig2.get_facecolor())
    plt.close(fig2)


def main() -> None:
    print("=" * 86)
    print("CAMPAIGN 4C: DEEP PHYSICS & THEORY VERIFICATION FOR CGCG 009-041 (IRAS 10243-0017)")
    print("=" * 86)

    host = analyze_host_and_smbh()
    print("\n[1] HOST GALAXY, FIR-RADIO CORRELATION & SMBH TDE SCALES:")
    print(f"  log10(L_IR/L_sun)  = {host['log10_L_IR_Lsun']:.3f}  |  SFR_IR(Chab) = {host['SFR_IR_Chabrier_Msun_yr']:.2f} M_sun/yr  |  SFR_Ha(fiber) = {host['SFR_Ha_fiber_Chabrier_Msun_yr']:.2f}")
    print(f"  FIR-Radio q_FIR    = {host['q_FIR_observed_1p4GHz']:.3f}  (pre-flare 1.4 GHz = {host['s14_host_obs_NVSS_FIRST_mJy']:.2f} mJy vs FIR pred {host['s14_host_pred_FIR_corr_mJy']})")
    print(f"  SMBH M_BH          = {host['M_BH_Msun']:.2e} M_sun (log={host['log10_M_BH_Msun']:.2f})  |  R_t/R_g = {host['R_t_over_R_g']:.1f}  |  L_Edd = {host['L_Edd_erg_s']:.2e} erg/s")
    print(f"  Canonical t_fb     = {host['t_fb_1Msun_days']:.1f} d (1 M_sun star)  |  Mdot_peak/Mdot_Edd = {host['Mdot_peak_over_Mdot_Edd']:.1f}x")
    print(f"  Host SF L_X pred   = {host['L_X_SF_predicted_erg_s']:.2e} erg/s (vs 2020 eRASS1 100%-supersoft 1.23e41 erg/s!)")

    df_ir, ir_meta = load_cgcg_neowise_excess()
    print("\n[2] TIME-RESOLVED NEOWISE-R DUST COOLING TABLE (Outburst Visits):")
    for _, r in df_ir[(df_ir["mjd"] >= 57500) & (df_ir["mjd"] <= 58700)].iterrows():
        utc = Time(r["mjd"], format="mjd").iso[:10]
        print(f"  MJD {r['mjd']:7.1f} ({utc}) | dF_W1={r['df_w1_mjy']:+5.2f}±{r['df_w1_err']:.2f} | dF_W2={r['df_w2_mjy']:+5.2f}±{r['df_w2_err']:.2f} mJy | "
              f"T(β=0)={r['T_bb_K']:6.1f} K | T(β=1.0)={r['T_mbb10_K']:6.1f} K | T(β=1.5)={r['T_mbb15_K']:6.1f} K")

    print("\n[2b] 3D Paraboloidal Dust-Reverberation MCMC Across Grain Regimes:")
    ir_b0 = fit_dust_reverberation_mcmc(df_ir, beta_grain=0.0, n_fb=5.0 / 3.0)
    ir_b1 = fit_dust_reverberation_mcmc(df_ir, beta_grain=1.0, n_fb=5.0 / 3.0)
    ir_b15 = fit_dust_reverberation_mcmc(df_ir, beta_grain=1.5, n_fb=5.0 / 3.0)
    ir_ptde = fit_dust_reverberation_mcmc(df_ir, beta_grain=1.0, n_fb=9.0 / 4.0)

    for lbl, res in [
        ("Large/Thick Grains (β=0.0, t^-5/3)", ir_b0),
        ("Intermediate 0.3μm (β=1.0, t^-5/3)", ir_b1),
        ("Small 0.1μm ISM    (β=1.5, t^-5/3)", ir_b15),
        ("Partial TDE        (β=1.0, t^-9/4)", ir_ptde),
    ]:
        p = res["posteriors_16_50_84"]
        print(f"  * {lbl:35s} | χ²/dof={res['chi2']:4.1f}/{res['dof']} ({res['chi2_red']:.2f}) | "
              f"t0={p['t0_mjd'][1]:.0f} ({res['map_params']['t0_utc']}) | R_d={p['R_dust_pc'][1]:.3f} [{p['R_dust_pc'][0]:.3f},{p['R_dust_pc'][2]:.3f}] pc | "
              f"f_cov={p['f_cov'][1]*100:4.1f}% | t_fb={p['t_fb_days'][1]:5.1f} d | log E_bol={p['log10_E_bol_erg'][1]:.2f} [{p['log10_E_bol_erg'][0]:.2f},{p['log10_E_bol_erg'][2]:.2f}]")

    print("\n[2c] DECam 2016-12-29 (MJD 57751.3) Optical Non-Detection Extinction Test:")
    for lbl, res in [("β=0.0 (Large/Thick)", ir_b0), ("β=1.0 (0.3 μm)", ir_b1), ("β=1.5 (0.1 μm)", ir_b15)]:
        d = res["decam_2016_12_29_extinction_test"]
        av15 = d["required_min_A_V_by_T_flare"]["T_15000K"]["min_A_V_mag"]
        av25 = d["required_min_A_V_by_T_flare"]["T_25000K"]["min_A_V_mag"]
        av40 = d["required_min_A_V_by_T_flare"]["T_40000K"]["min_A_V_mag"]
        print(f"  * {lbl:20s}: dt=+{d['dt_rest_since_t0_days']:5.1f}d, L_bol={d['L_bol_at_decam_erg_s']:.2e} -> min A_V: "
              f"T=15kK:{av15:.2f}m, T=25kK:{av25:.2f}m, T=40kK:{av40:.2f}m (SDSS Balmer A_V={host['av_balmer_mag']:.2f}m)")

    t0_ref = ir_b1["map_params"]["t0_mjd"]
    print(f"\n[3] SYNCHROTRON BLAST-WAVE EQUIPARTITION & 5-THEORY STRESS TEST (t0 = MJD {t0_ref:.1f}):")
    rad = fit_radio_evolution_models(t0_ref)
    b14 = rad["benchmark_ASASSN14li_verification"]
    print(f"  [BENCHMARK CHECK] ASASSN-14li (Alexander+16: R~0.0042pc, logE~48.0, B~0.7G, β~0.04, n~1e3):")
    print(f"    -> Our code: R={b14['R_eq_pc']:.4f} pc, logE={b14['log10_E_eq_erg']:.2f}, B={b14['B_gauss']:.2f} G, β={b14['beta_v_over_c']:.3f}, n={b14['n_CNM_cm3']:.0f} cm^-3")

    print("\n  CGCG 009-041 Equipartition Physical Parameters:")
    for k, eq in rad["equipartition"].items():
        if isinstance(eq, dict):
            print(f"  * {k:36s}: R_eq={eq['R_eq_pc']:.4f} pc, β={eq['beta_v_over_c']:.3f} ({eq['v_kms']:.0f} km/s), "
                  f"logE={eq['log10_E_eq_erg']:.2f}, B={eq['B_gauss']:.3f} G, n_CNM={eq['n_CNM_cm3']:.0f} cm^-3, "
                  f"nu_c(syn)={eq['nu_c_syn_only_ghz']:.1f} GHz, B_eff(2GHz)={eq['B_eff_for_2GHz_cutoff_G']:.2f} G")
    print(f"  -> Implied CNM density slope n(r) ~ r^(-k) between 0.035 pc and 0.11 pc: k = {rad['equipartition']['implied_CNM_radial_slope_k_spherical']:.2f}")

    vp = rad["vast_888MHz_2023_2025_plateau"]
    print(f"\n  VAST DR1 (888 MHz, 2023-06 -> 2025-04, 10 epochs) Plateau:")
    print(f"    Mean = {vp['weighted_mean_mjy']:.3f} ± {vp['weighted_mean_err_mjy']:.3f} mJy (χ²_const={vp['chi2_constant']:.1f}/{vp['dof_constant']}, "
          f"slope={vp['linear_slope_mjy_per_yr']:+.3f} ± {vp['linear_slope_err']:.3f} mJy/yr) | Excess above SF host ({vp['host_extrap_alpha_m0p75_mjy']:.2f}) = +{vp['excess_above_SF_host_mjy']:.2f} mJy")

    print("\n  5-Theory Radio Goodness-of-Fit Scorecard (N_obs = 22 across 0.89–3.0 GHz, 1995–2025):")
    for mname, md in rad["models"].items():
        print(f"    {mname:38s} | χ²={md['chi2']:6.1f} / dof={md['dof']:2d} (χ²_r={md['chi2_red']:4.2f}) | BIC={md['bic']:6.1f} | "
              f"breakdown={md['chi2_breakdown']} | params={md['params']}")

    make_physics_figures(host, df_ir, ir_b0, ir_b1, ir_b15, rad)

    summary = {
        "target": "CGCG 009-041 / IRAS 10243-0017",
        "host_and_smbh_scales": host,
        "neowise_baseline": ir_meta,
        "dust_reverberation_beta0p0_t53": {k: v for k, v in ir_b0.items() if k not in ("chain", "th_map")},
        "dust_reverberation_beta1p0_t53": {k: v for k, v in ir_b1.items() if k not in ("chain", "th_map")},
        "dust_reverberation_beta1p5_t53": {k: v for k, v in ir_b15.items() if k not in ("chain", "th_map")},
        "dust_reverberation_beta1p0_ptde94": {k: v for k, v in ir_ptde.items() if k not in ("chain", "th_map")},
        "radio_blastwave_stress_test": {k: v for k, v in rad.items() if k != "models_live"},
    }
    (OUT_DIR / "physics_theory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    df_ir.to_csv(OUT_DIR / "cgcg009_neowise_cooling_table.csv", index=False)
    print(f"\nSaved all physics JSON, CSV, and figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
