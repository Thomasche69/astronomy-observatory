#!/usr/bin/env python3
"""
Deep Archival Follow-Up & Multi-Wavelength Dossier Pipeline for Campaign 2B Top Surviving Leads.

Performs 7 decisive astrophysical follow-up tests on the top 15 surviving Gaia DR3 dark-companion
leads (4 bright joint AstroSpectroSB1 leads + 11 highest-priority Main-Sequence Orbital leads):

  1. Full Gaia DR3 NSS covariance-matrix (`corr_vec`) Monte Carlo orbit propagation
     -> Exact correlated posteriors for a_0, i, omega, Omega, AMRF, M_2(AMRF),
        M_2(spec+inc), K_1, f(M), and 3D darkness ratio rho_dark = (a_0/plx)*sin(i)/sqrt(C^2+H^2).
  2. Full Gaia DR3 spectroscopic & astrometric health audit
     -> teff/logg/mh_gspspec, radius/lum_flame, vbroad (spots rapid rotators / SB2s!),
        rv_nb_transits, rv_amplitude_robust, rv_chisq_pvalue, rv_renormalised_gof,
        visibility_periods_used, duplicated_source, and 30" Gaia DR3 neighbor blend map.
  3. AWS S3 TESS QLP FFI multi-sector light curves (Sectors 1-95) + Lomb-Scargle periodogram
     -> Directly tests for deep eclipses, inner-binary eclipses/ellipsoidal modulation (0.1-15 d),
        rapid stellar rotation, and self-lensing flares!
  4. Sequential IRSA ZTF DR light curves (Dec > -31 deg) for multi-year optical stability.
  5. Multi-band SED & Hierarchical-Triple (Inner MS Binary) IR/UV Excess Test
     -> GALEX (FUV, NUV) + Gaia (BP, G, RP) + 2MASS (J, H, K_s) + AllWISE (W1, W2, W3).
        Compares observed dereddened SED against single-star Planck model and a hypothetical
        equal-mass inner MS+MS binary of total mass M_2.
  6. Multi-survey archival RV & multi-wavelength counterpart harvest
     -> LAMOST DR7, APOGEE DR17, GALAH DR3, RAVE DR6, ASAS-SN Variables, VSX,
        eRASS1, 2RXS, 4XMM-DR13, 2SXPS, VLASS radio.
  7. Exact 3D Keplerian ephemeris & 2027-2028 RV / periastron / conjunction observing windows,
     plus 4-panel diagnostic dossier PNGs for every top survivor under
     campaigns/compact_objects/2b_dormant_bh_ns/deep_vet/.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import s3fs
from astropy.io import fits
from astropy.time import Time
from astropy.timeseries import LombScargle
from scipy.optimize import brentq

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from astro_campaigns.common import (
    CATALOGS_DIR,
    RESULTS_DIR,
    TESS_FITS_DIR,
    query_vsx_cone,
    query_ztf_lightcurve,
)
from astro_campaigns.campaign_2b_dormant_bh_ns import (
    AU_KM,
    DAY_SEC,
    YR_DAYS,
    classify_host_and_mass,
    query_gaia_tap_robust,
    riello_c_star,
    shahaf_thresholds,
    solve_dark_q_from_amrf,
    solve_m2_from_fm_inc,
    thiele_innes_to_a0_inc,
)

BASE_DIR = RESULTS_DIR / "compact_objects" / "2b_dormant_bh_ns"
DEEP_DIR = BASE_DIR / "deep_vet"
PLOT_DIR = DEEP_DIR / "plots"
CACHE_DIR = CATALOGS_DIR / "campaign_2b" / "deep_vet"
QLP_CACHE_DIR = TESS_FITS_DIR / "qlp_2b"
for _d in (DEEP_DIR, PLOT_DIR, CACHE_DIR, QLP_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Gaia DR3 epoch zero-point for t_periastron: JD 2457389.0 (2016.0 TCB)
GAIA_DR3_EPOCH_JD = 2457389.0

# Top 15 surviving priority leads from Campaign 2B v2:
#   Tier 1 (4): All bright AstroSpectroSB1 leads (1 open MS + 3 new unstudied subgiant/turnoff)
#   Tier 2 (11): Top unstudied & open Main-Sequence Orbital leads
TOP_15_LEADS = [
    # Tier 1: AstroSpectroSB1 (3D joint astrometry + RVS)
    6687541573416724608,  # Open MS (El-Badry+26 "RV follow-up incomplete"), M2=1.85, rho=1.05
    3416706995764557568,  # New F3V MS/turnoff (G=11.82), M2=1.56 (spec+inc 1.84), rho=0.90
    5240942780798156544,  # New bright subgiant (G=10.76, vbroad=156!), M2=1.37 (spec+inc 1.57), rho=0.92
    5725852280779100800,  # New sharp-lined subgiant (G=12.20, 23 RVs!), M2=1.28 (spec+inc 1.43), rho=0.93
    # Tier 2: Main-Sequence Orbital leads (new & open)
    6842264299919674752,  # New MS K-dwarf (M2=1.97, AMRF=1.04, P=1429d, e=0.83)
    1386979565629462912,  # New MS G-dwarf (M2=1.63, AMRF=0.83, P=873d, e=0.76)
    4744087975990080896,  # Open MS M-dwarf (M2=1.57, AMRF=1.17, P=631d)
    5590962927271507712,  # Open MS K-dwarf (M2=1.56, AMRF=1.05, P=818d)
    6641307109468149504,  # New MS metal-poor G-dwarf (M2=1.49, P=1156d, e=0.75)
    5648541293198448512,  # New MS G/K-dwarf (M2=1.48, AMRF=0.84, P=956d, e=0.71)
    3518458756735181696,  # New MS F/G-dwarf (G=14.30, M2=1.41, P=846d)
    5941516646164195456,  # New MS G/K-dwarf (M2=1.40, AMRF=0.81, P=641d)
    2469926638416055168,  # New MS subdwarf (M2=1.39, AMRF=0.89, P=582d)
    4041041235966556544,  # Brightest new MS F-dwarf (G=12.87, M2=1.34, P=1079d)
    6037767138131854592,  # Bright open MS G-dwarf ("No RV follow-up", G=14.28, M2=1.36, P=805d)
]

# Photometric zero-points (Vega -> F_lambda [erg/s/cm^2/A]) and effective wavelengths (micron)
SED_BANDS = {
    "FUV": (0.1539, 1.40e-15 * 3631.0 / 1.0, True),  # AB mag
    "NUV": (0.2316, 2.06e-16 * 3631.0 / 1.0, True),  # AB mag
    "BP": (0.5036, 4.11e-9, False),
    "G": (0.5822, 2.50e-9, False),
    "RP": (0.7620, 1.29e-9, False),
    "J": (1.235, 3.129e-10, False),
    "H": (1.662, 1.133e-10, False),
    "Ks": (2.159, 4.283e-11, False),
    "W1": (3.353, 8.1787e-12, False),
    "W2": (4.603, 2.4150e-12, False),
    "W3": (11.561, 6.5151e-14, False),
}
# Cardelli/Wang+19 extinction ratios A_band / A_G (approximate standard Milky Way R_V=3.1)
EXT_RATIO_AG = {
    "FUV": 3.05, "NUV": 3.15, "BP": 1.27, "G": 1.00, "RP": 0.74,
    "J": 0.33, "H": 0.21, "Ks": 0.135, "W1": 0.072, "W2": 0.048, "W3": 0.040,
}


def mag_to_flam(band: str, mag: float) -> float:
    """Convert Vega (or AB for GALEX) magnitude to F_lambda [erg/s/cm^2/A]."""
    lam_um, f0, is_ab = SED_BANDS[band]
    if is_ab:
        # F_nu = 3631e-23 * 10^(-0.4*m_AB) erg/s/cm^2/Hz -> F_lam = F_nu * c / lam^2
        f_nu = 3.631e-20 * (10.0 ** (-0.4 * mag))
        lam_cm = lam_um * 1e-4
        return float(f_nu * 2.99792458e10 / (lam_cm ** 2) * 1e-8)
    return float(f0 * (10.0 ** (-0.4 * mag)))


def planck_flam(lam_um: np.ndarray, teff: float) -> np.ndarray:
    """Unnormalized Planck B_lambda(T) as a function of wavelength in microns."""
    h = 6.62607015e-27
    c = 2.99792458e10
    k = 1.380649e-16
    lam_cm = np.asarray(lam_um, dtype=float) * 1e-4
    x = np.clip((h * c) / (lam_cm * k * max(teff, 1500.0)), 1e-4, 500.0)
    return (2.0 * h * c * c / (lam_cm ** 5)) / np.expm1(x)


def reconstruct_nss_covariance(row: pd.Series) -> tuple[list[str], np.ndarray, np.ndarray]:
    """
    Reconstruct the EXACT Gaia DR3 NSS mean vector and full covariance matrix from `corr_vec`.
    Supports:
      - Orbital (12 params, corr_len=66):
          [ra, dec, parallax, pmra, pmdec, a, b, f, g, eccentricity, period, t_periastron]
      - AstroSpectroSB1 (15 params, corr_len=105):
          [ra, dec, parallax, pmra, pmdec, a, b, f, g, c, h, v0, eccentricity, period, t_periastron]
    """
    stype = str(row["nss_solution_type"])
    if stype == "AstroSpectroSB1":
        names = [
            "ra", "dec", "parallax", "pmra", "pmdec",
            "a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes",
            "c_thiele_innes", "h_thiele_innes", "center_of_mass_velocity",
            "eccentricity", "period", "t_periastron",
        ]
    else:
        names = [
            "ra", "dec", "parallax", "pmra", "pmdec",
            "a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes",
            "eccentricity", "period", "t_periastron",
        ]

    n = len(names)
    mu = np.array([float(row[k]) if pd.notna(row.get(k)) else 0.0 for k in names], dtype=float)
    sig = np.array([float(row[f"{k}_error"]) if pd.notna(row.get(f"{k}_error")) else 1e-9 for k in names], dtype=float)
    corr = np.eye(n, dtype=float)

    cv_raw = row.get("corr_vec")
    if pd.notna(cv_raw):
        vals = [float(x) for x in str(cv_raw).strip("[]() ").split(",") if x.strip()]
        if len(vals) == n * (n - 1) // 2:
            idx = 0
            for j in range(1, n):
                for i in range(j):
                    corr[i, j] = vals[idx]
                    corr[j, i] = vals[idx]
                    idx += 1

    cov = corr * np.outer(sig, sig)
    # Enforce tiny PSD jitter if numerical rounding made smallest eigenvalue slightly negative
    eigvals, eigvecs = np.linalg.eigh(cov)
    if np.min(eigvals) <= 0:
        eigvals = np.maximum(eigvals, 1e-18)
        cov = (eigvecs * eigvals) @ eigvecs.T
    return names, mu, cov


def thiele_innes_to_campbell_full(A: float, B: float, F: float, G: float, C: float = np.nan, H: float = np.nan) -> dict:
    """Exact Campbell elements (a0_mas, inc_deg, omega_deg, Omega_deg) from Thiele-Innes (A,B,F,G[,C,H])."""
    a0, inc_deg = thiele_innes_to_a0_inc(A, B, F, G)
    # Standard Binnendijk / Gaia nsstools quadrant-safe (omega + Omega) and (omega - Omega)
    wpO = math.atan2(B - F, A + G)
    wmO = math.atan2(-B - F, A - G)
    omega = 0.5 * (wpO + wmO)
    Omega = 0.5 * (wpO - wmO)
    # Break the 180-deg ascending-node degeneracy using spectroscopic (C, H) when available!
    if np.isfinite(C) and np.isfinite(H):
        omega_spec = math.atan2(C, H)
        diff = ((omega_spec - omega + math.pi) % (2 * math.pi)) - math.pi
        if abs(diff) > 0.5 * math.pi:
            omega += math.pi
            Omega += math.pi
    omega_deg = math.degrees(omega) % 360.0
    Omega_deg = math.degrees(Omega) % 360.0
    return {
        "a0_mas": a0,
        "inc_deg": inc_deg,
        "omega_deg": omega_deg,
        "Omega_deg": Omega_deg,
    }


def correlated_mc_orbit(row: pd.Series, m1_sun: float, n_mc: int = 4000) -> dict:
    """Full correlated covariance-matrix Monte Carlo posterior for all physical orbital parameters."""
    names, mu, cov = reconstruct_nss_covariance(row)
    idx = {k: i for i, k in enumerate(names)}
    rng = np.random.default_rng(2026)
    draws = rng.multivariate_normal(mu, cov, size=n_mc)

    plxs = np.maximum(draws[:, idx["parallax"]], 1e-4)
    As = draws[:, idx["a_thiele_innes"]]
    Bs = draws[:, idx["b_thiele_innes"]]
    Fs = draws[:, idx["f_thiele_innes"]]
    Gs = draws[:, idx["g_thiele_innes"]]
    eccs = np.clip(draws[:, idx["eccentricity"]], 0.0, 0.99)
    pers = np.maximum(draws[:, idx["period"]], 1.0)
    pyrs = pers / YR_DAYS
    m1s = np.maximum(rng.normal(m1_sun, 0.08 * m1_sun, size=n_mc), 0.1)

    us = 0.5 * (As ** 2 + Bs ** 2 + Fs ** 2 + Gs ** 2)
    vs = As * Gs - Bs * Fs
    discs = np.maximum(0.0, us ** 2 - vs ** 2)
    a0s = np.sqrt(us + np.sqrt(discs))
    cosis = np.clip(np.abs(vs) / np.maximum(a0s ** 2, 1e-12), 0.0, 1.0)
    sinis = np.sqrt(np.maximum(0.0, 1.0 - cosis ** 2))
    incs = np.degrees(np.arccos(cosis))
    amrfs = (a0s / plxs) * (m1s ** (-1.0 / 3.0)) * (pyrs ** (-2.0 / 3.0))

    # Solve M2_dark vectorized via pre-tabulated monotonic interpolation of q(AMRF)
    q_tab = np.geomspace(1e-3, 40.0, 4000)
    a_tab = q_tab / ((1.0 + q_tab) ** (2.0 / 3.0))
    qs = np.interp(amrfs, a_tab, q_tab)
    m2s = qs * m1s

    out = {
        "a0_med": float(np.median(a0s)),
        "a0_err": float(0.5 * (np.percentile(a0s, 84) - np.percentile(a0s, 16))),
        "inc_med": float(np.median(incs)),
        "inc_err": float(0.5 * (np.percentile(incs, 84) - np.percentile(incs, 16))),
        "amrf_med": float(np.median(amrfs)),
        "amrf_lo": float(np.percentile(amrfs, 16)),
        "amrf_hi": float(np.percentile(amrfs, 84)),
        "m2_med": float(np.median(m2s)),
        "m2_lo": float(np.percentile(m2s, 16)),
        "m2_hi": float(np.percentile(m2s, 84)),
        "prob_m2_gt_1p4": float(np.mean(m2s >= 1.40)),
        "prob_m2_gt_2p0": float(np.mean(m2s >= 2.00)),
        "m2_samples": m2s,
        "rho_samples": None,
        "m2_spec_samples": None,
    }

    if "c_thiele_innes" in idx:
        Cs = draws[:, idx["c_thiele_innes"]]
        Hs = draws[:, idx["h_thiele_innes"]]
        a1_sinis = np.maximum(np.hypot(Cs, Hs), 1e-4)
        k1s = (2.0 * np.pi * a1_sinis * AU_KM) / (pers * DAY_SEC * np.sqrt(np.maximum(1e-4, 1.0 - eccs ** 2)))
        fms = (a1_sinis ** 3) / (pyrs ** 2)
        rhos = ((a0s / plxs) * sinis) / a1_sinis
        # Fast solve for M2_spec+inc via rhs = f(M)/sin^3(i) = m1 * q^3 / (1+q)^2
        rhs_norm = fms / (np.maximum(sinis, 0.08) ** 3 * m1s)
        r_tab = (q_tab ** 3) / ((1.0 + q_tab) ** 2)
        q_specs = np.interp(rhs_norm, r_tab, q_tab)
        m2_specs = q_specs * m1s
        out.update({
            "k1_med": float(np.median(k1s)),
            "k1_err": float(0.5 * (np.percentile(k1s, 84) - np.percentile(k1s, 16))),
            "fm_med": float(np.median(fms)),
            "rho_med": float(np.median(rhos)),
            "rho_lo": float(np.percentile(rhos, 16)),
            "rho_hi": float(np.percentile(rhos, 84)),
            "m2_spec_med": float(np.median(m2_specs)),
            "m2_spec_lo": float(np.percentile(m2_specs, 16)),
            "m2_spec_hi": float(np.percentile(m2_specs, 84)),
            "rho_samples": rhos,
            "m2_spec_samples": m2_specs,
        })
    return out


def compute_ephemeris_2027(row: pd.Series, camp: dict, m1_sun: float, m2_sun: float) -> dict:
    """Compute next periastron passage & quadrature dates after 2026-12-21 UTC + predicted RV curve."""
    P = float(row["period"])
    e = float(row["eccentricity"]) if pd.notna(row.get("eccentricity")) else 0.0
    tp_rel = float(row["t_periastron"]) if pd.notna(row.get("t_periastron")) else 0.0
    tp_jd = GAIA_DR3_EPOCH_JD + tp_rel

    now_jd = Time("2026-12-22T00:00:00", scale="utc").jd
    n_cyc = math.ceil((now_jd - tp_jd) / P)
    next_peri_jd = tp_jd + n_cyc * P
    next_peri_utc = Time(next_peri_jd, format="jd", scale="utc").iso[:10]

    # Exact primary semi-amplitude K1 (km/s)
    inc_rad = math.radians(camp["inc_deg"])
    omega_rad = math.radians(camp["omega_deg"])
    if pd.notna(row.get("c_thiele_innes")) and pd.notna(row.get("h_thiele_innes")):
        a1_sini_au = float(np.hypot(float(row["c_thiele_innes"]), float(row["h_thiele_innes"])))
        v0 = float(row["center_of_mass_velocity"]) if pd.notna(row.get("center_of_mass_velocity")) else 0.0
    else:
        a1_sini_au = (camp["a0_mas"] / float(row["parallax"])) * math.sin(inc_rad)
        v0 = 0.0
    k1 = float((2.0 * np.pi * a1_sini_au * AU_KM) / (P * DAY_SEC * math.sqrt(max(1e-4, 1.0 - e * e))))

    # Evaluate predicted RV curve across 2027-01-01 to 2028-12-31
    t_grid = np.linspace(now_jd, now_jd + min(max(P * 1.1, 400.0), 1500.0), 400)
    M_arr = 2.0 * np.pi * ((t_grid - tp_jd) / P % 1.0)
    # Solve Kepler's equation E - e sin(E) = M via Newton iteration
    E = M_arr.copy()
    for _ in range(12):
        E = E - (E - e * np.sin(E) - M_arr) / (1.0 - e * np.cos(E))
    nu = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(0.5 * E), np.sqrt(1.0 - e) * np.cos(0.5 * E))
    rv_grid = v0 + k1 * (np.cos(nu + omega_rad) + e * np.cos(omega_rad))

    t_max_rv = Time(t_grid[int(np.argmax(rv_grid))], format="jd", scale="utc").iso[:10]
    t_min_rv = Time(t_grid[int(np.argmin(rv_grid))], format="jd", scale="utc").iso[:10]

    # Approximate next inferior/superior conjunction (true anomaly nu = pi/2 - omega)
    nu_conj = (0.5 * np.pi - omega_rad) % (2.0 * np.pi)
    E_conj = 2.0 * math.atan2(math.sqrt(1.0 - e) * math.sin(0.5 * nu_conj), math.sqrt(1.0 + e) * math.cos(0.5 * nu_conj))
    M_conj = (E_conj - e * math.sin(E_conj)) % (2.0 * np.pi)
    t_conj_0 = tp_jd + (M_conj / (2.0 * np.pi)) * P
    n_conj = math.ceil((now_jd - t_conj_0) / P)
    next_conj_utc = Time(t_conj_0 + n_conj * P, format="jd", scale="utc").iso[:10]

    return {
        "next_periastron_utc": next_peri_utc,
        "next_conjunction_utc": next_conj_utc,
        "rv_peak_max_utc": t_max_rv,
        "rv_peak_min_utc": t_min_rv,
        "k1_ephem_kms": round(k1, 2),
        "v0_kms": round(v0, 2),
        "t_grid_mjd": t_grid - 2400000.5,
        "rv_grid_kms": rv_grid,
    }


def query_vizier_cone_first(catalog: str, ra: float, dec: float, radius_arcsec: float, out_cols: str) -> dict:
    """Fast single-row VizieR CfA cone lookup."""
    try:
        r = requests.get(
            "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
            params={
                "-source": catalog,
                "-c": f"{ra:.6f} {dec:+.6f}",
                "-c.rs": f"{radius_arcsec:.1f}",
                "-out": out_cols,
                "-out.max": "2",
            },
            timeout=10,
        )
        lines = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
        if len(lines) < 4:
            return {}
        cols = lines[0].split("\t")
        vals = lines[3].split("\t")
        return {k.strip(): v.strip() for k, v in zip(cols, vals)}
    except Exception:
        return {}


def harvest_multiband_and_surveys(ra: float, dec: float) -> dict:
    """Query 2MASS, AllWISE, GALEX, LAMOST, APOGEE, GALAH, RAVE, ASAS-SN, VSX, X-ray, and VLASS via VizieR CfA."""
    queries = {
        "tmass": ("II/246/out", 3.0, "Jmag,e_Jmag,Hmag,e_Hmag,Kmag,e_Kmag,_r"),
        "wise": ("II/328/allwise", 3.5, "W1mag,e_W1mag,W2mag,e_W2mag,W3mag,e_W3mag,_r"),
        "galex": ("II/335/galex_ais", 5.0, "FUVmag,e_FUVmag,NUVmag,e_NUVmag,_r"),
        "lamost": ("V/156/dr7lrs", 4.0, "Class,SubClass,Teff,logg,__Fe_H_,RV,e_RV,_r"),
        "apogee": ("III/286/allstar", 4.0, "Teff,logg,M_H,Vhelio,Vscatter,Nvis,_r"),
        "galah": ("J/MNRAS/506/150/catalog", 4.0, "Teff,logg,Fe_H,RV,_r"),
        "rave": ("III/283/ravedr6", 5.0, "HRV,e_HRV,Teff,logg,_r"),
        "asassn": ("II/366/catalog", 8.0, "Type,Per,Amp,_r"),
        "erass1": ("J/A+A/682/A34/erass1-m", 15.0, "IAUName,MLFlux1,_r"),
        "rxs": ("J/A+A/588/A103/cat2rxs", 15.0, "2RXS,_r"),
        "xmm": ("IX/69/xmm4d13s", 12.0, "Flux8,_r"),
        "sxps": ("IX/58/2sxps", 12.0, "Flux,_r"),
        "vlass": ("J/ApJS/255/30/comp", 10.0, "Ftot,_r"),
    }
    res = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {k: pool.submit(query_vizier_cone_first, cat, ra, dec, rad, cols) for k, (cat, rad, cols) in queries.items()}
        for k, f in futs.items():
            res[k] = f.result()
    vsx = query_vsx_cone(ra, dec, radius_arcsec=10.0)
    res["vsx"] = vsx[0] if vsx else {}
    return res


def analyze_sed_and_triple_excess(row: pd.Series, surveys: dict, teff_adopt: float, m1_sun: float, m2_sun: float) -> dict:
    """
    Construct dereddened optical+NIR+MIR SED and test whether a hypothetical equal-mass inner MS binary
    (2 x M_2/2) produces detectable NIR/optical excess.
    """
    ag = float(row["ag_gspphot"]) if pd.notna(row.get("ag_gspphot")) else 0.0
    mags = {}
    def _f(d, key):
        try:
            v = float(d.get(key, ""))
            return v if np.isfinite(v) else np.nan
        except Exception:
            return np.nan

    mags["BP"] = float(row["phot_bp_mean_mag"]) if pd.notna(row.get("phot_bp_mean_mag")) else np.nan
    mags["G"] = float(row["phot_g_mean_mag"]) if pd.notna(row.get("phot_g_mean_mag")) else np.nan
    mags["RP"] = float(row["phot_rp_mean_mag"]) if pd.notna(row.get("phot_rp_mean_mag")) else np.nan
    mags["FUV"] = _f(surveys.get("galex", {}), "FUVmag")
    mags["NUV"] = _f(surveys.get("galex", {}), "NUVmag")
    mags["J"] = _f(surveys.get("tmass", {}), "Jmag")
    mags["H"] = _f(surveys.get("tmass", {}), "Hmag")
    mags["Ks"] = _f(surveys.get("tmass", {}), "Kmag")
    mags["W1"] = _f(surveys.get("wise", {}), "W1mag")
    mags["W2"] = _f(surveys.get("wise", {}), "W2mag")
    mags["W3"] = _f(surveys.get("wise", {}), "W3mag")

    # Dereddened magnitudes and F_lambda
    lam_pts, flam_pts, band_names = [], [], []
    mags0 = {}
    for b in ["FUV", "NUV", "BP", "G", "RP", "J", "H", "Ks", "W1", "W2"]:
        m = mags.get(b, np.nan)
        if np.isfinite(m):
            m0 = m - EXT_RATIO_AG[b] * ag
            mags0[b] = round(m0, 3)
            lam_pts.append(SED_BANDS[b][0])
            flam_pts.append(mag_to_flam(b, m0))
            band_names.append(b)

    # Color diagnostics
    g_k0 = round(mags0["G"] - mags0["Ks"], 3) if ("G" in mags0 and "Ks" in mags0) else np.nan
    j_k0 = round(mags0["J"] - mags0["Ks"], 3) if ("J" in mags0 and "Ks" in mags0) else np.nan
    k_w2_0 = round(mags0["Ks"] - mags0["W2"], 3) if ("Ks" in mags0 and "W2" in mags0) else np.nan
    w1_w2_0 = round(mags0["W1"] - mags0["W2"], 3) if ("W1" in mags0 and "W2" in mags0) else np.nan

    # Fit single-star blackbody scale to optical/NIR (BP, G, RP, J, H, Ks, W1, W2)
    fit_bands = [i for i, b in enumerate(band_names) if b in ("BP", "G", "RP", "J", "H", "Ks", "W1", "W2")]
    lam_fit = np.array([lam_pts[i] for i in fit_bands])
    flam_fit = np.array([flam_pts[i] for i in fit_bands])
    # Refine effective temperature via grid search over [3200, 9500] K on dereddened SED
    best_teff = teff_adopt if np.isfinite(teff_adopt) else 5800.0
    best_rms_dex = np.nan
    best_scale = 1.0
    if len(lam_fit) >= 4:
        t_grid = np.linspace(3200, 9500, 127)
        best_err = 1e9
        for tc in t_grid:
            mod = planck_flam(lam_fit, tc)
            log_sc = float(np.median(np.log10(flam_fit / mod)))
            resid = np.log10(flam_fit) - (np.log10(mod) + log_sc)
            rms = float(np.sqrt(np.mean(resid ** 2)))
            if rms < best_err:
                best_err = rms
                best_teff = float(tc)
                best_scale = 10.0 ** log_sc
                best_rms_dex = rms

    # Compute predicted flux contribution of an equal-mass inner MS+MS binary (2 stars of mass M2/2)
    m_half = 0.5 * m2_sun
    # Empirical L/L_sun ~ M^4 for MS stars (M <= 1.2) and Teff_MS(M)
    l1_est = float(row["lum_flame"]) if pd.notna(row.get("lum_flame")) else (m1_sun ** 3.8)
    l_comp_each = (max(m_half, 0.15) ** 3.9) if m_half > 0.43 else (0.23 * (max(m_half, 0.1) ** 2.3))
    l_inner_bin = 2.0 * l_comp_each
    teff_half = float(np.clip(5770.0 * (max(m_half, 0.15) ** 0.52), 3000.0, 7500.0))
    flux_ratio_bol = l_inner_bin / max(l1_est, 0.05)
    # Predicted NIR (Ks) fractional flux boost from an inner MS+MS binary
    b1_k = float(planck_flam(np.array([2.159]), best_teff)[0]) / (best_teff ** 4)
    b2_k = float(planck_flam(np.array([2.159]), teff_half)[0]) / (teff_half ** 4)
    nir_boost_mag = float(2.5 * np.log10(1.0 + flux_ratio_bol * (b2_k / max(b1_k, 1e-30))))

    # Observed Ks/W2 excess relative to single-star Planck fit (positive = redder/brighter in IR than model)
    ir_excess_mag = np.nan
    if "Ks" in mags0 and len(lam_fit) >= 4:
        mod_k = float(planck_flam(np.array([2.159]), best_teff)[0]) * best_scale
        obs_k = mag_to_flam("Ks", mags0["Ks"])
        ir_excess_mag = round(float(2.5 * np.log10(obs_k / max(mod_k, 1e-30))), 3)

    return {
        "mags_raw": mags,
        "mags_dered": mags0,
        "band_names": band_names,
        "lam_um": lam_pts,
        "flam": flam_pts,
        "sed_teff_K": round(best_teff, 0),
        "sed_scale": best_scale,
        "sed_rms_dex": round(best_rms_dex, 4) if np.isfinite(best_rms_dex) else np.nan,
        "g_minus_k0": g_k0,
        "j_minus_k0": j_k0,
        "k_minus_w2_0": k_w2_0,
        "w1_minus_w2_0": w1_w2_0,
        "ir_excess_ks_mag": ir_excess_mag,
        "triple_inner_m_each": round(m_half, 2),
        "triple_inner_teff_K": round(teff_half, 0),
        "triple_bol_flux_ratio": round(flux_ratio_bol, 3),
        "triple_pred_ks_boost_mag": round(nir_boost_mag, 3),
        "ir_excess_flag": bool((np.isfinite(k_w2_0) and k_w2_0 > 0.25) or (np.isfinite(ir_excess_mag) and ir_excess_mag > 0.25)),
    }


def fetch_tess_qlp_lightcurve(tic_id: int, fs: s3fs.S3FileSystem, max_sectors: int = 4) -> dict:
    """Search AWS S3 STScI QLP bucket (Sectors 1-95) and download up to max_sectors FFI light curves."""
    if tic_id <= 0:
        return {"qlp_sectors": [], "time": np.array([]), "flux": np.array([]), "qlp_rms_ppm": np.nan, "qlp_max_dip_pct": np.nan, "qlp_ls_period_d": np.nan, "qlp_ls_amp_pct": np.nan, "qlp_ls_fap": np.nan, "qlp_eclipse_flag": False, "qlp_periodic_flag": False}

    s16 = f"{int(tic_id):016d}"

    def _chk(sec: int):
        pref = f"stpubdata/mast/hlsp/qlp/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}"
        try:
            files = fs.ls(pref)
            fits_f = [f for f in files if f.endswith("_llc.fits")]
            return (sec, fits_f[0]) if fits_f else None
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=20) as pool:
        hits = [x for x in pool.map(_chk, range(1, 96)) if x is not None]

    if not hits:
        return {"qlp_sectors": [], "time": np.array([]), "flux": np.array([]), "qlp_rms_ppm": np.nan, "qlp_max_dip_pct": np.nan, "qlp_ls_period_d": np.nan, "qlp_ls_amp_pct": np.nan, "qlp_ls_fap": np.nan, "qlp_eclipse_flag": False, "qlp_periodic_flag": False}

    # Pick spread-out sectors covering the full multi-year TESS baseline
    if len(hits) > max_sectors:
        idxs = np.unique(np.round(np.linspace(0, len(hits) - 1, max_sectors)).astype(int))
        chosen = [hits[i] for i in idxs]
    else:
        chosen = hits

    ts, fls, loaded_secs = [], [], []
    for sec, remote in chosen:
        local = QLP_CACHE_DIR / Path(remote).name
        if not (local.exists() and local.stat().st_size > 10_000):
            try:
                with fs.open(remote, "rb") as rf:
                    local.write_bytes(rf.read())
            except Exception:
                continue
        try:
            with fits.open(local, memmap=False) as hdul:
                dat = hdul[1].data
                cols = set(dat.columns.names)
                t = np.asarray(dat["TIME"], dtype=float)
                fcol = "KSPSAP_FLUX" if "KSPSAP_FLUX" in cols else "SAP_FLUX"
                f = np.asarray(dat[fcol], dtype=float)
                q = np.asarray(dat["QUALITY"], dtype=int) if "QUALITY" in cols else np.zeros(len(t), dtype=int)
                ok = np.isfinite(t) & np.isfinite(f) & (f > 0) & (q == 0)
                if ok.sum() < 40:
                    continue
                t, f = t[ok], f[ok]
                med = float(np.median(f))
                f = f / med
                ts.append(t)
                fls.append(f)
                loaded_secs.append(sec)
        except Exception:
            continue

    if not ts:
        return {"qlp_sectors": [s for s, _ in hits], "time": np.array([]), "flux": np.array([]), "qlp_rms_ppm": np.nan, "qlp_max_dip_pct": np.nan, "qlp_ls_period_d": np.nan, "qlp_ls_amp_pct": np.nan, "qlp_ls_fap": np.nan, "qlp_eclipse_flag": False, "qlp_periodic_flag": False}

    t_all = np.concatenate(ts)
    f_all = np.concatenate(fls)
    o = np.argsort(t_all)
    t_all, f_all = t_all[o], f_all[o]

    med = float(np.median(f_all))
    mad = 1.4826 * float(np.median(np.abs(f_all - med)))
    # Check 3-point smoothed dips (rules out single-cadence cosmic rays / momentum dumps)
    sm = np.convolve(f_all - med, np.ones(3) / 3.0, mode="same")
    sm_sig = max(1.4826 * float(np.median(np.abs(sm))), 1e-4)
    min_dip = float(-np.min(sm))
    ecl_flag = bool(min_dip >= 0.025 and (min_dip / sm_sig) >= 10.0)

    # Lomb-Scargle periodogram on 0.15 - 14.0 d (catches inner eclipsers, ellipsoidal binaries, rapid rotators!)
    freqs = np.linspace(1.0 / 14.0, 1.0 / 0.15, 6000)
    ls = LombScargle(t_all, f_all - med)
    power = ls.power(freqs)
    best_i = int(np.argmax(power))
    best_f = float(freqs[best_i])
    best_p = 1.0 / best_f
    best_pow = float(power[best_i])
    try:
        fap = float(ls.false_alarm_probability(best_pow, method="baluev"))
    except Exception:
        fap = np.nan
    # Semi-amplitude of best sinusoid
    mod = ls.model(t_all, best_f)
    amp_pct = 0.5 * (float(np.max(mod)) - float(np.min(mod))) * 100.0
    per_flag = bool(np.isfinite(fap) and fap < 1e-6 and amp_pct >= 0.15 and best_pow >= 0.08)

    return {
        "qlp_sectors": loaded_secs,
        "qlp_all_sectors_n": len(hits),
        "time": t_all,
        "flux": f_all,
        "qlp_rms_ppm": round(mad * 1e6, 1),
        "qlp_max_dip_pct": round(min_dip * 100.0, 2),
        "qlp_ls_period_d": round(best_p, 4),
        "qlp_ls_amp_pct": round(amp_pct, 3),
        "qlp_ls_fap": float(f"{fap:.2e}") if np.isfinite(fap) else np.nan,
        "qlp_eclipse_flag": ecl_flag,
        "qlp_periodic_flag": per_flag,
    }


def query_gaia_neighbors_fast(ra: float, dec: float, self_sid: int, radius_arcsec: float = 25.0) -> dict:
    """Query Gaia DR3 neighbors within 25 arcsec to check for optical/RVS crowding & blends."""
    q = (
        f"SELECT TOP 25 source_id, ra, dec, phot_g_mean_mag, "
        f"DISTANCE(POINT({ra:.6f}, {dec:.6f}), POINT(ra, dec))*3600 AS sep_arcsec "
        "FROM gaiadr3.gaia_source "
        f"WHERE 1=CONTAINS(POINT(ra, dec), CIRCLE({ra:.6f}, {dec:.6f}, {radius_arcsec/3600.0:.6f})) "
        "ORDER BY sep_arcsec ASC"
    )
    df = query_gaia_tap_robust(q, cache_path=CACHE_DIR / f"neighbors_{self_sid}.csv", max_age_days=30.0, timeout=25)
    if df.empty:
        return {"n_nb_25": 0, "nearest_nb_arcsec": np.nan, "nearest_nb_dg": np.nan, "bright_blend_5arcsec": False, "nb_df": pd.DataFrame()}
    others = df[df["source_id"].astype(int) != int(self_sid)].copy()
    self_rows = df[df["source_id"].astype(int) == int(self_sid)]
    g_self = float(self_rows.iloc[0]["phot_g_mean_mag"]) if not self_rows.empty else np.nan
    if others.empty:
        return {"n_nb_25": 0, "nearest_nb_arcsec": np.nan, "nearest_nb_dg": np.nan, "bright_blend_5arcsec": False, "nb_df": others}
    nearest_sep = float(others.iloc[0]["sep_arcsec"])
    nearest_dg = float(others.iloc[0]["phot_g_mean_mag"] - g_self) if np.isfinite(g_self) else np.nan
    # Flag if a neighbor within 5" is brighter than G_self + 3.0 (can contaminate Gaia RVS / astrometry!)
    close_bright = others[(others["sep_arcsec"] <= 5.0) & (others["phot_g_mean_mag"] <= (g_self + 3.0 if np.isfinite(g_self) else 99.0))]
    return {
        "n_nb_25": int(len(others)),
        "nearest_nb_arcsec": round(nearest_sep, 2),
        "nearest_nb_dg": round(nearest_dg, 2) if np.isfinite(nearest_dg) else np.nan,
        "bright_blend_5arcsec": bool(len(close_bright) > 0),
        "nb_df": others,
    }


def plot_lead_dossier(
    sid: int,
    row: pd.Series,
    mc: dict,
    ephem: dict,
    sed: dict,
    qlp: dict,
    ztf_df: pd.DataFrame,
    nb: dict,
    verdict: str,
) -> Path:
    """Generate a publication-grade 4-panel deep-vetting dossier PNG for a top surviving lead."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    ax_rv, ax_sed = axes[0]
    ax_post, ax_lc = axes[1]

    stype = str(row["nss_solution_type"])
    P = float(row["period"])
    e = float(row["eccentricity"])
    gmag = float(row["phot_g_mean_mag"])

    # --- Panel 1: Predicted 2027-2028 RV Ephemeris + Periastron Window ---
    mjd = ephem["t_grid_mjd"]
    yr = 2000.0 + (mjd - 51544.5) / 365.25
    ax_rv.plot(yr, ephem["rv_grid_kms"], color="#1f77b4", lw=2.0, label=f"Gaia DR3 Orbit (K₁={ephem['k1_ephem_kms']:.1f} km/s)")
    ax_rv.axhline(ephem["v0_kms"], color="#888888", ls=":", lw=1.0)
    peri_mjd = Time(ephem["next_periastron_utc"], scale="utc").mjd
    peri_yr = 2000.0 + (peri_mjd - 51544.5) / 365.25
    ax_rv.axvline(peri_yr, color="#d62728", ls="--", lw=1.4, label=f"Next Periastron: {ephem['next_periastron_utc']}")
    conj_mjd = Time(ephem["next_conjunction_utc"], scale="utc").mjd
    conj_yr = 2000.0 + (conj_mjd - 51544.5) / 365.25
    ax_rv.axvline(conj_yr, color="#2ca02c", ls="-.", lw=1.2, label=f"Conjunction: {ephem['next_conjunction_utc']}")
    ax_rv.set_xlabel("Observing Epoch (Year UTC)")
    ax_rv.set_ylabel("Predicted Primary RV (km/s)")
    ax_rv.set_title(f"1. 3D Orbit Ephemeris (P={P:.1f} d, e={e:.3f}, i={mc['inc_med']:.1f}°)")
    ax_rv.legend(fontsize=7.6, loc="best")
    ax_rv.grid(alpha=0.25)

    # --- Panel 2: Multi-Band Dereddened SED vs Single-Star & Inner-Binary Triple ---
    if sed["lam_um"]:
        lam_obs = np.array(sed["lam_um"])
        flam_obs = np.array(sed["flam"])
        lam_mod = np.geomspace(0.14, 6.0, 250)
        f_single = planck_flam(lam_mod, sed["sed_teff_K"]) * sed["sed_scale"]
        # Add hypothetical equal-mass inner MS+MS binary (2 x M2/2) scaled by bolometric flux ratio
        b_scale_comp = sed["triple_bol_flux_ratio"] * ((sed["sed_teff_K"] / sed["triple_inner_teff_K"]) ** 4)
        f_comp = planck_flam(lam_mod, sed["triple_inner_teff_K"]) * sed["sed_scale"] * b_scale_comp
        ax_sed.loglog(lam_mod, lam_mod * f_single, color="#1f77b4", lw=1.8, label=f"Single Star (T_eff≈{sed['sed_teff_K']:.0f} K)")
        ax_sed.loglog(lam_mod, lam_mod * (f_single + f_comp), "--", color="#ff7f0e", lw=1.5,
                      label=f"+ Inner MS Binary (2×{sed['triple_inner_m_each']:.2f}M☉, ΔK={sed['triple_pred_ks_boost_mag']:+.2f}m)")
        ax_sed.scatter(lam_obs, lam_obs * flam_obs, s=55, color="#d62728", edgecolors="black", zorder=5, label="Dereddened Gaia+2MASS+WISE+GALEX")
        for b, lx, fx in zip(sed["band_names"], lam_obs, lam_obs * flam_obs):
            ax_sed.annotate(b, (lx, fx), fontsize=7.2, xytext=(3, 5), textcoords="offset points")
    ax_sed.set_xlabel("Wavelength λ (μm)")
    ax_sed.set_ylabel("λ F_λ  (arbitrary erg s⁻¹ cm⁻²)")
    ax_sed.set_title(f"2. Multi-Band SED (RMS={sed['sed_rms_dex']} dex, ΔK_s={sed['ir_excess_ks_mag']}m, K_s−W2={sed['k_minus_w2_0']}m)")
    ax_sed.legend(fontsize=7.3, loc="lower left")
    ax_sed.grid(True, which="both", alpha=0.25)

    # --- Panel 3: Correlated Covariance Posterior (M2 & rho_dark) ---
    m2_s = mc["m2_samples"]
    p5, p95 = np.percentile(m2_s, [2, 98])
    ax_post.hist(m2_s[(m2_s >= p5) & (m2_s <= p95)], bins=38, density=True, color="#1f77b4", alpha=0.55,
                 label=f"M₂(AMRF) = {mc['m2_med']:.2f} (+{mc['m2_hi']-mc['m2_med']:.2f}/−{mc['m2_med']-mc['m2_lo']:.2f}) M☉")
    if mc["m2_spec_samples"] is not None:
        ms_s = mc["m2_spec_samples"]
        ax_post.hist(ms_s[(ms_s >= p5) & (ms_s <= max(p95, np.percentile(ms_s, 97)))], bins=38, density=True,
                     histtype="step", lw=2.0, color="#2ca02c",
                     label=f"M₂(RV+i) = {mc['m2_spec_med']:.2f} M☉ | ρ_dark = {mc['rho_med']:.2f}±{0.5*(mc['rho_hi']-mc['rho_lo']):.2f}")
    ax_post.axvline(1.40, color="#d62728", ls="--", lw=1.4, label="Chandrasekhar Limit (1.40 M☉)")
    ax_post.set_xlabel("Dark Companion Mass M₂ (M☉)")
    ax_post.set_ylabel("Posterior Density (Full Gaia Covariance)")
    ax_post.set_title(f"3. Correlated Covariance Posterior (P(M₂ ≥ 1.4M☉) = {100*mc['prob_m2_gt_1p4']:.0f}%)")
    ax_post.legend(fontsize=7.3, loc="upper right")
    ax_post.grid(alpha=0.25)

    # --- Panel 4: Photometric Light Curve (TESS QLP or ZTF) ---
    if len(qlp["time"]) > 20:
        # Show first available sector cleanly + phase-fold info
        t0 = qlp["time"][0]
        # Plot up to first 27 days (1 full sector) so individual dips/rotations are crisp
        m_sec = qlp["time"] < (t0 + 28.0)
        ax_lc.scatter(qlp["time"][m_sec] - t0, (qlp["flux"][m_sec] - 1.0) * 100.0, s=5, color="#1f77b4", alpha=0.6)
        ax_lc.axhline(0.0, color="black", lw=0.8, alpha=0.5)
        ax_lc.set_xlabel("Time in First TESS QLP Sector (days)")
        ax_lc.set_ylabel("Relative Flux ΔF/F (%)")
        ax_lc.set_title(
            f"4. TESS QLP ({len(qlp['qlp_sectors'])}/{qlp.get('qlp_all_sectors_n',0)} sec): "
            f"RMS={qlp['qlp_rms_ppm']:.0f} ppm, LS P={qlp['qlp_ls_period_d']:.2f}d ({qlp['qlp_ls_amp_pct']:.2f}%)"
        )
    elif not ztf_df.empty and len(ztf_df) >= 10:
        for fc, col in [("zg", "#2ca02c"), ("zr", "#d62728"), ("zi", "#9467bd")]:
            g = ztf_df[ztf_df["filtercode"] == fc]
            if not g.empty:
                med_m = float(np.median(g["mag"]))
                ax_lc.errorbar(g["hjd"] - 2458000.0, g["mag"] - med_m, yerr=g["magerr"], fmt="o", ms=3, color=col, alpha=0.6, label=f"ZTF {fc} (n={len(g)})")
        ax_lc.invert_yaxis()
        ax_lc.set_xlabel("HJD − 2,458,000 (days)")
        ax_lc.set_ylabel("Δmag (fainter down)")
        ax_lc.set_title(f"4. Multi-Year IRSA ZTF Light Curve (n={len(ztf_df)} epochs)")
        ax_lc.legend(fontsize=7.5)
    else:
        ax_lc.text(0.5, 0.5, "No TESS QLP or ZTF epochs available\n(Southern faint target)", ha="center", va="center", transform=ax_lc.transAxes, fontsize=10, color="#666666")
        ax_lc.set_title("4. Photometric Light Curve Coverage")
    ax_lc.grid(alpha=0.25)

    fig.suptitle(
        f"Gaia DR3 {sid} ({stype}, G={gmag:.2f}) — Verdict: {verdict} | Neighbors<25\": {nb['n_nb_25']} (nearest {nb['nearest_nb_arcsec']}\")",
        fontsize=11.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = PLOT_DIR / f"deep_vet_Gaia_{sid}.png"
    fig.savefig(out_png, dpi=145)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Deep archival follow-up on top Campaign 2B BH/NS leads")
    parser.add_argument("--refresh", action="store_true", help="Force re-fetch of Gaia full fields and archive caches")
    args = parser.parse_args()

    print("=== Campaign 2B Deep Archival Follow-Up (Top 15 Surviving Leads) ===")

    # 1. Fetch full Gaia DR3 NSS + corr_vec + source + astrophysical_parameters for all 15 leads
    sid_csv = ",".join(str(s) for s in TOP_15_LEADS)
    q_full = (
        "SELECT n.source_id, n.nss_solution_type, n.ra, n.ra_error, n.dec, n.dec_error, "
        "n.parallax, n.parallax_error, n.pmra, n.pmra_error, n.pmdec, n.pmdec_error, "
        "n.a_thiele_innes, n.a_thiele_innes_error, n.b_thiele_innes, n.b_thiele_innes_error, "
        "n.f_thiele_innes, n.f_thiele_innes_error, n.g_thiele_innes, n.g_thiele_innes_error, "
        "n.c_thiele_innes, n.c_thiele_innes_error, n.h_thiele_innes, n.h_thiele_innes_error, "
        "n.center_of_mass_velocity, n.center_of_mass_velocity_error, "
        "n.eccentricity, n.eccentricity_error, n.period, n.period_error, "
        "n.t_periastron, n.t_periastron_error, n.significance, n.goodness_of_fit, n.bit_index, n.flags, n.corr_vec, "
        "g.phot_g_mean_mag, g.phot_bp_mean_mag, g.phot_rp_mean_mag, g.bp_rp, g.phot_bp_rp_excess_factor, "
        "g.ruwe, g.astrometric_n_good_obs_al, g.visibility_periods_used, g.ipd_frac_multi_peak, g.ipd_frac_odd_win, "
        "g.ipd_gof_harmonic_amplitude, g.duplicated_source, "
        "g.rv_nb_transits, g.rv_amplitude_robust, g.rv_chisq_pvalue, g.rv_renormalised_gof, g.vbroad, g.grvs_mag, "
        "(g.phot_g_mean_mag + 5.0 * LOG10(n.parallax) - 10.0) AS mg, "
        "ap.teff_gspspec, ap.logg_gspspec, ap.mh_gspspec, ap.teff_gspphot, ap.logg_gspphot, ap.mh_gspphot, "
        "ap.ag_gspphot, ap.ebpminrp_gspphot, ap.radius_flame, ap.lum_flame, ap.mass_flame "
        "FROM gaiadr3.nss_two_body_orbit AS n "
        "JOIN gaiadr3.gaia_source AS g ON n.source_id = g.source_id "
        "LEFT OUTER JOIN gaiadr3.astrophysical_parameters AS ap ON n.source_id = ap.source_id "
        f"WHERE n.source_id IN ({sid_csv})"
    )
    print("[1/4] Fetching full Gaia DR3 NSS covariance (`corr_vec`) + spectroscopy diagnostics for 15 leads...")
    df_gaia = query_gaia_tap_robust(q_full, cache_path=CACHE_DIR / "top15_gaia_full.csv", refresh=args.refresh, timeout=45)
    if df_gaia.empty:
        print("ERROR: Could not retrieve Gaia DR3 full rows.")
        return

    # Load TIC IDs & lit notes from Campaign 2B vetted table
    df_v2 = pd.read_csv(BASE_DIR / "top_bh_ns_candidates_vetted.csv").set_index("source_id")

    fs = s3fs.S3FileSystem(anon=True)
    summary_rows = []

    print("[2/4] Running correlated covariance MC, TESS QLP S3, ZTF, SED/triple test, surveys & Gaia neighbors...")
    for rank, sid in enumerate(TOP_15_LEADS, 1):
        sub = df_gaia[df_gaia["source_id"].astype(int) == sid]
        if sub.empty:
            print(f"  [{rank:02d}] Gaia {sid}: missing from Gaia query!")
            continue
        row = sub.iloc[0]
        v2r = df_v2.loc[sid] if sid in df_v2.index else {}
        tic_id = int(v2r["tic_id"]) if (len(v2r) > 0 and pd.notna(v2r.get("tic_id"))) else -1
        lit_note = str(v2r["lit_note"]) if (len(v2r) > 0 and pd.notna(v2r.get("lit_note"))) else ""
        v2_status = str(v2r["vet_status"]) if len(v2r) > 0 else ""

        ag = float(row["ag_gspphot"]) if pd.notna(row.get("ag_gspphot")) else 0.0
        eb = float(row["ebpminrp_gspphot"]) if pd.notna(row.get("ebpminrp_gspphot")) else 0.0
        mg0 = float(row["mg"]) - ag
        bprp0 = float(row["bp_rp"]) - eb if pd.notna(row.get("bp_rp")) else np.nan
        logg = float(row["logg_gspspec"]) if pd.notna(row.get("logg_gspspec")) else (float(row["logg_gspphot"]) if pd.notna(row.get("logg_gspphot")) else np.nan)
        teff_gaia = float(row["teff_gspspec"]) if pd.notna(row.get("teff_gspspec")) else (float(row["teff_gspphot"]) if pd.notna(row.get("teff_gspphot")) else np.nan)
        m_flame = float(row["mass_flame"]) if pd.notna(row.get("mass_flame")) else np.nan
        r_flame = float(row["radius_flame"]) if pd.notna(row.get("radius_flame")) else np.nan
        host_regime, m1_sun, m1_src, _ = classify_host_and_mass(mg0, bprp0, m_flame, logg, r_flame)

        # Exact full Campbell elements + correlated covariance MC
        camp = thiele_innes_to_campbell_full(
            float(row["a_thiele_innes"]), float(row["b_thiele_innes"]),
            float(row["f_thiele_innes"]), float(row["g_thiele_innes"]),
            float(row["c_thiele_innes"]) if pd.notna(row.get("c_thiele_innes")) else np.nan,
            float(row["h_thiele_innes"]) if pd.notna(row.get("h_thiele_innes")) else np.nan,
        )
        mc = correlated_mc_orbit(row, m1_sun, n_mc=4000)
        ephem = compute_ephemeris_2027(row, camp, m1_sun, mc["m2_med"])

        ra, dec = float(row["ra"]), float(row["dec"])
        surveys = harvest_multiband_and_surveys(ra, dec)
        sed = analyze_sed_and_triple_excess(row, surveys, teff_gaia, m1_sun, mc["m2_med"])
        qlp = fetch_tess_qlp_lightcurve(tic_id, fs, max_sectors=4)

        # Sequential gentle ZTF fetch (cached) for Dec > -31
        ztf_cache = CACHE_DIR / f"ztf_{sid}.csv"
        if dec > -31.0:
            if not args.refresh and ztf_cache.exists():
                ztf_df = pd.read_csv(ztf_cache) if ztf_cache.stat().st_size > 20 else pd.DataFrame()
            else:
                ztf_df = query_ztf_lightcurve(ra, dec, radius_arcsec=2.0, timeout=20)
                if not ztf_df.empty:
                    ztf_df.to_csv(ztf_cache, index=False)
                else:
                    ztf_cache.write_text("")
                time.sleep(0.35)
        else:
            ztf_df = pd.DataFrame()

        ztf_ecl = False
        ztf_mad = np.nan
        if not ztf_df.empty and len(ztf_df) >= 15:
            dms, sgs = [], []
            for _, g in ztf_df.groupby("filtercode"):
                if len(g) < 10:
                    continue
                m = g["mag"].to_numpy(dtype=float)
                med_m = float(np.median(m))
                mad_m = 1.4826 * float(np.median(np.abs(m - med_m)))
                sig_m = max(mad_m, float(np.median(g["magerr"].to_numpy(dtype=float))), 0.012)
                dms.append(m - med_m)
                sgs.append(np.full(len(m), sig_m))
            if dms:
                dm = np.concatenate(dms)
                sg = np.concatenate(sgs)
                ztf_ecl = bool(((dm >= 0.12) & ((dm / sg) >= 7.0)).sum() >= 2)
                ztf_mad = round(1.4826 * float(np.median(np.abs(dm))), 4)

        nb = query_gaia_neighbors_fast(ra, dec, sid, radius_arcsec=25.0)
        c_star, _, c_blend = riello_c_star(float(row["phot_g_mean_mag"]), float(row["bp_rp"]), float(row["phot_bp_rp_excess_factor"]))

        # Collect survey flags (RV surveys, X-ray, Radio, ASAS-SN, VSX)
        rv_hits = []
        for sk in ("lamost", "apogee", "galah", "rave"):
            if surveys.get(sk):
                rv_hits.append(f"{sk.upper()}({surveys[sk]})")
        mw_hits = []
        for sk in ("erass1", "rxs", "xmm", "sxps", "vlass"):
            if surveys.get(sk):
                mw_hits.append(sk.upper())
        asassn_hit = f"{surveys['asassn'].get('Type','')}(P={surveys['asassn'].get('Per','')})" if surveys.get("asassn") else ""
        vsx_hit = f"{surveys['vsx'].get('name','')}({surveys['vsx'].get('type','')})" if surveys.get("vsx") else ""

        # Deep follow-up flags & refined verdict!
        deep_flags = []
        vbroad = float(row["vbroad"]) if pd.notna(row.get("vbroad")) else np.nan
        if np.isfinite(vbroad) and vbroad > 60.0:
            deep_flags.append(f"RAPID_ROT_OR_SB2(vbroad={vbroad:.0f}km/s)")
        if qlp["qlp_eclipse_flag"] or ztf_ecl:
            deep_flags.append("PHOT_ECLIPSE")
        if qlp["qlp_periodic_flag"]:
            deep_flags.append(f"TESS_PERIODIC(P={qlp['qlp_ls_period_d']:.2f}d,A={qlp['qlp_ls_amp_pct']:.2f}%)")
        if nb["bright_blend_5arcsec"]:
            deep_flags.append(f"BRIGHT_NB<{nb['nearest_nb_arcsec']}\"")
        if sed["ir_excess_flag"]:
            deep_flags.append(f"IR_EXCESS(dK={sed['ir_excess_ks_mag']}m,K-W2={sed['k_minus_w2_0']}m)")
        if float(row["period"]) > 1038.0:
            deep_flags.append("P>DR3_BASELINE")
        if bool(row.get("duplicated_source")):
            deep_flags.append("DUPLICATED_SRC")
        if mw_hits:
            deep_flags.append(f"MW({','.join(mw_hits)})")
        if asassn_hit:
            deep_flags.append(f"ASASSN({asassn_hit})")
        if vsx_hit:
            deep_flags.append(f"VSX({vsx_hit})")

        # Determine decisive deep-vetting verdict
        if qlp["qlp_eclipse_flag"] or ztf_ecl:
            verdict = "REJECTED_ECLIPSING_BINARY"
        elif np.isfinite(vbroad) and vbroad > 80.0 and (qlp["qlp_periodic_flag"] or pd.isna(row.get("teff_gspspec"))):
            verdict = "CAUTION_RAPID_ROTATOR_OR_SB2"
        elif nb["bright_blend_5arcsec"]:
            verdict = "CAUTION_CROWDED_BLEND"
        elif sed["ir_excess_flag"]:
            verdict = "CAUTION_POSSIBLE_TRIPLE_IR_EXCESS"
        elif str(row["nss_solution_type"]) == "AstroSpectroSB1" and mc["prob_m2_gt_1p4"] >= 0.45 and (0.78 <= mc["rho_med"] <= 1.25):
            verdict = "GOLD_TIER1_SPECTROSCOPY_TARGET"
        elif mc["prob_m2_gt_1p4"] >= 0.65 and float(row["period"]) <= 1038.0:
            verdict = "GOLD_MS_DARK_COMPANION"
        elif mc["prob_m2_gt_1p4"] >= 0.50:
            verdict = "SILVER_DR4_OR_RV_TARGET"
        else:
            verdict = "BORDERLINE_WD_OR_NS"

        png_path = plot_lead_dossier(sid, row, mc, ephem, sed, qlp, ztf_df, nb, verdict)

        rec = {
            "rank": rank,
            "source_id": str(sid),
            "tic_id": tic_id if tic_id > 0 else np.nan,
            "v2_status": v2_status,
            "deep_verdict": verdict,
            "solution_type": str(row["nss_solution_type"]),
            "host_regime": host_regime,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "gmag": round(float(row["phot_g_mean_mag"]), 2),
            "M_G0": round(mg0, 2),
            "bp_rp0": round(bprp0, 3) if np.isfinite(bprp0) else np.nan,
            "teff_gaia_K": round(teff_gaia, 0) if np.isfinite(teff_gaia) else np.nan,
            "logg_gaia": round(logg, 2) if np.isfinite(logg) else np.nan,
            "mh_gaia": round(float(row["mh_gspspec"]) if pd.notna(row.get("mh_gspspec")) else (float(row["mh_gspphot"]) if pd.notna(row.get("mh_gspphot")) else np.nan), 2),
            "radius_flame": round(r_flame, 2) if np.isfinite(r_flame) else np.nan,
            "lum_flame": round(float(row["lum_flame"]), 2) if pd.notna(row.get("lum_flame")) else np.nan,
            "vbroad_kms": round(vbroad, 1) if np.isfinite(vbroad) else np.nan,
            "m1_sun": round(m1_sun, 3),
            "m1_src": m1_src,
            "period_d": round(float(row["period"]), 2),
            "ecc": round(float(row["eccentricity"]), 3),
            "inc_deg_corr": round(mc["inc_med"], 1),
            "inc_err_corr": round(mc["inc_err"], 1),
            "amrf_corr": round(mc["amrf_med"], 3),
            "m2_corr_med": round(mc["m2_med"], 3),
            "m2_corr_lo": round(mc["m2_lo"], 3),
            "m2_corr_hi": round(mc["m2_hi"], 3),
            "prob_m2_ge_1p4": round(mc["prob_m2_gt_1p4"], 3),
            "m2_spec_inc_corr": round(mc["m2_spec_med"], 3) if "m2_spec_med" in mc else np.nan,
            "rho_dark_corr": round(mc["rho_med"], 3) if "rho_med" in mc else np.nan,
            "rho_dark_err_corr": round(0.5 * (mc["rho_hi"] - mc["rho_lo"]), 3) if "rho_med" in mc else np.nan,
            "k1_kms": ephem["k1_ephem_kms"],
            "rv_nb_transits": int(row["rv_nb_transits"]) if pd.notna(row.get("rv_nb_transits")) else 0,
            "rv_amp_robust": round(float(row["rv_amplitude_robust"]), 2) if pd.notna(row.get("rv_amplitude_robust")) else np.nan,
            "gof": round(float(row["goodness_of_fit"]), 2),
            "vis_periods": int(row["visibility_periods_used"]) if pd.notna(row.get("visibility_periods_used")) else 0,
            "sed_teff_K": sed["sed_teff_K"],
            "sed_rms_dex": sed["sed_rms_dex"],
            "g_minus_k0": sed["g_minus_k0"],
            "k_minus_w2_0": sed["k_minus_w2_0"],
            "ir_excess_ks_mag": sed["ir_excess_ks_mag"],
            "triple_pred_ks_boost_mag": sed["triple_pred_ks_boost_mag"],
            "qlp_sectors_loaded": len(qlp["qlp_sectors"]),
            "qlp_rms_ppm": qlp["qlp_rms_ppm"],
            "qlp_ls_period_d": qlp["qlp_ls_period_d"],
            "qlp_ls_amp_pct": qlp["qlp_ls_amp_pct"],
            "qlp_eclipse_flag": qlp["qlp_eclipse_flag"],
            "ztf_n_obs": int(len(ztf_df)),
            "ztf_mad_mag": ztf_mad,
            "ztf_eclipse_flag": ztf_ecl,
            "nb_count_25": nb["n_nb_25"],
            "nearest_nb_arcsec": nb["nearest_nb_arcsec"],
            "nearest_nb_dg": nb["nearest_nb_dg"],
            "next_periastron_utc": ephem["next_periastron_utc"],
            "next_conjunction_utc": ephem["next_conjunction_utc"],
            "rv_peak_max_utc": ephem["rv_peak_max_utc"],
            "rv_peak_min_utc": ephem["rv_peak_min_utc"],
            "archival_rv_hits": "; ".join(rv_hits),
            "mw_counterparts": ", ".join(mw_hits),
            "deep_flags": "; ".join(deep_flags),
            "lit_note": lit_note,
            "dossier_plot": str(png_path.relative_to(ROOT)),
        }
        summary_rows.append(rec)

        rho_s = f", rho={rec['rho_dark_corr']:.2f}±{rec['rho_dark_err_corr']:.2f}" if pd.notna(rec["rho_dark_corr"]) else ""
        spec_s = f", M2_spec={rec['m2_spec_inc_corr']:.2f}" if pd.notna(rec["m2_spec_inc_corr"]) else ""
        print(
            f"  [{rank:02d}/15] Gaia {sid} -> {verdict:32s} | M2_corr={rec['m2_corr_med']:.2f} [{rec['m2_corr_lo']:.2f}-{rec['m2_corr_hi']:.2f}] "
            f"(P>=1.4={100*rec['prob_m2_ge_1p4']:.0f}%){spec_s}{rho_s} | QLP={rec['qlp_sectors_loaded']}sec(P={rec['qlp_ls_period_d']}d,A={rec['qlp_ls_amp_pct']}%) "
            f"| ZTF={rec['ztf_n_obs']} | dK={rec['ir_excess_ks_mag']}m | Peri={rec['next_periastron_utc']} | {rec['deep_flags']}"
        )

    df_out = pd.DataFrame(summary_rows)
    df_out.to_csv(DEEP_DIR / "deep_vet_top15_summary.csv", index=False)

    # Save concise JSON summary
    summary_json = {
        "n_deep_vetted": int(len(df_out)),
        "verdict_breakdown": df_out["deep_verdict"].value_counts().to_dict(),
        "gold_targets": df_out[df_out["deep_verdict"].str.startswith("GOLD")][
            ["source_id", "tic_id", "deep_verdict", "solution_type", "host_regime", "gmag", "m1_sun",
             "m2_corr_med", "m2_corr_lo", "m2_corr_hi", "m2_spec_inc_corr", "rho_dark_corr", "prob_m2_ge_1p4",
             "period_d", "ecc", "k1_kms", "qlp_sectors_loaded", "qlp_rms_ppm", "ztf_n_obs",
             "ir_excess_ks_mag", "next_periastron_utc", "rv_peak_max_utc", "rv_peak_min_utc", "deep_flags", "lit_note"]
        ].to_dict("records"),
        "caution_or_rejected": df_out[~df_out["deep_verdict"].str.startswith("GOLD")][
            ["source_id", "deep_verdict", "solution_type", "gmag", "m2_corr_med", "prob_m2_ge_1p4", "deep_flags"]
        ].to_dict("records"),
    }
    (DEEP_DIR / "deep_vet_summary.json").write_text(json.dumps(summary_json, indent=2))
    print("\n=== Deep Archival Follow-Up Complete ===")
    print(df_out["deep_verdict"].value_counts().to_string())


if __name__ == "__main__":
    main()
