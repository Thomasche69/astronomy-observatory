#!/usr/bin/env python3
"""
Campaign 4A: Joint ZTF + 10.5-Year NEOWISE-R Hunt for Unreported Tidal Disruption Events (TDEs),
Delayed Mid-Infrared Dust Echoes & Extreme Extragalactic Transients.

Architecture:
  Stage 0 — Benchmark Recovery Verification:
    Runs the exact pipeline on 3 canonical published TDE benchmarks:
      * TDE 2019qiz (ZTF19abzrhgq) — Dusty nearby TDE with strong delayed mid-IR dust echo
      * TDE 2019dsg (ZTF19aapreis) — IceCube-associated TDE with textbook ~176d NEOWISE echo
      * TDE 2021ehb (ZTF21aanxhjv) — Dust-poor optical TDE control (flat ~0.02 mag IR baseline)

  Stage 1 — Dual-Classifier Live ALeRCE ZTF Harvest:
    Queries ALeRCE's forced-photometry Transformer (`LC_classifier_ATAT_forced_phot(beta)`)
    and Bayesian Hierarchical Random Forest (`lc_classifier_BHRF_forced_phot`) across multiple
    probability tiers for TDE and SLSN candidates in the ZTF–NEOWISE overlap epoch (MJD 58200–60250)
    plus recent bright candidates (MJD 60250–61400). Applies Galactic latitude (|b| >= 15 deg) and
    extended-host (`stellar == False`) pre-filters.

  Stage 2 — ZTF Optical Light-Curve Physics & Rees/Phinney Fallback Modeling:
    Fetches full positive-difference ZTF `g` and `r` photometry, measures nuclear offset (`distnr`),
    single-episode flare concentration (`flare_frac_365d`), peak blue color `(g - r)_peak`, color
    cooling slope `d(g-r)/dt`, rise/fade timescales, and nonlinear power-law decay `F(t) ~ (t - t0)^(-p)`
    compared directly against the canonical `p = 5/3` tidal fallback curve.

  Stage 3 — Multi-Archive Host, Star/AGN Exclusion & Live Official IAU TNS Novelty Audit:
    Cross-matches top optical candidates against:
      * Live Official IAU Transient Name Server (`wis-tns.org` CSV search, 10" cone)
      * Gaia DR3 (`I/355/gaiadr3`, 3" cone) — astrometric parallax/PM veto against foreground stars
      * Milliquas v8 (`VII/294/catalog`, 5" cone) & AAVSO VSX (`B/vsx/vsx`, 10" cone)
      * GLADE+ (`VII/291/gladep`), SDSS DR16 (`V/154/sdss16`), AllWISE (`II/328/allwise`)

  Stage 4 — 10.5-Year IRSA Gator NEOWISE-R Mid-Infrared Dust Echo Analysis:
    Retrieves single-exposure `neowiser_p1bs_psd` (2013–2024), applies strict quality & MAD-clip
    visit binning, verifies pre-flare galaxy quiescence (non-Stern AGN & low RMS), detects delayed
    post-flare W1/W2 dust echoes, fits blackbody dust temperature `T_dust` (K) via exact Planck
    excess flux ratios, and computes dust echo luminosity `L_dust` (when redshift is known).

  Stage 5 — Discovery Tiering, DESI Legacy DR10 RGB Host Cutouts & 4-Panel Vetting Sheets:
    Outputs `summary.json`, `benchmarks_verification.csv`, `tde_dust_echo_candidates.csv`,
    `alerce_harvest_raw.csv`, and publication-grade 4-panel plots in `plots/`.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from PIL import Image
from scipy.optimize import brentq, least_squares

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4a_ztf_neowise_tde_hunt"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)

# Physical constants for Planck dust temperature & WISE flux zero points (Jarrett et al. 2011)
H_PLANCK = 6.62607015e-34   # J s
C_LIGHT = 2.99792458e8      # m / s
K_BOLTZ = 1.380649e-23      # J / K
LAMBDA_W1_M = 3.368e-6      # m
LAMBDA_W2_M = 4.618e-6      # m
NU_W1_HZ = C_LIGHT / LAMBDA_W1_M
NU_W2_HZ = C_LIGHT / LAMBDA_W2_M
F0_W1_JY = 309.540          # Vega zero point (Jy)
F0_W2_JY = 171.787          # Vega zero point (Jy)
JY_TO_CGS = 1e-23           # erg s^-1 cm^-2 Hz^-1
MPC_TO_CM = 3.085677581e24

HEADERS = {"User-Agent": "AstronomyObservatory-Track4A/1.0 (Archival Astrophysics Research)"}

# Canonical published TDE benchmarks (2 strong dust echoes + 1 dust-poor negative control)
BENCHMARKS = [
    {
        "name": "TDE 2019qiz",
        "oid": "ZTF19abzrhgq",
        "ra": 71.65783,
        "dec": -10.22639,
        "expected_echo": "STRONG_DUST_ECHO",
        "note": "Nearby dusty TDE (z=0.0151, Nicholl+20/Short+23); strong mid-IR dust echo + late IR flare",
    },
    {
        "name": "TDE 2019dsg",
        "oid": "ZTF19aapreis",
        "ra": 314.26242,
        "dec": 14.20447,
        "expected_echo": "STRONG_DUST_ECHO",
        "note": "IceCube-associated nuclear TDE (z=0.0512, Stein+21); textbook ~176d NEOWISE dust echo",
    },
    {
        "name": "TDE 2021ehb",
        "oid": "ZTF21aanxhjv",
        "ra": 46.94929,
        "dec": 40.31131,
        "expected_echo": "QUIESCENT_NO_ECHO",
        "note": "Dust-poor optical TDE control (z=0.018, Yao+22); verifies ~0.02 mag NEOWISE null stability",
    },
]

# Polite rate limiter for live IAU TNS CSV endpoint (anonymous bucket ~1 req / 6.5s)
_TNS_LOCK = threading.Lock()
_TNS_LAST_CALL = 0.0


def _http_get(
    url: str,
    params: Optional[dict[str, Any]] = None,
    timeout: int = 20,
    retries: int = 3,
    backoff: float = 1.2,
    headers: Optional[dict[str, str]] = None,
) -> Optional[requests.Response]:
    hdrs = headers or HEADERS
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, params=params, headers=hdrs, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(backoff * attempt)
                continue
            return r
        except Exception:
            if attempt < retries:
                time.sleep(backoff * attempt)
    return None


# ==============================================================================
# Stage 1: ALeRCE Live ZTF Candidate Harvest
# ==============================================================================

def harvest_alerce_candidates(include_recent: bool = True, include_slsn: bool = True) -> pd.DataFrame:
    """
    Query ALeRCE's archival v1 (`lc_classifier`, `lc_classifier_transient` SLSN bin — where 4/5
    published TDE benchmarks reside across 2018–2023 with full NEOWISE-R overlap) AND
    forced-photometry (`ATAT`, `BHRF` TDE bin for 2024–2026) to assemble true single-episode
    extragalactic flare candidates.
    """
    queries: list[tuple[str, str, float, list[int] | int, tuple[float, float], int]] = [
        # Archival 2018–2023 NEOWISE-overlap single-episode extragalactic flares
        # (ALeRCE v1 puts luminous slow blue TDEs, ENTs, and SLSNe into SLSN!)
        ("lc_classifier_transient", "SLSN", 0.55, [14, 160], (58250.0, 58880.0), 100),
        ("lc_classifier_transient", "SLSN", 0.55, [14, 160], (58880.0, 59520.0), 100),
        ("lc_classifier_transient", "SLSN", 0.55, [14, 160], (59520.0, 60150.0), 100),
        ("lc_classifier", "SLSN", 0.42, [14, 160], (58250.0, 58880.0), 100),
        ("lc_classifier", "SLSN", 0.42, [14, 160], (58880.0, 59520.0), 100),
        ("lc_classifier", "SLSN", 0.42, [14, 160], (59520.0, 60150.0), 100),
        # Also sample very slow/luminous blue SNII-like nuclear flares (e.g., TDE 2019qiz!)
        ("lc_classifier_transient", "SLSN", 0.35, [20, 180], (58500.0, 60050.0), 100),
    ]
    if include_recent:
        queries.extend([
            ("LC_classifier_ATAT_forced_phot(beta)", "TDE", 0.72, [12, 120], (60350.0, 61500.0), 80),
            ("lc_classifier_BHRF_forced_phot", "TDE", 0.55, [12, 120], (60350.0, 61500.0), 80),
        ])

    by_oid: dict[str, dict[str, Any]] = {}
    print(f"[Stage 1] Querying ALeRCE ZTF broker across {len(queries)} archival & live slices...")

    for clf, cls_name, pmin, ndet_spec, (m0, m1), psize in queries:
        r = _http_get(
            "https://api.alerce.online/ztf/v1/objects/",
            params={
                "classifier": clf,
                "class_name": cls_name,
                "ranking": 1,
                "probability": pmin,
                "ndet": ndet_spec,
                "firstmjd": [m0, m1],
                "page_size": psize,
            },
            timeout=25,
        )
        if r is None or r.status_code != 200:
            print(f"  ! slice {clf} {cls_name} p>={pmin} MJD[{int(m0)}-{int(m1)}] failed")
            continue
        items = r.json().get("items", [])
        short_clf = (
            "ATAT" if "ATAT" in clf else
            "BHRF" if "BHRF" in clf else
            "LC_TR" if "transient" in clf else "LC_V1"
        )
        n_short = sum(1 for x in items if not x.get("stellar") and (x.get("deltajd") or 9999) <= 550)
        print(
            f"  + {short_clf:5s} {cls_name:4s} p>={pmin:.2f} MJD[{int(m0)}-{int(m1)}]: "
            f"{len(items):3d} rows ({n_short:2d} non-stellar & dt<=550d)"
        )
        for it in items:
            oid = str(it.get("oid", "")).strip()
            if not oid:
                continue
            prob = float(it.get("probability") or 0.0)
            rec = by_oid.get(oid)
            if rec is None:
                rec = {
                    "oid": oid,
                    "ra": float(it.get("meanra", np.nan)),
                    "dec": float(it.get("meandec", np.nan)),
                    "ndet": int(it.get("ndet") or 0),
                    "ndethist": int(it.get("ndethist") or 0),
                    "stellar": bool(it.get("stellar", False)),
                    "firstmjd": float(it.get("firstmjd") or np.nan),
                    "lastmjd": float(it.get("lastmjd") or np.nan),
                    "deltajd": float(it.get("deltajd") or np.nan),
                    "g_r_max": float(it["g_r_max"]) if it.get("g_r_max") is not None else np.nan,
                    "g_r_mean": float(it["g_r_mean"]) if it.get("g_r_mean") is not None else np.nan,
                    "primary_class": cls_name,
                    "best_prob": prob,
                    "p_atat_tde": np.nan,
                    "p_bhrf_tde": np.nan,
                    "p_lcv1_slsn": np.nan,
                    "p_lctr_slsn": np.nan,
                    "sources": set(),
                }
                by_oid[oid] = rec
            rec["sources"].add(f"{short_clf}:{cls_name}")
            if short_clf == "ATAT" and cls_name == "TDE":
                rec["p_atat_tde"] = max(prob, rec["p_atat_tde"] if np.isfinite(rec["p_atat_tde"]) else 0.0)
            elif short_clf == "BHRF" and cls_name == "TDE":
                rec["p_bhrf_tde"] = max(prob, rec["p_bhrf_tde"] if np.isfinite(rec["p_bhrf_tde"]) else 0.0)
            elif short_clf == "LC_V1" and cls_name == "SLSN":
                rec["p_lcv1_slsn"] = max(prob, rec["p_lcv1_slsn"] if np.isfinite(rec["p_lcv1_slsn"]) else 0.0)
            elif short_clf == "LC_TR" and cls_name == "SLSN":
                rec["p_lctr_slsn"] = max(prob, rec["p_lctr_slsn"] if np.isfinite(rec["p_lctr_slsn"]) else 0.0)
            if prob > rec["best_prob"]:
                rec["best_prob"] = prob
                rec["primary_class"] = cls_name

    if not by_oid:
        return pd.DataFrame()

    rows = []
    for rec in by_oid.values():
        srcs = sorted(rec.pop("sources"))
        rec["harvest_sources"] = ";".join(srcs)
        rec["dual_agree"] = bool(len(srcs) >= 2)
        rows.append(rec)
    df = pd.DataFrame(rows)

    valid_coord = np.isfinite(df["ra"]) & np.isfinite(df["dec"])
    df = df[valid_coord].copy()
    sc = SkyCoord(ra=df["ra"].values * u.deg, dec=df["dec"].values * u.deg, frame="icrs")
    df["gal_b_deg"] = sc.galactic.b.deg
    df["gal_l_deg"] = sc.galactic.l.deg
    df["neowise_overlap"] = (df["firstmjd"] <= 60150.0) & (df["deltajd"] <= 600.0)

    # Hard pre-cut: extragalactic (|b| >= 15 deg, non-stellar) AND finite-duration transient (deltajd <= 650 d)
    df["passes_precut"] = (~df["stellar"]) & (df["gal_b_deg"].abs() >= 15.0) & (df["deltajd"] <= 650.0)

    def _pre_score(row: pd.Series) -> float:
        s = float(row["best_prob"]) * 30.0
        if row["dual_agree"]:
            s += 18.0
        # Strongly prioritize 2018-2023 NEOWISE-R overlap so we can detect delayed dust echoes!
        if row["neowise_overlap"]:
            s += 32.0
        dj = row["deltajd"]
        if np.isfinite(dj):
            if 35.0 <= dj <= 420.0:
                s += 18.0
            elif 15.0 <= dj <= 600.0:
                s += 8.0
        gr = row["g_r_max"]
        if np.isfinite(gr):
            if -0.6 <= gr <= 0.25:
                s += 18.0
            elif gr <= 0.50:
                s += 8.0
            elif gr > 0.85:
                s -= 14.0
        if 18 <= row["ndet"] <= 140:
            s += 10.0
        return s

    df["pre_score"] = df.apply(_pre_score, axis=1)
    df = df.sort_values(["passes_precut", "pre_score"], ascending=[False, False]).reset_index(drop=True)
    n_nw = int((df["passes_precut"] & df["neowise_overlap"]).sum())
    print(
        f"[Stage 1] Harvested {len(df)} unique ZTF objects "
        f"({int(df['passes_precut'].sum())} extragalactic finite-duration dt<=650d, "
        f"{n_nw} with full 2018–2023 NEOWISE-R dust-echo overlap)."
    )
    return df


# ==============================================================================
# Stage 2: ZTF Optical Light-Curve Physics & Rees/Phinney Fallback Fit
# ==============================================================================

def fetch_alerce_object_data(oid: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch clean ZTF positive detections and ALeRCE classifier probabilities for one OID."""
    r_det = _http_get(f"https://api.alerce.online/ztf/v1/objects/{oid}/detections", timeout=18)
    dets = r_det.json() if (r_det is not None and r_det.status_code == 200) else []
    if not isinstance(dets, list) or not dets:
        return pd.DataFrame(), {}

    rows = []
    for d in dets:
        isdiff = d.get("isdiffpos")
        if isdiff not in (1, "1", "t", "T", True):
            continue
        mag = d.get("magpsf")
        err = d.get("sigmapsf")
        mjd = d.get("mjd")
        fid = d.get("fid")
        if mag is None or err is None or mjd is None or fid not in (1, 2, 3):
            continue
        drb = d.get("drb")
        rb = d.get("rb")
        if drb is not None and float(drb) < 0.5:
            continue
        if drb is None and rb is not None and float(rb) < 0.5:
            continue
        err_f = float(err)
        if not np.isfinite(err_f) or err_f <= 0 or err_f > 1.0:
            continue
        rows.append({
            "mjd": float(mjd),
            "fid": int(fid),
            "mag": float(mag),
            "mag_err": err_f,
            "mag_corr": float(d["magpsf_corr"]) if d.get("magpsf_corr") is not None else np.nan,
            "distnr": float(d["distnr"]) if d.get("distnr") is not None else np.nan,
            "ra": float(d["ra"]) if d.get("ra") is not None else np.nan,
            "dec": float(d["dec"]) if d.get("dec") is not None else np.nan,
            "rb": float(rb) if rb is not None else np.nan,
            "drb": float(drb) if drb is not None else np.nan,
        })

    df_lc = pd.DataFrame(rows)
    if not df_lc.empty:
        df_lc = df_lc.sort_values("mjd").drop_duplicates(subset=["mjd", "fid"]).reset_index(drop=True)

    # Classifier summary probabilities
    prob_info: dict[str, Any] = {}
    r_pr = _http_get(f"https://api.alerce.online/ztf/v1/objects/{oid}/probabilities", timeout=15)
    if r_pr is not None and r_pr.status_code == 200:
        plist = r_pr.json()
        if isinstance(plist, list):
            for p in plist:
                cname = p.get("classifier_name", "")
                cls = p.get("class_name", "")
                val = float(p.get("probability") or 0.0)
                if cname == "LC_classifier_ATAT_forced_phot(beta)":
                    if cls == "TDE":
                        prob_info["prob_atat_tde"] = val
                    elif cls == "SLSN":
                        prob_info["prob_atat_slsn"] = val
                    elif cls == "AGN":
                        prob_info["prob_atat_agn"] = val
                    elif cls == "QSO":
                        prob_info["prob_atat_qso"] = val
                    elif cls == "CV/Nova":
                        prob_info["prob_atat_cv"] = val
                    elif cls == "SNIa":
                        prob_info["prob_atat_snia"] = val
                    if p.get("ranking") == 1:
                        prob_info["atat_top_class"] = cls
                        prob_info["atat_top_prob"] = val
                elif cname == "lc_classifier_BHRF_forced_phot":
                    if cls == "TDE":
                        prob_info["prob_bhrf_tde"] = val
                    elif cls == "SLSN":
                        prob_info["prob_bhrf_slsn"] = val
                    if p.get("ranking") == 1:
                        prob_info["bhrf_top_class"] = cls
                        prob_info["bhrf_top_prob"] = val
    return df_lc, prob_info


def fit_tidal_fallback_powerlaw(t_post: np.ndarray, f_post: np.ndarray, fe_post: np.ndarray, t_peak: float) -> dict[str, float]:
    """
    Fit post-peak optical excess flux to Rees (1988) / Phinney (1989) power-law decay:
        F(t) = A * ((t - t0) / 30.0)^(-p)
    Returns best-fit free-p solution and fixed canonical p=5/3 R^2 comparison.
    """
    out = {
        "decay_power_p": np.nan,
        "decay_t0_mjd": np.nan,
        "decay_amp": np.nan,
        "decay_r2": np.nan,
        "t53_r2": np.nan,
        "t53_amp": np.nan,
        "t53_t0_mjd": np.nan,
    }
    if len(t_post) < 6 or (float(np.max(t_post)) - float(np.min(t_post))) < 15.0:
        return out
    f_norm = float(np.max(f_post))
    f_min = float(np.min(f_post))
    if not np.isfinite(f_norm) or f_norm <= 0 or (f_min / f_norm) > 0.72:
        # Require at least ~0.35 mag of post-peak fading before fitting a decay power-law
        return out

    y = f_post / f_norm
    ye = np.clip(fe_post / f_norm, 0.02, 0.5)
    dt = t_post - t_peak  # strictly > 0

    # 1. Free power-law fit: params = [logA, dt0 (t_peak - t0), p]
    def _res_free(params):
        logA, dt0, p = params
        model = np.exp(logA) * np.power((dt + dt0) / 30.0, -p)
        return (model - y) / ye

    try:
        sol = least_squares(
            _res_free,
            x0=[0.0, 25.0, 1.67],
            bounds=([-4.0, 3.0, 0.3], [4.0, 140.0, 4.0]),
            loss="soft_l1",
            max_nfev=300,
        )
        logA, dt0, p_fit = sol.x
        pred = np.exp(logA) * np.power((dt + dt0) / 30.0, -p_fit)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        out["decay_power_p"] = float(p_fit)
        out["decay_t0_mjd"] = float(t_peak - dt0)
        out["decay_amp"] = float(np.exp(logA) * f_norm)
        out["decay_r2"] = float(r2)
    except Exception:
        pass

    # 2. Canonical fixed p = 5/3 fit
    def _res_53(params):
        logA, dt0 = params
        model = np.exp(logA) * np.power((dt + dt0) / 30.0, -5.0 / 3.0)
        return (model - y) / ye

    try:
        sol53 = least_squares(
            _res_53,
            x0=[0.0, 25.0],
            bounds=([-4.0, 3.0], [4.0, 140.0]),
            loss="soft_l1",
            max_nfev=250,
        )
        logA53, dt053 = sol53.x
        pred53 = np.exp(logA53) * np.power((dt + dt053) / 30.0, -5.0 / 3.0)
        ss_res = float(np.sum((y - pred53) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        out["t53_r2"] = float(1.0 - ss_res / max(ss_tot, 1e-12))
        out["t53_amp"] = float(np.exp(logA53) * f_norm)
        out["t53_t0_mjd"] = float(t_peak - dt053)
    except Exception:
        pass

    return out


def analyze_ztf_optical(df_lc: pd.DataFrame) -> dict[str, Any]:
    """Compute physical optical flare metrics from clean ZTF positive detections."""
    res: dict[str, Any] = {
        "n_det_clean": int(len(df_lc)),
        "n_det_g": 0,
        "n_det_r": 0,
        "t_peak_mjd": np.nan,
        "m_peak_g": np.nan,
        "m_peak_r": np.nan,
        "m_peak_best": np.nan,
        "distnr_med_arcsec": np.nan,
        "site_class": "UNKNOWN",
        "flare_frac_365d": np.nan,
        "n_outside_bright": 0,
        "is_single_episode": False,
        "rise_days": np.nan,
        "fade_days": np.nan,
        "t_half_fade_days": np.nan,
        "g_r_peak": np.nan,
        "g_r_late": np.nan,
        "color_slope_30d": np.nan,
        "decay_band": "",
        "decay_power_p": np.nan,
        "decay_t0_mjd": np.nan,
        "decay_amp": np.nan,
        "decay_r2": np.nan,
        "t53_r2": np.nan,
        "t53_amp": np.nan,
        "t53_t0_mjd": np.nan,
        "ra_med": np.nan,
        "dec_med": np.nan,
    }
    if df_lc.empty or len(df_lc) < 5:
        return res

    df = df_lc.copy()
    df["flux"] = np.power(10.0, -0.4 * (df["mag"].values - 20.0))
    df["flux_err"] = 0.921034 * df["flux"].values * df["mag_err"].values

    g_df = df[df["fid"] == 1]
    r_df = df[df["fid"] == 2]
    res["n_det_g"] = int(len(g_df))
    res["n_det_r"] = int(len(r_df))
    res["ra_med"] = float(np.nanmedian(df["ra"]))
    res["dec_med"] = float(np.nanmedian(df["dec"]))

    if np.isfinite(df["distnr"]).any():
        dnr = float(np.nanmedian(df["distnr"]))
        res["distnr_med_arcsec"] = dnr
        if dnr <= 1.2:
            res["site_class"] = "NUCLEAR"
        elif dnr <= 2.5:
            res["site_class"] = "NEAR_NUCLEAR"
        else:
            res["site_class"] = "OFF_NUCLEAR"

    # Robust peak epoch: top-3 brightest detections (avoids single-point cosmic-ray peak)
    top_k = df.nsmallest(min(3, len(df)), "mag")
    # Pick the brightest detection whose mag is within 0.6 mag of the 2nd brightest
    if len(top_k) >= 2 and (top_k.iloc[1]["mag"] - top_k.iloc[0]["mag"]) > 0.65:
        peak_row = top_k.iloc[1]
    else:
        peak_row = top_k.iloc[0]
    t_peak = float(peak_row["mjd"])
    m_peak_best = float(peak_row["mag"])
    res["t_peak_mjd"] = t_peak
    res["m_peak_best"] = m_peak_best

    # Peak magnitudes in g & r within +-60 days of main flare
    in_peak_win = (df["mjd"] >= t_peak - 60.0) & (df["mjd"] <= t_peak + 60.0)
    g_pk = df[(df["fid"] == 1) & in_peak_win]
    r_pk = df[(df["fid"] == 2) & in_peak_win]
    if not g_pk.empty:
        res["m_peak_g"] = float(g_pk["mag"].min())
    if not r_pk.empty:
        res["m_peak_r"] = float(r_pk["mag"].min())

    # Single-episode flare concentration: integrated excess flux inside [t_peak-120, t_peak+365]
    in_ep = (df["mjd"] >= t_peak - 120.0) & (df["mjd"] <= t_peak + 365.0)
    tot_flux = float(df["flux"].sum())
    ep_flux = float(df.loc[in_ep, "flux"].sum())
    flare_frac = ep_flux / max(tot_flux, 1e-12)
    res["flare_frac_365d"] = float(flare_frac)

    out_wide = (df["mjd"] < t_peak - 150.0) | (df["mjd"] > t_peak + 450.0)
    n_out_bright = int(((df.loc[out_wide, "mag"] <= m_peak_best + 2.0)).sum())
    res["n_outside_bright"] = n_out_bright
    res["is_single_episode"] = bool(flare_frac >= 0.72 and n_out_bright <= 3)

    # Rise and fade duration inside the main episode
    ep_df = df[in_ep]
    if not ep_df.empty:
        res["rise_days"] = float(max(0.0, t_peak - float(ep_df["mjd"].min())))
        res["fade_days"] = float(max(0.0, float(ep_df["mjd"].max()) - t_peak))
        # Time to fade by 0.75 mag (half maximum flux)
        post_ep = ep_df[ep_df["mjd"] > t_peak + 1.0].sort_values("mjd")
        faded = post_ep[post_ep["mag"] >= m_peak_best + 0.75]
        if not faded.empty:
            res["t_half_fade_days"] = float(faded.iloc[0]["mjd"] - t_peak)

    # Simultaneous g - r color evolution (pair g and r within +-3.5 days)
    if not g_df.empty and not r_df.empty:
        gt, gm = g_df["mjd"].values, g_df["mag"].values
        rt, rm = r_df["mjd"].values, r_df["mag"].values
        c_times, c_vals = [], []
        for t_i, g_i in zip(gt, gm):
            idx = int(np.argmin(np.abs(rt - t_i)))
            if abs(rt[idx] - t_i) <= 3.5:
                c_times.append(0.5 * (t_i + rt[idx]))
                c_vals.append(g_i - rm[idx])
        if c_times:
            ct = np.asarray(c_times)
            cv = np.asarray(c_vals)
            pk_c = cv[(ct >= t_peak - 18.0) & (ct <= t_peak + 25.0)]
            if len(pk_c) > 0:
                res["g_r_peak"] = float(np.median(pk_c))
            else:
                # Nearest color to peak within +-50d
                near_c = np.abs(ct - t_peak) <= 50.0
                if np.any(near_c):
                    res["g_r_peak"] = float(cv[near_c][np.argmin(np.abs(ct[near_c] - t_peak))])
            late_c = cv[(ct >= t_peak + 25.0) & (ct <= t_peak + 110.0)]
            if len(late_c) > 0:
                res["g_r_late"] = float(np.median(late_c))
            # Linear color slope (mag per 30 days) over [t_peak - 5, t_peak + 90]
            evol_m = (ct >= t_peak - 5.0) & (ct <= t_peak + 90.0)
            if np.sum(evol_m) >= 4 and (ct[evol_m].max() - ct[evol_m].min()) >= 12.0:
                x30 = (ct[evol_m] - t_peak) / 30.0
                slope, _ = np.polyfit(x30, cv[evol_m], 1)
                res["color_slope_30d"] = float(slope)

    # Power-law fallback fit in best-sampled post-peak band (g preferred if >=6 pts)
    g_post = df[(df["fid"] == 1) & (df["mjd"] > t_peak + 2.0) & (df["mjd"] <= t_peak + 400.0)]
    r_post = df[(df["fid"] == 2) & (df["mjd"] > t_peak + 2.0) & (df["mjd"] <= t_peak + 400.0)]
    if len(g_post) >= 6 and len(g_post) >= len(r_post) - 2:
        fit_df, fit_band = g_post, "g"
    elif len(r_post) >= 6:
        fit_df, fit_band = r_post, "r"
    else:
        fit_df, fit_band = pd.DataFrame(), ""

    if not fit_df.empty:
        res["decay_band"] = fit_band
        fit = fit_tidal_fallback_powerlaw(
            fit_df["mjd"].values, fit_df["flux"].values, fit_df["flux_err"].values, t_peak
        )
        res.update(fit)

    return res


# ==============================================================================
# Stage 3: Multi-Archive Host, Star/AGN Exclusion & Live IAU TNS Novelty Audit
# ==============================================================================

def query_vizier_cone(
    source: str, ra: float, dec: float, radius_arcsec: float, out_cols: str, max_rows: int = 3
) -> pd.DataFrame:
    """Fast direct TSV cone search against VizieR CfA Harvard mirror."""
    r = _http_get(
        "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
        params={
            "-source": source,
            "-c": f"{ra:.6f} {dec:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out": out_cols,
            "-out.max": str(max_rows),
        },
        timeout=12,
        retries=2,
    )
    if r is None or r.status_code != 200:
        return pd.DataFrame()
    lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 4:
        return pd.DataFrame()
    cols = [c.strip() for c in lines[0].split("\t")]
    data_rows = []
    for ln in lines[3:]:
        parts = ln.split("\t")
        if len(parts) < len(cols):
            parts += [""] * (len(cols) - len(parts))
        data_rows.append([p.strip() for p in parts[: len(cols)]])
    return pd.DataFrame(data_rows, columns=cols)


def query_tns_live(ra: float, dec: float, radius_arcsec: float = 10.0, min_interval_sec: float = 6.8) -> dict[str, Any]:
    """Query the official live IAU Transient Name Server CSV search around (ra, dec) with polite 429 handling."""
    global _TNS_LAST_CALL
    out = {
        "tns_status": "TNS_QUERY_ERR",
        "tns_name": "",
        "tns_type": "",
        "tns_z": np.nan,
        "tns_host": "",
        "tns_disc_date": "",
        "tns_internal_name": "",
        "tns_n_matches": 0,
    }
    r = None
    for attempt in range(1, 5):
        with _TNS_LOCK:
            wait = min_interval_sec - (time.time() - _TNS_LAST_CALL)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = requests.get(
                    "https://www.wis-tns.org/search",
                    params={
                        "ra": f"{ra:.6f}",
                        "decl": f"{dec:.6f}",
                        "radius": f"{radius_arcsec:.1f}",
                        "coords_unit": "arcsec",
                        "format": "csv",
                    },
                    headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
                    timeout=18,
                )
            except Exception:
                resp = None
            _TNS_LAST_CALL = time.time()

        if resp is not None and resp.status_code == 200 and '"Name"' in resp.text[:400]:
            r = resp
            break
        if resp is not None and resp.status_code == 429:
            reset_s = resp.headers.get("x-rate-limit-reset") or resp.headers.get("Retry-After")
            try:
                sleep_s = min(max(float(reset_s) + 1.0, 8.0), 25.0)
            except Exception:
                sleep_s = 8.0 * attempt
            time.sleep(sleep_s)
            continue
        time.sleep(2.5 * attempt)

    if r is None:
        return out

    try:
        df = pd.read_csv(io.StringIO(r.text))
    except Exception:
        return out

    out["tns_n_matches"] = int(len(df))
    if df.empty:
        out["tns_status"] = "TNS_UNREPORTED"
        return out

    # Prefer a classified row if multiple TNS objects exist within 10", else newest row
    df["_has_type"] = df["Obj. Type"].notna() & (df["Obj. Type"].astype(str).str.strip() != "")
    df = df.sort_values(["_has_type", "Discovery Date (UT)"], ascending=[False, False]).reset_index(drop=True)
    row = df.iloc[0]

    name = str(row.get("Name", "") or "").strip()
    otype = str(row.get("Obj. Type", "") or "").strip()
    if otype.lower() == "nan":
        otype = ""
    host = str(row.get("Host Name", "") or "").strip()
    if host.lower() == "nan":
        host = ""
    internal = str(row.get("Disc. Internal Name", "") or "").strip()
    if internal.lower() == "nan":
        internal = ""
    disc_date = str(row.get("Discovery Date (UT)", "") or "").strip()

    z_val = np.nan
    for zcol in ("Redshift", "Host Redshift"):
        zv = pd.to_numeric(row.get(zcol), errors="coerce")
        if np.isfinite(zv) and zv > 0:
            z_val = float(zv)
            break

    out.update({
        "tns_status": "TNS_CLASSIFIED" if otype else "TNS_UNCLASSIFIED_AT",
        "tns_name": name,
        "tns_type": otype,
        "tns_z": z_val,
        "tns_host": host,
        "tns_disc_date": disc_date,
        "tns_internal_name": internal,
    })
    return out


def vet_multiarchive(ra: float, dec: float, m_peak_best: float, query_tns: bool = False) -> dict[str, Any]:
    """Query Gaia DR3, Milliquas v8, VSX, GLADE+, SDSS DR16, AllWISE, and optionally live IAU TNS."""
    info: dict[str, Any] = {
        "tns_status": "TNS_SKIPPED_VETO",
        "tns_name": "",
        "tns_type": "",
        "tns_z": np.nan,
        "tns_host": "",
        "tns_disc_date": "",
        "tns_internal_name": "",
        "tns_n_matches": 0,
        "is_galactic_star": False,
        "gaia_plx_snr": np.nan,
        "gaia_pm_mas_yr": np.nan,
        "gaia_pm_snr": np.nan,
        "gaia_gmag": np.nan,
        "in_milliquas": False,
        "mq_name": "",
        "mq_type": "",
        "mq_z": np.nan,
        "in_vsx": False,
        "vsx_name": "",
        "vsx_type": "",
        "glade_id": "",
        "glade_z": np.nan,
        "glade_dl_mpc": np.nan,
        "glade_sep_arcsec": np.nan,
        "sdss_class": "",
        "sdss_rmag": np.nan,
        "sdss_zsp": np.nan,
        "sdss_zph": np.nan,
        "allwise_id": "",
        "aw_w1": np.nan,
        "aw_w2": np.nan,
        "aw_w1_w2": np.nan,
        "aw_ext_flg": np.nan,
        "best_z": np.nan,
        "best_z_src": "",
        "dl_mpc": np.nan,
        "m_abs_peak": np.nan,
        "log10_l_opt_erg_s": np.nan,
    }

    # 1. Optional Live Official IAU TNS (called only on benchmarks & clean non-vetoed survivors!)
    if query_tns:
        info.update(query_tns_live(ra, dec, radius_arcsec=10.0))

    # 2. Gaia DR3 foreground star check (3" cone)
    g = query_vizier_cone("I/355/gaiadr3", ra, dec, 3.0, "Source,Plx,e_Plx,PM,pmRA,e_pmRA,pmDE,e_pmDE,Gmag,_r", max_rows=2)
    if not g.empty:
        row = g.iloc[0]
        plx = pd.to_numeric(row.get("Plx"), errors="coerce")
        e_plx = pd.to_numeric(row.get("e_Plx"), errors="coerce")
        pm = pd.to_numeric(row.get("PM"), errors="coerce")
        pmra = pd.to_numeric(row.get("pmRA"), errors="coerce")
        epmra = pd.to_numeric(row.get("e_pmRA"), errors="coerce")
        pmde = pd.to_numeric(row.get("pmDE"), errors="coerce")
        epmde = pd.to_numeric(row.get("e_pmDE"), errors="coerce")
        gmag = pd.to_numeric(row.get("Gmag"), errors="coerce")
        info["gaia_gmag"] = float(gmag) if np.isfinite(gmag) else np.nan
        plx_snr = float(plx / e_plx) if (np.isfinite(plx) and np.isfinite(e_plx) and e_plx > 0) else np.nan
        info["gaia_plx_snr"] = plx_snr
        info["gaia_pm_mas_yr"] = float(pm) if np.isfinite(pm) else np.nan
        pm_snr = np.nan
        if np.isfinite(pm) and pm > 0 and np.isfinite(epmra) and np.isfinite(epmde):
            e_pm = float(np.hypot(pmra * epmra, pmde * epmde) / max(pm, 1e-6))
            if e_pm > 0:
                pm_snr = float(pm / e_pm)
        info["gaia_pm_snr"] = pm_snr
        if (np.isfinite(plx_snr) and plx_snr > 3.5 and plx > 0.3) or (
            np.isfinite(pm) and pm > 4.5 and np.isfinite(pm_snr) and pm_snr > 4.0
        ):
            info["is_galactic_star"] = True

    # 3. Milliquas v8 QSO/AGN check (5" cone)
    mq = query_vizier_cone("VII/294/catalog", ra, dec, 5.0, "Name,Type,z,Qpct,_r", max_rows=2)
    if not mq.empty:
        row = mq.iloc[0]
        info["in_milliquas"] = True
        info["mq_name"] = str(row.get("Name", "")).strip()
        info["mq_type"] = str(row.get("Type", "")).strip()
        zv = pd.to_numeric(row.get("z"), errors="coerce")
        info["mq_z"] = float(zv) if (np.isfinite(zv) and zv > 0) else np.nan

    # 4. AAVSO VSX Galactic variable star check (8" cone)
    vsx = query_vizier_cone("B/vsx/vsx", ra, dec, 8.0, "Name,Type,Period,_r", max_rows=2)
    if not vsx.empty:
        row = vsx.iloc[0]
        vtype = str(row.get("Type", "")).strip()
        # Note: VSX occasionally includes extragalactic QSO/AGN/SN; record name & type cleanly
        info["in_vsx"] = True
        info["vsx_name"] = str(row.get("Name", "")).strip()
        info["vsx_type"] = vtype

    # 5. GLADE+ nearby galaxy host catalog (10" cone)
    gl = query_vizier_cone("VII/291/gladep", ra, dec, 10.0, "GLADE+,zhelio,dL,Bmag,Kmag,_r", max_rows=2)
    if not gl.empty:
        row = gl.iloc[0]
        info["glade_id"] = str(row.get("GLADE+", "")).strip()
        gz = pd.to_numeric(row.get("zhelio"), errors="coerce")
        gdl = pd.to_numeric(row.get("dL"), errors="coerce")
        gsep = pd.to_numeric(row.get("_r"), errors="coerce")
        info["glade_z"] = float(gz) if (np.isfinite(gz) and gz > 0) else np.nan
        info["glade_dl_mpc"] = float(gdl) if (np.isfinite(gdl) and gdl > 0) else np.nan
        info["glade_sep_arcsec"] = float(gsep) if np.isfinite(gsep) else np.nan

    # 6. SDSS DR16 host morphology & redshift (5" cone)
    sdss = query_vizier_cone("V/154/sdss16", ra, dec, 5.0, "SDSS16,cl,rmag,gmag,zsp,zph,_r", max_rows=2)
    if not sdss.empty:
        row = sdss.iloc[0]
        cl = str(row.get("cl", "")).strip()
        info["sdss_class"] = "GALAXY" if cl == "3" else ("STAR" if cl == "6" else cl)
        rm = pd.to_numeric(row.get("rmag"), errors="coerce")
        zsp = pd.to_numeric(row.get("zsp"), errors="coerce")
        zph = pd.to_numeric(row.get("zph"), errors="coerce")
        info["sdss_rmag"] = float(rm) if np.isfinite(rm) else np.nan
        info["sdss_zsp"] = float(zsp) if (np.isfinite(zsp) and zsp > 0.0005) else np.nan
        info["sdss_zph"] = float(zph) if (np.isfinite(zph) and zph > 0.001) else np.nan

    # 7. AllWISE quiescent 2010 baseline (5" cone)
    aw = query_vizier_cone("II/328/allwise", ra, dec, 5.0, "AllWISE,W1mag,W2mag,W3mag,ext_flg,_r", max_rows=2)
    if not aw.empty:
        row = aw.iloc[0]
        info["allwise_id"] = str(row.get("AllWISE", "")).strip()
        w1 = pd.to_numeric(row.get("W1mag"), errors="coerce")
        w2 = pd.to_numeric(row.get("W2mag"), errors="coerce")
        ef = pd.to_numeric(row.get("ext_flg"), errors="coerce")
        info["aw_w1"] = float(w1) if np.isfinite(w1) else np.nan
        info["aw_w2"] = float(w2) if np.isfinite(w2) else np.nan
        if np.isfinite(w1) and np.isfinite(w2):
            info["aw_w1_w2"] = float(w1 - w2)
        info["aw_ext_flg"] = float(ef) if np.isfinite(ef) else np.nan

    # Best host redshift & peak absolute luminosity
    for z_src, z_val in [
        ("TNS", info.get("tns_z", np.nan)),
        ("SDSS_SPEC", info["sdss_zsp"]),
        ("GLADE+", info["glade_z"]),
        ("MILLIQUAS", info["mq_z"]),
        ("SDSS_PHOT", info["sdss_zph"]),
    ]:
        if np.isfinite(z_val) and 0.0005 < z_val < 4.0:
            info["best_z"] = float(z_val)
            info["best_z_src"] = z_src
            break

    if np.isfinite(info["best_z"]):
        z = info["best_z"]
        dl_mpc = float(COSMO.luminosity_distance(z).to(u.Mpc).value)
        info["dl_mpc"] = dl_mpc
        if np.isfinite(m_peak_best):
            dist_mod = 5.0 * math.log10(dl_mpc * 1e6 / 10.0)
            m_abs = m_peak_best - dist_mod + 2.5 * math.log10(1.0 + z)
            info["m_abs_peak"] = float(m_abs)
            # Approximate optical νL_ν at ZTF g/r (~5500 A, AB zero point 3631 Jy)
            f_nu_cgs = 3631.0 * JY_TO_CGS * (10.0 ** (-0.4 * m_peak_best))
            nu_opt = C_LIGHT / 5.5e-7
            l_opt = 4.0 * math.pi * ((dl_mpc * MPC_TO_CM) ** 2) * nu_opt * f_nu_cgs / (1.0 + z)
            if l_opt > 0:
                info["log10_l_opt_erg_s"] = float(math.log10(l_opt))

    return info


# ==============================================================================
# Stage 4: 10.5-Year IRSA Gator NEOWISE-R Mid-IR Dust Echo Engine
# ==============================================================================

def fetch_neowise_gator(ra: float, dec: float, radius_arcsec: float = 3.0) -> pd.DataFrame:
    """Query 10.5-year NEOWISE-R Single Exposure L1b Source Table via IRSA Gator."""
    r = _http_get(
        "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query",
        params={
            "catalog": "neowiser_p1bs_psd",
            "spatial": "cone",
            "objstr": f"{ra:.6f} {dec:+.6f}",
            "radius": f"{radius_arcsec:.1f}",
            "radunits": "arcsec",
            "outfmt": "1",
            "selcols": "mjd,w1mpro,w1sigmpro,w2mpro,w2sigmpro,qual_frame,qi_fact,saa_sep,moon_masked",
        },
        timeout=30,
        retries=3,
    )
    if r is None or r.status_code != 200:
        return pd.DataFrame()
    lines = r.text.splitlines()
    hdr_idxs = [i for i, ln in enumerate(lines) if ln.startswith("|")]
    if not hdr_idxs:
        return pd.DataFrame()
    hdr_idx = hdr_idxs[0]
    cols = [c.strip() for c in lines[hdr_idx].strip("|").split("|")]
    rows = []
    for ln in lines[hdr_idx + 4 :]:
        if not ln.strip() or ln.startswith("\\") or ln.startswith("|"):
            continue
        parts = ln.split()
        if len(parts) >= len(cols):
            rows.append(parts[: len(cols)])
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=cols)
    for c in ("mjd", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "qual_frame", "qi_fact", "saa_sep"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    q = (
        (df["qual_frame"] > 0)
        & (df["qi_fact"] > 0)
        & (df["saa_sep"] > 5)
        & np.isfinite(df["mjd"])
        & np.isfinite(df["w1mpro"])
        & np.isfinite(df["w2mpro"])
        & (df["w1mpro"] > 5.0)
        & (df["w2mpro"] > 5.0)
        & (df["w1mpro"] < 18.5)
        & (df["w2mpro"] < 17.5)
    )
    if "moon_masked" in df.columns:
        q &= df["moon_masked"].astype(str) == "00"
    return df[q].sort_values("mjd").reset_index(drop=True)


def bin_neowise_visits(df: pd.DataFrame, gap_days: float = 30.0) -> pd.DataFrame:
    """Group NEOWISE-R single exposures into 6-month visit bins with 3-sigma MAD outlier rejection."""
    if df.empty or len(df) < 3:
        return pd.DataFrame()
    mjd = df["mjd"].values
    splits = np.where(np.diff(mjd) > gap_days)[0] + 1
    indices = np.split(np.arange(len(df)), splits)
    out = []
    for idx in indices:
        if len(idx) < 3:
            continue
        g = df.iloc[idx]
        w1 = g["w1mpro"].values
        w2 = g["w2mpro"].values
        m1 = float(np.median(w1))
        s1 = 1.4826 * float(np.median(np.abs(w1 - m1)))
        m2 = float(np.median(w2))
        s2 = 1.4826 * float(np.median(np.abs(w2 - m2)))
        keep = (np.abs(w1 - m1) <= max(3.0 * s1, 0.25)) & (np.abs(w2 - m2) <= max(3.0 * s2, 0.35))
        g = g.iloc[keep]
        if len(g) < 3:
            continue
        w1k = g["w1mpro"].values
        w2k = g["w2mpro"].values
        med_w1 = float(np.median(w1k))
        med_w2 = float(np.median(w2k))
        mad_w1 = 1.4826 * float(np.median(np.abs(w1k - med_w1)))
        mad_w2 = 1.4826 * float(np.median(np.abs(w2k - med_w2)))
        # Combine empirical visit scatter with median formal error
        e1_formal = float(np.nanmedian(g["w1sigmpro"].values)) if np.isfinite(g["w1sigmpro"]).any() else 0.05
        e2_formal = float(np.nanmedian(g["w2sigmpro"].values)) if np.isfinite(g["w2sigmpro"]).any() else 0.08
        w1_err = max(mad_w1 / math.sqrt(len(g)), e1_formal / math.sqrt(len(g)), 0.015)
        w2_err = max(mad_w2 / math.sqrt(len(g)), e2_formal / math.sqrt(len(g)), 0.020)
        out.append({
            "mjd": float(np.median(g["mjd"].values)),
            "n_exp": int(len(g)),
            "w1": med_w1,
            "w1_err": float(w1_err),
            "w2": med_w2,
            "w2_err": float(w2_err),
            "w1_w2": float(med_w1 - med_w2),
        })
    return pd.DataFrame(out)


def solve_dust_temperature_k(df_w1_jy: float, df_w2_jy: float) -> float:
    """
    Solve exact blackbody temperature T_dust (K) matching excess mid-IR flux ratio
    ΔF_ν(W1 3.368 μm) / ΔF_ν(W2 4.618 μm) = B_ν(W1, T) / B_ν(W2, T).
    """
    if not (np.isfinite(df_w1_jy) and np.isfinite(df_w2_jy) and df_w1_jy > 0 and df_w2_jy > 0):
        return np.nan
    target_ratio = df_w1_jy / df_w2_jy

    def _planck_ratio(T: float) -> float:
        x1 = (H_PLANCK * NU_W1_HZ) / (K_BOLTZ * T)
        x2 = (H_PLANCK * NU_W2_HZ) / (K_BOLTZ * T)
        if x1 > 500 or x2 > 500:
            return 0.0
        return ((NU_W1_HZ / NU_W2_HZ) ** 3) * (math.expm1(x2) / math.expm1(x1))

    r_lo = _planck_ratio(200.0) - target_ratio
    r_hi = _planck_ratio(6000.0) - target_ratio
    if r_lo * r_hi > 0:
        return np.nan
    try:
        return float(brentq(lambda T: _planck_ratio(T) - target_ratio, 200.0, 6000.0))
    except Exception:
        return np.nan


def analyze_neowise_echo(
    vb: pd.DataFrame,
    t_peak_mjd: float,
    dl_mpc: float = np.nan,
    aw_w1_w2: float = np.nan,
) -> dict[str, Any]:
    """Measure pre-flare IR quiescence and post-flare delayed mid-IR dust echo physics."""
    res: dict[str, Any] = {
        "ir_n_visits": int(len(vb)),
        "ir_n_pre": 0,
        "ir_n_post": 0,
        "w1_base": np.nan,
        "w2_base": np.nan,
        "w1_w2_base": float(aw_w1_w2) if np.isfinite(aw_w1_w2) else np.nan,
        "w1_pre_rms": np.nan,
        "w2_pre_rms": np.nan,
        "dw1_echo_mag": np.nan,
        "dw2_echo_mag": np.nan,
        "dw1_at_w2peak": np.nan,
        "snr_w1_echo": np.nan,
        "snr_w2_echo": np.nan,
        "w1_w2_echo_peak": np.nan,
        "delta_w1_w2_echo": np.nan,
        "echo_peak_mjd": np.nan,
        "echo_lag_days": np.nan,
        "n_echo_visits_w2_3sig": 0,
        "t_dust_k": np.nan,
        "log10_l_dust_erg_s": np.nan,
        "ir_verdict": "POST_NEOWISE_OR_FAINT",
    }
    if vb.empty or not np.isfinite(t_peak_mjd):
        return res

    pre = vb[vb["mjd"] < t_peak_mjd - 60.0]
    post = vb[(vb["mjd"] > t_peak_mjd - 10.0) & (vb["mjd"] <= t_peak_mjd + 1400.0)]
    res["ir_n_pre"] = int(len(pre))
    res["ir_n_post"] = int(len(post))

    if len(pre) < 2:
        return res

    w1_base = float(np.median(pre["w1"].values))
    w2_base = float(np.median(pre["w2"].values))
    w1_w2_base = float(np.median(pre["w1_w2"].values))
    w1_pre_rms = 1.4826 * float(np.median(np.abs(pre["w1"].values - w1_base)))
    w2_pre_rms = 1.4826 * float(np.median(np.abs(pre["w2"].values - w2_base)))
    res.update({
        "w1_base": w1_base,
        "w2_base": w2_base,
        "w1_w2_base": w1_w2_base,
        "w1_pre_rms": w1_pre_rms,
        "w2_pre_rms": w2_pre_rms,
    })

    # Pre-flare Stern AGN or chronic IR variable check
    is_stern_or_var = (w1_w2_base >= 0.75) or (w1_pre_rms >= 0.16) or (w2_pre_rms >= 0.25)

    if post.empty:
        res["ir_verdict"] = "AGN_STERN_OR_VARIABLE" if is_stern_or_var else "POST_NEOWISE_OR_FAINT"
        return res

    # Post-flare brightening relative to pre-flare baseline (positive = brighter!)
    dw1_arr = w1_base - post["w1"].values
    dw2_arr = w2_base - post["w2"].values
    sig_w1 = np.sqrt(post["w1_err"].values ** 2 + w1_pre_rms ** 2 + 0.025 ** 2)
    sig_w2 = np.sqrt(post["w2_err"].values ** 2 + w2_pre_rms ** 2 + 0.030 ** 2)
    snr1_arr = dw1_arr / sig_w1
    snr2_arr = dw2_arr / sig_w2

    idx_w2 = int(np.argmax(snr2_arr))
    idx_w1 = int(np.argmax(snr1_arr))

    dw2_max = float(dw2_arr[idx_w2])
    snr_w2 = float(snr2_arr[idx_w2])
    dw1_max = float(dw1_arr[idx_w1])
    snr_w1 = float(snr1_arr[idx_w1])
    dw1_at_w2 = float(dw1_arr[idx_w2])
    peak_visit = post.iloc[idx_w2]

    w1_w2_pk = float(peak_visit["w1_w2"])
    delta_col = float(w1_w2_pk - w1_w2_base)
    echo_mjd = float(peak_visit["mjd"])
    lag_days = float(echo_mjd - t_peak_mjd)
    n_echo_3sig = int(np.sum(snr2_arr >= 3.0))

    res.update({
        "dw1_echo_mag": dw1_max,
        "dw2_echo_mag": dw2_max,
        "dw1_at_w2peak": dw1_at_w2,
        "snr_w1_echo": snr_w1,
        "snr_w2_echo": snr_w2,
        "w1_w2_echo_peak": w1_w2_pk,
        "delta_w1_w2_echo": delta_col,
        "echo_peak_mjd": echo_mjd,
        "echo_lag_days": lag_days,
        "n_echo_visits_w2_3sig": n_echo_3sig,
    })

    # Dust blackbody temperature & IR luminosity from excess flux at echo peak
    f1_base = F0_W1_JY * (10.0 ** (-0.4 * w1_base))
    f2_base = F0_W2_JY * (10.0 ** (-0.4 * w2_base))
    f1_pk = F0_W1_JY * (10.0 ** (-0.4 * float(peak_visit["w1"])))
    f2_pk = F0_W2_JY * (10.0 ** (-0.4 * float(peak_visit["w2"])))
    df1 = f1_pk - f1_base
    df2 = f2_pk - f2_base
    if df1 > 0 and df2 > 0 and snr_w2 >= 3.0:
        t_dust = solve_dust_temperature_k(df1, df2)
        res["t_dust_k"] = t_dust
        if np.isfinite(dl_mpc) and dl_mpc > 0:
            # Integrated νF_ν proxy across W1 & W2 (conservative lower bound on L_dust)
            f_bol_proxy = (NU_W1_HZ * df1 + NU_W2_HZ * df2) * JY_TO_CGS
            l_dust = 4.0 * math.pi * ((dl_mpc * MPC_TO_CM) ** 2) * f_bol_proxy
            if l_dust > 0:
                res["log10_l_dust_erg_s"] = float(math.log10(l_dust))

    # Assign physical mid-IR echo verdict
    if is_stern_or_var:
        res["ir_verdict"] = "AGN_STERN_OR_VARIABLE"
    elif (
        dw2_max >= 0.25
        and snr_w2 >= 5.0
        and dw1_at_w2 >= 0.10
        and delta_col >= 0.08
    ):
        res["ir_verdict"] = "STRONG_DUST_ECHO"
    elif (
        (dw2_max >= 0.15 and snr_w2 >= 3.5 and dw1_at_w2 >= 0.04)
        or (dw1_max >= 0.15 and snr_w1 >= 4.0 and dw2_max >= 0.10)
    ):
        res["ir_verdict"] = "MODERATE_DUST_ECHO"
    else:
        res["ir_verdict"] = "QUIESCENT_NO_ECHO"

    return res


# ==============================================================================
# Stage 5: Discovery Classification, Ranking & Publication-Grade Diagnostics
# ==============================================================================

def classify_candidate(row: dict[str, Any], is_benchmark: bool = False) -> tuple[str, str, float]:
    """
    Assign transparent discovery tier, veto reason (if any), and composite discovery score.
    Returns (tier, veto_reason, score).
    """
    vetoes: list[str] = []

    # 1. Foreground Milky Way star veto
    if row.get("is_galactic_star"):
        vetoes.append("GALACTIC_STAR_GAIA")
    if row.get("sdss_class") == "STAR" and not np.isfinite(row.get("glade_z", np.nan)):
        vetoes.append("SDSS_STAR")

    # 2. AAVSO VSX Galactic variable veto (exclude extragalactic entries if labeled AGN/QSO/SN)
    if row.get("in_vsx"):
        vt = str(row.get("vsx_type", "")).upper()
        if not any(tok in vt for tok in ("AGN", "QSO", "BLLAC", "SN", "TDE")):
            vetoes.append(f"VSX_VAR({vt or 'UNK'})")

    # 3. AGN / QSO veto (Milliquas or Stern mid-IR wedge or pre-flare IR variability)
    if row.get("in_milliquas"):
        vetoes.append(f"MILLIQUAS({row.get('mq_type', 'QSO')})")
    if row.get("ir_verdict") == "AGN_STERN_OR_VARIABLE":
        vetoes.append("STERN_OR_VAR_AGN")
    elif np.isfinite(row.get("aw_w1_w2", np.nan)) and row["aw_w1_w2"] >= 0.78:
        vetoes.append("ALLWISE_STERN_AGN")

    # 4. Optical repeating/stochastic multi-year variability veto
    if not row.get("is_single_episode", False):
        # Allow benchmark or strong single dust echo only if flare_frac >= 0.55
        ff = row.get("flare_frac_365d", 0.0)
        if not (np.isfinite(ff) and ff >= 0.55 and row.get("ir_verdict") == "STRONG_DUST_ECHO"):
            vetoes.append("REPEATING_OPTICAL")

    # 5. Official live IAU TNS classification audit
    tns_status = str(row.get("tns_status", ""))
    tns_type = str(row.get("tns_type", "")).strip()
    is_known_tde = "TDE" in tns_type.upper()
    if tns_status == "TNS_CLASSIFIED" and not is_known_tde:
        vetoes.append(f"KNOWN_TNS({tns_type})")

    # Compute transparent physical discovery score
    score = 0.0
    ir_v = str(row.get("ir_verdict", ""))
    if ir_v == "STRONG_DUST_ECHO":
        score += 45.0 + min(20.0, float(row.get("dw2_echo_mag", 0.0)) * 12.0)
    elif ir_v == "MODERATE_DUST_ECHO":
        score += 24.0 + min(10.0, float(row.get("dw2_echo_mag", 0.0)) * 15.0)
    elif ir_v == "QUIESCENT_NO_ECHO":
        score += 8.0

    # Nuclear host association
    site = str(row.get("site_class", ""))
    if site == "NUCLEAR":
        score += 18.0
    elif site == "NEAR_NUCLEAR":
        score += 10.0

    # Blue optical color & slow cooling (canonical TDE properties)
    gr = row.get("g_r_peak", np.nan)
    if np.isfinite(gr):
        if -0.6 <= gr <= 0.15:
            score += 14.0
        elif gr <= 0.35:
            score += 7.0
        elif gr > 0.75:
            score -= 10.0
    cslope = row.get("color_slope_30d", np.nan)
    if np.isfinite(cslope) and abs(cslope) <= 0.35:
        score += 8.0

    # Rees/Phinney t^(-5/3) fallback fit quality
    r2_53 = row.get("t53_r2", np.nan)
    if np.isfinite(r2_53) and r2_53 >= 0.75:
        score += 12.0
    elif np.isfinite(r2_53) and r2_53 >= 0.50:
        score += 6.0

    # Classifier confidence
    p_tde = max(
        float(row.get("prob_atat_tde", 0.0) or 0.0),
        float(row.get("prob_bhrf_tde", 0.0) or 0.0),
        float(row.get("best_prob", 0.0) or 0.0),
    )
    score += 12.0 * min(1.0, p_tde)

    # Novelty bonus on official IAU TNS
    if tns_status == "TNS_UNREPORTED":
        score += 16.0
    elif tns_status == "TNS_UNCLASSIFIED_AT":
        score += 10.0

    veto_str = ";".join(vetoes)

    if is_benchmark:
        return "BENCHMARK_TDE", veto_str, round(score, 2)

    if vetoes:
        return "REJECTED_VETO", veto_str, round(score - 60.0, 2)

    if is_known_tde:
        return "KNOWN_TDE_REDISCOVERED", "", round(score, 2)

    # Clean, non-vetoed, novel/unclassified candidate!
    if site in ("NUCLEAR", "NEAR_NUCLEAR") and ir_v in ("STRONG_DUST_ECHO", "MODERATE_DUST_ECHO"):
        return "TIER1_GOLD_TDE_DUST_ECHO", "", round(score, 2)

    if site in ("NUCLEAR", "NEAR_NUCLEAR") and (not np.isfinite(gr) or gr <= 0.40):
        return "TIER2_SILVER_NUCLEAR_TDE", "", round(score, 2)

    if tns_status == "TNS_UNREPORTED":
        return "TIER3_ORPHAN_EXTRAGALACTIC", "", round(score, 2)

    return "TIER3_UNCLASSIFIED_TRANSIENT", "", round(score, 2)


def fetch_legacy_cutout(ra: float, dec: float, size_px: int = 128, pixscale: float = 0.262) -> Optional[np.ndarray]:
    """Download a tiny DESI Legacy Imaging Survey DR10 RGB host galaxy stamp (~5 KB)."""
    for layer in ("ls-dr10", "ls-dr9", "sdss"):
        r = _http_get(
            "https://www.legacysurvey.org/viewer/cutout.jpg",
            params={"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "size": size_px, "layer": layer, "pixscale": pixscale},
            timeout=15,
            retries=2,
        )
        if r is not None and r.status_code == 200 and len(r.content) > 800:
            try:
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                arr = np.asarray(img)
                if arr.std() > 2.0:
                    return arr
            except Exception:
                continue
    return None


def plot_vetting_sheet(
    rec: dict[str, Any],
    df_lc: pd.DataFrame,
    vb_ir: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render a publication-grade 4-panel vetting sheet (Legacy RGB, ZTF LC + t^-5/3, NEOWISE echo, colors)."""
    fig = plt.figure(figsize=(13.2, 9.2), dpi=145, facecolor="#0e1117")
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.26, left=0.07, right=0.97, top=0.89, bottom=0.07)

    oid = rec["oid"]
    tier = rec["discovery_tier"]
    tns_lbl = rec.get("tns_name") or rec.get("tns_status", "")
    z_str = f"z={rec['best_z']:.4f} ({rec['best_z_src']})" if np.isfinite(rec.get("best_z", np.nan)) else "z=unknown"
    title = (
        f"{oid}  |  {tier}  |  TNS: {tns_lbl} ({rec.get('tns_type') or 'Unclassified'})  |  {z_str}"
    )
    fig.suptitle(title, color="#f0f4f8", fontsize=12.5, fontweight="bold", y=0.96)
    sub = (
        f"RA={rec['ra']:.5f}, Dec={rec['dec']:+.5f}  |  "
        f"Site={rec['site_class']} (distnr={rec.get('distnr_med_arcsec', np.nan):.2f}\")  |  "
        f"IR={rec['ir_verdict']} (dW2={rec.get('dw2_echo_mag', np.nan):+.2f} mag, SNR={rec.get('snr_w2_echo', np.nan):.1f})"
    )
    fig.text(0.5, 0.922, sub, color="#a8b3c2", fontsize=9.8, ha="center")

    def _style_ax(ax):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")

    # --- Panel 1: DESI Legacy DR10 RGB Cutout ---
    ax1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax1)
    img = fetch_legacy_cutout(rec["ra"], rec["dec"], size_px=128, pixscale=0.262)
    fov_arcsec = 128 * 0.262
    if img is not None:
        ax1.imshow(img, origin="upper", extent=[-fov_arcsec / 2, fov_arcsec / 2, -fov_arcsec / 2, fov_arcsec / 2])
    else:
        ax1.text(0.5, 0.5, "No Legacy DR10 Cutout", color="#8b949e", ha="center", va="center", transform=ax1.transAxes)
    ax1.axhline(0, color="#58a6ff", lw=0.7, ls="--", alpha=0.7)
    ax1.axvline(0, color="#58a6ff", lw=0.7, ls="--", alpha=0.7)
    circ = plt.Circle((0, 0), 2.0, fill=False, edgecolor="#3fb950", lw=1.2, ls="-", label='2" nuclear aperture')
    ax1.add_patch(circ)
    ax1.set_xlabel("ΔRA (arcsec, East left)")
    ax1.set_ylabel("ΔDec (arcsec, North up)")
    ax1.set_title("DESI Legacy DR10 Host Cutout (33.5\" × 33.5\")", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # --- Panel 2: ZTF Optical Light Curve + Rees/Phinney Fallback Fit ---
    ax2 = fig.add_subplot(gs[0, 1])
    _style_ax(ax2)
    t_pk = rec.get("t_peak_mjd", np.nan)
    if not df_lc.empty:
        for fid, col, lbl in [(1, "#3fb950", "ZTF g"), (2, "#f85149", "ZTF r")]:
            sub_df = df_lc[df_lc["fid"] == fid]
            if not sub_df.empty:
                ax2.errorbar(
                    sub_df["mjd"] - t_pk,
                    sub_df["mag"],
                    yerr=sub_df["mag_err"],
                    fmt="o",
                    ms=4.5,
                    color=col,
                    ecolor=col,
                    alpha=0.88,
                    elinewidth=0.9,
                    capsize=1.5,
                    label=f"{lbl} (n={len(sub_df)})",
                )
        # Overlay best-fit power-law and canonical t^(-5/3)
        if np.isfinite(rec.get("decay_power_p", np.nan)) and np.isfinite(rec.get("decay_t0_mjd", np.nan)):
            t_grid = np.linspace(t_pk + 2.0, min(t_pk + 360.0, float(df_lc["mjd"].max()) + 15.0), 120)
            dt_free = np.maximum(t_grid - rec["decay_t0_mjd"], 1.0)
            f_free = rec["decay_amp"] * np.power(dt_free / 30.0, -rec["decay_power_p"])
            m_free = 20.0 - 2.5 * np.log10(np.maximum(f_free, 1e-12))
            ax2.plot(
                t_grid - t_pk,
                m_free,
                color="#d2a8ff",
                lw=1.8,
                ls="-",
                label=f"Fit t^(-{rec['decay_power_p']:.2f}) (R²={rec['decay_r2']:.2f})",
            )
        if np.isfinite(rec.get("t53_t0_mjd", np.nan)) and np.isfinite(rec.get("t53_amp", np.nan)):
            t_grid = np.linspace(t_pk + 2.0, min(t_pk + 360.0, float(df_lc["mjd"].max()) + 15.0), 120)
            dt_53 = np.maximum(t_grid - rec["t53_t0_mjd"], 1.0)
            f_53 = rec["t53_amp"] * np.power(dt_53 / 30.0, -5.0 / 3.0)
            m_53 = 20.0 - 2.5 * np.log10(np.maximum(f_53, 1e-12))
            ax2.plot(
                t_grid - t_pk,
                m_53,
                color="#79c0ff",
                lw=1.3,
                ls="--",
                label=f"Rees t^(-5/3) (R²={rec['t53_r2']:.2f})",
            )
        ax2.axvline(0.0, color="#8b949e", lw=0.9, ls=":")
        ax2.set_xlim(-120, 420)
        ax2.invert_yaxis()
        ax2.legend(loc="lower right", fontsize=7.8, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax2.set_xlabel(f"Days from Optical Peak (MJD {t_pk:.1f})" if np.isfinite(t_pk) else "Days")
    ax2.set_ylabel("ZTF Difference Mag (AB)")
    ax2.set_title("ZTF Optical Flare & Tidal Fallback Decay Fit", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.18, color="#8b949e")

    # --- Panel 3: 10.5-Year NEOWISE-R Mid-IR Light Curve (W1 & W2) ---
    ax3 = fig.add_subplot(gs[1, 0])
    _style_ax(ax3)
    if not vb_ir.empty:
        ax3.errorbar(
            vb_ir["mjd"], vb_ir["w1"], yerr=vb_ir["w1_err"],
            fmt="s-", ms=5.0, lw=1.3, color="#58a6ff", capsize=2, label="NEOWISE W1 (3.4 μm)"
        )
        ax3.errorbar(
            vb_ir["mjd"], vb_ir["w2"], yerr=vb_ir["w2_err"],
            fmt="o-", ms=5.2, lw=1.4, color="#ff7b72", capsize=2, label="NEOWISE W2 (4.6 μm)"
        )
        if np.isfinite(rec.get("w1_base", np.nan)):
            ax3.axhline(rec["w1_base"], color="#58a6ff", lw=0.9, ls="--", alpha=0.55)
            ax3.axhline(rec["w2_base"], color="#ff7b72", lw=0.9, ls="--", alpha=0.55)
        if np.isfinite(t_pk):
            ax3.axvline(t_pk, color="#3fb950", lw=1.5, ls="-", alpha=0.85, label="ZTF Optical Peak")
            ax3.axvspan(t_pk, t_pk + 365, color="#3fb950", alpha=0.08)
        if np.isfinite(rec.get("echo_peak_mjd", np.nan)) and rec["ir_verdict"] in ("STRONG_DUST_ECHO", "MODERATE_DUST_ECHO"):
            ax3.axvline(rec["echo_peak_mjd"], color="#ffa657", lw=1.3, ls=":", label=f"IR Echo Peak (+{rec['echo_lag_days']:.0f}d)")
        ax3.invert_yaxis()
        ax3.legend(loc="best", fontsize=7.8, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    else:
        ax3.text(0.5, 0.5, "No NEOWISE-R Visits Found", color="#8b949e", ha="center", va="center", transform=ax3.transAxes)
    td_txt = f" | T_dust ≈ {rec['t_dust_k']:.0f} K" if np.isfinite(rec.get("t_dust_k", np.nan)) else ""
    ax3.set_xlabel("MJD (2014–2024 NEOWISE-R Baseline)")
    ax3.set_ylabel("WISE Vega Magnitude")
    ax3.set_title(f"10.5-Year NEOWISE-R Mid-IR Light Curve{td_txt}", fontsize=10.5, fontweight="bold")
    ax3.grid(alpha=0.18, color="#8b949e")

    # --- Panel 4: Mid-IR W1 - W2 Trajectory (Stern AGN Wedge Check) + Optical g-r ---
    ax4 = fig.add_subplot(gs[1, 1])
    _style_ax(ax4)
    if not vb_ir.empty:
        ax4.plot(vb_ir["mjd"], vb_ir["w1_w2"], "o-", color="#ffa657", lw=1.5, ms=5.0, label="NEOWISE W1 − W2")
        ax4.axhline(0.80, color="#f85149", lw=1.1, ls="--", alpha=0.8, label="Stern+12 AGN Wedge (0.8)")
        ax4.axhspan(0.80, max(1.6, float(vb_ir["w1_w2"].max()) + 0.25), color="#f85149", alpha=0.08)
        if np.isfinite(t_pk):
            ax4.axvline(t_pk, color="#3fb950", lw=1.3, ls="-", alpha=0.8)
    # Add text summary box of key vetting diagnostics
    info_lines = [
        f"Score: {rec['discovery_score']:.1f}  |  Single-Ep Flux Frac: {rec.get('flare_frac_365d', np.nan):.2f}",
        f"Peak Optical: {rec.get('m_peak_best', np.nan):.2f} mag  |  (g-r)_pk: {rec.get('g_r_peak', np.nan):+.2f}",
        f"Color Slope: {rec.get('color_slope_30d', np.nan):+.2f} mag/30d  |  M_abs: {rec.get('m_abs_peak', np.nan):.1f}",
        f"log L_opt: {rec.get('log10_l_opt_erg_s', np.nan):.2f}  |  log L_dust: {rec.get('log10_l_dust_erg_s', np.nan):.2f}",
        f"Pre-IR RMS(W1): {rec.get('w1_pre_rms', np.nan):.3f}  |  Base W1-W2: {rec.get('w1_w2_base', np.nan):+.2f}",
        f"Gaia Star: {rec.get('is_galactic_star')}  |  Milliquas: {rec.get('in_milliquas')}  |  VSX: {rec.get('in_vsx')}",
    ]
    if rec.get("veto_reason"):
        info_lines.append(f"VETO: {rec['veto_reason']}")
    ax4.text(
        0.03,
        0.04,
        "\n".join(info_lines),
        transform=ax4.transAxes,
        fontsize=7.6,
        family="monospace",
        color="#e6edf3",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0e1117", edgecolor="#30363d", alpha=0.92),
    )
    ax4.set_xlabel("MJD")
    ax4.set_ylabel("Mid-IR Color W1 − W2 (Vega mag)")
    ax4.set_title("Mid-IR Dust Reddening & Multi-Archive Vetting Audit", fontsize=10.5, fontweight="bold")
    ax4.legend(loc="upper left", fontsize=7.8, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax4.grid(alpha=0.18, color="#8b949e")

    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_campaign_overview(df_all: pd.DataFrame, df_bench: pd.DataFrame, out_path: Path) -> None:
    """Create a 2-panel Campaign 4A overview diagram (Mid-IR Dust Echo Phase Space & Optical Color/Decay)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=150, facecolor="#0e1117")
    fig.suptitle(
        "Campaign 4A — Joint ZTF + 10.5-Yr NEOWISE-R Extragalactic Transient & Dust Echo Discovery Space",
        color="#f0f4f8",
        fontsize=12.5,
        fontweight="bold",
        y=0.97,
    )

    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=9.5)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.18, color="#8b949e")

    tier_styles = {
        "TIER1_GOLD_TDE_DUST_ECHO": ("#ffa657", "*", 170, "Tier 1: Gold TDE + Dust Echo"),
        "TIER2_SILVER_NUCLEAR_TDE": ("#58a6ff", "D", 65, "Tier 2: Nuclear TDE Candidate"),
        "TIER3_ORPHAN_EXTRAGALACTIC": ("#3fb950", "^", 70, "Tier 3: TNS-Unreported Orphan"),
        "TIER3_UNCLASSIFIED_TRANSIENT": ("#a5d6ff", "o", 45, "Tier 3: Unclassified AT"),
        "KNOWN_TDE_REDISCOVERED": ("#d2a8ff", "P", 95, "Blindly Rediscovered TDE"),
        "REJECTED_VETO": ("#6e7681", "x", 32, "Vetoed (AGN/Star/Known SN)"),
    }

    # --- Left Panel: ΔW2 Dust Echo Amplitude vs Pre-Flare (W1 - W2)_base ---
    ax1.axvline(0.75, color="#f85149", lw=1.2, ls="--", alpha=0.85, label="Stern+12 AGN Boundary (~0.75–0.8)")
    ax1.axvspan(0.75, 1.8, color="#f85149", alpha=0.07)
    ax1.axhline(0.25, color="#ffa657", lw=1.0, ls=":", alpha=0.8, label="Strong Dust Echo Threshold (ΔW2 ≥ 0.25)")

    for tier, (col, mk, sz, lbl) in tier_styles.items():
        sub = df_all[(df_all["discovery_tier"] == tier) & np.isfinite(df_all["w1_w2_base"]) & np.isfinite(df_all["dw2_echo_mag"])]
        if not sub.empty:
            ax1.scatter(sub["w1_w2_base"], sub["dw2_echo_mag"], c=col, marker=mk, s=sz, alpha=0.88, edgecolors="#0e1117", linewidths=0.5, label=f"{lbl} ({len(sub)})", zorder=4 if "TIER1" in tier else 3)

    if not df_bench.empty:
        bsub = df_bench[np.isfinite(df_bench["w1_w2_base"]) & np.isfinite(df_bench["dw2_echo_mag"])]
        ax1.scatter(bsub["w1_w2_base"], bsub["dw2_echo_mag"], c="#ffdf5d", marker="*", s=240, edgecolors="#f85149", linewidths=1.1, label="Published TDE Benchmarks", zorder=6)
        for _, r in bsub.iterrows():
            ax1.annotate(r.get("benchmark_name", r["oid"]), (r["w1_w2_base"], r["dw2_echo_mag"]), xytext=(6, 4), textcoords="offset points", color="#ffdf5d", fontsize=8.5, fontweight="bold")

    # Label top Tier 1 / Tier 2 discoveries
    top_lbl = df_all[df_all["discovery_tier"].isin(["TIER1_GOLD_TDE_DUST_ECHO", "KNOWN_TDE_REDISCOVERED"]) & np.isfinite(df_all["dw2_echo_mag"])].head(6)
    for _, r in top_lbl.iterrows():
        ax1.annotate(r["oid"], (r["w1_w2_base"], r["dw2_echo_mag"]), xytext=(5, -9), textcoords="offset points", color="#ffa657", fontsize=7.8)

    ax1.set_xlim(-0.4, 1.5)
    ax1.set_xlabel("Pre-Flare Quiescent Host Color (W1 − W2)_base (mag)")
    ax1.set_ylabel("Post-Flare NEOWISE Echo Brightening ΔW2 (mag)")
    ax1.set_title("Mid-IR Dust Echo Amplitude vs. Host AGN Diagnostic", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.3, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # --- Right Panel: Optical Peak Color (g - r)_peak vs Rees/Phinney Fallback Decay Index p ---
    ax2.axvline(5.0 / 3.0, color="#79c0ff", lw=1.3, ls="--", alpha=0.85, label="Canonical Rees Fallback p = 5/3")
    ax2.axhline(0.25, color="#3fb950", lw=1.0, ls=":", alpha=0.75, label="Blue Optical TDE Zone (g − r ≤ 0.25)")
    ax2.axhspan(-0.8, 0.25, color="#3fb950", alpha=0.05)

    for tier, (col, mk, sz, lbl) in tier_styles.items():
        sub = df_all[(df_all["discovery_tier"] == tier) & np.isfinite(df_all["decay_power_p"]) & np.isfinite(df_all["g_r_peak"])]
        if not sub.empty:
            ax2.scatter(sub["decay_power_p"], sub["g_r_peak"], c=col, marker=mk, s=sz, alpha=0.88, edgecolors="#0e1117", linewidths=0.5, zorder=4 if "TIER1" in tier else 3)

    if not df_bench.empty:
        bsub = df_bench[np.isfinite(df_bench["decay_power_p"]) & np.isfinite(df_bench["g_r_peak"])]
        ax2.scatter(bsub["decay_power_p"], bsub["g_r_peak"], c="#ffdf5d", marker="*", s=240, edgecolors="#f85149", linewidths=1.1, zorder=6)
        for _, r in bsub.iterrows():
            ax2.annotate(r.get("benchmark_name", r["oid"]), (r["decay_power_p"], r["g_r_peak"]), xytext=(6, 4), textcoords="offset points", color="#ffdf5d", fontsize=8.5, fontweight="bold")

    ax2.set_xlim(0.2, 4.1)
    ax2.set_ylim(-0.7, 1.3)
    ax2.set_xlabel("Post-Peak Optical Power-Law Decay Index p  [F(t) ∝ (t − t₀)⁻ᵖ]")
    ax2.set_ylabel("Peak Optical Color (g − r)_peak (AB mag)")
    ax2.set_title("Optical Color vs. Tidal Fallback Decay Power-Law", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.8, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ==============================================================================
# Full End-to-End Object Vetting Driver
# ==============================================================================

def vet_single_object(
    base_row: dict[str, Any],
    is_benchmark: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run Stages 2, 3, 4, and 5 on a single ZTF object."""
    oid = str(base_row["oid"])
    rec = dict(base_row)

    # Stage 2: ZTF optical light curve & physics
    df_lc, prob_info = fetch_alerce_object_data(oid)
    rec.update(prob_info)
    opt = analyze_ztf_optical(df_lc)
    rec.update(opt)

    ra = float(rec["ra"]) if np.isfinite(rec.get("ra", np.nan)) else float(rec.get("ra_med", np.nan))
    dec = float(rec["dec"]) if np.isfinite(rec.get("dec", np.nan)) else float(rec.get("dec_med", np.nan))
    rec["ra"] = ra
    rec["dec"] = dec

    # Stage 3: Multi-archive host, star/AGN veto, and live official IAU TNS check
    arch = vet_multiarchive(ra, dec, rec.get("m_peak_best", np.nan), query_tns=True)
    rec.update(arch)

    # Stage 4: 10.5-Year NEOWISE-R dust echo analysis
    df_nw_raw = fetch_neowise_gator(ra, dec, radius_arcsec=3.0)
    vb_ir = bin_neowise_visits(df_nw_raw)
    ir = analyze_neowise_echo(
        vb_ir,
        rec.get("t_peak_mjd", np.nan),
        dl_mpc=rec.get("dl_mpc", np.nan),
        aw_w1_w2=rec.get("aw_w1_w2", np.nan),
    )
    rec.update(ir)

    # Stage 5: Classification & composite discovery score
    tier, veto, score = classify_candidate(rec, is_benchmark=is_benchmark)
    rec["discovery_tier"] = tier
    rec["veto_reason"] = veto
    rec["discovery_score"] = score
    return rec, df_lc, vb_ir


def run_campaign(max_optical_scan: int = 110, max_deep_vet: int = 42, make_plots: bool = True) -> dict[str, Any]:
    t_start = time.time()
    print("=" * 78)
    print("CAMPAIGN 4A — JOINT ZTF + 10.5-YR NEOWISE-R TDE & DUST ECHO DISCOVERY SWEEP")
    print("=" * 78)

    # --- Stage 0: Published TDE Benchmarks ---
    print("\n[Stage 0] Verifying pipeline recovery on 3 published TDE benchmarks...")
    bench_rows = []
    bench_cache: dict[str, tuple[dict, pd.DataFrame, pd.DataFrame]] = {}
    for b in BENCHMARKS:
        base = {
            "oid": b["oid"],
            "benchmark_name": b["name"],
            "expected_echo": b["expected_echo"],
            "ra": b["ra"],
            "dec": b["dec"],
            "primary_class": "BENCHMARK",
            "best_prob": 1.0,
        }
        rec, df_lc, vb_ir = vet_single_object(base, is_benchmark=True)
        rec["benchmark_passed"] = bool(rec["ir_verdict"] == b["expected_echo"])
        bench_rows.append(rec)
        bench_cache[b["oid"]] = (rec, df_lc, vb_ir)
        print(
            f"  * {b['name']:12s} ({b['oid']}): TNS={rec['tns_name']} ({rec['tns_type']}), "
            f"z={rec['best_z']:.4f}, (g-r)={rec['g_r_peak']:+.2f}, p={rec['decay_power_p']:.2f} | "
            f"NEOWISE dW2={rec['dw2_echo_mag']:+.2f} mag (SNR={rec['snr_w2_echo']:.1f}, lag={rec['echo_lag_days']:.0f}d, "
            f"T_dust={rec['t_dust_k']:.0f}K) -> {rec['ir_verdict']} "
            f"[{'PASS' if rec['benchmark_passed'] else 'CHECK'}]"
        )

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "benchmarks_verification.csv", index=False)

    # --- Stage 1: Harvest Live ALeRCE ZTF Pool ---
    print()
    df_raw = harvest_alerce_candidates(include_recent=True, include_slsn=True)
    if df_raw.empty:
        raise RuntimeError("ALeRCE candidate harvest returned zero objects.")
    df_raw.to_csv(OUT_DIR / "alerce_harvest_raw.csv", index=False)

    # Exclude benchmarks from blind discovery list (or keep them separate — wait: let's keep real blind pool!)
    pool = df_raw[df_raw["passes_precut"]].head(max_optical_scan).copy()
    print(f"\n[Stage 2] Fetching & analyzing ZTF optical light curves for top {len(pool)} extragalactic candidates...")

    opt_results: list[dict[str, Any]] = []
    lc_store: dict[str, pd.DataFrame] = {}

    def _opt_worker(row_dict: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
        oid = str(row_dict["oid"])
        df_lc, prob_info = fetch_alerce_object_data(oid)
        merged = dict(row_dict)
        merged.update(prob_info)
        merged.update(analyze_ztf_optical(df_lc))
        return merged, df_lc

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_opt_worker, r.to_dict()) for _, r in pool.iterrows()]
        for fut in as_completed(futs):
            try:
                mrec, df_lc = fut.result()
                opt_results.append(mrec)
                lc_store[mrec["oid"]] = df_lc
            except Exception:
                continue

    df_opt = pd.DataFrame(opt_results)
    # Optical pre-ranking to choose the best single-episode extragalactic flares for deep multi-archive + NEOWISE vetting
    def _opt_rank(r: pd.Series) -> float:
        s = float(r.get("pre_score", 0.0)) * 0.45
        if r.get("is_single_episode"):
            s += 40.0
        else:
            s -= 30.0
        site = r.get("site_class", "")
        if site == "NUCLEAR":
            s += 22.0
        elif site == "NEAR_NUCLEAR":
            s += 12.0
        elif site == "OFF_NUCLEAR":
            s += 4.0
        gr = r.get("g_r_peak", np.nan)
        if np.isfinite(gr) and -0.6 <= gr <= 0.35:
            s += 15.0
        r2 = r.get("t53_r2", np.nan)
        if np.isfinite(r2) and r2 >= 0.60:
            s += 12.0
        if r.get("neowise_overlap"):
            s += 15.0
        # Penalize if ATAT strongly thinks it's an AGN/QSO/CV
        if float(r.get("prob_atat_agn", 0.0) or 0.0) > 0.35 or float(r.get("prob_atat_cv", 0.0) or 0.0) > 0.35:
            s -= 15.0
        return s

    df_opt["opt_rank_score"] = df_opt.apply(_opt_rank, axis=1)
    df_opt = df_opt.sort_values("opt_rank_score", ascending=False).reset_index(drop=True)
    n_single = int(df_opt["is_single_episode"].sum())
    n_nuc = int((df_opt["site_class"] == "NUCLEAR").sum())
    print(
        f"[Stage 2] Optical analysis complete on {len(df_opt)} objects: "
        f"{n_single} clean single-episode flares, {n_nuc} nuclear (distnr <= 1.2\")."
    )

    # Select top candidates for Stage 3a (VizieR) + Stage 4 (10.5-yr NEOWISE-R) deep vetting
    shortlist = df_opt[df_opt["n_det_clean"] >= 8].head(max_deep_vet).copy()
    print(f"\n[Stages 3–4] Deep vetting top {len(shortlist)} candidates (Gaia/Milliquas/VSX/GLADE+/SDSS/AllWISE + 10.5-yr NEOWISE-R)...")

    vetted_rows: list[dict[str, Any]] = []
    ir_store: dict[str, pd.DataFrame] = {}

    def _deep_worker(row_dict: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
        rec = dict(row_dict)
        ra = float(rec["ra"])
        dec = float(rec["dec"])
        arch = vet_multiarchive(ra, dec, rec.get("m_peak_best", np.nan), query_tns=False)
        rec.update(arch)
        # Skip slow IRSA Gator NEOWISE query if already hard-vetoed by Gaia/Milliquas/VSX/AllWISE Stern AGN
        pre_veto = (
            rec.get("is_galactic_star")
            or rec.get("in_milliquas")
            or (rec.get("sdss_class") == "STAR" and not np.isfinite(rec.get("glade_z", np.nan)))
            or (np.isfinite(rec.get("aw_w1_w2", np.nan)) and rec["aw_w1_w2"] >= 0.78)
        )
        if pre_veto:
            vb_ir = pd.DataFrame()
            ir = analyze_neowise_echo(
                vb_ir,
                rec.get("t_peak_mjd", np.nan),
                dl_mpc=rec.get("dl_mpc", np.nan),
                aw_w1_w2=rec.get("aw_w1_w2", np.nan),
            )
            if np.isfinite(rec.get("aw_w1_w2", np.nan)) and rec["aw_w1_w2"] >= 0.78:
                ir["ir_verdict"] = "AGN_STERN_OR_VARIABLE"
        else:
            df_nw_raw = fetch_neowise_gator(ra, dec, radius_arcsec=3.0)
            vb_ir = bin_neowise_visits(df_nw_raw)
            ir = analyze_neowise_echo(
                vb_ir,
                rec.get("t_peak_mjd", np.nan),
                dl_mpc=rec.get("dl_mpc", np.nan),
                aw_w1_w2=rec.get("aw_w1_w2", np.nan),
            )
        rec.update(ir)
        tier, veto, score = classify_candidate(rec, is_benchmark=False)
        rec["discovery_tier"] = tier
        rec["veto_reason"] = veto
        rec["discovery_score"] = score
        return rec, vb_ir

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_deep_worker, r.to_dict()) for _, r in shortlist.iterrows()]
        done_n = 0
        for fut in as_completed(futs):
            done_n += 1
            try:
                vrec, vb_ir = fut.result()
                vetted_rows.append(vrec)
                ir_store[vrec["oid"]] = vb_ir
                if done_n % 10 == 0 or vrec["ir_verdict"] in ("STRONG_DUST_ECHO", "MODERATE_DUST_ECHO"):
                    print(
                        f"  [{done_n:2d}/{len(shortlist)}] {vrec['oid']} | pre-TNS={vrec['discovery_tier']:26s} | "
                        f"Site={vrec['site_class']:12s} | IR={vrec['ir_verdict']} "
                        f"(dW2={vrec.get('dw2_echo_mag', np.nan):+.2f}, SNR={vrec.get('snr_w2_echo', np.nan):.1f})"
                    )
            except Exception as exc:
                print(f"  ! deep vetting error: {exc}")

    # Stage 4b: Polite sequential Live Official IAU TNS verification ONLY on clean non-vetoed survivors!
    clean_indices = [
        i for i, r in enumerate(vetted_rows)
        if r["discovery_tier"] != "REJECTED_VETO"
    ]
    # Sort so strongest dust echoes & nuclear candidates are verified first (cap at 24 for polite runtime)
    clean_indices.sort(key=lambda i: vetted_rows[i]["discovery_score"], reverse=True)
    to_tns = clean_indices[:24]
    print(f"\n[Stage 4b] Running polite sequential live IAU TNS audit on {len(to_tns)} clean non-vetoed survivors...")
    for k, idx in enumerate(to_tns, 1):
        rec = vetted_rows[idx]
        tns = query_tns_live(rec["ra"], rec["dec"], radius_arcsec=10.0)
        rec.update(tns)
        # Update best_z / luminosity if TNS supplies a spectroscopic redshift!
        if np.isfinite(rec.get("tns_z", np.nan)) and rec["tns_z"] > 0.0005:
            z = float(rec["tns_z"])
            rec["best_z"] = z
            rec["best_z_src"] = "TNS"
            dl_mpc = float(COSMO.luminosity_distance(z).to(u.Mpc).value)
            rec["dl_mpc"] = dl_mpc
            if np.isfinite(rec.get("m_peak_best", np.nan)):
                dist_mod = 5.0 * math.log10(dl_mpc * 1e6 / 10.0)
                rec["m_abs_peak"] = float(rec["m_peak_best"] - dist_mod + 2.5 * math.log10(1.0 + z))
                f_nu_cgs = 3631.0 * JY_TO_CGS * (10.0 ** (-0.4 * rec["m_peak_best"]))
                l_opt = 4.0 * math.pi * ((dl_mpc * MPC_TO_CM) ** 2) * (C_LIGHT / 5.5e-7) * f_nu_cgs / (1.0 + z)
                if l_opt > 0:
                    rec["log10_l_opt_erg_s"] = float(math.log10(l_opt))
            # Recompute dust luminosity if IR echo exists
            vb_ir = ir_store.get(rec["oid"], pd.DataFrame())
            if not vb_ir.empty:
                ir_upd = analyze_neowise_echo(
                    vb_ir, rec.get("t_peak_mjd", np.nan), dl_mpc=dl_mpc, aw_w1_w2=rec.get("aw_w1_w2", np.nan)
                )
                rec["log10_l_dust_erg_s"] = ir_upd.get("log10_l_dust_erg_s", rec.get("log10_l_dust_erg_s", np.nan))

        tier, veto, score = classify_candidate(rec, is_benchmark=False)
        rec["discovery_tier"] = tier
        rec["veto_reason"] = veto
        rec["discovery_score"] = score
        print(
            f"  [TNS {k:2d}/{len(to_tns)}] {rec['oid']} -> {tier:28s} | "
            f"TNS={rec['tns_status']} ({rec['tns_name']} {rec['tns_type']}) | "
            f"IR={rec['ir_verdict']} (dW2={rec.get('dw2_echo_mag', np.nan):+.2f}, SNR={rec.get('snr_w2_echo', np.nan):.1f})"
        )

    df_vet = pd.DataFrame(vetted_rows)
    tier_order = {
        "TIER1_GOLD_TDE_DUST_ECHO": 0,
        "TIER2_SILVER_NUCLEAR_TDE": 1,
        "TIER3_ORPHAN_EXTRAGALACTIC": 2,
        "TIER3_UNCLASSIFIED_TRANSIENT": 3,
        "KNOWN_TDE_REDISCOVERED": 4,
        "REJECTED_VETO": 5,
    }
    df_vet["_tier_ord"] = df_vet["discovery_tier"].map(lambda x: tier_order.get(x, 9))
    df_vet = df_vet.sort_values(["_tier_ord", "discovery_score"], ascending=[True, False]).drop(columns=["_tier_ord"]).reset_index(drop=True)
    df_vet.to_csv(OUT_DIR / "tde_dust_echo_candidates.csv", index=False)

    # --- Stage 5: Plots ---
    plotted: list[str] = []
    if make_plots:
        print("\n[Stage 5] Rendering campaign overview & 4-panel vetting sheets (with DESI Legacy DR10 cutouts)...")
        plot_campaign_overview(df_vet, df_bench, PLOT_DIR / "campaign_4a_overview.png")
        plotted.append("campaign_4a_overview.png")

        # Plot all 3 benchmarks
        for b in BENCHMARKS:
            brec, blc, bir = bench_cache[b["oid"]]
            fname = f"BENCH_{b['oid']}_{b['name'].replace(' ', '_')}.png"
            plot_vetting_sheet(brec, blc, bir, PLOT_DIR / fname)
            plotted.append(fname)

        # Plot top clean discovery candidates (up to 12) + any blindly rediscovered TDEs (up to 3)
        clean_top = df_vet[df_vet["discovery_tier"].str.startswith("TIER")].head(12)
        redisc_top = df_vet[df_vet["discovery_tier"] == "KNOWN_TDE_REDISCOVERED"].head(3)
        for _, row in pd.concat([clean_top, redisc_top], ignore_index=True).iterrows():
            oid = row["oid"]
            fname = f"{row['discovery_tier'][:5]}_{oid}_vetting.png"
            plot_vetting_sheet(row.to_dict(), lc_store.get(oid, pd.DataFrame()), ir_store.get(oid, pd.DataFrame()), PLOT_DIR / fname)
            plotted.append(fname)

    # --- Summary JSON ---
    tier_counts = df_vet["discovery_tier"].value_counts().to_dict()
    tns_counts = df_vet["tns_status"].value_counts().to_dict()
    ir_counts = df_vet["ir_verdict"].value_counts().to_dict()

    def _clean_top_records(sub_df: pd.DataFrame, k: int = 12) -> list[dict[str, Any]]:
        cols = [
            "oid", "discovery_tier", "discovery_score", "ra", "dec", "gal_b_deg",
            "primary_class", "best_prob", "site_class", "distnr_med_arcsec",
            "t_peak_mjd", "m_peak_best", "g_r_peak", "color_slope_30d",
            "decay_power_p", "t53_r2", "flare_frac_365d",
            "tns_status", "tns_name", "tns_type", "tns_disc_date",
            "best_z", "best_z_src", "m_abs_peak", "log10_l_opt_erg_s",
            "ir_verdict", "w1_w2_base", "dw1_echo_mag", "dw2_echo_mag",
            "snr_w2_echo", "delta_w1_w2_echo", "echo_lag_days", "t_dust_k", "log10_l_dust_erg_s",
        ]
        recs = []
        for _, r in sub_df.head(k).iterrows():
            d = {}
            for c in cols:
                v = r.get(c, None)
                if isinstance(v, (float, np.floating)):
                    d[c] = None if not np.isfinite(v) else round(float(v), 4)
                elif isinstance(v, (np.integer,)):
                    d[c] = int(v)
                elif isinstance(v, (np.bool_,)):
                    d[c] = bool(v)
                else:
                    d[c] = v
            recs.append(d)
        return recs

    summary = {
        "campaign": "4a_ztf_neowise_tde_hunt",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.time() - t_start, 1),
        "counts": {
            "alerce_harvest_unique": int(len(df_raw)),
            "alerce_extragalactic_precut": int(df_raw["passes_precut"].sum()),
            "optical_analyzed": int(len(df_opt)),
            "optical_single_episode": int(n_single),
            "deep_vetted": int(len(df_vet)),
            "by_discovery_tier": {str(k): int(v) for k, v in tier_counts.items()},
            "by_tns_status": {str(k): int(v) for k, v in tns_counts.items()},
            "by_ir_verdict": {str(k): int(v) for k, v in ir_counts.items()},
        },
        "benchmarks": [
            {
                "name": r["benchmark_name"],
                "oid": r["oid"],
                "tns_name": r["tns_name"],
                "tns_type": r["tns_type"],
                "expected_echo": r["expected_echo"],
                "observed_ir_verdict": r["ir_verdict"],
                "passed": bool(r["benchmark_passed"]),
                "w1_w2_base": round(float(r["w1_w2_base"]), 3) if np.isfinite(r["w1_w2_base"]) else None,
                "dw1_echo_mag": round(float(r["dw1_echo_mag"]), 3) if np.isfinite(r["dw1_echo_mag"]) else None,
                "dw2_echo_mag": round(float(r["dw2_echo_mag"]), 3) if np.isfinite(r["dw2_echo_mag"]) else None,
                "snr_w2_echo": round(float(r["snr_w2_echo"]), 2) if np.isfinite(r["snr_w2_echo"]) else None,
                "echo_lag_days": round(float(r["echo_lag_days"]), 1) if np.isfinite(r["echo_lag_days"]) else None,
                "t_dust_k": round(float(r["t_dust_k"]), 0) if np.isfinite(r["t_dust_k"]) else None,
            }
            for r in bench_rows
        ],
        "top_clean_discoveries": _clean_top_records(df_vet[df_vet["discovery_tier"].str.startswith("TIER")], k=15),
        "blindly_rediscovered_tdes": _clean_top_records(df_vet[df_vet["discovery_tier"] == "KNOWN_TDE_REDISCOVERED"], k=10),
        "plots_generated": plotted,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"CAMPAIGN 4A COMPLETE in {summary['runtime_sec']:.1f}s")
    print(f"  Benchmarks passed : {sum(1 for b in summary['benchmarks'] if b['passed'])}/{len(summary['benchmarks'])}")
    print(f"  Tier counts       : {summary['counts']['by_discovery_tier']}")
    print(f"  TNS status counts : {summary['counts']['by_tns_status']}")
    print(f"  IR verdict counts : {summary['counts']['by_ir_verdict']}")
    print(f"  Outputs written to: {OUT_DIR}")
    print("=" * 78)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Campaign 4A: Joint ZTF + NEOWISE-R TDE & Mid-IR Dust Echo Hunt")
    parser.add_argument("--max-optical", type=int, default=110, help="Max extragalactic ZTF objects for Stage 2 optical analysis")
    parser.add_argument("--max-vet", type=int, default=42, help="Max top optical candidates for Stage 3-4 deep TNS+NEOWISE vetting")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG diagnostic sheets")
    args = parser.parse_args()
    run_campaign(max_optical_scan=args.max_optical, max_deep_vet=args.max_vet, make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
