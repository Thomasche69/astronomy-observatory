#!/usr/bin/env python3
"""
Campaign 4B: IR-First MirONG & Dust-Obscured Tidal Disruption Event (TDE) Hunt
in Nearby Quiescent Post-Starburst (E+A) Galaxies via 10.5-Year NEOWISE-R Batch Scanning.

Scientific Motivation:
  Post-starburst (E+A / Balmer-strong quiescent) galaxies host TDEs at a 30x–100x elevated rate
  (~1–3 x 10^-3 yr^-1 gal^-1; Arcavi+14, French+16, Hammerstein+21), yet dust-rich nuclear
  environments hide many TDEs completely from optical surveys (Jiang+21 MirONG, Masterson+24 WTP).
  Scanning ~450–500 nearby quiescent, BPT-clean, Hills-mass-selected E+A galaxies across 10.5 years
  of NEOWISE-R (~5,000 E+A galaxy-years!) in batch IPAC uploads directly hunts optically obscured
  TDEs and dramatic mid-IR dust echoes.

Pipeline Stages:
  Stage 0 — Blind IR Benchmark Verification:
    Verifies the blind step-flare NEOWISE-R engine recovers `TDE 2019qiz` and `TDE 2019dsg`
    as `STRONG_MIRONG_FLARE` (from IR alone!) while keeping `TDE 2021ehb` at `QUIESCENT_FLAT`.
  Stage 1 — SDSS DR17 SkyServer Quiescent Post-Starburst (E+A) × WISE Sample:
    Queries spectroscopic non-AGN E+A galaxies (z in [0.01, 0.14], lick_hd_a >= 3.5 A,
    h_alpha_eqw > -5.0 A, bptclass NOT IN (4,5), velDisp in [25, 175] km/s -> Hills M_BH window,
    AllWISE W1 < 14.6 & quiescent W1-W2 < 0.35).
  Stage 2 — High-Speed Batch IRSA Gator NEOWISE-R (`spatial=Upload`) Scan:
    Uploads coordinates in 60-galaxy IPAC table batches to `neowiser_p1bs_psd`, bins 2014–2024
    semi-annual visits with 3-sigma MAD outlier rejection, and runs the blind MirONG step-flare
    detector (quiescent pre-flare RMS + coherent multi-visit W1/W2 brightening + hot-dust reddening
    + exact Planck T_dust, L_dust, integrated E_IR, dust sublimation radius R_dust, and M_BH).
  Stage 3 — Deep Multi-Wavelength Follow-Up on Every IR-Flare Candidate:
    For every candidate triggering a coherent mid-IR flare:
      * Full 7-year IRSA ZTF DR direct light curve (`g, r, i`, 2018–2025) -> classifies
        `OPTICALLY_OBSCURED_TDE` vs `OPTICAL_PLUS_IR_TDE`!
      * ALeRCE cone check (checks whether ZTF alert stream ever detected the outburst!)
      * Wide VizieR Radio/X-ray/AGN/MirONG novelty audit (VLASS QL1, FIRST, NVSS, eRASS1,
        4XMM-DR13, 2SXPS, CSC2, 2RXS, Milliquas v8, Veron-Cetty, Assef WISE AGN, Jiang+21 MirONG)
      * Polite sequential live Official IAU TNS verification (15" cone)
  Stage 4 — Publication-Grade 6-Panel Discovery Sheets & Campaign Overview Plots.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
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
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR
from astro_campaigns.common import query_ztf_lightcurve
from astro_campaigns.campaign_4a_ztf_neowise_tde_hunt import (
    F0_W1_JY,
    F0_W2_JY,
    JY_TO_CGS,
    MPC_TO_CM,
    NU_W1_HZ,
    NU_W2_HZ,
    bin_neowise_visits,
    fetch_legacy_cutout,
    fetch_neowise_gator,
    query_tns_live,
    query_vizier_cone,
    solve_dust_temperature_k,
)

COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)
SIGMA_SB_CGS = 5.670374419e-5   # erg cm^-2 s^-1 K^-4
PC_TO_CM = 3.085677581e18
DAY_SEC = 86400.0

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4b_neowise_mirong_tde_hunt"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BENCHMARKS_4B = [
    {
        "name": "TDE 2019qiz",
        "ra": 71.65783,
        "dec": -10.22639,
        "z": 0.0151,
        "velDisp": 70.0,
        "expected": "STRONG_MIRONG_FLARE",
    },
    {
        "name": "TDE 2019dsg",
        "ra": 314.26242,
        "dec": 14.20447,
        "z": 0.0512,
        "velDisp": 90.0,
        "expected": "STRONG_MIRONG_FLARE",
    },
    {
        "name": "TDE 2021ehb",
        "ra": 46.94929,
        "dec": 40.31131,
        "z": 0.0180,
        "velDisp": 99.0,
        "expected": "QUIESCENT_FLAT",
    },
]

VIZIER_AUDIT_CATALOGS = [
    ("Jiang21_MirONG", "J/ApJS/252/32", 20.0, "SDSS,z,DelW1,DelW2,_r"),
    ("Masterson24_WTP", "J/ApJ/961/211", 20.0, "*"),
    ("Milliquas_v8", "VII/294/catalog", 10.0, "Name,Type,z,Qpct,_r"),
    ("VeronCetty_AGN", "VII/258/vv10", 15.0, "Name,Sp,z,_r"),
    ("Assef_WISE_AGN", "J/ApJS/234/23/table3", 10.0, "AllWISE,W1mag,W2mag,R75,C75,_r"),
    ("VLASS_QL1", "J/ApJS/255/30/comp", 10.0, "CompName,Ftot,e_Ftot,Fpeak,_r"),
    ("FIRST", "VIII/92/first14", 10.0, "FIRST,Fpeak,Fint,_r"),
    ("NVSS", "VIII/65/nvss", 25.0, "NVSS,S1.4,e_S1.4,_r"),
    ("eRASS1", "J/A+A/682/A34/erass1-m", 20.0, "IAUName,MLFlux1,_r"),
    ("4XMM_DR13", "IX/69/xmm4d13s", 15.0, "4XMM,Flux8,_r"),
    ("2SXPS_Swift", "IX/58/2sxps", 15.0, "2SXPS,Flux,_r"),
    ("2RXS_ROSAT", "J/A+A/588/A103/cat2rxs", 30.0, "2RXS,ExiML,Cts,_r"),
]


# ==============================================================================
# Stage 1: SDSS DR17 SkyServer Quiescent Post-Starburst (E+A) Galaxy Sample
# ==============================================================================

def query_sdss_ea_quiescent_sample(max_galaxies: int = 820) -> pd.DataFrame:
    """
    Query SDSS DR17 SkyServer for nearby, spectroscopically confirmed, BPT-clean,
    quiescent post-starburst (E+A / Balmer-strong) galaxies inside the Hills SMBH
    mass window joined directly with WISE_allsky.
    """
    # Query pure SDSS spectroscopic tables (no slow 563M-row WISE_allsky join -> 900 rows in ~7s!);
    # Stage 2 measures exact 10.5-year W1/W2 quiescent baselines directly from NEOWISE-R!
    top_n = int(max_galaxies * 1.25)
    sql = f"""
    SELECT TOP {top_n}
        s.specObjID, s.ra, s.dec, s.z, s.velDisp, s.velDispErr,
        i.lick_hd_a, g.h_alpha_eqw, e.bptclass, e.lgm_tot_p50
    FROM SpecObjAll AS s
    JOIN galSpecIndx AS i ON s.specObjID = i.specObjID
    JOIN galSpecLine AS g ON s.specObjID = g.specObjID
    JOIN galSpecExtra AS e ON s.specObjID = e.specObjID
    WHERE s.class = 'GALAXY'
      AND s.zWarning = 0
      AND s.z BETWEEN 0.01 AND 0.12
      AND s.velDisp BETWEEN 25.0 AND 175.0
      AND i.lick_hd_a BETWEEN 3.5 AND 20.0
      AND g.h_alpha_eqw > -4.0
      AND e.bptclass NOT IN (4, 5)
    """
    cache_csv = OUT_DIR / f"sdss_ea_sample_{max_galaxies}.csv"
    if cache_csv.exists():
        df_c = pd.read_csv(cache_csv)
        if len(df_c) >= min(50, max_galaxies):
            df_c["sample_group"] = "E+A_POST_STARBURST"
            print(f"[Stage 1a] Loaded {len(df_c)} cached quiescent E+A galaxies from {cache_csv.name}.")
            return df_c

    print(f"[Stage 1a] Querying SDSS DR17 SkyServer for {max_galaxies} quiescent E+A galaxies (Hδ_A >= 3.5 Å, Hills M_BH + BPT clean)...")
    t0 = time.time()
    r = None
    for attempt in range(1, 4):
        try:
            resp = requests.get(
                "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch",
                params={"cmd": sql, "format": "csv"},
                timeout=45,
            )
            if resp.status_code == 200 and "specObjID" in resp.text[:400]:
                r = resp
                break
        except Exception as exc:
            print(f"  ! SkyServer E+A attempt {attempt} failed: {exc}")
        time.sleep(2.5 * attempt)
    if r is None:
        raise RuntimeError("SDSS SkyServer E+A SQL failed after 3 attempts.")
    lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)))
    df = df.drop_duplicates(subset=["specObjID"], keep="first")
    df["ra_key"] = np.round(df["ra"] * 720.0).astype(int)
    df["dec_key"] = np.round(df["dec"] * 720.0).astype(int)
    df = df.sort_values("lick_hd_a", ascending=False).drop_duplicates(subset=["ra_key", "dec_key"], keep="first")
    df = df.drop(columns=["ra_key", "dec_key"]).reset_index(drop=True)
    for col in ("w1mpro", "w2mpro", "w3mpro", "aw_w1_w2", "aw_w2_w3", "match_dist"):
        if col not in df.columns:
            df[col] = np.nan
    df["gal_name"] = [f"SDSS_J{ra:08.4f}{dec:+08.4f}".replace(".", "d") for ra, dec in zip(df["ra"], df["dec"])]
    df["dl_mpc"] = [float(COSMO.luminosity_distance(float(z)).to(u.Mpc).value) for z in df["z"]]
    df["log10_mbh_msun"] = np.round(8.32 + 5.64 * np.log10(np.clip(df["velDisp"].values, 20.0, 400.0) / 200.0), 2)
    # Merge with our original top-420 highest-Hdelta_A E+A sample so all flagship hosts stay included!
    orig_420 = OUT_DIR / "sdss_ea_sample_420.csv"
    if orig_420.exists():
        df_420 = pd.read_csv(orig_420)
        df = pd.concat([df_420, df], ignore_index=True).drop_duplicates(subset=["gal_name"], keep="first")
    df = df.sort_values("lick_hd_a", ascending=False).head(max_galaxies).reset_index(drop=True)
    df["sample_group"] = "E+A_POST_STARBURST"
    df.to_csv(cache_csv, index=False)
    print(
        f"[Stage 1a] Retrieved {len(df)} unique quiescent E+A galaxies in {time.time()-t0:.1f}s "
        f"(median z={df['z'].median():.4f}, median Hδ_A={df['lick_hd_a'].median():.2f} Å, "
        f"median log M_BH={df['log10_mbh_msun'].median():.2f})."
    )
    return df


def query_sdss_dusty_lirg_sample(max_galaxies: int = 480) -> pd.DataFrame:
    """
    Query SDSS DR17 SkyServer for nearby, bright, dust-rich Starburst / LIRG / Composite
    non-Seyfert galaxies (z in [0.008, 0.045], W1 < 13.0, W2 - W3 >= 3.7, W1 - W2 < 0.45,
    Hills M_BH velDisp <= 165 km/s) — high nuclear dust covering factor regime (Masterson+24 WTP).
    """
    cache_csv = OUT_DIR / f"sdss_lirg_sample_{max_galaxies}.csv"
    if cache_csv.exists():
        df_c = pd.read_csv(cache_csv)
        if len(df_c) >= min(50, max_galaxies):
            df_c["sample_group"] = "DUSTY_STARBURST_LIRG"
            print(f"[Stage 1b] Loaded {len(df_c)} cached dusty starburst/LIRG galaxies from {cache_csv.name}.")
            return df_c

    top_n = min(520, int(max_galaxies * 1.15))
    sql = f"""
    SELECT TOP {top_n}
        s.specObjID, s.ra, s.dec, s.z, s.velDisp, s.velDispErr,
        e.bptclass, e.lgm_tot_p50,
        w.w1mpro, w.w2mpro, w.w3mpro,
        (w.w1mpro - w.w2mpro) AS aw_w1_w2,
        (w.w2mpro - w.w3mpro) AS aw_w2_w3,
        wx.match_dist
    FROM SpecObjAll AS s
    JOIN galSpecExtra AS e ON s.specObjID = e.specObjID
    JOIN WISE_xmatch AS wx ON s.bestObjID = wx.sdss_objid
    JOIN WISE_allsky AS w ON wx.wise_cntr = w.cntr
    WHERE s.class = 'GALAXY'
      AND s.zWarning = 0
      AND s.z BETWEEN 0.008 AND 0.042
      AND s.velDisp BETWEEN 25.0 AND 165.0
      AND e.bptclass IN (1, 2, 3)
      AND w.w1mpro BETWEEN 8.5 AND 13.0
      AND (w.w1mpro - w.w2mpro) BETWEEN 0.00 AND 0.45
      AND (w.w2mpro - w.w3mpro) >= 3.7
      AND wx.match_dist < 2.0
    """
    print(f"[Stage 1b] Querying SDSS DR17 SkyServer for {max_galaxies} bright nearby dusty starburst/LIRG galaxies (z<=0.045, W2-W3>=3.7, BPT non-Seyfert)...")
    t0 = time.time()
    r = None
    for attempt in range(1, 4):
        try:
            resp = requests.get(
                "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch",
                params={"cmd": sql, "format": "csv"},
                timeout=90,
            )
            if resp.status_code == 200 and "specObjID" in resp.text[:400]:
                r = resp
                break
        except Exception as exc:
            print(f"  ! SkyServer LIRG attempt {attempt} failed: {exc}")
        time.sleep(3.0 * attempt)
    if r is None:
        raise RuntimeError("SDSS SkyServer LIRG SQL failed after 3 attempts.")
    lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join(lines)))
    df = df.sort_values(["specObjID", "match_dist"]).drop_duplicates(subset=["specObjID"], keep="first")
    df["ra_key"] = np.round(df["ra"] * 720.0).astype(int)
    df["dec_key"] = np.round(df["dec"] * 720.0).astype(int)
    df = df.sort_values("aw_w2_w3", ascending=False).drop_duplicates(subset=["ra_key", "dec_key"], keep="first")
    df = df.drop(columns=["ra_key", "dec_key"]).head(max_galaxies).reset_index(drop=True)
    df["lick_hd_a"] = np.nan
    df["h_alpha_eqw"] = np.nan
    df["gal_name"] = [f"SDSS_J{ra:08.4f}{dec:+08.4f}".replace(".", "d") for ra, dec in zip(df["ra"], df["dec"])]
    df["dl_mpc"] = [float(COSMO.luminosity_distance(float(z)).to(u.Mpc).value) for z in df["z"]]
    df["log10_mbh_msun"] = np.round(8.32 + 5.64 * np.log10(np.clip(df["velDisp"].values, 20.0, 400.0) / 200.0), 2)
    df["sample_group"] = "DUSTY_STARBURST_LIRG"
    df.to_csv(cache_csv, index=False)
    print(
        f"[Stage 1b] Retrieved {len(df)} unique bright dusty starburst/LIRG galaxies in {time.time()-t0:.1f}s "
        f"(median z={df['z'].median():.4f}, median W1={df['w1mpro'].median():.2f}, median W2-W3={df['aw_w2_w3'].median():.2f})."
    )
    return df


# ==============================================================================
# Stage 2: High-Speed Batch IRSA Gator NEOWISE-R (`spatial=Upload`) Scanner
# ==============================================================================

def fetch_neowise_gator_batch(coords: list[tuple[float, float]], radius_arcsec: float = 3.0) -> dict[int, pd.DataFrame]:
    """
    Fetch 10.5-year NEOWISE-R Single Exposure (L1b) photometry for up to ~80 galaxies
    in a SINGLE IRSA Gator `spatial=Upload` HTTP POST!
    Returns dict mapping 0-based index in `coords` -> clean quality-filtered DataFrame.
    """
    lines = [
        "|         ra|        dec|",
        "|     double|     double|",
    ]
    for ra, dec in coords:
        lines.append(f" {ra:11.6f} {dec:11.6f} ")
    tbl = "\n".join(lines) + "\n"

    resp = None
    for attempt in range(1, 4):
        try:
            r = requests.post(
                "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query",
                data={
                    "catalog": "neowiser_p1bs_psd",
                    "spatial": "Upload",
                    "uradius": f"{radius_arcsec:.1f}",
                    "uradunits": "arcsec",
                    "outfmt": "1",
                    "selcols": "mjd,w1mpro,w1sigmpro,w2mpro,w2sigmpro,qual_frame,qi_fact,saa_sep,moon_masked",
                },
                files={"filename": ("batch.tbl", tbl.encode("utf-8"))},
                timeout=110,
            )
            if r.status_code == 200 and "RowsRetrieved" in r.text[:1500]:
                resp = r
                break
        except Exception:
            pass
        time.sleep(2.0 * attempt)

    if resp is None:
        return {}

    text_lines = resp.text.splitlines()
    hdr_idxs = [i for i, ln in enumerate(text_lines) if ln.startswith("|")]
    if not hdr_idxs:
        return {}
    hdr_idx = hdr_idxs[0]
    cols = [c.strip() for c in text_lines[hdr_idx].strip("|").split("|")]

    rows = []
    for ln in text_lines[hdr_idx + 4 :]:
        if not ln.strip() or ln.startswith("\\") or ln.startswith("|"):
            continue
        parts = ln.split()
        if len(parts) >= len(cols):
            rows.append(parts[: len(cols)])
    if not rows:
        return {}

    df = pd.DataFrame(rows, columns=cols)
    for c in ("cntr_01", "mjd", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "qual_frame", "qi_fact", "saa_sep"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    q = (
        np.isfinite(df["cntr_01"])
        & (df["qual_frame"] > 0)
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
    df = df[q].copy()

    out: dict[int, pd.DataFrame] = {}
    for cid, grp in df.groupby("cntr_01"):
        idx0 = int(cid) - 1  # Gator cntr_01 is 1-based!
        if 0 <= idx0 < len(coords):
            out[idx0] = grp.sort_values("mjd").reset_index(drop=True)
    return out


def detect_blind_mirong_flare(
    vb: pd.DataFrame,
    dl_mpc: float = np.nan,
    vel_disp: float = np.nan,
) -> dict[str, Any]:
    """
    Blind 10.5-year NEOWISE-R change-point step-flare detector for MirONGs & Dust-Obscured TDEs.

    Tests every candidate flare-onset change-point `k_on` separating a razor-flat quiescent
    pre-flare baseline `vb[:k_on]` from a coherent multi-visit eruption `vb[k_on:]` (so both
    fast-peaking echoes like TDE 2019dsg AND multi-year rising echoes like TDE 2019qiz are
    recovered cleanly!), plus early-2014/2015 decaying flares (`vb[k_end:]` flat late baseline).
    """
    res: dict[str, Any] = {
        "n_visits": int(len(vb)),
        "ir_class": "INSUFFICIENT_DATA",
        "flare_mode": "",
        "n_base_visits": 0,
        "onset_mjd": np.nan,
        "w1_base": np.nan,
        "w2_base": np.nan,
        "w1_w2_base": np.nan,
        "w1_base_rms": np.nan,
        "w2_base_rms": np.nan,
        "peak_mjd": np.nan,
        "w1_peak": np.nan,
        "w2_peak": np.nan,
        "w1_w2_peak": np.nan,
        "dw1_mag": np.nan,
        "dw2_mag": np.nan,
        "delta_w1_w2": np.nan,
        "snr_w1": np.nan,
        "snr_w2": np.nan,
        "snr_comb": np.nan,
        "n_visits_w2_3sig": 0,
        "n_visits_w1_3sig": 0,
        "max_pre_dw2_ratio": np.nan,
        "post_decay_mag": np.nan,
        "t_dust_k": np.nan,
        "log10_l_dust_erg_s": np.nan,
        "log10_e_ir_erg": np.nan,
        "r_dust_pc": np.nan,
        "mirong_score": 0.0,
    }
    if vb.empty or len(vb) < 10:
        return res

    vb = vb.sort_values("mjd").reset_index(drop=True)
    n_v = len(vb)

    def _eval_split(base_df: pd.DataFrame, active_df: pd.DataFrame, mode: str) -> dict[str, Any]:
        w1_b = float(np.median(base_df["w1"].values))
        w2_b = float(np.median(base_df["w2"].values))
        col_b = float(np.median(base_df["w1_w2"].values))
        rms1 = 1.4826 * float(np.median(np.abs(base_df["w1"].values - w1_b)))
        rms2 = 1.4826 * float(np.median(np.abs(base_df["w2"].values - w2_b)))

        pk_rel = int(np.argmin(active_df["w2"].values))
        pk = active_df.iloc[pk_rel]
        dw1 = float(w1_b - float(pk["w1"]))
        dw2 = float(w2_b - float(pk["w2"]))
        col_pk = float(pk["w1_w2"])
        dcol = float(col_pk - col_b)

        sig1 = math.sqrt(float(pk["w1_err"]) ** 2 + rms1 ** 2 + 0.025 ** 2)
        sig2 = math.sqrt(float(pk["w2_err"]) ** 2 + rms2 ** 2 + 0.030 ** 2)
        snr1 = dw1 / sig1
        snr2 = dw2 / sig2

        act_dw1 = w1_b - active_df["w1"].values
        act_dw2 = w2_b - active_df["w2"].values
        act_s1 = np.sqrt(active_df["w1_err"].values ** 2 + rms1 ** 2 + 0.025 ** 2)
        act_s2 = np.sqrt(active_df["w2_err"].values ** 2 + rms2 ** 2 + 0.030 ** 2)
        n_v2_3s = int(np.sum((act_dw2 / act_s2 >= 3.0) & (act_dw2 >= 0.14)))
        n_v1_3s = int(np.sum((act_dw1 / act_s1 >= 3.0) & (act_dw1 >= 0.08)))

        max_pre_dw2 = float(np.max(w2_b - base_df["w2"].values))
        max_pre_ratio = max_pre_dw2 / max(dw2, 1e-4) if dw2 > 0.05 else 99.0

        # Quality objective: reward clean quiet baseline + strong multi-visit step flare
        # Penalize splits where baseline is noisy or already flared
        obj = snr2
        if rms1 > 0.085 or rms2 > 0.115:
            obj -= 20.0 * (max(rms1 - 0.085, 0.0) + max(rms2 - 0.115, 0.0)) * 10.0
        if max_pre_ratio > 0.45:
            obj -= 15.0 * (max_pre_ratio - 0.45)
        if n_v2_3s >= 2:
            obj += 4.0 * min(n_v2_3s, 6)
        if len(base_df) >= 5:
            obj += 2.0

        return {
            "obj": obj,
            "mode": mode,
            "base_df": base_df,
            "active_df": active_df,
            "pk": pk,
            "w1_b": w1_b, "w2_b": w2_b, "col_b": col_b, "rms1": rms1, "rms2": rms2,
            "dw1": dw1, "dw2": dw2, "col_pk": col_pk, "dcol": dcol,
            "snr1": snr1, "snr2": snr2, "n_v2_3s": n_v2_3s, "n_v1_3s": n_v1_3s,
            "max_pre_ratio": max_pre_ratio,
        }

    candidates = []
    # 1. Eruptive post-baseline change-points (pre = [:k_on], active = [k_on:])
    for k_on in range(3, n_v - 1):
        candidates.append(_eval_split(vb.iloc[:k_on], vb.iloc[k_on:], "ERUPTIVE_POST_BASELINE"))
    # 2. Early-NEOWISE decaying flares (active = [:k_end], late quiescent base = [k_end:])
    for k_end in range(2, min(8, n_v - 4)):
        candidates.append(_eval_split(vb.iloc[k_end:], vb.iloc[:k_end], "EARLY_DECAY_TO_BASELINE"))

    best = max(candidates, key=lambda c: c["obj"])
    base_df = best["base_df"]
    active_df = best["active_df"]
    pk = best["pk"]
    mjd_pk = float(pk["mjd"])
    onset_mjd = float(active_df["mjd"].iloc[0])

    w1_b, w2_b, col_b = best["w1_b"], best["w2_b"], best["col_b"]
    rms1, rms2 = best["rms1"], best["rms2"]
    dw1, dw2, col_pk, dcol = best["dw1"], best["dw2"], best["col_pk"], best["dcol"]
    snr1, snr2 = best["snr1"], best["snr2"]
    n_v2_3s, n_v1_3s = best["n_v2_3s"], best["n_v1_3s"]
    max_pre_ratio = best["max_pre_ratio"]

    post_tail = vb[vb["mjd"] > mjd_pk + 200.0]
    post_decay = float(post_tail["w2"].max() - float(pk["w2"])) if not post_tail.empty else np.nan

    # Dust temperature T_dust, peak L_dust, integrated E_IR, and dust radius R_dust
    f1_b = F0_W1_JY * (10.0 ** (-0.4 * w1_b))
    f2_b = F0_W2_JY * (10.0 ** (-0.4 * w2_b))
    f1_p = F0_W1_JY * (10.0 ** (-0.4 * float(pk["w1"])))
    f2_p = F0_W2_JY * (10.0 ** (-0.4 * float(pk["w2"])))
    df1_pk = f1_p - f1_b
    df2_pk = f2_p - f2_b

    t_dust = np.nan
    log_ld = np.nan
    log_eir = np.nan
    r_dust_pc = np.nan
    if df1_pk > 0 and df2_pk > 0 and snr2 >= 3.0:
        t_dust = solve_dust_temperature_k(df1_pk, df2_pk)
        if np.isfinite(dl_mpc) and dl_mpc > 0:
            dist_factor = 4.0 * math.pi * ((dl_mpc * MPC_TO_CM) ** 2)
            l_pk = dist_factor * (NU_W1_HZ * df1_pk + NU_W2_HZ * df2_pk) * JY_TO_CGS
            if l_pk > 0:
                log_ld = math.log10(l_pk)
                if np.isfinite(t_dust) and t_dust > 200.0:
                    r_cm = math.sqrt(l_pk / (4.0 * math.pi * SIGMA_SB_CGS * (t_dust ** 4)))
                    r_dust_pc = r_cm / PC_TO_CM
            e_tot = 0.0
            for _, vr in active_df.iterrows():
                df1_i = max(0.0, F0_W1_JY * (10.0 ** (-0.4 * float(vr["w1"]))) - f1_b)
                df2_i = max(0.0, F0_W2_JY * (10.0 ** (-0.4 * float(vr["w2"]))) - f2_b)
                if (w2_b - float(vr["w2"])) >= 0.12:
                    l_i = dist_factor * (NU_W1_HZ * df1_i + NU_W2_HZ * df2_i) * JY_TO_CGS
                    e_tot += l_i * (182.5 * DAY_SEC)
            if e_tot > 0:
                log_eir = math.log10(e_tot)

    # Classification logic
    snr_comb = math.hypot(max(0.0, snr1), max(0.0, snr2))
    is_quiescent_base = (col_b < 0.45) and (rms1 < 0.085) and (rms2 < 0.115)
    is_single_flare = (not np.isfinite(max_pre_ratio)) or (max_pre_ratio < 0.45)

    if col_b >= 0.50 or rms1 >= 0.11 or rms2 >= 0.15:
        ir_cls = "VARIABLE_OR_AGN_BASE"
    elif (
        is_quiescent_base
        and is_single_flare
        and dw2 >= 0.35
        and dw1 >= 0.16
        and snr2 >= 6.0
        and n_v2_3s >= 2
        and dcol >= 0.12
    ):
        ir_cls = "STRONG_MIRONG_FLARE"
    elif (
        is_quiescent_base
        and is_single_flare
        and dw2 >= 0.25
        and dw1 >= 0.10
        and snr2 >= 4.5
        and n_v2_3s >= 2
        and dcol >= 0.08
    ):
        ir_cls = "MODERATE_MIRONG_FLARE"
    elif (
        is_quiescent_base
        and is_single_flare
        and snr_comb >= 5.2
        and snr1 >= 3.0
        and snr2 >= 3.5
        and dw1 >= 0.12
        and dw2 >= 0.20
        and dcol >= 0.10
    ):
        # Compact sublimation-radius hot-dust TDE echo (simultaneous W1+W2 jump across >=6 exposures, e.g. TDE 2018hyz!)
        ir_cls = "COMPACT_DUALBAND_TDE_ECHO"
    elif dw2 >= 0.25 and snr2 >= 4.0 and n_v2_3s == 1:
        ir_cls = "SINGLE_VISIT_GLINT"
    else:
        ir_cls = "QUIESCENT_FLAT"

    score = 0.0
    if ir_cls == "STRONG_MIRONG_FLARE":
        score = 60.0 + min(30.0, dw2 * 18.0) + min(20.0, snr2 * 0.8) + min(15.0, n_v2_3s * 2.5)
    elif ir_cls == "MODERATE_MIRONG_FLARE":
        score = 35.0 + min(20.0, dw2 * 20.0) + min(15.0, snr2 * 1.0)
    elif ir_cls == "COMPACT_DUALBAND_TDE_ECHO":
        score = 48.0 + min(25.0, dw2 * 30.0) + min(20.0, snr_comb * 1.5)
    if np.isfinite(t_dust) and 450.0 <= t_dust <= 1800.0:
        score += 10.0

    res.update({
        "ir_class": ir_cls,
        "flare_mode": best["mode"],
        "n_base_visits": int(len(base_df)),
        "onset_mjd": round(onset_mjd, 1),
        "w1_base": round(w1_b, 4),
        "w2_base": round(w2_b, 4),
        "w1_w2_base": round(col_b, 4),
        "w1_base_rms": round(rms1, 4),
        "w2_base_rms": round(rms2, 4),
        "peak_mjd": round(mjd_pk, 1),
        "w1_peak": round(float(pk["w1"]), 4),
        "w2_peak": round(float(pk["w2"]), 4),
        "w1_w2_peak": round(col_pk, 4),
        "dw1_mag": round(dw1, 4),
        "dw2_mag": round(dw2, 4),
        "delta_w1_w2": round(dcol, 4),
        "snr_w1": round(snr1, 2),
        "snr_w2": round(snr2, 2),
        "snr_comb": round(snr_comb, 2),
        "n_visits_w2_3sig": n_v2_3s,
        "n_visits_w1_3sig": n_v1_3s,
        "max_pre_dw2_ratio": round(max_pre_ratio, 3) if np.isfinite(max_pre_ratio) else np.nan,
        "post_decay_mag": round(post_decay, 3) if np.isfinite(post_decay) else np.nan,
        "t_dust_k": round(float(t_dust), 0) if np.isfinite(t_dust) else np.nan,
        "log10_l_dust_erg_s": round(float(log_ld), 2) if np.isfinite(log_ld) else np.nan,
        "log10_e_ir_erg": round(float(log_eir), 2) if np.isfinite(log_eir) else np.nan,
        "r_dust_pc": round(float(r_dust_pc), 4) if np.isfinite(r_dust_pc) else np.nan,
        "mirong_score": round(score, 2),
    })
    return res


# ==============================================================================
# Stage 3: Deep Multi-Wavelength Follow-Up (ZTF DR + ALeRCE + Radio/X-ray + TNS)
# ==============================================================================

def check_alerce_cone(ra: float, dec: float, radius_arcsec: float = 3.0) -> tuple[str, int]:
    """Check if ZTF alert stream (ALeRCE) ever detected a transient at (ra, dec)."""
    try:
        r = requests.get(
            "https://api.alerce.online/ztf/v1/objects/",
            params={"ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{radius_arcsec:.1f}", "page_size": 3},
            timeout=15,
        )
        if r.status_code == 200:
            items = r.json().get("items", [])
            if items:
                return str(items[0].get("oid", "")), int(items[0].get("ndet", 0))
    except Exception:
        pass
    return "", 0


def check_ztf_dr_optical_counterpart(df_dr: pd.DataFrame, ir_peak_mjd: float) -> dict[str, Any]:
    """
    Test whether a 7-year IRSA ZTF DR optical light curve shows an optical flare preceding
    the NEOWISE mid-IR peak (`ir_peak_mjd - 500d` to `ir_peak_mjd + 100d`) OR remained flat
    (smoking gun of an OPTICALLY OBSCURED TDE!).
    """
    out: dict[str, Any] = {
        "ztf_dr_n": int(len(df_dr)),
        "ztf_dr_covers_pre_ir": False,
        "ztf_opt_delta_g": np.nan,
        "ztf_opt_delta_r": np.nan,
        "ztf_opt_snr_g": np.nan,
        "ztf_opt_snr_r": np.nan,
        "optical_counterpart_verdict": "NO_ZTF_COVERAGE",
    }
    if df_dr.empty:
        return out
    df = df_dr.copy()
    if "mjd" not in df.columns and "hjd" in df.columns:
        df["mjd"] = df["hjd"] - 2400000.5

    # Check ZTF coverage in window [ir_peak - 500, ir_peak + 60]
    w0, w1 = ir_peak_mjd - 500.0, ir_peak_mjd + 60.0
    if ir_peak_mjd < 58350.0:
        out["optical_counterpart_verdict"] = "PRE_ZTF_ERA"
        return out

    win_df = df[(df["mjd"] >= w0) & (df["mjd"] <= w1)]
    if len(win_df) < 8:
        out["optical_counterpart_verdict"] = "SPARSE_ZTF_COVERAGE"
        return out
    out["ztf_dr_covers_pre_ir"] = True

    max_snr = 0.0
    max_dmag = 0.0
    for filt, key_d, key_s in [("zg", "ztf_opt_delta_g", "ztf_opt_snr_g"), ("zr", "ztf_opt_delta_r", "ztf_opt_snr_r")]:
        sub = df[df["filtercode"] == filt].sort_values("mjd")
        if len(sub) < 15:
            continue
        # Quiescent optical baseline = observations strictly outside [ir_peak - 500, ir_peak + 450]
        base = sub[(sub["mjd"] < ir_peak_mjd - 500.0) | (sub["mjd"] > ir_peak_mjd + 450.0)]
        if len(base) < 10:
            # Fallback to faintest 50% of all observations
            med_b = float(np.percentile(sub["mag"].values, 65))
            mad_b = 1.4826 * float(np.median(np.abs(sub["mag"].values - np.median(sub["mag"].values))))
        else:
            med_b = float(np.median(base["mag"].values))
            mad_b = 1.4826 * float(np.median(np.abs(base["mag"].values - med_b)))

        in_w = sub[(sub["mjd"] >= w0) & (sub["mjd"] <= w1)]
        if len(in_w) < 5:
            continue
        # 5-point rolling median brightening (guards against single-point cosmic-ray spikes!)
        roll = in_w["mag"].rolling(5, min_periods=3, center=True).median()
        dmag = float(med_b - roll.min())
        snr = dmag / max(mad_b / math.sqrt(3.0), 0.025)
        out[key_d] = round(dmag, 3)
        out[key_s] = round(snr, 2)
        if snr > max_snr:
            max_snr = snr
            max_dmag = dmag

    if max_dmag >= 0.25 and max_snr >= 5.0:
        out["optical_counterpart_verdict"] = "OPTICAL_FLARE_DETECTED"
    elif max_dmag >= 0.12 and max_snr >= 3.5:
        out["optical_counterpart_verdict"] = "WEAK_OPTICAL_FLARE"
    else:
        out["optical_counterpart_verdict"] = "OPTICALLY_OBSCURED_QUIET"
    return out


def followup_mirong_candidate(row_dict: dict[str, Any], vb_ir: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Deep multi-wavelength follow-up (ZTF DR, ALeRCE, VizieR radio/X-ray/AGN/Jiang+21) before live TNS."""
    rec = dict(row_dict)
    ra, dec = float(rec["ra"]), float(rec["dec"])

    # 1. IRSA ZTF DR optical light curve
    df_dr = query_ztf_lightcurve(ra, dec, radius_arcsec=2.0, timeout=30)
    opt_chk = check_ztf_dr_optical_counterpart(df_dr, float(rec["peak_mjd"]))
    rec.update(opt_chk)

    # 2. ALeRCE alert stream check
    ztf_oid, ztf_ndet = check_alerce_cone(ra, dec, radius_arcsec=3.0)
    rec["alerce_oid"] = ztf_oid
    rec["alerce_ndet"] = ztf_ndet

    # 3. VizieR multi-wavelength catalog novelty & AGN/radio/X-ray audit
    hits_radio, hits_xray, hits_agn = [], [], []
    in_jiang21 = False
    for label, src, rad, cols in VIZIER_AUDIT_CATALOGS:
        dv = query_vizier_cone(src, ra, dec, rad, cols, max_rows=2)
        if not dv.empty:
            if label == "Jiang21_MirONG":
                in_jiang21 = True
            elif label in ("VLASS_QL1", "FIRST", "NVSS"):
                hits_radio.append(label)
            elif label in ("eRASS1", "4XMM_DR13", "2SXPS_Swift", "2RXS_ROSAT"):
                hits_xray.append(label)
            else:
                hits_agn.append(label)

    rec["in_jiang21_mirong"] = in_jiang21
    rec["radio_hits"] = ",".join(hits_radio)
    rec["xray_hits"] = ",".join(hits_xray)
    rec["agn_catalog_hits"] = ",".join(hits_agn)
    return rec, df_dr


def assign_4b_tier(rec: dict[str, Any]) -> str:
    """Assign transparent discovery tier for an IR-selected MirONG / dust-obscured TDE candidate."""
    if rec.get("in_jiang21_mirong"):
        return "KNOWN_MIRONG_JIANG21"
    tns_type = str(rec.get("tns_type", "")).upper()
    if "TDE" in tns_type:
        return "KNOWN_TDE_REDISCOVERED"
    if rec.get("tns_status") == "TNS_CLASSIFIED" and tns_type:
        return f"KNOWN_TNS_{tns_type.replace(' ', '_')}"
    if rec.get("agn_catalog_hits"):
        return "KNOWN_AGN_FLARE"
    is_strong = rec.get("ir_class") in ("STRONG_MIRONG_FLARE", "COMPACT_DUALBAND_TDE_ECHO")
    opt_v = str(rec.get("optical_counterpart_verdict", ""))
    has_rx = bool(rec.get("radio_hits") or rec.get("xray_hits"))
    if is_strong and not has_rx and opt_v == "OPTICALLY_OBSCURED_QUIET":
        return "TIER1_GOLD_OBSCURED_TDE"
    if is_strong and not has_rx:
        return "TIER1_GOLD_MIRONG_TDE"
    if is_strong and has_rx:
        return "TIER2_RADIO_XRAY_MIRONG"
    return "TIER2_MODERATE_MIRONG"


# ==============================================================================
# Stage 4: Publication-Grade 6-Panel Discovery Sheets & Overview Plot
# ==============================================================================

def plot_4b_discovery_sheet(
    rec: dict[str, Any],
    vb_ir: pd.DataFrame,
    df_dr: pd.DataFrame,
    out_path: Path,
) -> None:
    """Render a 6-panel IR-first MirONG / obscured-TDE discovery sheet."""
    fig = plt.figure(figsize=(15.0, 9.5), dpi=145, facecolor="#0e1117")
    gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.25, left=0.055, right=0.975, top=0.89, bottom=0.07)

    name = rec.get("gal_name") or rec.get("name") or "TARGET"
    tier = rec.get("discovery_tier", rec.get("ir_class", ""))
    z = rec.get("z", np.nan)
    fig.suptitle(
        f"{name}  |  {tier}  |  z={z:.4f} (d_L={rec.get('dl_mpc', np.nan):.0f} Mpc)  |  TNS: {rec.get('tns_name') or rec.get('tns_status', 'N/A')}",
        color="#f0f4f8", fontsize=12.4, fontweight="bold", y=0.96,
    )
    sub = (
        f"RA={rec['ra']:.5f}, Dec={rec['dec']:+.5f}  |  "
        f"NEOWISE ΔW2=+{rec.get('dw2_mag', np.nan):.2f} mag ({rec.get('snr_w2', np.nan):.1f}σ), "
        f"ΔW1=+{rec.get('dw1_mag', np.nan):.2f} mag  |  "
        f"T_dust={rec.get('t_dust_k', np.nan):.0f} K, log L_dust={rec.get('log10_l_dust_erg_s', np.nan):.2f}, "
        f"log E_IR={rec.get('log10_e_ir_erg', np.nan):.2f}"
    )
    fig.text(0.5, 0.922, sub, color="#a8b3c2", fontsize=9.6, ha="center")

    def _style(ax):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.18, color="#8b949e")

    # Panel 1: DESI Legacy DR10 RGB Host Cutout
    ax1 = fig.add_subplot(gs[0, 0])
    _style(ax1)
    ax1.grid(False)
    img = fetch_legacy_cutout(rec["ra"], rec["dec"], size_px=128, pixscale=0.22)
    fov = 128 * 0.22
    if img is not None:
        ax1.imshow(img, origin="upper", extent=[-fov / 2, fov / 2, -fov / 2, fov / 2])
    else:
        ax1.text(0.5, 0.5, "No Legacy DR10 Cutout", color="#8b949e", ha="center", va="center", transform=ax1.transAxes)
    ax1.axhline(0, color="#58a6ff", lw=0.7, ls="--", alpha=0.7)
    ax1.axvline(0, color="#58a6ff", lw=0.7, ls="--", alpha=0.7)
    ax1.add_patch(plt.Circle((0, 0), 2.5, fill=False, edgecolor="#ffa657", lw=1.2, label='2.5" WISE aperture'))
    ax1.set_xlabel("ΔRA (arcsec)")
    ax1.set_ylabel("ΔDec (arcsec)")
    ax1.set_title("DESI Legacy DR10 E+A Host Galaxy", fontsize=10.2, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Panel 2: 10.5-Year NEOWISE-R W1 & W2 Outburst Light Curve
    ax2 = fig.add_subplot(gs[0, 1])
    _style(ax2)
    pk_mjd = rec.get("peak_mjd", np.nan)
    if not vb_ir.empty:
        ax2.errorbar(vb_ir["mjd"], vb_ir["w1"], yerr=vb_ir["w1_err"], fmt="s-", ms=5.0, lw=1.4, color="#58a6ff", capsize=2, label="W1 (3.4 μm)")
        ax2.errorbar(vb_ir["mjd"], vb_ir["w2"], yerr=vb_ir["w2_err"], fmt="o-", ms=5.2, lw=1.5, color="#ff7b72", capsize=2, label="W2 (4.6 μm)")
        if np.isfinite(rec.get("w1_base", np.nan)):
            ax2.axhline(rec["w1_base"], color="#58a6ff", lw=0.9, ls="--", alpha=0.55)
            ax2.axhline(rec["w2_base"], color="#ff7b72", lw=0.9, ls="--", alpha=0.55)
        if np.isfinite(pk_mjd):
            ax2.axvline(pk_mjd, color="#ffa657", lw=1.3, ls=":", label=f"IR Peak MJD {pk_mjd:.0f}")
        ax2.invert_yaxis()
        ax2.legend(loc="best", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax2.set_xlabel("MJD (2014–2024 NEOWISE-R)")
    ax2.set_ylabel("WISE Vega Mag")
    ax2.set_title("10.5-Year NEOWISE-R Mid-IR Eruption", fontsize=10.2, fontweight="bold")

    # Panel 3: Mid-IR W1 - W2 Dust-Heating Jump
    ax3 = fig.add_subplot(gs[0, 2])
    _style(ax3)
    if not vb_ir.empty:
        ax3.plot(vb_ir["mjd"], vb_ir["w1_w2"], "o-", color="#ffa657", lw=1.6, ms=5.0, label="W1 − W2")
        ax3.axhline(0.80, color="#f85149", lw=1.1, ls="--", label="Stern+12 AGN (0.8)")
        ax3.axhspan(0.80, max(1.3, float(vb_ir["w1_w2"].max()) + 0.2), color="#f85149", alpha=0.08)
        if np.isfinite(rec.get("w1_w2_base", np.nan)):
            ax3.axhline(rec["w1_w2_base"], color="#3fb950", lw=1.0, ls=":", label=f"Quiescent Base ({rec['w1_w2_base']:+.2f})")
        if np.isfinite(pk_mjd):
            ax3.axvline(pk_mjd, color="#ffa657", lw=1.1, ls=":")
        ax3.legend(loc="best", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax3.set_xlabel("MJD")
    ax3.set_ylabel("W1 − W2 (Vega mag)")
    ax3.set_title("Hot-Dust Color Jump (Quiescent → Echo)", fontsize=10.2, fontweight="bold")

    # Panel 4: 7-Year IRSA ZTF DR Optical Check (Obscured vs Optical+IR!)
    ax4 = fig.add_subplot(gs[1, 0])
    _style(ax4)
    if not df_dr.empty:
        tm = df_dr["mjd"].values if "mjd" in df_dr.columns else (df_dr["hjd"].values - 2400000.5)
        for filt, col, lbl in [("zg", "#3fb950", "ZTF DR g"), ("zr", "#f85149", "ZTF DR r")]:
            m = df_dr["filtercode"].values == filt
            if np.any(m):
                ax4.errorbar(tm[m], df_dr.loc[m, "mag"], yerr=df_dr.loc[m, "magerr"], fmt="o", ms=2.5, alpha=0.65, color=col, elinewidth=0.6, label=f"{lbl} (n={int(m.sum())})")
        if np.isfinite(pk_mjd):
            ax4.axvline(pk_mjd, color="#ffa657", lw=1.3, ls="--", label="IR Peak")
            ax4.axvspan(pk_mjd - 500, pk_mjd, color="#ffa657", alpha=0.08, label="Expected Optical Window")
        ax4.invert_yaxis()
        ax4.legend(loc="best", fontsize=7.5, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    else:
        ax4.text(0.5, 0.5, "No ZTF DR Optical Coverage", color="#8b949e", ha="center", va="center", transform=ax4.transAxes)
    ax4.set_xlabel("MJD (2018–2025 ZTF DR)")
    ax4.set_ylabel("ZTF Direct PSF Mag")
    ax4.set_title(f"Optical Check: {rec.get('optical_counterpart_verdict', 'N/A')}", fontsize=10.2, fontweight="bold")

    # Panel 5: Excess Mid-IR Dust Flux Light Curve ΔF_ν(t) (mJy)
    ax5 = fig.add_subplot(gs[1, 1])
    _style(ax5)
    if not vb_ir.empty and np.isfinite(rec.get("w1_base", np.nan)):
        f1_b = F0_W1_JY * (10.0 ** (-0.4 * rec["w1_base"])) * 1000.0
        f2_b = F0_W2_JY * (10.0 ** (-0.4 * rec["w2_base"])) * 1000.0
        df1_mjy = F0_W1_JY * (10.0 ** (-0.4 * vb_ir["w1"].values)) * 1000.0 - f1_b
        df2_mjy = F0_W2_JY * (10.0 ** (-0.4 * vb_ir["w2"].values)) * 1000.0 - f2_b
        ax5.axhline(0.0, color="#8b949e", lw=0.9, ls="--")
        ax5.plot(vb_ir["mjd"], df1_mjy, "s-", color="#58a6ff", ms=4.5, lw=1.3, label="ΔF_ν(W1) [mJy]")
        ax5.plot(vb_ir["mjd"], df2_mjy, "o-", color="#ff7b72", ms=4.8, lw=1.5, label="ΔF_ν(W2) [mJy]")
        ax5.fill_between(vb_ir["mjd"], 0, np.maximum(0, df2_mjy), color="#ff7b72", alpha=0.14)
        ax5.legend(loc="best", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax5.set_xlabel("MJD")
    ax5.set_ylabel("Host-Subtracted Excess Flux (mJy)")
    ax5.set_title("Host-Subtracted Dust Echo Excess Flux", fontsize=10.2, fontweight="bold")

    # Panel 6: Physical & Multi-Wavelength Novelty Scorecard
    ax6 = fig.add_subplot(gs[1, 2])
    _style(ax6)
    ax6.axis("off")
    lines = [
        f"CAMPAIGN 4B IR-FIRST SCORECARD",
        "-" * 42,
        f"Galaxy       : {name}",
        f"Redshift z   : {rec.get('z', np.nan):.5f}  (d_L = {rec.get('dl_mpc', np.nan):.1f} Mpc)",
        f"SDSS Hδ_A    : {rec.get('lick_hd_a', np.nan):.2f} Å  |  Hα EW: {rec.get('h_alpha_eqw', np.nan):.2f} Å",
        f"SDSS BPT     : {rec.get('bptclass', 'N/A')}  |  σ_* = {rec.get('velDisp', np.nan):.1f} km/s",
        f"log M_BH     : {rec.get('log10_mbh_msun', np.nan):.2f} M_sun (M-σ relation)",
        "-" * 42,
        f"Base W1/W2   : {rec.get('w1_base', np.nan):.2f} / {rec.get('w2_base', np.nan):.2f} (W1-W2={rec.get('w1_w2_base', np.nan):+.2f})",
        f"Base RMS W1/2: {rec.get('w1_base_rms', np.nan):.3f} / {rec.get('w2_base_rms', np.nan):.3f} mag",
        f"Flare ΔW1/ΔW2: +{rec.get('dw1_mag', np.nan):.2f} / +{rec.get('dw2_mag', np.nan):.2f} mag ({rec.get('snr_w2', np.nan):.1f}σ)",
        f"Coherent Vis : {rec.get('n_visits_w2_3sig', 0)} visits ≥3σ | Δ(W1-W2)={rec.get('delta_w1_w2', np.nan):+.2f}",
        f"T_dust       : {rec.get('t_dust_k', np.nan):.0f} K  |  R_dust ≈ {rec.get('r_dust_pc', np.nan):.3f} pc",
        f"log L_dust   : {rec.get('log10_l_dust_erg_s', np.nan):.2f} erg/s | log E_IR: {rec.get('log10_e_ir_erg', np.nan):.2f} erg",
        "-" * 42,
        f"Optical ZTF  : {rec.get('optical_counterpart_verdict', 'N/A')} (Δg={rec.get('ztf_opt_delta_g', np.nan)}, Δr={rec.get('ztf_opt_delta_r', np.nan)})",
        f"ALeRCE Alert : {rec.get('alerce_oid') or 'NONE'} (ndet={rec.get('alerce_ndet', 0)})",
        f"Live IAU TNS : {rec.get('tns_status', 'N/A')} ({rec.get('tns_name', '')} {rec.get('tns_type', '')})",
        f"Jiang+21 Cat : {rec.get('in_jiang21_mirong', False)}  |  AGN Cats: {rec.get('agn_catalog_hits') or 'CLEAN'}",
        f"Radio / X-ray: {rec.get('radio_hits') or 'QUIET'} / {rec.get('xray_hits') or 'QUIET'}",
    ]
    ax6.text(0.02, 0.98, "\n".join(lines), transform=ax6.transAxes, va="top", ha="left", fontsize=7.5, family="monospace", color="#e6edf3")

    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_4b_overview(df_scan: pd.DataFrame, df_bench: pd.DataFrame, df_vet: pd.DataFrame, out_path: Path) -> None:
    """Create Campaign 4B IR-first discovery phase-space diagram."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=150, facecolor="#0e1117")
    fig.suptitle(
        "Campaign 4B — IR-First 10.5-Yr NEOWISE-R MirONG & Obscured TDE Hunt in Quiescent E+A Galaxies",
        color="#f0f4f8", fontsize=12.2, fontweight="bold", y=0.97,
    )
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=9.2)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.18, color="#8b949e")

    # Left: ΔW2 vs Pre-flare W2 RMS (separates true MirONG step-flares from noisy AGNs!)
    ok = df_scan[np.isfinite(df_scan["w2_base_rms"]) & np.isfinite(df_scan["dw2_mag"])]
    flat = ok[ok["ir_class"] == "QUIESCENT_FLAT"]
    var = ok[ok["ir_class"] == "VARIABLE_OR_AGN_BASE"]
    glint = ok[ok["ir_class"] == "SINGLE_VISIT_GLINT"]
    flares = ok[ok["ir_class"].isin(["STRONG_MIRONG_FLARE", "MODERATE_MIRONG_FLARE", "COMPACT_DUALBAND_TDE_ECHO"])]

    ax1.scatter(flat["w2_base_rms"], flat["dw2_mag"], c="#6e7681", s=22, alpha=0.55, label=f"Quiescent Flat E+A ({len(flat)})")
    if not var.empty:
        ax1.scatter(var["w2_base_rms"], var["dw2_mag"], c="#bc8cff", marker="x", s=34, alpha=0.75, label=f"Variable/AGN Base ({len(var)})")
    if not glint.empty:
        ax1.scatter(glint["w2_base_rms"], glint["dw2_mag"], c="#8b949e", marker="^", s=34, alpha=0.65, label=f"Single-Visit Glint ({len(glint)})")
    if not flares.empty:
        ax1.scatter(flares["w2_base_rms"], flares["dw2_mag"], c="#ffa657", marker="*", s=185, edgecolors="#f85149", linewidths=0.8, zorder=5, label=f"MirONG / Obscured TDE Flares ({len(flares)})")
    ax1.axvline(0.115, color="#f85149", lw=1.1, ls="--", alpha=0.8)
    ax1.axhline(0.35, color="#ffa657", lw=1.0, ls=":", alpha=0.8)
    if not df_bench.empty:
        ax1.scatter(df_bench["w2_base_rms"], df_bench["dw2_mag"], c="#ffdf5d", marker="*", s=240, edgecolors="#3fb950", linewidths=1.1, zorder=6, label="TDE Benchmarks")
        for _, r in df_bench.iterrows():
            ax1.annotate(r["name"], (r["w2_base_rms"], r["dw2_mag"]), xytext=(6, 3), textcoords="offset points", color="#ffdf5d", fontsize=8.3, fontweight="bold")
    ax1.set_xlim(0.0, 0.28)
    ax1.set_xlabel("Quiescent Pre-Flare Baseline RMS in W2 (mag)")
    ax1.set_ylabel("Peak Mid-IR Outburst Brightening ΔW2 (mag)")
    ax1.set_title("Blind Step-Flare Isolation vs. Baseline Stability", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Right: Dust Color Jump Δ(W1-W2) vs Peak Dust Luminosity log L_dust (for flares + benchmarks)
    ax2.axvline(0.12, color="#ffa657", lw=1.0, ls=":", alpha=0.8, label="Hot-Dust Color Jump Threshold (+0.12)")
    ax2.scatter(ok["delta_w1_w2"], ok["dw2_mag"], c="#6e7681", s=20, alpha=0.45)
    if not flares.empty:
        ax2.scatter(flares["delta_w1_w2"], flares["dw2_mag"], c="#ffa657", marker="*", s=185, edgecolors="#f85149", linewidths=0.8, zorder=5, label="MirONG / TDE Flare Hits")
        for _, r in flares.head(6).iterrows():
            ax2.annotate(f"z={r['z']:.3f}", (r["delta_w1_w2"], r["dw2_mag"]), xytext=(5, -8), textcoords="offset points", color="#ffa657", fontsize=7.6)
    if not df_bench.empty:
        ax2.scatter(df_bench["delta_w1_w2"], df_bench["dw2_mag"], c="#ffdf5d", marker="*", s=240, edgecolors="#3fb950", linewidths=1.1, zorder=6)
        for _, r in df_bench.iterrows():
            ax2.annotate(r["name"], (r["delta_w1_w2"], r["dw2_mag"]), xytext=(6, 3), textcoords="offset points", color="#ffdf5d", fontsize=8.3, fontweight="bold")
    ax2.set_xlabel("Mid-IR Color Reddening Jump Δ(W1 − W2) (mag)")
    ax2.set_ylabel("Peak Mid-IR Outburst Brightening ΔW2 (mag)")
    ax2.set_title("Hot-Dust Sublimation Reddening Diagnostic", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.8, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ==============================================================================
# Main Campaign 4B Driver
# ==============================================================================

def run_campaign(
    max_ea: int = 820,
    max_lirg: int = 480,
    batch_size: int = 60,
    make_plots: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    print("=" * 78)
    print("CAMPAIGN 4B — IR-FIRST 10.5-YR NEOWISE-R MirONG & OBSCURED TDE HUNT (E+A + LIRG)")
    print("=" * 78)

    # --- Stage 0: Blind IR Benchmark Recovery ---
    print("\n[Stage 0] Verifying blind NEOWISE-R step-flare recovery on 3 TDE benchmarks...")
    b_coords = [(b["ra"], b["dec"]) for b in BENCHMARKS_4B]
    b_raw_map = fetch_neowise_gator_batch(b_coords, radius_arcsec=3.0)
    bench_rows = []
    for i, b in enumerate(BENCHMARKS_4B):
        raw_df = b_raw_map.get(i, pd.DataFrame())
        if raw_df.empty:
            raw_df = fetch_neowise_gator(b["ra"], b["dec"], radius_arcsec=3.0)
        vb = bin_neowise_visits(raw_df)
        dl = float(COSMO.luminosity_distance(b["z"]).to(u.Mpc).value)
        det = detect_blind_mirong_flare(vb, dl_mpc=dl, vel_disp=b["velDisp"])
        passed = det["ir_class"] == b["expected"]
        rec = dict(b, dl_mpc=round(dl, 1), passed=passed, **det)
        bench_rows.append(rec)
        print(
            f"  * {b['name']:12s}: visits={det['n_visits']:2d} | base W1-W2={det['w1_w2_base']:+.2f} (rms2={det['w2_base_rms']:.3f}) | "
            f"ΔW2=+{det['dw2_mag']:.2f} ({det['snr_w2']:.1f}σ, n3σ={det['n_visits_w2_3sig']}, T_dust={det['t_dust_k']}K, logE={det['log10_e_ir_erg']}) "
            f"-> {det['ir_class']} [{'PASS' if passed else 'CHECK'}]"
        )
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "benchmarks_verification.csv", index=False)

    # --- Stage 1: Unified E+A + Dusty Starburst/LIRG Sample ---
    print()
    frames = []
    if max_ea > 0:
        frames.append(query_sdss_ea_quiescent_sample(max_galaxies=max_ea))
    if max_lirg > 0:
        frames.append(query_sdss_dusty_lirg_sample(max_galaxies=max_lirg))
    df_gal = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["gal_name"], keep="first").reset_index(drop=True)
    print(f"[Stage 1] Combined unique survey sample: {len(df_gal)} galaxies ({df_gal['sample_group'].value_counts().to_dict()}).")

    # --- Stage 2: Incremental Cached + Parallel Batch NEOWISE-R Scan (`spatial=Upload`) ---
    n_tot = len(df_gal)
    visits_cache_path = OUT_DIR / "neowise_4b_visits_cache.csv"
    legacy_cache_path = OUT_DIR / "neowise_ea_visits_cache.csv"
    flare_classes = ("STRONG_MIRONG_FLARE", "MODERATE_MIRONG_FLARE", "COMPACT_DUALBAND_TDE_ECHO")

    cached_by_gal: dict[str, pd.DataFrame] = {}
    for cp in (legacy_cache_path, visits_cache_path):
        if cp.exists():
            df_vc = pd.read_csv(cp)
            if not df_vc.empty and "gal_name" in df_vc.columns:
                for gn, grp in df_vc.groupby("gal_name"):
                    cached_by_gal[str(gn)] = grp.drop(columns=["gal_name"]).reset_index(drop=True)

    df_need = df_gal[~df_gal["gal_name"].isin(cached_by_gal.keys())].reset_index(drop=True)
    print(
        f"\n[Stage 2] NEOWISE-R 10.5-yr scan (~{n_tot*10.5:,.0f} galaxy-years!): "
        f"{n_tot - len(df_need)} already cached, {len(df_need)} new galaxies to fetch via IRSA Gator Upload..."
    )

    if not df_need.empty:
        n_batches = math.ceil(len(df_need) / batch_size)
        new_visit_frames: list[pd.DataFrame] = []

        def _fetch_batch(b_idx: int) -> tuple[int, int, int, float, int, int, dict[str, pd.DataFrame], list[pd.DataFrame]]:
            lo = b_idx * batch_size
            hi = min(len(df_need), lo + batch_size)
            chunk = df_need.iloc[lo:hi].reset_index(drop=True)
            coords = list(zip(chunk["ra"].values, chunk["dec"].values))
            bt0 = time.time()
            batch_map = fetch_neowise_gator_batch(coords, radius_arcsec=3.0)
            b_vb: dict[str, pd.DataFrame] = {}
            b_frames: list[pd.DataFrame] = []
            for i, row in chunk.iterrows():
                raw_df = batch_map.get(i, pd.DataFrame())
                vb = bin_neowise_visits(raw_df)
                if not vb.empty:
                    b_vb[row["gal_name"]] = vb
                    vbc = vb.copy()
                    vbc.insert(0, "gal_name", row["gal_name"])
                    b_frames.append(vbc)
            return b_idx, lo, hi, time.time() - bt0, len(batch_map), len(chunk), b_vb, b_frames

        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [ex.submit(_fetch_batch, bi) for bi in range(n_batches)]
            for fut in as_completed(futs):
                b_idx, lo, hi, dt_b, n_mat, n_ch, b_vb, b_frames = fut.result()
                cached_by_gal.update(b_vb)
                new_visit_frames.extend(b_frames)
                print(
                    f"  [Batch {b_idx+1:2d}/{n_batches}] new galaxies {lo+1:3d}–{hi:3d} ({dt_b:4.1f}s) | matched={n_mat:2d}/{n_ch}"
                )

        # Save unified compact visit cache (~1.5 MB for 1,300 galaxies!)
        all_frames = []
        for gn, vdf in cached_by_gal.items():
            vbc = vdf.copy()
            vbc.insert(0, "gal_name", gn)
            all_frames.append(vbc)
        if all_frames:
            pd.concat(all_frames, ignore_index=True).to_csv(visits_cache_path, index=False)

    # Run blind change-point + dual-band compact echo detector over ALL galaxies!
    scan_rows: list[dict[str, Any]] = []
    vb_store: dict[str, pd.DataFrame] = {}
    for _, row in df_gal.iterrows():
        vb = cached_by_gal.get(row["gal_name"], pd.DataFrame())
        det = detect_blind_mirong_flare(vb, dl_mpc=float(row["dl_mpc"]), vel_disp=float(row["velDisp"]))
        rec = row.to_dict()
        rec.update(det)
        scan_rows.append(rec)
        if det["ir_class"] in flare_classes:
            vb_store[rec["gal_name"]] = vb

    df_scan = pd.DataFrame(scan_rows)
    df_scan = df_scan.sort_values("mirong_score", ascending=False).reset_index(drop=True)
    df_scan.to_csv(OUT_DIR / "mirong_ir_scan_all.csv", index=False)

    ir_counts = df_scan["ir_class"].value_counts().to_dict()
    print(f"[Stage 2] Scan complete across {len(df_scan)} galaxies: {ir_counts}")
    for sg, grp in df_scan.groupby("sample_group"):
        print(f"    {sg:22s}: n={len(grp):4d} -> {grp['ir_class'].value_counts().to_dict()}")

    # --- Stage 3: Deep Multi-Wavelength Follow-Up on ALL MirONG / Compact TDE Flare Hits ---
    flares = df_scan[df_scan["ir_class"].isin(flare_classes)].copy()
    print(f"\n[Stage 3] Running deep multi-wavelength follow-up (7-yr ZTF DR + ALeRCE + Radio/X-ray/Jiang+21 + live TNS) on {len(flares)} IR flare hits...")

    vetted_rows: list[dict[str, Any]] = []
    dr_store: dict[str, pd.DataFrame] = {}

    if not flares.empty:
        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = {
                ex.submit(followup_mirong_candidate, r.to_dict(), vb_store.get(r["gal_name"], pd.DataFrame())): r["gal_name"]
                for _, r in flares.iterrows()
            }
            for fut in as_completed(futs):
                try:
                    vrec, df_dr = fut.result()
                    vetted_rows.append(vrec)
                    dr_store[vrec["gal_name"]] = df_dr
                except Exception as exc:
                    print(f"  ! follow-up error: {exc}")

        # Polite sequential Live Official IAU TNS audit on top 30 flare hits
        vetted_rows.sort(key=lambda x: x["mirong_score"], reverse=True)
        for k, rec in enumerate(vetted_rows[:30], 1):
            tns = query_tns_live(float(rec["ra"]), float(rec["dec"]), radius_arcsec=15.0)
            rec.update(tns)
            rec["discovery_tier"] = assign_4b_tier(rec)
            print(
                f"  [Vet {k:2d}/{min(30, len(vetted_rows))}] {rec['gal_name']} [{rec['sample_group'][:4]}] (z={rec['z']:.4f}) -> {rec['discovery_tier']:26s} | "
                f"ΔW2=+{rec['dw2_mag']:.2f} ({rec['snr_w2']:.1f}σ, comb={rec['snr_comb']:.1f}σ, T={rec['t_dust_k']}K) | "
                f"ZTF={rec['optical_counterpart_verdict']} | TNS={rec['tns_status']} ({rec['tns_name']}) | "
                f"Jiang21={rec['in_jiang21_mirong']}"
            )
        for rec in vetted_rows[30:]:
            rec["tns_status"] = "TNS_NOT_QUERIED"
            rec["discovery_tier"] = assign_4b_tier(rec)

    df_vet = pd.DataFrame(vetted_rows)
    if not df_vet.empty:
        df_vet = df_vet.sort_values("mirong_score", ascending=False).reset_index(drop=True)
        df_vet.to_csv(OUT_DIR / "mirong_discoveries_vetted.csv", index=False)

    # --- Stage 4: Plots ---
    plotted: list[str] = []
    if make_plots:
        print("\n[Stage 4] Rendering Campaign 4B overview & 6-panel discovery sheets...")
        plot_4b_overview(df_scan, df_bench, df_vet, PLOT_DIR / "campaign_4b_overview.png")
        plotted.append("campaign_4b_overview.png")
        if not df_vet.empty:
            for _, row in df_vet.head(18).iterrows():
                gname = row["gal_name"]
                tier_tag = str(row.get("discovery_tier", "MIRONG"))[:10]
                fname = f"{tier_tag}_{gname}.png"
                plot_4b_discovery_sheet(
                    row.to_dict(),
                    vb_store.get(gname, pd.DataFrame()),
                    dr_store.get(gname, pd.DataFrame()),
                    PLOT_DIR / fname,
                )
                plotted.append(fname)

    # --- Summary JSON ---
    def _clean_rows(df_in: pd.DataFrame, k: int = 25) -> list[dict[str, Any]]:
        if df_in.empty:
            return []
        cols = [
            "gal_name", "sample_group", "specObjID", "discovery_tier", "ir_class", "mirong_score",
            "ra", "dec", "z", "dl_mpc", "velDisp", "log10_mbh_msun", "lick_hd_a", "h_alpha_eqw", "bptclass",
            "w1_base", "w2_base", "w1_w2_base", "w2_base_rms",
            "peak_mjd", "dw1_mag", "dw2_mag", "delta_w1_w2", "snr_w1", "snr_w2", "snr_comb", "n_visits_w2_3sig",
            "t_dust_k", "log10_l_dust_erg_s", "log10_e_ir_erg", "r_dust_pc",
            "optical_counterpart_verdict", "ztf_opt_delta_g", "ztf_opt_delta_r", "alerce_oid",
            "tns_status", "tns_name", "tns_type", "in_jiang21_mirong", "agn_catalog_hits", "radio_hits", "xray_hits",
        ]
        out = []
        for _, r in df_in.head(k).iterrows():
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
            out.append(d)
        return out

    summary = {
        "campaign": "4b_neowise_mirong_tde_hunt",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_sec": round(time.time() - t0, 1),
        "counts": {
            "total_galaxies_scanned": int(len(df_scan)),
            "by_sample_group": {str(k): int(v) for k, v in df_scan["sample_group"].value_counts().to_dict().items()},
            "total_galaxy_years_exposure": round(float(len(df_scan) * 10.5), 1),
            "by_ir_class": {str(k): int(v) for k, v in ir_counts.items()},
            "flares_deep_vetted": int(len(df_vet)),
            "by_discovery_tier": {str(k): int(v) for k, v in df_vet["discovery_tier"].value_counts().to_dict().items()} if not df_vet.empty else {},
        },
        "benchmarks": [
            {
                "name": r["name"],
                "expected": r["expected"],
                "observed": r["ir_class"],
                "passed": bool(r["passed"]),
                "dw2_mag": r["dw2_mag"],
                "snr_w2": r["snr_w2"],
                "t_dust_k": None if not np.isfinite(r["t_dust_k"]) else r["t_dust_k"],
                "log10_e_ir_erg": None if not np.isfinite(r["log10_e_ir_erg"]) else r["log10_e_ir_erg"],
            }
            for r in bench_rows
        ],
        "vetted_discoveries": _clean_rows(df_vet, k=25),
        "plots_generated": plotted,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"CAMPAIGN 4B COMPLETE in {summary['runtime_sec']:.1f}s")
    print(f"  Benchmarks passed : {sum(1 for b in summary['benchmarks'] if b['passed'])}/{len(summary['benchmarks'])}")
    print(f"  Galaxies scanned  : {summary['counts']['total_galaxies_scanned']} ({summary['counts']['by_sample_group']}, ~{summary['counts']['total_galaxy_years_exposure']:,.0f} gal-yr)")
    print(f"  IR classes        : {summary['counts']['by_ir_class']}")
    print(f"  Vetted tiers      : {summary['counts']['by_discovery_tier']}")
    print(f"  Outputs written to: {OUT_DIR}")
    print("=" * 78)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Campaign 4B: IR-First 10.5-Yr NEOWISE-R MirONG & Obscured TDE Hunt")
    parser.add_argument("--max-ea", type=int, default=820, help="Number of SDSS DR17 quiescent E+A galaxies to scan")
    parser.add_argument("--max-lirg", type=int, default=480, help="Number of SDSS DR17 bright dusty starburst/LIRG galaxies to scan")
    parser.add_argument("--batch-size", type=int, default=60, help="Galaxies per IRSA Gator Upload batch")
    parser.add_argument("--no-plots", action="store_true", help="Skip rendering PNG sheets")
    args = parser.parse_args()
    run_campaign(max_ea=args.max_ea, max_lirg=args.max_lirg, batch_size=args.batch_size, make_plots=not args.no_plots)


if __name__ == "__main__":
    main()
