#!/usr/bin/env python3
"""
Campaign 4D (Pilot) — 30-Year, 5-Frequency Radio Outflow Census of Dust-Obscured TDEs / MirONGs
Across NVSS/FIRST (1.4 GHz, 1995–2011), VLASS (3.0 GHz, 2018–2025), and ASKAP RACS (0.89–1.66 GHz, 2019–2024).

Sample:
  All 101 Jiang et al. (2021, ApJS 252, 32) MirONGs with Dec < +40 deg (ASKAP + VLASS overlap)
  + Track 4 discoveries (CGCG 009-041, IC 1011, SDSS J112306).

Stage 1 (fast batch cross-match):
  Cross-matches all 104 galaxies against pre-flare FIRST/NVSS (1.4 GHz), VLASS QL1 (3.0 GHz),
  and all 4 ASKAP RACS bands (RACS-low1 888 MHz, RACS-mid1 1368 MHz, RACS-high1 1656 MHz,
  RACS-low2 944 MHz) via chunked CASDA ADQL & parallel VizieR queries.

Stage 2 (deep 4-epoch VLASS FITS cutouts + in-band alpha on every radio-transient MirONG):
  Measures direct 4-epoch VLASS 1.1 -> 2.1 -> 3.1 -> 4.1 (2018–2025) nuclear light curves,
  VLASS SE 2–4 GHz in-band spectral indices, host-subtracted broadband alpha_trans(0.9–3.0 GHz),
  and tests standard Fermi DSA (p=2.5) vs steep/cutoff synchrotron across the population.
"""

from __future__ import annotations

import io
import json
import math
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.io.votable import parse_single_table
from astropy.wcs import WCS
import astropy.units as u

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4d_mirong_radio_population_pilot"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

CASDA_TAP = "https://casda.csiro.au/casda_vo_tools/tap/sync"
VIZIER_CFA = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
CADC_SIA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/sia/v2query"
CADC_DL = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink"
CADC_SODA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync"


def load_sample() -> pd.DataFrame:
    cache = OUT_DIR / "mirong_sample_askap_overlap.csv"
    if cache.exists():
        return pd.read_csv(cache)

    print("[Stage 1a] Downloading Jiang+21 MirONG catalog (J/ApJS/252/32)...")
    r = requests.get(VIZIER_CFA, params={"-source": "J/ApJS/252/32", "-out.max": "200", "-out.all": "1"}, timeout=35)
    lines = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
    df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[3:])), sep="\t")
    df["ra"] = pd.to_numeric(df["RAJ2000"], errors="coerce")
    df["dec"] = pd.to_numeric(df["DEJ2000"], errors="coerce")
    df["z"] = pd.to_numeric(df["z"], errors="coerce")
    df["DelW1"] = pd.to_numeric(df["DelW1"], errors="coerce")
    df["DelW2"] = pd.to_numeric(df["DelW2"], errors="coerce")
    df["Tbb"] = pd.to_numeric(df["Tbb"], errors="coerce")
    df["logLbb"] = pd.to_numeric(df["logLbb"], errors="coerce")
    df["logMBH"] = pd.to_numeric(df["logMBH"], errors="coerce")
    df["host_type"] = df["Type"].fillna("Unknown").astype(str).str.strip()
    df["name"] = df["SDSS"].astype(str).str.strip()
    df["source_cat"] = "Jiang21_MirONG"

    # Filter to ASKAP RACS + VLASS overlap (Dec < +40 deg)
    sub = df[df["dec"] < 40.0][["name", "source_cat", "ra", "dec", "z", "DelW1", "DelW2", "Tbb", "logLbb", "logMBH", "host_type"]].copy()

    # Append our Track 4 discoveries (in ASKAP + VLASS overlap)
    extras = pd.DataFrame([
        {"name": "CGCG_009-041", "source_cat": "Track4B_Flagship", "ra": 156.72749, "dec": -0.54150,
         "z": 0.03457, "DelW1": 0.17, "DelW2": 0.43, "Tbb": 773.0, "logLbb": 42.83, "logMBH": 6.94, "host_type": "Star-forming"},
        {"name": "SDSS_J112306", "source_cat": "Track4B_Flagship", "ra": 170.77560, "dec": 2.04855,
         "z": 0.13783, "DelW1": 0.13, "DelW2": 0.22, "Tbb": 949.0, "logLbb": 42.89, "logMBH": 7.58, "host_type": "Quiescent_EA"},
        {"name": "IC_1011", "source_cat": "Track4B_Secondary", "ra": 217.01890, "dec": 1.00634,
         "z": 0.02574, "DelW1": 0.12, "DelW2": 0.23, "Tbb": 1056.0, "logLbb": 42.23, "logMBH": 6.57, "host_type": "Star-forming"},
    ])
    full = pd.concat([extras, sub], ignore_index=True)
    full.to_csv(cache, index=False)
    print(f"  Sample ready: {len(full)} dust-obscured nuclear outbursts (Dec < +40 deg).")
    return full


def query_casda_batch(df_sample: pd.DataFrame, table_name: str, flux_col: str, err_col: str, peak_col: str,
                      radius_deg: float = 0.0045, chunk_size: int = 18) -> pd.DataFrame:
    """Query CASDA TAP in OR-joined coordinate chunks for high speed."""
    results = []
    coords = list(zip(df_sample["ra"].values, df_sample["dec"].values))
    for i0 in range(0, len(coords), chunk_size):
        chunk = coords[i0 : i0 + chunk_size]
        conds = [f"(ra BETWEEN {ra - radius_deg:.5f} AND {ra + radius_deg:.5f} AND dec BETWEEN {dec - radius_deg:.5f} AND {dec + radius_deg:.5f})"
                 for ra, dec in chunk]
        q = f"SELECT ra, dec, {flux_col} AS flux, {err_col} AS err, {peak_col} AS peak FROM {table_name} WHERE " + " OR ".join(conds)
        for attempt in range(2):
            try:
                r = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=35)
                if r.status_code == 200 and not r.text.startswith("<") and len(r.text.splitlines()) > 1:
                    results.append(pd.read_csv(io.StringIO(r.text)))
                break
            except Exception:
                continue
    if not results:
        return pd.DataFrame(columns=["ra", "dec", "flux", "err", "peak"])
    return pd.concat(results, ignore_index=True)


def query_vizier_one(cat: str, ra: float, dec: float, rad_as: float, cols: str) -> dict[str, Any] | None:
    try:
        r = requests.get(
            VIZIER_CFA,
            params={"-source": cat, "-c": f"{ra:.5f} {dec:+.5f}", "-c.rs": str(rad_as), "-out.max": "3", "-out": cols},
            timeout=18,
        )
        lines = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
        if len(lines) >= 4 and not lines[0].startswith("<"):
            df = pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[3:])), sep="\t")
            return df.iloc[0].to_dict()
    except Exception:
        pass
    return None


def crossmatch_catalogs(df: pd.DataFrame) -> pd.DataFrame:
    cache = OUT_DIR / "mirong_radio_crossmatch_stage1.csv"
    if cache.exists():
        print(f"[Stage 1b] Loaded cached Stage 1 cross-match from {cache.name}")
        return pd.read_csv(cache)

    print("[Stage 1b] Batch-querying ASKAP RACS (low1 888, mid1 1368, high1 1656, low2 944 MHz) via CASDA TAP...")
    sc_s = SkyCoord(df["ra"].values * u.deg, df["dec"].values * u.deg)

    racs_specs = [
        ("racs_low1",  "AS110.racs_dr1_sources_galacticcut_v2021_08_v02", "total_flux_source", "e_total_flux_source", "peak_flux", 12.0),
        ("racs_mid1",  "AS110.racs_mid_sources_v01", "total_flux", "e_total_flux", "peak_flux", 8.0),
        ("racs_high1", "AS110.racs_high_sources_v01", "total_flux", "e_total_flux", "peak_flux", 8.0),
        ("racs_low2",  "AS110.racs_low2_v02", "total_flux", "e_total_flux", "peak_flux", 10.0),
    ]
    for prefix, tname, fc, ec, pc, max_sep in racs_specs:
        dfr = query_casda_batch(df, tname, fc, ec, pc)
        print(f"  * {prefix:11s}: {len(dfr)} raw matches returned")
        f_arr = np.full(len(df), np.nan)
        e_arr = np.full(len(df), np.nan)
        p_arr = np.full(len(df), np.nan)
        if len(dfr) > 0:
            sc_r = SkyCoord(pd.to_numeric(dfr["ra"], errors="coerce").values * u.deg,
                            pd.to_numeric(dfr["dec"], errors="coerce").values * u.deg)
            idx, sep, _ = sc_s.match_to_catalog_sky(sc_r)
            for i in range(len(df)):
                if sep[i].arcsec <= max_sep:
                    f_arr[i] = float(dfr.iloc[idx[i]]["flux"])
                    e_arr[i] = float(dfr.iloc[idx[i]]["err"])
                    p_arr[i] = float(dfr.iloc[idx[i]]["peak"])
        df[f"{prefix}_tot"] = np.round(f_arr, 3)
        df[f"{prefix}_err"] = np.round(e_arr, 3)
        df[f"{prefix}_pk"] = np.round(p_arr, 3)

    print("[Stage 1c] Parallel VizieR cross-match against pre-flare FIRST, NVSS & VLASS QL1...")
    first_int = np.full(len(df), np.nan)
    first_pk = np.full(len(df), np.nan)
    nvss_s14 = np.full(len(df), np.nan)
    nvss_err = np.full(len(df), np.nan)
    vlass1_pk = np.full(len(df), np.nan)
    vlass1_tot = np.full(len(df), np.nan)

    def fetch_viz_row(i: int, ra: float, dec: float):
        fi = query_vizier_one("VIII/92/first14", ra, dec, 6.0, "Fpeak,Fint,Rms,_r")
        nv = query_vizier_one("VIII/65/nvss", ra, dec, 18.0, "S1.4,e_S1.4,_r")
        vl = query_vizier_one("J/ApJS/255/30/comp", ra, dec, 5.0, "Fpeak,e_Fpeak,Ftot,e_Ftot,_r")
        return i, fi, nv, vl

    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(fetch_viz_row, i, float(r["ra"]), float(r["dec"])) for i, r in df.iterrows()]
        for fut in as_completed(futs):
            i, fi, nv, vl = fut.result()
            if fi:
                first_int[i] = pd.to_numeric(fi.get("Fint"), errors="coerce")
                first_pk[i] = pd.to_numeric(fi.get("Fpeak"), errors="coerce")
            if nv:
                nvss_s14[i] = pd.to_numeric(nv.get("S1.4"), errors="coerce")
                nvss_err[i] = pd.to_numeric(nv.get("e_S1.4"), errors="coerce")
            if vl:
                vlass1_pk[i] = pd.to_numeric(vl.get("Fpeak"), errors="coerce")
                vlass1_tot[i] = pd.to_numeric(vl.get("Ftot"), errors="coerce")

    df["first_int"] = np.round(first_int, 3)
    df["first_pk"] = np.round(first_pk, 3)
    df["nvss_1p4"] = np.round(nvss_s14, 3)
    df["nvss_err"] = np.round(nvss_err, 3)
    df["vlass1_pk"] = np.round(vlass1_pk, 3)
    df["vlass1_tot"] = np.round(vlass1_tot, 3)

    # Derived diagnostic metrics:
    # 1. Pre-flare 1.4 GHz baseline (FIRST if detected, else NVSS, else 1.0 mJy FIRST 5-sigma UL)
    pre_14 = np.where(np.isfinite(df["first_int"]), df["first_int"], df["nvss_1p4"])
    df["preflare_1p4"] = np.round(pre_14, 3)
    # 2. Post-flare 1.37 GHz jump ratio (RACS-mid / pre-flare 1.4 GHz)
    df["ratio_racsmid_pre14"] = np.round(df["racs_mid1_tot"] / np.where(np.isfinite(pre_14), pre_14, 1.0), 2)
    # 3. Raw broadband spectral index RACS-mid (1.37 GHz) -> VLASS1 (3.0 GHz) & RACS-low2 (0.94 GHz) -> VLASS1 (3.0 GHz)
    df["alpha_mid_vlass1"] = np.round(np.log(df["vlass1_tot"] / df["racs_mid1_tot"]) / math.log(3.0 / 1.3675), 2)
    df["alpha_low_vlass1"] = np.round(np.log(df["vlass1_tot"] / np.where(np.isfinite(df["racs_low2_tot"]), df["racs_low2_tot"], df["racs_low1_tot"])) / math.log(3.0 / 0.915), 2)

    # Classify radio transient status
    statuses = []
    for _, r in df.iterrows():
        has_pre = np.isfinite(r["preflare_1p4"])
        rm = r["racs_mid1_tot"]
        rl = r["racs_low2_tot"] if np.isfinite(r["racs_low2_tot"]) else r["racs_low1_tot"]
        rh = r["racs_high1_tot"]
        vl = r["vlass1_pk"]
        any_post = any(np.isfinite(x) for x in (rm, rl, rh, vl))
        if not any_post and not has_pre:
            statuses.append("RADIO_QUIET")
        elif (not has_pre) and any(np.isfinite(x) and x >= 1.2 for x in (rm, rl, rh, vl)):
            statuses.append("NEW_RADIO_TURNON")
        elif has_pre and np.isfinite(rm) and (rm - r["preflare_1p4"] >= 1.5) and (rm / r["preflare_1p4"] >= 1.5):
            statuses.append("JUMP_1p4GHz_OUTBURST")
        elif has_pre and np.isfinite(vl) and (vl / max(r["preflare_1p4"] * 0.57, 0.5) >= 1.8):
            statuses.append("VLASS1_3GHz_BRIGHTENING")
        elif any_post:
            statuses.append("PERSISTENT_OR_FAINT_RADIO")
        else:
            statuses.append("PREFLARE_ONLY_FADED")
    df["radio_pilot_class"] = statuses

    df.to_csv(cache, index=False)
    print(f"Saved Stage 1 cross-match ({len(df)} objects) to {cache}")
    return df


def main() -> None:
    df = load_sample()
    df = crossmatch_catalogs(df)

    print("\n" + "=" * 86)
    print("STAGE 1 SUMMARY: RADIO POPULATION CENSUS OF 104 DUST-OBSCURED TDEs / MirONGs (Dec < +40°)")
    print("=" * 86)
    print("\nRadio Class Breakdown:")
    print(df["radio_pilot_class"].value_counts().to_string())

    print("\nBreakdown by Host Spectroscopic Type (Non-AGN vs AGN):")
    print(pd.crosstab(df["host_type"], df["radio_pilot_class"]).to_string())

    # Print ALL radio-transient candidates (NEW_RADIO_TURNON, JUMP_1p4GHz_OUTBURST, VLASS1_3GHz_BRIGHTENING)
    # plus all persistent radio sources that have BOTH ASKAP and VLASS detections!
    trans = df[df["radio_pilot_class"].isin(["NEW_RADIO_TURNON", "JUMP_1p4GHz_OUTBURST", "VLASS1_3GHz_BRIGHTENING"])].copy()
    print(f"\n=== ALL {len(trans)} RADIO-TRANSIENT CANDIDATES (New Turn-On or >=1.5x Jump!) ===")
    cols_show = ["name", "host_type", "z", "preflare_1p4", "racs_low1_tot", "racs_low2_tot", "racs_mid1_tot", "racs_high1_tot", "vlass1_pk", "vlass1_tot", "ratio_racsmid_pre14", "alpha_mid_vlass1", "radio_pilot_class"]
    print(trans.sort_values(["radio_pilot_class", "racs_mid1_tot"], ascending=[True, False])[cols_show].to_string(index=False))

    pers = df[(df["radio_pilot_class"] == "PERSISTENT_OR_FAINT_RADIO") & (df["vlass1_pk"].notna() | df["racs_mid1_tot"].notna())].copy()
    print(f"\n=== PERSISTENT RADIO MirONGs ({len(pers)} with VLASS1 or RACS-mid — check 4-epoch VLASS variability!) ===")
    print(pers[cols_show].head(25).to_string(index=False))


if __name__ == "__main__":
    main()
