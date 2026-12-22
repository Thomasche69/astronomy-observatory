#!/usr/bin/env python3
"""
Campaign 4E Stage 2 — Full-Population Resolution Audit, 1995 NVSS Forced Photometry,
NEOWISE-R Flare Timing, CASDA VAST DR1 Multi-Epoch, Population Host Correlations,
and Unified Shock-Physics Modeling (Canonical DSA vs. Late-Time Cutoff / Thermal).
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
from astropy.cosmology import FlatLambdaCDM
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
import astropy.units as u
from scipy.optimize import minimize
from scipy.stats import fisher_exact, mannwhitneyu

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4e_full_mirong_radio_census"
CASDA_TAP = "https://casda.csiro.au/casda_vo_tools/tap/sync"
SKYVIEW_URL = "https://skyview.gsfc.nasa.gov/cgi-bin/images"
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)


def backfill_all_4_racs_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Cleanly backfill ALL 4 CASDA RACS bands using exact verified schema columns."""
    askap_idx = df.index[df["in_askap"]].tolist()
    sub = df.loc[askap_idx]

    specs = [
        ("racs_low1",  "AS110.racs_dr1_sources_galacticcut_v2021_08_v02", "total_flux_source", "e_total_flux_source", 12.0, False, "obs_start_time"),
        ("racs_mid1",  "AS110.racs_mid_sources_v01",                     "total_flux",        "e_total_flux",         8.0, True,  "scan_start_mjd"),
        ("racs_high1", "AS110.racs_high_sources_v01",                    "total_flux",        "e_total_flux",         8.0, True,  None),
        ("racs_low2",  "AS110.racs_low2_v02",                            "total_flux",        "e_total_flux",        10.0, True,  None),
    ]

    for tag, tname, fc, efc, max_sep, has_psf, time_col in specs:
        for suf in ["_tot", "_etot", "_pk", "_totpk", "_majpsf", "_mjd"]:
            df[f"{tag}{suf}"] = np.nan

        psf_sel = ", psf_maj" if has_psf else ""
        time_sel = f", {time_col}" if time_col else ""
        matched = 0
        for start in range(0, len(sub), 45):
            chunk = sub.iloc[start:start + 45]
            conds = [
                f"(ra BETWEEN {r['ra']-0.005:.5f} AND {r['ra']+0.005:.5f} AND dec BETWEEN {r['dec']-0.005:.5f} AND {r['dec']+0.005:.5f})"
                for _, r in chunk.iterrows()
            ]
            q = f"SELECT ra, dec, {fc} AS tot, {efc} AS etot, peak_flux AS pk, maj_axis{psf_sel}{time_sel} FROM {tname} WHERE " + " OR ".join(conds)
            try:
                r = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=35)
                if r.status_code != 200 or r.text.startswith("<") or len(r.text.splitlines()) <= 1:
                    continue
                dfr = pd.read_csv(io.StringIO(r.text))
                sc_r = SkyCoord(pd.to_numeric(dfr["ra"]).values * u.deg, pd.to_numeric(dfr["dec"]).values * u.deg)
                sc_c = SkyCoord(chunk["ra"].values * u.deg, chunk["dec"].values * u.deg)
                idx_m, sep_m, _ = sc_c.match_to_catalog_sky(sc_r)
                for j, orig_i in enumerate(chunk.index):
                    if sep_m[j].arcsec <= max_sep:
                        row = dfr.iloc[idx_m[j]]
                        tot = float(row["tot"])
                        etot = float(row["etot"]) if pd.notna(row["etot"]) else np.nan
                        pk = float(row["pk"]) if pd.notna(row["pk"]) else np.nan
                        maj = float(row["maj_axis"]) if pd.notna(row["maj_axis"]) else np.nan
                        psf = float(row["psf_maj"]) if (has_psf and pd.notna(row["psf_maj"])) else 25.0
                        df.loc[orig_i, f"{tag}_tot"] = round(tot, 3)
                        df.loc[orig_i, f"{tag}_etot"] = round(etot, 3) if np.isfinite(etot) else np.nan
                        df.loc[orig_i, f"{tag}_pk"] = round(pk, 3) if np.isfinite(pk) else np.nan
                        df.loc[orig_i, f"{tag}_totpk"] = round(tot / pk, 2) if (np.isfinite(pk) and pk > 0) else np.nan
                        df.loc[orig_i, f"{tag}_majpsf"] = round(maj / psf, 2) if (np.isfinite(maj) and psf > 0) else np.nan
                        if time_col and pd.notna(row.get(time_col)):
                            tv = row[time_col]
                            try:
                                if time_col == "obs_start_time":
                                    df.loc[orig_i, f"{tag}_mjd"] = round(float(Time(str(tv)).mjd), 2)
                                else:
                                    df.loc[orig_i, f"{tag}_mjd"] = round(float(tv), 2)
                            except Exception:
                                pass
                        matched += 1
            except Exception as exc:
                print(f"  [warn] {tag} chunk {start}: {exc}")
        print(f"  Backfilled {tag:10s}: {matched} matches across {len(sub)} ASKAP targets")

    # Recompute time-matched raw spectral indices
    for i, r in df.iterrows():
        rm = r["racs_mid1_tot"]
        rl2 = r["racs_low2_tot"]
        v2 = r["VLASS2_pk"]
        v_late = r["VLASS3_pk"] if pd.notna(r["VLASS3_pk"]) else r["VLASS4_pk"]
        if pd.notna(rm) and rm > 0 and pd.notna(v2):
            df.loc[i, "alpha_2021_raw"] = round(math.log(max(float(v2), 0.35) / float(rm)) / math.log(3.0 / 1.3675), 2)
        if pd.notna(rl2) and rl2 > 0 and pd.notna(v_late):
            df.loc[i, "alpha_2024_raw"] = round(math.log(max(float(v_late), 0.35) / float(rl2)) / math.log(3.0 / 0.9435), 2)
    return df


def nvss_forced_one(name: str, ra: float, dec: float) -> dict[str, Any]:
    out = {"name": name, "nvss_forced": np.nan, "nvss_rms": np.nan}
    if dec <= -40.0:
        return out
    try:
        r = requests.get(
            SKYVIEW_URL,
            params={"Survey": "nvss", "Position": f"{ra:.5f}, {dec:.5f}", "Size": "0.15", "Pixels": "90", "Return": "FITS"},
            timeout=25,
        )
        if r.status_code != 200 or r.content[:6] != b"SIMPLE":
            return out
        with fits.open(io.BytesIO(r.content), memmap=False) as h:
            d = np.squeeze(np.asarray(h[0].data, dtype=float)) * 1000.0
            w = WCS(h[0].header).celestial
        cx, cy = w.wcs_world2pix(ra, dec, 0)
        iy, ix = int(round(float(cy))), int(round(float(cx)))
        if not (10 <= iy < d.shape[0] - 10 and 10 <= ix < d.shape[1] - 10):
            return out
        yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        rr = np.hypot(xx - float(cx), yy - float(cy)) * (0.15 * 3600.0 / 90.0)
        bkg = (rr >= 90.0) & (rr <= 220.0) & np.isfinite(d)
        bmed = float(np.median(d[bkg]))
        rms = 1.4826 * float(np.median(np.abs(d[bkg] - bmed)))
        out["nvss_forced"] = round(float(d[iy, ix] - bmed), 3)
        out["nvss_rms"] = round(rms, 3)
    except Exception:
        pass
    return out


def fetch_neowise_flare_mjd(name: str, ra: float, dec: float) -> dict[str, Any]:
    """Query IRSA NEOWISE-R to measure exact IR flare onset MJD, peak MJD, and peak Delta-W2."""
    out = {"name": name, "mjd_ir_onset": np.nan, "mjd_ir_peak": np.nan, "dw2_mag": np.nan, "n_visits": 0}
    q = (
        f"SELECT mjd, w1mpro, w2mpro, w2sigmpro, qual_frame, qi_fact, saa_sep, moon_masked "
        f"FROM neowiser_p1bs_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.000833))=1"
    )
    try:
        r = requests.post(IRSA_TAP, data={"QUERY": q, "FORMAT": "csv"}, timeout=30)
        if r.status_code != 200 or r.text.startswith("<") or len(r.text.splitlines()) <= 5:
            return out
        df = pd.read_csv(io.StringIO(r.text))
        df = df[(df["qual_frame"] > 0) & (df["qi_fact"] > 0) & (df["saa_sep"] > 5) & df["w2mpro"].notna()].copy()
        if len(df) < 10:
            return out
        # Group into ~6-month visits (gaps > 40 days)
        df = df.sort_values("mjd")
        vis_id = (df["mjd"].diff().fillna(0) > 40.0).cumsum()
        vis = df.groupby(vis_id).agg(mjd=("mjd", "median"), w2=("w2mpro", "median"), n=("w2mpro", "count")).reset_index(drop=True)
        vis = vis[vis["n"] >= 3].reset_index(drop=True)
        if len(vis) < 4:
            return out
        # Baseline = faintest 3 visits (highest magnitude)
        base_w2 = float(np.median(np.sort(vis["w2"].values)[-3:]))
        peak_idx = int(np.argmin(vis["w2"].values))
        mjd_peak = float(vis.loc[peak_idx, "mjd"])
        dw2 = base_w2 - float(vis.loc[peak_idx, "w2"])
        # Onset = last visit BEFORE peak still within 0.15 mag of baseline (or peak - 180d)
        pre = vis.iloc[:peak_idx]
        quiet_pre = pre[pre["w2"] >= base_w2 - 0.15]
        if len(quiet_pre) > 0:
            mjd_onset = 0.5 * (float(quiet_pre.iloc[-1]["mjd"]) + float(vis.iloc[min(quiet_pre.index[-1] + 1, peak_idx)]["mjd"]))
        else:
            mjd_onset = mjd_peak - 180.0
        out["mjd_ir_onset"] = round(mjd_onset, 1)
        out["mjd_ir_peak"] = round(mjd_peak, 1)
        out["dw2_mag"] = round(dw2, 2)
        out["n_visits"] = int(len(vis))
    except Exception:
        pass
    return out


def query_vast_dr1(name: str, ra: float, dec: float) -> list[dict[str, Any]]:
    """Query CASDA VAST DR1 888 MHz per-epoch component tables for confirmed radio variables."""
    if dec > 16.0:
        return []
    epochs = []
    try:
        q = (
            f"SELECT obs_id, t_min FROM ivoa.obscore "
            f"WHERE obs_collection LIKE '%VAST%' AND dataproduct_type='image' "
            f"AND CONTAINS(POINT('ICRS', {ra:.5f}, {dec:.5f}), s_region)=1"
        )
        r = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=25)
        if r.status_code != 200 or r.text.startswith("<") or len(r.text.splitlines()) <= 1:
            return []
        dfo = pd.read_csv(io.StringIO(r.text))
        tiles = set()
        for oid in dfo["obs_id"].astype(str):
            for tok in oid.split("."):
                if tok.startswith("VAST_"):
                    tiles.add(tok.lower().replace("+", "p").replace("-", "m"))
        if not tiles:
            return []
        like_cond = " OR ".join(f"table_name LIKE '%{t}%'" for t in sorted(tiles)[:6])
        qt = f"SELECT table_name FROM TAP_SCHEMA.tables WHERE schema_name='AS207' AND table_name LIKE '%components%' AND ({like_cond})"
        rt = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": qt}, timeout=20)
        if rt.status_code != 200 or rt.text.startswith("<") or len(rt.text.splitlines()) <= 1:
            return []
        tnames = pd.read_csv(io.StringIO(rt.text))["table_name"].tolist()
        for tn in tnames[:25]:
            qc = (
                f"SELECT ra_deg_cont, dec_deg_cont, flux_peak, flux_int, flux_int_err, local_rms "
                f"FROM {tn} WHERE ra_deg_cont BETWEEN {ra-0.004:.5f} AND {ra+0.004:.5f} "
                f"AND dec_deg_cont BETWEEN {dec-0.004:.5f} AND {dec+0.004:.5f}"
            )
            rc = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": qc}, timeout=15)
            if rc.status_code == 200 and not rc.text.startswith("<") and len(rc.text.splitlines()) > 1:
                dfc = pd.read_csv(io.StringIO(rc.text))
                sc_c = SkyCoord(dfc["ra_deg_cont"].values * u.deg, dfc["dec_deg_cont"].values * u.deg)
                sep = sc_c.separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec
                imin = int(np.argmin(sep))
                if sep[imin] <= 10.0:
                    row = dfc.iloc[imin]
                    sbid = next((p[2:] for p in tn.split("_") if p.startswith("sb")), "")
                    m_sb = dfo["obs_id"].astype(str).str.contains(sbid, case=False) if sbid else pd.Series(False, index=dfo.index)
                    mjd = float(dfo.loc[m_sb, "t_min"].iloc[0]) if m_sb.any() else np.nan
                    epochs.append({
                        "sbid": sbid,
                        "mjd": round(mjd, 2) if np.isfinite(mjd) else np.nan,
                        "flux_int": round(float(row["flux_int"]), 3),
                        "flux_int_err": round(float(row["flux_int_err"]), 3),
                        "local_rms": round(float(row["local_rms"]), 3),
                    })
    except Exception:
        pass
    return sorted(epochs, key=lambda x: (x["mjd"] if np.isfinite(x["mjd"]) else 99999))


def fit_ssa_dsa_vs_cutoff(name: str, t0_mjd: float, pts: list[tuple[float, float, float, float, str]]) -> dict[str, Any]:
    """Fit M1 (p=2.5 DSA), M2 (cooled DSA), M3 (free alpha_thin), M4 (exp cutoff) to multi-frequency points."""
    t_arr = np.array([max(p[0], 0.25) for p in pts])
    nu_arr = np.array([p[1] for p in pts])
    f_arr = np.array([p[2] for p in pts])
    e_arr = np.array([p[3] for p in pts])

    def ssa(nu, nu_a, fp, alpha_thin):
        s = 1.5
        x = nu / np.maximum(nu_a, 1e-4)
        return fp * (2.0 ** (1.0 / s)) * (x ** (-2.5 * s) + x ** (-alpha_thin * s)) ** (-1.0 / s)

    def m1(p):
        lfp, afp, lnua, anua, fh = p
        return ssa(nu_arr, (10**lnua)*(t_arr/3.0)**anua, (10**lfp)*(t_arr/3.0)**afp, -0.75) + fh*(nu_arr/1.4)**(-0.75)

    def m2(p):
        lfp, afp, lnua, anua, fh = p
        return ssa(nu_arr, (10**lnua)*(t_arr/3.0)**anua, (10**lfp)*(t_arr/3.0)**afp, -1.25) + fh*(nu_arr/1.4)**(-0.75)

    def m3(p):
        lfp, afp, lnua, anua, athin, fh = p
        return ssa(nu_arr, (10**lnua)*(t_arr/3.0)**anua, (10**lfp)*(t_arr/3.0)**afp, athin) + fh*(nu_arr/1.4)**(-0.75)

    def m4(p):
        lfp, afp, lnua, anua, lnuc, anuc, fh = p
        nuc = (10**lnuc)*(t_arr/3.0)**anuc
        return ssa(nu_arr, (10**lnua)*(t_arr/3.0)**anua, (10**lfp)*(t_arr/3.0)**afp, -0.75)*np.exp(-nu_arr/np.maximum(nuc, 0.05)) + fh*(nu_arr/1.4)**(-0.75)

    def run_opt(fn, x0, bounds):
        res = minimize(lambda p: float(np.sum(((f_arr - fn(p)) / e_arr) ** 2)), x0, method="L-BFGS-B", bounds=bounds)
        k, n = len(x0), len(f_arr)
        chi2 = float(res.fun)
        return {"chi2": round(chi2, 2), "dof": n - k, "bic": round(chi2 + k * math.log(max(n, 2)), 2),
                "params": [round(float(v), 3) for v in res.x]}

    fmax = max(float(np.max(f_arr)), 1.0)
    b_base = [(math.log10(0.2*fmax), math.log10(15*fmax)), (-4.0, 2.0), (-0.6, 1.3), (-3.5, 0.5), (0.0, 1.2*fmax)]
    x0_base = [math.log10(fmax), -0.8, 0.3, -0.9, 0.2*min(f_arr)]
    return {
        "name": name,
        "t0_mjd": t0_mjd,
        "n_pts": len(pts),
        "M1_DSA_p25": run_opt(m1, x0_base, b_base),
        "M2_DSA_cool": run_opt(m2, x0_base, b_base),
        "M3_free_alpha": run_opt(m3, x0_base[:4] + [-1.5, x0_base[4]], b_base[:4] + [(-5.0, -0.3), b_base[4]]),
        "M4_exp_cutoff": run_opt(m4, x0_base[:4] + [0.5, -0.8, x0_base[4]], b_base[:4] + [(-0.5, 2.0), (-3.0, 0.5), b_base[4]]),
    }


def main() -> None:
    print("=" * 105)
    print("CAMPAIGN 4E STAGE 2: FULL-POPULATION RESOLUTION AUDIT, NVSS FORCED, NEOWISE TIMING, VAST & PHYSICS")
    print("=" * 105)

    df = pd.read_csv(OUT_DIR / "full_mirong_radio_census_master.csv")
    print(f"\n[1] Backfilling ALL 4 ASKAP RACS bands (exact schemas) across {int(df['in_askap'].sum())} ASKAP targets...")
    df = backfill_all_4_racs_bands(df)

    # Identify EVERY VLASS variable + EVERY RACS-detected object for 1995 NVSS 45" forced photometry!
    is_vvar = df["vlass_trend"].isin(["3GHz_FADE", "3GHz_DELAYED_RISE", "3GHz_RISE_AND_FALL"])
    has_racs = df[["racs_low1_tot", "racs_mid1_tot", "racs_high1_tot", "racs_low2_tot"]].notna().any(axis=1)
    audit_mask = df["in_vlass"] & (is_vvar | has_racs)
    audit_sub = df[audit_mask].copy()
    print(f"\n[2] Running 1995 NVSS 45\"-beam FORCED photometry on {len(audit_sub)} radio-detected / variable targets...")

    nvss_map = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(nvss_forced_one, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"])
                for _, r in audit_sub.iterrows()}
        for fut in as_completed(futs):
            res = fut.result()
            nvss_map[res["name"]] = res

    df["nvss_forced"] = df["name"].map(lambda n: nvss_map.get(n, {}).get("nvss_forced", np.nan))
    df["nvss_rms"] = df["name"].map(lambda n: nvss_map.get(n, {}).get("nvss_rms", np.nan))

    # Best RACS compactness ratio (prefer mid1 10", else low2 14", else high1 8", else low1 25")
    def best_compact(row):
        for col in ["racs_mid1_totpk", "racs_low2_totpk", "racs_high1_totpk", "racs_low1_totpk"]:
            if pd.notna(row[col]):
                return float(row[col])
        return np.nan

    def best_majpsf(row):
        for col in ["racs_mid1_majpsf", "racs_low2_majpsf", "racs_high1_majpsf", "racs_low1_majpsf"]:
            if pd.notna(row[col]):
                return float(row[col])
        return np.nan

    df["racs_best_totpk"] = df.apply(best_compact, axis=1)
    df["racs_best_majpsf"] = df.apply(best_majpsf, axis=1)

    # Resolution-proof 1.4 GHz brightening sigma (RACS-mid 10" vs 1995 NVSS 45" forced)
    def calc_sig14(row):
        if pd.notna(row["racs_mid1_tot"]) and pd.notna(row["nvss_forced"]) and pd.notna(row["nvss_rms"]):
            et = float(row["racs_mid1_etot"]) if pd.notna(row["racs_mid1_etot"]) else 0.25
            return round((float(row["racs_mid1_tot"]) - max(float(row["nvss_forced"]), 0.0)) / math.hypot(et, float(row["nvss_rms"])), 1)
        return np.nan

    df["sig_1p4_vs_nvss"] = df.apply(calc_sig14, axis=1)

    # Peak 3 GHz Luminosity nu*L_nu (erg/s) for every VLASS-detected source!
    def calc_nuLnu(row):
        if pd.notna(row["vlass_max_mjy"]) and pd.notna(row["z"]) and row["z"] > 0:
            dl_cm = COSMO.luminosity_distance(float(row["z"])).to(u.cm).value
            f_cgs = float(row["vlass_max_mjy"]) * 1e-26  # mJy -> erg/s/cm^2/Hz
            nu_hz = 3.0e9
            return round(math.log10(4.0 * math.pi * dl_cm * dl_cm * nu_hz * f_cgs), 2)
        return np.nan

    df["log_nuLnu_3GHz_peak"] = df.apply(calc_nuLnu, axis=1)

    # Classify ALL 154 targets cleanly (resolution-proof!)
    def classify_row(row):
        tr = str(row["vlass_trend"])
        is_ext = (pd.notna(row["racs_best_totpk"]) and row["racs_best_totpk"] >= 1.35) or \
                 (pd.notna(row["racs_best_majpsf"]) and row["racs_best_majpsf"] >= 1.25)
        pre_nvss = float(row["nvss_cat"]) if pd.notna(row["nvss_cat"]) else (float(row["nvss_forced"]) if pd.notna(row["nvss_forced"]) else np.nan)
        pre_first = float(row["first_int"]) if pd.notna(row["first_int"]) else np.nan
        # Distinguish brand-new/large-amplitude compact 3 GHz outflow vs mild fluctuation on bright pre-flare radio AGN
        if tr in ("3GHz_FADE", "3GHz_DELAYED_RISE", "3GHz_RISE_AND_FALL"):
            if pd.notna(pre_nvss) and pre_nvss > 8.0 and row["vlass_ratio"] < 1.8:
                return "PERSISTENT_RADIO_AGN_VAR"
            return "CONFIRMED_COMPACT_3GHz_OUTFLOW"
        if pd.notna(row["sig_1p4_vs_nvss"]) and row["sig_1p4_vs_nvss"] >= 4.0 and not is_ext:
            return "CONFIRMED_COMPACT_1p4GHz_TURNON"
        if is_ext:
            return "RESOLVED_HOST_DISK_ARTIFACT"
        if tr == "3GHz_STEADY":
            return "STEADY_COMPACT_HOST_OR_AGN"
        return "RADIO_QUIET"

    df["final_class"] = df.apply(classify_row, axis=1)

    # [3] Fetch NEOWISE-R IR flare timing for ALL confirmed 3 GHz outflows / radio-AGN variables!
    var_df = df[df["final_class"].isin(["CONFIRMED_COMPACT_3GHz_OUTFLOW", "CONFIRMED_COMPACT_1p4GHz_TURNON", "PERSISTENT_RADIO_AGN_VAR"])].copy()
    print(f"\n[3] Querying IRSA NEOWISE-R flare timing & CASDA VAST DR1 (888 MHz) on {len(var_df)} confirmed variables...")

    nw_map = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_neowise_flare_mjd, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"])
                for _, r in var_df.iterrows()}
        for fut in as_completed(futs):
            res = fut.result()
            nw_map[res["name"]] = res

    for nm, nw in nw_map.items():
        idx_l = df.index[df["name"] == nm].tolist()
        for i in idx_l:
            df.loc[i, "mjd_ir_onset"] = nw["mjd_ir_onset"]
            df.loc[i, "mjd_ir_peak"] = nw["mjd_ir_peak"]
            df.loc[i, "dw2_neowise"] = nw["dw2_mag"]
            if pd.isna(df.loc[i, "mjd_flare"]) and pd.notna(nw["mjd_ir_onset"]):
                df.loc[i, "mjd_flare"] = nw["mjd_ir_onset"]

    vast_map = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(query_vast_dr1, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"])
                for _, r in var_df.iterrows()}
        for fut in as_completed(futs):
            vast_map[futs[fut]] = fut.result()

    # [4] Run unified physics fits on EVERY confirmed compact outflow with >=6 multi-frequency points!
    print("\n[4] Running unified shock-physics modeling (DSA vs. Cutoff) on all multi-frequency outflows...")
    phys_fits = {}
    for _, r in df[df["final_class"] == "CONFIRMED_COMPACT_3GHz_OUTFLOW"].iterrows():
        nm = str(r["name"])
        t0 = float(r["mjd_flare"]) if pd.notna(r["mjd_flare"]) else 57500.0
        pts = []
        for cyc in [1, 2, 3, 4]:
            pk, re_, mjd = r[f"VLASS{cyc}_pk"], r[f"VLASS{cyc}_rms"], r[f"VLASS{cyc}_mjd"]
            if pd.notna(pk) and pd.notna(mjd):
                pts.append(((float(mjd) - t0) / 365.25, 3.00, float(pk), math.hypot(float(re_), 0.05 * max(float(pk), 0.0)), f"VLASS{cyc}"))
        for tag, nu, mfb in [("racs_low1", 0.8875, 58620.0), ("racs_mid1", 1.3675, 59230.0), ("racs_high1", 1.6555, 59570.0), ("racs_low2", 0.9435, 60340.0)]:
            if pd.notna(r[f"{tag}_tot"]):
                mjd = float(r[f"{tag}_mjd"]) if pd.notna(r[f"{tag}_mjd"]) else mfb
                et = float(r[f"{tag}_etot"]) if pd.notna(r[f"{tag}_etot"]) else 0.25
                pts.append(((mjd - t0) / 365.25, nu, float(r[f"{tag}_tot"]), math.hypot(et, 0.06 * float(r[f"{tag}_tot"])), tag))
        for ve in vast_map.get(nm, []):
            if np.isfinite(ve.get("mjd", np.nan)):
                pts.append(((ve["mjd"] - t0) / 365.25, 0.8875, ve["flux_int"], math.hypot(max(ve["flux_int_err"], ve["local_rms"]), 0.06 * ve["flux_int"]), f"VAST_{ve['sbid']}"))
        # Require >= 6 points spanning at least 2 distinct frequencies!
        n_freqs = len(set(round(p[1], 1) for p in pts))
        if len(pts) >= 6 and n_freqs >= 2:
            phys_fits[nm] = fit_ssa_dsa_vs_cutoff(nm, t0, pts)

    # [5] Population Statistical Tests across ALL 151 VLASS-monitored targets (excluding optical benchmark TDE_2018hyz)!
    pop = df[df["in_vlass"] & (df["sample"] != "Optical_TDE_Bench")].copy()
    pop["is_outflow"] = pop["final_class"] == "CONFIRMED_COMPACT_3GHz_OUTFLOW"
    pop["is_any_var"] = pop["final_class"].isin(["CONFIRMED_COMPACT_3GHz_OUTFLOW", "PERSISTENT_RADIO_AGN_VAR"])

    # Clean host group (Non-AGN = Star-forming / WTP_Gold / E+A_PostSB vs Composite vs LINER/Seyfert)
    def host_group(ht):
        s = str(ht)
        if any(k in s for k in ["Star-forming", "WTP_Gold", "E+A"]):
            return "Non-AGN (SF/WTP_Gold/E+A)"
        if "Composite" in s or "WTP_Silver" in s:
            return "Composite / WTP_Silver"
        if "Seyfert" in s:
            return "Seyfert"
        if "LINER" in s:
            return "LINER"
        return "Other/Uncertain"

    pop["host_group"] = pop["host_type"].map(host_group)

    stat_tests = {}
    for col in ["z", "DelW2", "Td", "logLd", "logMd", "logRd", "logM*", "logSFR", "logMBH"]:
        a = pop.loc[pop["is_outflow"], col].dropna().values
        b = pop.loc[~pop["is_outflow"], col].dropna().values
        if len(a) >= 3 and len(b) >= 5:
            u_stat, p_val = mannwhitneyu(a, b, alternative="two-sided")
            stat_tests[col] = {
                "n_outflow": int(len(a)), "med_outflow": round(float(np.median(a)), 3),
                "n_quiet": int(len(b)), "med_quiet": round(float(np.median(b)), 3),
                "mwu_p": round(float(p_val), 4),
            }

    # Resolution-trap census across ALL 115 ASKAP-footprint targets
    ask = df[df["in_askap"] & (df["sample"] != "Optical_TDE_Bench")].copy()
    steep_naive = ask[(ask["alpha_2021_raw"] <= -1.3) | (ask["alpha_2024_raw"] <= -1.3)]
    steep_artifacts = steep_naive[steep_naive["final_class"] != "CONFIRMED_COMPACT_3GHz_OUTFLOW"]

    # Save enriched master table and full JSON!
    df.to_csv(OUT_DIR / "full_mirong_radio_census_enriched.csv", index=False)
    summary_json = {
        "total_unique_targets": int(len(df)),
        "dusty_mirong_vlass_monitored": int(len(pop)),
        "confirmed_compact_3ghz_outflows_dusty": int(pop["is_outflow"].sum()),
        "overall_luminous_outflow_rate_pct": round(100.0 * pop["is_outflow"].mean(), 2),
        "persistent_radio_agn_vars": int((pop["final_class"] == "PERSISTENT_RADIO_AGN_VAR").sum()),
        "host_group_breakdown": pop.groupby("host_group")["is_outflow"].agg(["count", "sum", "mean"]).to_dict(orient="index"),
        "resolution_trap_full_population": {
            "askap_overlap_total": int(len(ask)),
            "naive_steep_alpha_le_m1p3": int(len(steep_naive)),
            "false_positive_host_disks": int(len(steep_artifacts)),
            "true_compact_outflows": int(len(steep_naive) - len(steep_artifacts)),
            "false_positive_rate_pct": round(100.0 * len(steep_artifacts) / max(len(steep_naive), 1), 1),
        },
        "mann_whitney_host_tests": stat_tests,
        "multi_freq_physics_fits": phys_fits,
        "vast_dr1_hits": {k: len(v) for k, v in vast_map.items() if len(v) > 0},
    }
    (OUT_DIR / "campaign_4e_audit_summary.json").write_text(json.dumps(summary_json, indent=2, default=str), encoding="utf-8")
    (OUT_DIR / "campaign_4e_vast_dr1.json").write_text(json.dumps(vast_map, indent=2, default=str), encoding="utf-8")

    # Print full scientific diagnostics!
    print("\n" + "=" * 125)
    print(f"CONFIRMED COMPACT 3 GHz RADIO OUTFLOWS (ALL {int((df['final_class']=='CONFIRMED_COMPACT_3GHz_OUTFLOW').sum())} INCL. BENCHMARK):")
    print("=" * 125)
    c_out = df[df["final_class"].isin(["CONFIRMED_COMPACT_3GHz_OUTFLOW", "PERSISTENT_RADIO_AGN_VAR"])].sort_values(
        ["final_class", "vlass_var_sig_sys"], ascending=[True, False]
    )
    scols = ["name", "alt_name", "host_type", "z", "mjd_flare", "nvss_cat", "nvss_forced", "first_int",
             "racs_low2_tot", "racs_mid1_tot", "racs_best_totpk", "VLASS1_pk", "VLASS2_pk", "VLASS3_pk", "VLASS4_pk",
             "vlass_var_sig_sys", "vlass_trend", "log_nuLnu_3GHz_peak", "alpha_2021_raw", "alpha_2024_raw", "vlass_se_alpha", "final_class"]
    print(c_out[scols].to_string(index=False))

    print("\n=== FULL-POPULATION OUTFLOW RATE BY HOST GROUP (N=150 DUSTY TDEs/MirONGs IN VLASS) ===")
    grp = pop.groupby("host_group")["is_outflow"].agg(["count", "sum", "mean"])
    grp["pct"] = (grp["mean"] * 100.0).round(1)
    print(grp[["count", "sum", "pct"]].to_string())

    print("\n=== FULL-POPULATION RESOLUTION-TRAP AUDIT (N=114 ASKAP OVERLAP) ===")
    print(json.dumps(summary_json["resolution_trap_full_population"], indent=2))

    print("\n=== HOST-PROPERTY MANN-WHITNEY U TESTS (OUTFLOW vs. RADIO-QUIET) ===")
    for col, st in stat_tests.items():
        print(f"  {col:8s}: Outflow med={st['med_outflow']:7.3f} (n={st['n_outflow']:2d}) vs Quiet med={st['med_quiet']:7.3f} (n={st['n_quiet']:3d}) | p = {st['mwu_p']:.4f}")

    print("\n=== MULTI-FREQUENCY SHOCK PHYSICS MODEL COMPARISON (DSA p=2.5 vs. STEEP/CUTOFF) ===")
    for nm, pf in phys_fits.items():
        m1, m2, m3, m4 = pf["M1_DSA_p25"], pf["M2_DSA_cool"], pf["M3_free_alpha"], pf["M4_exp_cutoff"]
        print(f"  {nm:22s} (n={pf['n_pts']:2d}, t0={pf['t0_mjd']:.0f}): "
              f"M1(DSA) chi2={m1['chi2']:6.2f}/{m1['dof']} BIC={m1['bic']:6.2f} | "
              f"M2(cool) chi2={m2['chi2']:6.2f} BIC={m2['bic']:6.2f} | "
              f"M3(free α={m3['params'][4]:+.2f}) chi2={m3['chi2']:6.2f} BIC={m3['bic']:6.2f} | "
              f"M4(cut) chi2={m4['chi2']:6.2f} BIC={m4['bic']:6.2f}")

    print("\n=== VAST DR1 (888 MHz) MULTI-EPOCH HITS ===")
    for nm, vl in vast_map.items():
        if vl:
            print(f"  {nm:22s}: {len(vl)} epochs -> " + ", ".join(f"{v['mjd']}:{v['flux_int']}±{v['flux_int_err']}" for v in vl[:6]))


if __name__ == "__main__":
    main()
