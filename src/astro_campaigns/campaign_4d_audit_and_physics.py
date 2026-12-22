#!/usr/bin/env python3
"""
Campaign 4D Pilot — Rigorous Resolution, Compactness, Pre-Flare NVSS Forced Photometry,
VAST DR1 Multi-Epoch, VLASS-SE Aperture/Alpha Audit, and WTP15acbuuv Physics Stress Test.

Tests EVERY apparent steep-spectrum or newly detected dust-obscured TDE / MirONG against:
  1. ASKAP RACS compactness (S_tot / S_peak, maj_axis / psf_maj, exact obs MJD)
  2. Pre-flare 1993-1996 NVSS 45"-beam FORCED photometry (eliminates catalog-threshold
     AND extended-disk resolution artifacts: a 10" RACS source can NEVER exceed 45" NVSS
     unless genuine radio emission turned on!)
  3. CASDA VAST DR1 (888 MHz) multi-epoch light curves
  4. VLASS Single-Epoch (.se.) preferred peak + 8"-aperture integrated flux + in-band tt1/tt0 alpha
  5. Direct physics model comparison (Canonical p=2.5 DSA vs Exponential Cutoff / Thermal)
     on WTP15acbuuv alongside CGCG 009-041 and VT J1548!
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
from astropy.time import Time
from astropy.wcs import WCS
import astropy.units as u
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4d_mirong_radio_population_pilot"
CASDA_TAP = "https://casda.csiro.au/casda_vo_tools/tap/sync"
CADC_SIA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/sia/v2query"
CADC_DL = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink"
CADC_SODA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync"
SKYVIEW_URL = "https://skyview.gsfc.nasa.gov/cgi-bin/images"


def get_table_columns(table_name: str) -> list[str]:
    q = f"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name = '{table_name}'"
    r = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=20)
    if r.status_code == 200 and not r.text.startswith("<"):
        return pd.read_csv(io.StringIO(r.text))["column_name"].tolist()
    return []


def audit_racs_compactness(df_targets: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Query CASDA RACS-low1, mid1, high1, low2 for peak/total flux, beam/source size, and obs date."""
    tables = {
        "low1":  ("AS110.racs_dr1_sources_galacticcut_v2021_08_v02", 12.0),
        "mid1":  ("AS110.racs_mid_sources_v01", 8.0),
        "high1": ("AS110.racs_high_sources_v01", 8.0),
        "low2":  ("AS110.racs_low2_v02", 10.0),
    }
    sc_s = SkyCoord(df_targets["ra"].values * u.deg, df_targets["dec"].values * u.deg)
    results: dict[str, dict[str, Any]] = {str(r["name"]): {} for _, r in df_targets.iterrows()}

    for tag, (tname, max_sep) in tables.items():
        cols = get_table_columns(tname)
        want = []
        for c in ["ra", "dec", "total_flux_source", "e_total_flux_source", "total_flux", "e_total_flux",
                  "peak_flux", "e_peak_flux", "maj_axis", "min_axis", "dc_maj_axis", "dc_min_axis",
                  "psf_maj", "psf_min", "scan_start_mjd", "sbid", "tile_id", "n_gaussians", "flag"]:
            if c in cols:
                want.append(c)
        if not want:
            continue
        conds = [f"(ra BETWEEN {r['ra']-0.005:.5f} AND {r['ra']+0.005:.5f} AND dec BETWEEN {r['dec']-0.005:.5f} AND {r['dec']+0.005:.5f})"
                 for _, r in df_targets.iterrows()]
        q = f"SELECT {', '.join(want)} FROM {tname} WHERE " + " OR ".join(conds)
        try:
            r = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=30)
            if r.status_code != 200 or r.text.startswith("<") or len(r.text.splitlines()) <= 1:
                continue
            dfr = pd.read_csv(io.StringIO(r.text))
            sc_r = SkyCoord(pd.to_numeric(dfr["ra"]).values * u.deg, pd.to_numeric(dfr["dec"]).values * u.deg)
            idx, sep, _ = sc_s.match_to_catalog_sky(sc_r)
            for i in range(len(df_targets)):
                if sep[i].arcsec <= max_sep:
                    row = dfr.iloc[idx[i]]
                    nm = str(df_targets.iloc[i]["name"])
                    ftot = float(row["total_flux_source"]) if "total_flux_source" in row else float(row["total_flux"])
                    etot = float(row["e_total_flux_source"]) if "e_total_flux_source" in row else float(row.get("e_total_flux", np.nan))
                    fpk = float(row["peak_flux"]) if "peak_flux" in row else np.nan
                    maj = float(row["maj_axis"]) if "maj_axis" in row and pd.notna(row["maj_axis"]) else np.nan
                    psf = float(row["psf_maj"]) if "psf_maj" in row and pd.notna(row["psf_maj"]) else np.nan
                    dcmaj = float(row["dc_maj_axis"]) if "dc_maj_axis" in row and pd.notna(row["dc_maj_axis"]) else np.nan
                    mjd = float(row["scan_start_mjd"]) if "scan_start_mjd" in row and pd.notna(row["scan_start_mjd"]) else np.nan
                    results[nm][tag] = {
                        "sep_as": round(float(sep[i].arcsec), 2),
                        "tot": round(ftot, 3),
                        "etot": round(etot, 3) if np.isfinite(etot) else np.nan,
                        "pk": round(fpk, 3) if np.isfinite(fpk) else np.nan,
                        "tot_pk": round(ftot / fpk, 2) if (np.isfinite(fpk) and fpk > 0) else np.nan,
                        "maj_as": round(maj, 2) if np.isfinite(maj) else np.nan,
                        "psf_as": round(psf, 2) if np.isfinite(psf) else np.nan,
                        "dc_maj_as": round(dcmaj, 2) if np.isfinite(dcmaj) else np.nan,
                        "mjd": round(mjd, 2) if np.isfinite(mjd) else np.nan,
                        "sbid": str(row.get("sbid", "")),
                    }
        except Exception as exc:
            print(f"  [warn] RACS {tag} failed: {exc}")
    return results


def nvss_forced_photometry(name: str, ra: float, dec: float) -> dict[str, Any]:
    """Measure exact 1993-1996 NVSS 1.4 GHz 45"-beam flux & local RMS at galaxy nucleus via SkyView FITS."""
    out: dict[str, Any] = {"name": name, "nvss_forced_mjy": np.nan, "nvss_rms_mjy": np.nan, "nvss_snr": np.nan}
    if dec < -40.0:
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
            d = np.squeeze(np.asarray(h[0].data, dtype=float)) * 1000.0  # Jy/bm -> mJy/bm
            hdr = h[0].header
            w = WCS(hdr).celestial
        cx, cy = w.wcs_world2pix(ra, dec, 0)
        iy, ix = int(round(float(cy))), int(round(float(cx)))
        if not (10 <= iy < d.shape[0] - 10 and 10 <= ix < d.shape[1] - 10):
            return out
        yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        pix_as = 0.15 * 3600.0 / 90.0  # 6"/pix
        rr = np.hypot(xx - float(cx), yy - float(cy)) * pix_as
        # NVSS beam is 45" FWHM (radius 22.5"); sample center pixel and annulus 90"-220" for RMS
        bkg = (rr >= 90.0) & (rr <= 220.0) & np.isfinite(d)
        bkg_med = float(np.median(d[bkg]))
        rms = 1.4826 * float(np.median(np.abs(d[bkg] - bkg_med)))
        # Exact value at galaxy center (and max within 12" in case of astrometric offset)
        nuc_val = float(d[iy, ix] - bkg_med)
        peak12 = float(np.nanmax(d[rr <= 12.0] - bkg_med))
        out["nvss_forced_mjy"] = round(nuc_val, 3)
        out["nvss_peak12_mjy"] = round(peak12, 3)
        out["nvss_rms_mjy"] = round(rms, 3)
        out["nvss_snr"] = round(nuc_val / max(rms, 1e-6), 2)
    except Exception as exc:
        out["err"] = str(exc)
    return out


def query_vast_dr1_epochs(name: str, ra: float, dec: float) -> list[dict[str, Any]]:
    """Query CASDA AS207 VAST DR1 per-epoch 888 MHz component tables for a single source."""
    # Find VAST DR1 component tables covering this (ra, dec) via obscore first
    q = (
        f"SELECT obs_id, t_min, t_max, em_min, em_max "
        f"FROM ivoa.obscore "
        f"WHERE obs_collection LIKE '%VAST%' AND dataproduct_type='image' "
        f"AND CONTAINS(POINT('ICRS', {ra:.5f}, {dec:.5f}), s_region)=1"
    )
    # Better: find AS207 component table names in TAP_SCHEMA.tables matching RA/Dec tile or directly check obscore
    # Actually, let's find matching VAST tiles via obscore obs_id (format: VAST_XXXX+XX_SB...)
    epochs = []
    try:
        r = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=25)
        if r.status_code != 200 or r.text.startswith("<") or len(r.text.splitlines()) <= 1:
            return epochs
        dfo = pd.read_csv(io.StringIO(r.text))
        # Also list matching AS207 component tables
        q_t = "SELECT table_name FROM TAP_SCHEMA.tables WHERE schema_name='AS207' AND table_name LIKE '%components%'"
        # Filter by unique tile prefixes from obs_id
        tiles = set()
        for oid in dfo["obs_id"].astype(str):
            # e.g. image.i.VAST_1022-12A.SB9668... or VAST_1022-12A
            for tok in oid.split("."):
                if tok.startswith("VAST_"):
                    tiles.add(tok.lower().replace("+", "p").replace("-", "m"))
        if not tiles:
            return epochs
        like_cond = " OR ".join(f"table_name LIKE '%{t}%'" for t in sorted(tiles)[:6])
        qt = f"SELECT table_name FROM TAP_SCHEMA.tables WHERE schema_name='AS207' AND table_name LIKE '%components%' AND ({like_cond})"
        rt = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": qt}, timeout=20)
        if rt.status_code != 200 or rt.text.startswith("<") or len(rt.text.splitlines()) <= 1:
            return epochs
        tnames = pd.read_csv(io.StringIO(rt.text))["table_name"].tolist()
        for tn in tnames[:20]:
            qc = (
                f"SELECT ra_deg_cont, dec_deg_cont, flux_peak, flux_peak_err, flux_int, flux_int_err, local_rms "
                f"FROM {tn} "
                f"WHERE ra_deg_cont BETWEEN {ra-0.004:.5f} AND {ra+0.004:.5f} "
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
                    # Extract sbid from table_name to match t_min from obscore
                    sbid = ""
                    for p in tn.split("_"):
                        if p.startswith("sb"):
                            sbid = p[2:]
                    m_sb = dfo["obs_id"].astype(str).str.contains(sbid, case=False) if sbid else pd.Series(False, index=dfo.index)
                    mjd = float(dfo.loc[m_sb, "t_min"].iloc[0]) if m_sb.any() else np.nan
                    epochs.append({
                        "table": tn,
                        "sbid": sbid,
                        "mjd": round(mjd, 2) if np.isfinite(mjd) else np.nan,
                        "flux_int": round(float(row["flux_int"]), 3),
                        "flux_int_err": round(float(row["flux_int_err"]), 3),
                        "flux_peak": round(float(row["flux_peak"]), 3),
                        "local_rms": round(float(row["local_rms"]), 3),
                        "sep_as": round(float(sep[imin]), 2),
                    })
    except Exception:
        pass
    return sorted(epochs, key=lambda x: (x["mjd"] if np.isfinite(x["mjd"]) else 99999))


def vlass_se_and_aperture_audit(name: str, ra: float, dec: float) -> dict[str, Any]:
    """Pull VLASS cutouts preferring .se. over .ql., measuring 2.5" peak, 8" integrated flux, and tt1/tt0 alpha."""
    out: dict[str, Any] = {"name": name, "epochs": {}}
    try:
        r = requests.get(CADC_SIA, params={"COLLECTION": "VLASS", "POS": f"CIRCLE {ra:.5f} {dec:.5f} 0.02"}, timeout=25)
        tbl = parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
    except Exception as exc:
        out["err"] = str(exc)
        return out

    # Group rows by epoch tag (VLASS1.1, VLASS2.1, etc.) and inspect datalinks to prefer .se. over .ql.!
    ep_rows: dict[str, list[dict[str, Any]]] = {}
    for _, row in tbl.iterrows():
        oid = str(row["obs_id"])
        acc = str(row["access_url"])
        parts = oid.split(".")
        if len(parts) < 2:
            continue
        ep_tag = parts[0] + "." + parts[1]
        is_se_hint = (".se." in oid.lower()) or ("se" in parts[2].lower() if len(parts) > 2 else False)
        ep_rows.setdefault(ep_tag, []).append({"oid": oid, "acc": acc, "is_se_hint": is_se_hint})

    for ep_tag, items in sorted(ep_rows.items()):
        # Sort so .se. comes BEFORE .ql.
        items.sort(key=lambda d: (0 if d["is_se_hint"] else 1))
        for it in items:
            try:
                rdl = requests.get(CADC_DL, params={"ID": it["acc"]}, timeout=18)
                if rdl.status_code != 200:
                    continue
                dl = parse_single_table(io.BytesIO(rdl.content)).to_table().to_pandas()
                urls = dl["access_url"].fillna("").astype(str)
                m = urls.str.contains(r"\.I\.iter\d+\.image\.pbcor\.tt0\.subim\.fits$", regex=True)
                if not m.any():
                    m = urls.str.contains("tt0.subim.fits") & ~urls.str.contains("rms") & ~urls.str.contains("mask")
                if not m.any():
                    continue
                furl = urls[m].iloc[0]
                fname = furl.split("/")[-1]
                rc = requests.get(CADC_SODA, params={"ID": f"nrao:VLASS/{fname}", "CIRCLE": f"{ra:.6f} {dec:.6f} 0.008"}, timeout=25)
                if rc.status_code != 200 or rc.content[:6] != b"SIMPLE":
                    continue

                with fits.open(io.BytesIO(rc.content), memmap=False) as h:
                    d = np.squeeze(np.asarray(h[0].data, dtype=float))
                    hdr = h[0].header
                    w = WCS(hdr).celestial
                    dob = str(hdr.get("DATE-OBS", ""))[:10]
                    bmaj = float(hdr.get("BMAJ", 2.5 / 3600.0)) * 3600.0
                    bmin = float(hdr.get("BMIN", 2.5 / 3600.0)) * 3600.0
                    pix_as = abs(float(hdr.get("CDELT2", 1.0 / 3600.0))) * 3600.0

                cx, cy = w.wcs_world2pix(ra, dec, 0)
                if not (10 <= cy < d.shape[0] - 10 and 10 <= cx < d.shape[1] - 10):
                    continue
                yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
                rr = np.hypot(xx - float(cx), yy - float(cy)) * pix_as
                bkg = (rr >= 12.0) & (rr <= 24.0) & np.isfinite(d)
                bkg_med = float(np.median(d[bkg]))
                rms_mjy = 1.4826 * float(np.median(np.abs(d[bkg] - bkg_med))) * 1000.0
                d_sub = (d - bkg_med) * 1000.0
                nuc = rr <= 3.0
                peak_mjy = float(np.nanmax(d_sub[nuc]))
                # Integrated flux inside 8" radius aperture (beam area in pixels = pi*bmaj*bmin / (4*ln2*pix_as^2))
                beam_pix = math.pi * bmaj * bmin / (4.0 * math.log(2.0) * pix_as * pix_as)
                ap8 = (rr <= 8.0) & np.isfinite(d_sub)
                int8_mjy = float(np.sum(d_sub[ap8]) / beam_pix)
                # Noise of integrated flux over N_beams = sqrt(N_pix / beam_pix) * rms_mjy
                int8_err = math.sqrt(float(np.sum(ap8)) / beam_pix) * rms_mjy

                ep_rec: dict[str, Any] = {
                    "date": dob,
                    "mjd": round(float(Time(dob).mjd), 1) if len(dob) == 10 else np.nan,
                    "is_se": (".se." in fname),
                    "peak_mjy": round(peak_mjy, 3),
                    "rms_mjy": round(rms_mjy, 3),
                    "snr": round(peak_mjy / max(rms_mjy, 1e-6), 1),
                    "int8_mjy": round(int8_mjy, 3),
                    "int8_err": round(int8_err, 3),
                    "bmaj_as": round(bmaj, 2),
                }

                # Check tt1 for in-band alpha if .se. and snr >= 5
                if ".se." in fname and ep_rec["snr"] >= 5.0:
                    m_tt1 = urls.str.contains(r"\.I\.iter\d+\.image\.pbcor\.tt1\.subim\.fits$", regex=True)
                    if m_tt1.any():
                        f1 = urls[m_tt1].iloc[0].split("/")[-1]
                        rc1 = requests.get(CADC_SODA, params={"ID": f"nrao:VLASS/{f1}", "CIRCLE": f"{ra:.6f} {dec:.6f} 0.008"}, timeout=20)
                        if rc1.status_code == 200 and rc1.content[:6] == b"SIMPLE":
                            with fits.open(io.BytesIO(rc1.content), memmap=False) as h1:
                                d1 = np.squeeze(np.asarray(h1[0].data, dtype=float)) * 1000.0
                            pidx = int(np.nanargmax(np.where(nuc, d_sub, -1e9)))
                            py, px = divmod(pidx, d_sub.shape[1])
                            rms1 = 1.4826 * float(np.median(np.abs(d1[bkg] - np.median(d1[bkg]))))
                            pk0 = d_sub[py, px]
                            pk1 = d1[py, px]
                            ep_rec["alpha_se"] = round(float(pk1 / pk0), 2)
                            ep_rec["alpha_se_err"] = round(float(abs(rms1 / pk0)), 2)

                out["epochs"][ep_tag] = ep_rec
                break  # got best product for this epoch
            except Exception:
                continue
    return out


def fit_wtp15acbuuv_physics(vlass_ep: dict[str, Any], racs_info: dict[str, Any], vast_eps: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Run the EXACT Campaign 4C SSA + Canonical p=2.5 DSA vs Exponential Cutoff physics test on WTP15acbuuv!
    t0 = MJD 57277 (2015-09-12, Masterson+24 IR flare onset/peak).
    """
    t0_mjd = 57277.0
    pts = []  # (t_yr, nu_ghz, flux_mjy, err_mjy, label)

    # VLASS 4 epochs (3.00 GHz)
    for k, e in sorted(vlass_ep.items()):
        if np.isfinite(e.get("mjd", np.nan)):
            t_yr = (e["mjd"] - t0_mjd) / 365.25
            # Add 5% calibration floor
            err = math.hypot(e["rms_mjy"], 0.05 * max(e["peak_mjy"], 0.0))
            pts.append((t_yr, 3.00, e["peak_mjy"], err, f"{k} (3.0 GHz)"))

    # RACS epochs (exact MJDs from CASDA, or survey median fallback)
    racs_meta = [
        ("low1",  0.8875, 58620.0),
        ("mid1",  1.3675, 59230.0),
        ("high1", 1.6555, 59570.0),
        ("low2",  0.9435, 60340.0),
    ]
    for tag, nu, mjd_fb in racs_meta:
        if tag in racs_info:
            ri = racs_info[tag]
            mjd = ri["mjd"] if np.isfinite(ri.get("mjd", np.nan)) else mjd_fb
            t_yr = (mjd - t0_mjd) / 365.25
            err = math.hypot(ri["etot"] if np.isfinite(ri.get("etot", np.nan)) else 0.25, 0.06 * ri["tot"])
            pts.append((t_yr, nu, ri["tot"], err, f"RACS-{tag} ({nu:.2f} GHz)"))

    # VAST DR1 888 MHz epochs if any
    for ve in vast_eps:
        if np.isfinite(ve.get("mjd", np.nan)):
            t_yr = (ve["mjd"] - t0_mjd) / 365.25
            err = math.hypot(max(ve["flux_int_err"], ve["local_rms"]), 0.06 * ve["flux_int"])
            pts.append((t_yr, 0.8875, ve["flux_int"], err, f"VAST SB{ve['sbid']} (0.89 GHz)"))

    t_arr = np.array([p[0] for p in pts])
    nu_arr = np.array([p[1] for p in pts])
    f_arr = np.array([p[2] for p in pts])
    e_arr = np.array([p[3] for p in pts])

    def ssa_curve(nu, nu_a, fp, alpha_thin):
        # Smooth Granot & Sari (2002) SSA spectrum: F_nu = F_p * 2^(1/s) / [(nu/nu_a)^(-2.5*s) + (nu/nu_a)^(-alpha_thin*s)]^(1/s)
        s = 1.5
        x = nu / np.maximum(nu_a, 1e-4)
        return fp * (2.0 ** (1.0 / s)) * (x ** (-2.5 * s) + x ** (-alpha_thin * s)) ** (-1.0 / s)

    # Model 1: Canonical p=2.5 DSA (alpha_thin = -0.75 fixed) + host floor F_h*(nu/1.4)^(-0.75)
    # Params: log10(Fp_3yr), a_fp, log10(nu_a_3yr), a_nua, F_host_1p4
    def pred_m1(par):
        lfp, afp, lnua, anua, fh = par
        fp = (10.0 ** lfp) * (t_arr / 3.0) ** afp
        nua = (10.0 ** lnua) * (t_arr / 3.0) ** anua
        f_host = fh * (nu_arr / 1.40) ** (-0.75)
        return ssa_curve(nu_arr, nua, fp, -0.75) + f_host

    # Model 2: Canonical p=2.5 + continuous cooling break (alpha_thin = -1.25 fixed) + host
    def pred_m2(par):
        lfp, afp, lnua, anua, fh = par
        fp = (10.0 ** lfp) * (t_arr / 3.0) ** afp
        nua = (10.0 ** lnua) * (t_arr / 3.0) ** anua
        f_host = fh * (nu_arr / 1.40) ** (-0.75)
        return ssa_curve(nu_arr, nua, fp, -1.25) + f_host

    # Model 3: Free optically-thin alpha_thin + host
    def pred_m3(par):
        lfp, afp, lnua, anua, alpha_thin, fh = par
        fp = (10.0 ** lfp) * (t_arr / 3.0) ** afp
        nua = (10.0 ** lnua) * (t_arr / 3.0) ** anua
        f_host = fh * (nu_arr / 1.40) ** (-0.75)
        return ssa_curve(nu_arr, nua, fp, alpha_thin) + f_host

    # Model 4: Canonical p=2.5 DSA + exponential high-frequency cutoff exp(-nu / nu_cut(t)) + host
    def pred_m4(par):
        lfp, afp, lnua, anua, lnuc, anuc, fh = par
        fp = (10.0 ** lfp) * (t_arr / 3.0) ** afp
        nua = (10.0 ** lnua) * (t_arr / 3.0) ** anua
        nuc = (10.0 ** lnuc) * (t_arr / 3.0) ** anuc
        f_host = fh * (nu_arr / 1.40) ** (-0.75)
        return ssa_curve(nu_arr, nua, fp, -0.75) * np.exp(-nu_arr / np.maximum(nuc, 0.05)) + f_host

    def fit_mod(fn, x0, bounds):
        def loss(p):
            r = (f_arr - fn(p)) / e_arr
            return float(np.sum(r * r))
        res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds)
        k = len(x0)
        n = len(f_arr)
        chi2 = float(res.fun)
        bic = chi2 + k * math.log(max(n, 2))
        return {"chi2": round(chi2, 2), "dof": n - k, "k": k, "n": n, "bic": round(bic, 2), "params": [round(float(v), 4) for v in res.x]}

    m1 = fit_mod(pred_m1, [1.0, -1.0, 0.4, -1.0, 0.5], [(0.0, 2.0), (-4.0, 1.0), (-0.5, 1.2), (-3.5, 0.0), (0.0, 2.5)])
    m2 = fit_mod(pred_m2, [1.0, -1.0, 0.4, -1.0, 0.5], [(0.0, 2.0), (-4.0, 1.0), (-0.5, 1.2), (-3.5, 0.0), (0.0, 2.5)])
    m3 = fit_mod(pred_m3, [1.0, -1.0, 0.4, -1.0, -1.5, 0.5], [(0.0, 2.0), (-4.0, 1.0), (-0.5, 1.2), (-3.5, 0.0), (-5.0, -0.4), (0.0, 2.5)])
    m4 = fit_mod(pred_m4, [1.0, -0.8, 0.4, -1.0, 0.6, -1.0, 0.5], [(0.0, 2.0), (-4.0, 1.0), (-0.5, 1.2), (-3.5, 0.0), (-0.5, 2.0), (-3.0, 0.5), (0.0, 2.5)])

    return {
        "n_points": len(pts),
        "points": [{"t_yr": round(p[0], 2), "nu_ghz": p[1], "flux_mjy": p[2], "err_mjy": round(p[3], 3), "label": p[4]} for p in pts],
        "M1_DSA_p25": m1,
        "M2_DSA_cooled": m2,
        "M3_free_alpha": m3,
        "M4_exp_cutoff": m4,
    }


def main() -> None:
    print("=" * 98)
    print("CAMPAIGN 4D PILOT — RIGOROUS RESOLUTION, COMPACTNESS, NVSS FORCED & PHYSICS AUDIT")
    print("=" * 98)

    df_s2 = pd.read_csv(OUT_DIR / "pilot_stage2_4epoch_vlass_askap_table.csv")
    raw_v = json.loads((OUT_DIR / "pilot_stage2_vlass_raw.json").read_text())
    df_s2["ra"] = df_s2["name"].map(lambda n: raw_v[n]["ra"])
    df_s2["dec"] = df_s2["name"].map(lambda n: raw_v[n]["dec"])

    # Also append the 3 deep-south Masterson+24 WTP TDEs (Dec < -40) for RACS compactness + VAST check!
    deep_south = pd.DataFrame([
        {"name": "WTP15abymdq", "host_type": "WTP_TDE_South", "z": 0.0378, "ra": 173.400042, "dec": -42.592954},
        {"name": "WTP16aaqrcr", "host_type": "WTP_TDE_South", "z": 0.0439, "ra":  19.048750, "dec": -57.997778},
        {"name": "WTP17aamoxe", "host_type": "WTP_TDE_South", "z": 0.0422, "ra":  47.181583, "dec": -53.835000},
    ])
    df_all = pd.concat([df_s2[["name", "host_type", "z", "ra", "dec"]], deep_south], ignore_index=True)

    print(f"\n[1] Auditing ASKAP RACS compactness (S_tot/S_peak, maj_axis/psf_maj, exact obs MJD) for {len(df_all)} targets...")
    racs_audit = audit_racs_compactness(df_all)

    print("\n[2] Running 1993–1996 NVSS 45\"-beam FORCED photometry via SkyView FITS (eliminates resolution bias)...")
    nvss_forced: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(nvss_forced_photometry, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"])
                for _, r in df_s2.iterrows()}
        for fut in as_completed(futs):
            res = fut.result()
            nvss_forced[res["name"]] = res

    print("\n[3] Running VLASS Single-Epoch (.se.) + 8\"-Aperture Integrated Flux Audit on 12 priority sources...")
    priority_se = [
        "CGCG_009-041", "WTP15acbuuv", "J154843.06+220812.6",
        "J010320.42+140149.8", "J120057.93+064823.1", "J215648.45+004110.6",
        "WTP16aatsnw", "WTP18aampwj", "WTP18aajkmk", "WTP17aalzpx",
        "J140950.27+105740.2", "J100955.70+220949.3",
    ]
    vlass_se_res: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(vlass_se_and_aperture_audit, nm, float(raw_v[nm]["ra"]), float(raw_v[nm]["dec"])): nm
                for nm in priority_se}
        for fut in as_completed(futs):
            res = fut.result()
            vlass_se_res[res["name"]] = res

    print("\n[4] Querying CASDA VAST DR1 (888 MHz multi-epoch) for equatorial/southern targets...")
    vast_targets = [
        "WTP15acbuuv", "J010320.42+140149.8", "J120057.93+064823.1", "J215648.45+004110.6",
        "WTP17aalzpx", "WTP18aajkmk", "WTP14adbjsh", "J020552.16+000411.8",
        "WTP15abymdq", "WTP16aaqrcr", "WTP17aamoxe",
    ]
    vast_res: dict[str, list[dict[str, Any]]] = {}
    coords_map = {str(r["name"]): (float(r["ra"]), float(r["dec"])) for _, r in df_all.iterrows()}
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(query_vast_dr1_epochs, nm, coords_map[nm][0], coords_map[nm][1]): nm for nm in vast_targets}
        for fut in as_completed(futs):
            nm = futs[fut]
            vast_res[nm] = fut.result()

    # Build Master Resolution-Proof Audit Table
    audit_rows = []
    for _, r in df_s2.iterrows():
        nm = str(r["name"])
        ra_d = racs_audit.get(nm, {})
        nf = nvss_forced.get(nm, {})
        nv_cat = r["nvss_1p4"]
        nv_f = nf.get("nvss_forced_mjy", np.nan)
        nv_rms = nf.get("nvss_rms_mjy", np.nan)
        # Use catalog NVSS if available, else forced NVSS (clamped at 0 for excess calc)
        nv_best = nv_cat if np.isfinite(nv_cat) else nv_f
        rm = ra_d.get("mid1", {})
        rl2 = ra_d.get("low2", {})
        rl1 = ra_d.get("low1", {})

        # Compactness metric: prefer RACS-mid1 (10" beam), else RACS-low2 (14" beam)
        best_r = rm if rm else (rl2 if rl2 else rl1)
        tot_pk = best_r.get("tot_pk", np.nan)
        maj_as = best_r.get("maj_as", np.nan)
        psf_as = best_r.get("psf_as", np.nan)
        size_ratio = round(maj_as / psf_as, 2) if (np.isfinite(maj_as) and np.isfinite(psf_as) and psf_as > 0) else np.nan

        # Resolution-proof 1.4 GHz brightening sigma: (RACS_mid_tot - NVSS_forced) / hypot(e_racs, nvss_rms)
        rm_tot = rm.get("tot", np.nan)
        rm_etot = rm.get("etot", 0.25) if rm else np.nan
        if np.isfinite(rm_tot) and np.isfinite(nv_f) and np.isfinite(nv_rms):
            diff_1p4 = rm_tot - max(nv_f, 0.0)
            sig_1p4 = diff_1p4 / math.hypot(rm_etot if np.isfinite(rm_etot) else 0.25, nv_rms)
        else:
            sig_1p4 = np.nan

        # Check 8" aperture flux in VLASS (mean of available epochs in vlass_se_res)
        v8_str = ""
        v_se_alpha_str = ""
        if nm in vlass_se_res:
            eps = vlass_se_res[nm]["epochs"]
            v8_vals = [f"{k[-3:]}:{e['peak_mjy']:.2f}/{e['int8_mjy']:.2f}" for k, e in sorted(eps.items())]
            v8_str = " ".join(v8_vals)
            a_vals = [f"{k[-3:]}:{e['alpha_se']:+.2f}±{e['alpha_se_err']:.2f}" for k, e in sorted(eps.items()) if "alpha_se" in e]
            v_se_alpha_str = "; ".join(a_vals)

        # Classification Verdict (HONEST & RUTHLESS!)
        v_sig = r["vlass_var_sig"]
        is_extended = (np.isfinite(tot_pk) and tot_pk >= 1.35) or (np.isfinite(size_ratio) and size_ratio >= 1.25)
        if np.isfinite(v_sig) and v_sig >= 3.0:
            verdict = "CONFIRMED_COMPACT_3GHz_OUTFLOW"
        elif np.isfinite(sig_1p4) and sig_1p4 >= 4.0 and not is_extended:
            verdict = "CONFIRMED_COMPACT_1p4GHz_TURNON"
        elif np.isfinite(sig_1p4) and sig_1p4 >= 3.0:
            verdict = "CANDIDATE_1p4GHz_EXCESS_CHECK_SIZE"
        elif is_extended:
            verdict = "RESOLVED_HOST_DISK_ARTIFACT"
        elif np.isfinite(nv_f) and np.isfinite(rm_tot) and abs(rm_tot - nv_f) < 2.5 * max(nv_rms, 0.45):
            verdict = "STEADY_PREFLARE_HOST_RADIO"
        elif np.isfinite(rl2.get("tot", np.nan)) and np.isfinite(nv_f) and rl2["tot"] > max(nv_f, 0.0) + 3.0 * max(nv_rms, 0.45):
            verdict = "LOW_FREQ_ONLY_EXCESS_CHECK"
        else:
            verdict = "QUIET_OR_STEADY_HOST"

        audit_rows.append({
            "name": nm,
            "host_type": r["host_type"],
            "nvss_cat": nv_cat,
            "nvss_forced": nv_f,
            "nvss_rms": nv_rms,
            "racs_mid": rm_tot,
            "racs_low2": rl2.get("tot", np.nan),
            "sig_1p4_vs_nvss": round(sig_1p4, 1) if np.isfinite(sig_1p4) else np.nan,
            "RACS_tot_pk": tot_pk,
            "RACS_maj_psf": size_ratio,
            "VLASS_var_sig": v_sig,
            "alpha_2021": r["alpha_2021"],
            "alpha_2024": r["alpha_2024"],
            "verdict": verdict,
            "vlass_pk_vs_int8": v8_str,
            "vlass_se_alpha": v_se_alpha_str,
        })

    df_aud = pd.DataFrame(audit_rows)
    df_aud.to_csv(OUT_DIR / "pilot_stage2_resolution_audit.csv", index=False)

    print("\n" + "=" * 115)
    print("RESOLUTION-PROOF AUDIT TABLE: PRE-FLARE NVSS FORCED (45\") vs RACS (10\"-14\") COMPACTNESS vs 4-EPOCH VLASS (2.5\")")
    print("=" * 115)
    cols_show = ["name", "host_type", "nvss_forced", "nvss_rms", "racs_mid", "racs_low2", "sig_1p4_vs_nvss",
                 "RACS_tot_pk", "RACS_maj_psf", "VLASS_var_sig", "alpha_2021", "verdict"]
    print(df_aud[cols_show].to_string(index=False))

    print("\n=== VLASS PEAK vs 8\"-APERTURE INTEGRATED FLUX + IN-BAND SE ALPHA (PRIORITY 12) ===")
    for _, rw in df_aud[df_aud["vlass_pk_vs_int8"] != ""].iterrows():
        print(f"  {rw['name']:22s} | {rw['verdict']:32s} | pk/int8: {rw['vlass_pk_vs_int8']} | SE_alpha: {rw['vlass_se_alpha']}")

    print("\n=== DEEP-SOUTH WTP TDEs (Dec < -40, RACS COMPACTNESS + VAST DR1) ===")
    for nm in ["WTP15abymdq", "WTP16aaqrcr", "WTP17aamoxe"]:
        print(f"  {nm}: RACS={racs_audit.get(nm, {})} | VAST_n={len(vast_res.get(nm, []))}")

    print("\n=== VAST DR1 (888 MHz) MULTI-EPOCH HITS ===")
    for nm, vlist in vast_res.items():
        if vlist:
            s = ", ".join(f"MJD {v['mjd']}: {v['flux_int']}±{v['flux_int_err']} mJy" for v in vlist)
            print(f"  {nm:22s} ({len(vlist)} epochs): {s}")

    # 5. WTP15acbuuv Deep Physics Test!
    print("\n" + "=" * 98)
    print("[5] DEEP PHYSICS STRESS TEST ON WTP15acbuuv (TWIN TEST OF CGCG 009-041!)")
    print("=" * 98)
    wtp_phys = fit_wtp15acbuuv_physics(
        vlass_se_res.get("WTP15acbuuv", {}).get("epochs", {}),
        racs_audit.get("WTP15acbuuv", {}),
        vast_res.get("WTP15acbuuv", []),
    )
    print(f"  Data points used: {wtp_phys['n_points']}")
    for p in wtp_phys["points"]:
        print(f"    t={p['t_yr']:5.2f} yr | nu={p['nu_ghz']:4.2f} GHz | F={p['flux_mjy']:6.3f} ± {p['err_mjy']:.3f} mJy | {p['label']}")
    print("\n  Model Comparison (WTP15acbuuv):")
    for mname in ["M1_DSA_p25", "M2_DSA_cooled", "M3_free_alpha", "M4_exp_cutoff"]:
        m = wtp_phys[mname]
        print(f"    {mname:16s}: chi2 = {m['chi2']:6.2f} / {m['dof']} dof | BIC = {m['bic']:6.2f} | params = {m['params']}")

    # Save full audit JSON
    full_out = {
        "racs_audit": racs_audit,
        "nvss_forced": nvss_forced,
        "vlass_se_aperture": vlass_se_res,
        "vast_dr1": vast_res,
        "wtp15acbuuv_physics": wtp_phys,
    }
    (OUT_DIR / "pilot_stage2_full_audit.json").write_text(json.dumps(full_out, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved full audit to {OUT_DIR / 'pilot_stage2_full_audit.json'}")


if __name__ == "__main__":
    main()
