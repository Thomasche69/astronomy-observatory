#!/usr/bin/env python3
"""
Campaign 4E — Full-Population 30-Year Multi-Frequency Radio Outflow & Shock-Physics Census
of Dust-Obscured TDEs and MirONGs (Paper II Full Scale-Up).

Complete, Deduplicated Sample (~155 unique nuclear infrared outbursts):
  1. ALL 137 Jiang et al. (2021, ApJS 252, 32) MIRONGs (all declinations, full host properties:
     z, DelW1, DelW2, Td, logLd, logMd, logRd, logM*, logSFR, logMBH, BPT Type).
  2. ALL 18 Masterson et al. (2024, ApJ 961, 211 / arXiv:2401.01403) Gold + Silver WTP TDEs.
  3. ALL Track 4B unique discoveries (CGCG 009-041, SDSS J112306.14+020254.8, IC 1011) +
     calibration benchmark TDE 2018hyz (AT 2018hyz, Cendes+22 famous delayed radio TDE).

Pipeline (Resumable & Homogeneous):
  Stage 1: Build & deduplicate unified master catalog (5" sky-match deduplication).
  Stage 2: Batch CASDA TAP ASKAP RACS (low1/mid1/high1/low2 flux + compactness + obs MJD)
           and parallel VizieR archival NVSS (1.4 GHz), FIRST (1.4 GHz), VLASS1 (Gordon+21).
  Stage 3: Direct CADC SIAv2 + SODA 4-epoch VLASS (1.1 -> 2.1 -> 3.1 -> 4.1, 2017–2025)
           homogeneous FITS cutout photometry on ALL VLASS-footprint targets (Dec > -40°),
           preferring Single-Epoch (.se.) over QuickLook (.ql.), measuring 2.5" peak, 3"
           integrated flux, local RMS, exact MJD, and in-band 2-4 GHz tt1/tt0 spectral index.
           Saves resumable JSONL checkpoints after every target!
"""

from __future__ import annotations

import io
import json
import math
import re
import sys
import threading
import time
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

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4e_full_mirong_radio_census"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

VIZIER_CFA = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
CASDA_TAP = "https://casda.csiro.au/casda_vo_tools/tap/sync"
CADC_SIA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/sia/v2query"
CADC_DL = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink"
CADC_SODA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync"

# Complete 18 Masterson+24 (arXiv:2401.01403) Gold + Silver WTP Dust-Obscured TDEs
MASTERSON24_WTP = [
    {"name": "WTP14abnpgk", "sample": "Masterson24_Gold",   "ra": 251.477888, "dec": -23.451942, "z": 0.02035, "mjd_flare": 56901, "host_type": "WTP_Gold"},
    {"name": "WTP14acnjbu", "sample": "Masterson24_Gold",   "ra": 264.328943, "dec":  19.292112, "z": 0.02600, "mjd_flare": 57823, "host_type": "WTP_Gold"},
    {"name": "WTP14adbjsh", "sample": "Masterson24_Gold",   "ra": 342.953459, "dec": -20.608018, "z": 0.01060, "mjd_flare": 57070, "host_type": "WTP_Gold"},
    {"name": "WTP14adbwvs", "sample": "Masterson24_Silver", "ra": 198.748944, "dec":  51.272774, "z": 0.02489, "mjd_flare": 56996, "host_type": "WTP_Silver"},
    {"name": "WTP14adeqka", "sample": "Masterson24_Gold",   "ra": 297.353597, "dec":  63.509271, "z": 0.01895, "mjd_flare": 57131, "host_type": "WTP_Gold"},
    {"name": "WTP15abymdq", "sample": "Masterson24_Gold",   "ra":  57.219702, "dec": -55.426525, "z": 0.03742, "mjd_flare": 57303, "host_type": "WTP_Gold"},
    {"name": "WTP15acbgpn", "sample": "Masterson24_Silver", "ra": 166.258054, "dec":  59.684626, "z": 0.03369, "mjd_flare": 57310, "host_type": "WTP_Silver"},
    {"name": "WTP15acbuuv", "sample": "Masterson24_Gold",   "ra": 154.672586, "dec": -13.001884, "z": 0.03059, "mjd_flare": 57277, "host_type": "WTP_Gold"},
    {"name": "WTP16aaqrcr", "sample": "Masterson24_Gold",   "ra": 280.829573, "dec": -62.112048, "z": 0.01509, "mjd_flare": 57429, "host_type": "WTP_Gold"},
    {"name": "WTP16aatsnw", "sample": "Masterson24_Silver", "ra": 254.844458, "dec":  20.829800, "z": 0.04513, "mjd_flare": 57495, "host_type": "WTP_Silver"},
    {"name": "WTP17aaldjb", "sample": "Masterson24_Gold",   "ra": 197.064964, "dec":   4.485906, "z": 0.04832, "mjd_flare": 57765, "host_type": "WTP_Gold"},
    {"name": "WTP17aalzpx", "sample": "Masterson24_Gold",   "ra":  50.856858, "dec":  -2.046782, "z": 0.03725, "mjd_flare": 57972, "host_type": "WTP_Gold"},
    {"name": "WTP17aamoxe", "sample": "Masterson24_Gold",   "ra": 317.242691, "dec": -56.475355, "z": 0.04200, "mjd_flare": 57934, "host_type": "WTP_Gold"},
    {"name": "WTP17aamzew", "sample": "Masterson24_Silver", "ra": 146.235700, "dec":  31.097848, "z": 0.03465, "mjd_flare": 57944, "host_type": "WTP_Silver"},
    {"name": "WTP17aanbso", "sample": "Masterson24_Silver", "ra": 180.909755, "dec":  58.986509, "z": 0.04692, "mjd_flare": 57934, "host_type": "WTP_Silver"},
    {"name": "WTP18aajkmk", "sample": "Masterson24_Gold",   "ra":  40.099143, "dec":  -2.728314, "z": 0.02870, "mjd_flare": 57991, "host_type": "WTP_Gold"},
    {"name": "WTP18aamced", "sample": "Masterson24_Silver", "ra": 233.283417, "dec":  44.535533, "z": 0.03672, "mjd_flare": 58275, "host_type": "WTP_Silver"},
    {"name": "WTP18aampwj", "sample": "Masterson24_Gold",   "ra":  26.676815, "dec":  32.508168, "z": 0.03750, "mjd_flare": 58324, "host_type": "WTP_Gold"},
]

TRACK4B_AND_BENCH = [
    {"name": "CGCG_009-041",       "sample": "Track4B_Flagship", "ra": 156.727490, "dec": -0.541500, "z": 0.03457, "mjd_flare": 57540, "host_type": "Star-forming", "logMBH": 6.94, "logSFR": 0.65},
    {"name": "SDSS_J112306+0202",  "sample": "Track4B_Flagship", "ra": 170.775580, "dec":  2.048560, "z": 0.04810, "mjd_flare": 60080, "host_type": "E+A_PostSB",   "logMBH": 7.10, "logSFR": -0.50},
    {"name": "IC_1011",            "sample": "Track4B_Secondary","ra": 217.018900, "dec":  1.006340, "z": 0.02570, "mjd_flare": 58650, "host_type": "Star-forming", "logMBH": 7.05, "logSFR": 0.85},
    {"name": "TDE_2018hyz_Bench",  "sample": "Optical_TDE_Bench","ra": 151.711958, "dec":  1.692722, "z": 0.04573, "mjd_flare": 58428, "host_type": "E+A_OptTDE",   "logMBH": 6.72, "logSFR": -1.00},
]


def fetch_jiang21_full() -> pd.DataFrame:
    """Download ALL 137 Jiang+21 (J/ApJS/252/32) MIRONGs with complete host & dust-echo metadata."""
    r = requests.get(VIZIER_CFA, params={"-source": "J/ApJS/252/32", "-out.max": "500"}, timeout=30)
    r.raise_for_status()
    lns = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
    tsv = "\n".join([lns[0]] + lns[3:])
    df = pd.read_csv(io.StringIO(tsv), sep="\t")
    df.columns = [c.strip() for c in df.columns]

    out = pd.DataFrame()
    out["name"] = df["SDSS"].astype(str).str.strip()
    out["sample"] = "Jiang21_MIRONG"
    out["ra"] = pd.to_numeric(df["RAJ2000"], errors="coerce")
    out["dec"] = pd.to_numeric(df["DEJ2000"], errors="coerce")
    out["z"] = pd.to_numeric(df["z"], errors="coerce")
    out["host_type"] = df["Type"].astype(str).str.strip()
    for col in ["DelW1", "DelW2", "W1Lum", "W2Lum", "Td", "logLd", "logMd", "logRd", "logM*", "logSFR", "logMBH"]:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    out["mjd_flare"] = np.nan
    out["alt_name"] = ""
    return out.dropna(subset=["ra", "dec"]).reset_index(drop=True)


def build_unified_catalog() -> pd.DataFrame:
    """Combine Jiang+21 (137) + Masterson+24 (18) + Track 4B (3) + Benchmark (1), deduplicating within 5\"."""
    df_j = fetch_jiang21_full()
    print(f"  Fetched {len(df_j)} Jiang+21 MIRONGs from VizieR J/ApJS/252/32")

    sc_j = SkyCoord(df_j["ra"].values * u.deg, df_j["dec"].values * u.deg)
    extra_rows = []
    overlap_notes = []

    for rec in MASTERSON24_WTP + TRACK4B_AND_BENCH:
        sc_one = SkyCoord(rec["ra"] * u.deg, rec["dec"] * u.deg)
        sep = sc_j.separation(sc_one).arcsec
        imin = int(np.argmin(sep))
        if sep[imin] <= 5.0:
            # Merge metadata into Jiang+21 row and record alias!
            jname = str(df_j.loc[imin, "name"])
            df_j.loc[imin, "alt_name"] = rec["name"]
            df_j.loc[imin, "sample"] = f"Jiang21+{rec['sample']}"
            if pd.notna(rec.get("mjd_flare")):
                df_j.loc[imin, "mjd_flare"] = rec["mjd_flare"]
            overlap_notes.append(f"{rec['name']} == {jname} (sep={sep[imin]:.2f}\")")
        else:
            row = {c: np.nan for c in df_j.columns}
            row["alt_name"] = ""
            row.update(rec)
            extra_rows.append(row)

    df_all = pd.concat([df_j, pd.DataFrame(extra_rows)], ignore_index=True)
    df_all["in_vlass"] = df_all["dec"] > -40.0
    df_all["in_askap"] = df_all["dec"] < 40.0
    df_all = df_all.sort_values(["sample", "name"]).reset_index(drop=True)

    print(f"  Deduplicated overlaps ({len(overlap_notes)}): {', '.join(overlap_notes)}")
    print(f"  Unified sample total: {len(df_all)} unique targets "
          f"({int(df_all['in_vlass'].sum())} in VLASS Dec>-40°, "
          f"{int(df_all['in_askap'].sum())} in ASKAP Dec<+40°, "
          f"{int((df_all['in_vlass'] & df_all['in_askap']).sum())} in dual overlap)")
    df_all.to_csv(OUT_DIR / "unified_dusty_tde_mirong_catalog.csv", index=False)
    return df_all


def batch_casda_racs_all(df: pd.DataFrame) -> pd.DataFrame:
    """Query ALL 4 ASKAP RACS bands (flux, peak, tot/pk, maj/psf, scan_start_mjd) for Dec < +40°."""
    askap_idx = df.index[df["in_askap"]].tolist()
    sub = df.loc[askap_idx]
    sc_s = SkyCoord(sub["ra"].values * u.deg, sub["dec"].values * u.deg)

    tables = [
        ("racs_low1",  "AS110.racs_dr1_sources_galacticcut_v2021_08_v02", "total_flux_source", "e_total_flux_source", 12.0, True),
        ("racs_mid1",  "AS110.racs_mid_sources_v01",                     "total_flux",        "e_total_flux",         8.0, True),
        ("racs_high1", "AS110.racs_high_sources_v01",                    "total_flux",        "e_total_flux",         8.0, True),
        ("racs_low2",  "AS110.racs_low2_v02",                            "total_flux",        "e_total_flux",        10.0, False),
    ]

    for tag, tname, fc, efc, max_sep, has_mjd in tables:
        for suf in ["_tot", "_etot", "_pk", "_totpk", "_majpsf", "_mjd"]:
            df[f"{tag}{suf}"] = np.nan

        # Chunk into batches of 45 to keep ADQL URL/body compact
        chunk_size = 45
        matched_cnt = 0
        mjd_sel = ", scan_start_mjd" if has_mjd else ""
        for start in range(0, len(sub), chunk_size):
            chunk = sub.iloc[start:start + chunk_size]
            conds = [
                f"(ra BETWEEN {r['ra']-0.005:.5f} AND {r['ra']+0.005:.5f} AND dec BETWEEN {r['dec']-0.005:.5f} AND {r['dec']+0.005:.5f})"
                for _, r in chunk.iterrows()
            ]
            q = f"SELECT ra, dec, {fc} AS tot, {efc} AS etot, peak_flux AS pk, maj_axis, psf_maj{mjd_sel} FROM {tname} WHERE " + " OR ".join(conds)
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
                        psf = float(row["psf_maj"]) if pd.notna(row["psf_maj"]) else np.nan
                        df.loc[orig_i, f"{tag}_tot"] = round(tot, 3)
                        df.loc[orig_i, f"{tag}_etot"] = round(etot, 3) if np.isfinite(etot) else np.nan
                        df.loc[orig_i, f"{tag}_pk"] = round(pk, 3) if np.isfinite(pk) else np.nan
                        df.loc[orig_i, f"{tag}_totpk"] = round(tot / pk, 2) if (np.isfinite(pk) and pk > 0) else np.nan
                        df.loc[orig_i, f"{tag}_majpsf"] = round(maj / psf, 2) if (np.isfinite(maj) and np.isfinite(psf) and psf > 0) else np.nan
                        if has_mjd and "scan_start_mjd" in row and pd.notna(row["scan_start_mjd"]):
                            df.loc[orig_i, f"{tag}_mjd"] = round(float(row["scan_start_mjd"]), 2)
                        matched_cnt += 1
            except Exception as exc:
                print(f"  [warn] CASDA {tag} chunk {start}: {exc}")
        print(f"  CASDA {tag:10s}: {matched_cnt} matches")
    return df


def parallel_vizier_archival(df: pd.DataFrame) -> pd.DataFrame:
    """Query VizieR NVSS (1.4 GHz), FIRST (1.4 GHz), and VLASS1 (Gordon+21) across ALL targets."""
    for c in ["nvss_cat", "first_int", "first_pk", "vlass1_cat_pk", "vlass1_cat_tot"]:
        df[c] = np.nan

    def query_one(idx: int, ra: float, dec: float):
        res = {}
        # NVSS
        if dec > -40.0:
            try:
                r = requests.get(VIZIER_CFA, params={"-source": "VIII/65/nvss", "-c": f"{ra:.5f} {dec:+.5f}", "-c.rs": "18", "-out.max": "2", "-out": "S1.4"}, timeout=12)
                lns = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
                if len(lns) >= 4 and not lns[0].startswith("<"):
                    v = float(pd.to_numeric(lns[3].strip(), errors="coerce"))
                    if np.isfinite(v):
                        res["nvss_cat"] = round(v, 3)
            except Exception:
                pass
            # FIRST
            try:
                r = requests.get(VIZIER_CFA, params={"-source": "VIII/92/first14", "-c": f"{ra:.5f} {dec:+.5f}", "-c.rs": "6", "-out.max": "2", "-out": "Fint,Fpeak"}, timeout=12)
                lns = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
                if len(lns) >= 4 and not lns[0].startswith("<"):
                    parts = lns[3].split("\t")
                    if len(parts) >= 2:
                        fi = float(pd.to_numeric(parts[0].strip(), errors="coerce"))
                        fp = float(pd.to_numeric(parts[1].strip(), errors="coerce"))
                        if np.isfinite(fi):
                            res["first_int"] = round(fi, 3)
                        if np.isfinite(fp):
                            res["first_pk"] = round(fp, 3)
            except Exception:
                pass
            # VLASS1 Gordon+21
            try:
                r = requests.get(VIZIER_CFA, params={"-source": "J/ApJS/255/30/comp", "-c": f"{ra:.5f} {dec:+.5f}", "-c.rs": "5", "-out.max": "2", "-out": "Ftot,Fpeak"}, timeout=12)
                lns = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
                if len(lns) >= 4 and not lns[0].startswith("<"):
                    parts = lns[3].split("\t")
                    if len(parts) >= 2:
                        ft = float(pd.to_numeric(parts[0].strip(), errors="coerce"))
                        fp = float(pd.to_numeric(parts[1].strip(), errors="coerce"))
                        if np.isfinite(ft):
                            res["vlass1_cat_tot"] = round(ft, 3)
                        if np.isfinite(fp):
                            res["vlass1_cat_pk"] = round(fp, 3)
            except Exception:
                pass
        return idx, res

    with ThreadPoolExecutor(max_workers=12) as ex:
        for idx, res in ex.map(lambda a: query_one(*a), [(i, float(r["ra"]), float(r["dec"])) for i, r in df.iterrows()]):
            for k, v in res.items():
                df.loc[idx, k] = v

    print(f"  VizieR matches: NVSS={df['nvss_cat'].notna().sum()}, FIRST={df['first_int'].notna().sum()}, VLASS1_cat={df['vlass1_cat_pk'].notna().sum()}")
    return df


def measure_vlass_4epoch_homogeneous(name: str, ra: float, dec: float) -> dict[str, Any]:
    """
    Homogeneous 4-epoch VLASS (1.1 -> 2.1 -> 3.1 -> 4.1, 2017–2025) nuclear cutout photometry.
    Prefers Single-Epoch (.se.) over QuickLook (.ql.) for every epoch; measures 2.5" peak,
    3" integrated flux, local MAD RMS, exact MJD, and in-band 2-4 GHz tt1/tt0 alpha when SNR >= 5.5.
    """
    out: dict[str, Any] = {"name": name, "ra": ra, "dec": dec, "epochs": {}}
    if dec <= -40.0:
        return out

    sess = requests.Session()
    try:
        r = sess.get(CADC_SIA, params={"COLLECTION": "VLASS", "POS": f"CIRCLE {ra:.5f} {dec:.5f} 0.02"}, timeout=22)
        if r.status_code != 200:
            out["error"] = f"SIA HTTP {r.status_code}"
            return out
        tbl = parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
    except Exception as exc:
        out["error"] = str(exc)
        return out

    ep_rows: dict[str, list[dict[str, Any]]] = {}
    for _, row in tbl.iterrows():
        oid = str(row["obs_id"])
        acc = str(row["access_url"])
        parts = oid.split(".")
        if len(parts) < 2:
            continue
        ep_tag = parts[0] + "." + parts[1]
        # Prefer rows whose access_url or obs_id hints at SE (if present)
        is_se_hint = (".se." in acc.lower()) or (".se." in oid.lower())
        ep_rows.setdefault(ep_tag, []).append({"oid": oid, "acc": acc, "is_se_hint": is_se_hint})

    for ep_tag, items in sorted(ep_rows.items()):
        # Inspect up to 2 datalinks if multiple rows exist for an epoch so we pick .se. when available!
        chosen = None
        for it in sorted(items, key=lambda d: (0 if d["is_se_hint"] else 1)):
            try:
                rdl = sess.get(CADC_DL, params={"ID": it["acc"]}, timeout=16)
                if rdl.status_code != 200:
                    continue
                dl = parse_single_table(io.BytesIO(rdl.content)).to_table().to_pandas()
                urls = dl["access_url"].fillna("").astype(str)
                m = urls.str.contains(r"\.I\.iter\d+\.image\.pbcor\.tt0\.subim\.fits$", regex=True)
                if not m.any():
                    m = urls.str.contains("tt0.subim.fits") & ~urls.str.contains("rms") & ~urls.str.contains("mask")
                if not m.any():
                    continue
                fname = urls[m].iloc[0].split("/")[-1]
                is_se = ".se." in fname
                if chosen is None or (is_se and not chosen["is_se"]):
                    chosen = {"fname": fname, "is_se": is_se, "urls": urls}
                if is_se:
                    break
            except Exception:
                continue

        if chosen is None:
            continue

        try:
            fname = chosen["fname"]
            rc = sess.get(CADC_SODA, params={"ID": f"nrao:VLASS/{fname}", "CIRCLE": f"{ra:.6f} {dec:.6f} 0.007"}, timeout=22)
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
            if not (6 <= cy < d.shape[0] - 6 and 6 <= cx < d.shape[1] - 6):
                continue
            yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
            rr = np.hypot(xx - float(cx), yy - float(cy)) * pix_as
            nuc = rr <= 3.0
            bkg = (rr >= 8.0) & (rr <= 20.0) & np.isfinite(d)
            bkg_med = float(np.median(d[bkg]))
            rms_mjy = 1.4826 * float(np.median(np.abs(d[bkg] - bkg_med))) * 1000.0
            d_sub = (d - bkg_med) * 1000.0
            peak_mjy = float(np.nanmax(d_sub[nuc]))
            snr = peak_mjy / max(rms_mjy, 1e-6)
            beam_pix = math.pi * bmaj * bmin / (4.0 * math.log(2.0) * pix_as * pix_as)
            r3_int = float(np.sum(d_sub[nuc & np.isfinite(d_sub)]) / beam_pix)

            ep_rec: dict[str, Any] = {
                "date": dob,
                "mjd": round(float(Time(dob).mjd), 1) if len(dob) == 10 else np.nan,
                "is_se": chosen["is_se"],
                "peak_mjy": round(peak_mjy, 3),
                "r3_int_mjy": round(r3_int, 3),
                "rms_mjy": round(rms_mjy, 3),
                "snr": round(snr, 1),
                "bmaj_as": round(bmaj, 2),
                "bmin_as": round(bmin, 2),
            }

            # Pull tt1 for in-band 2-4 GHz spectral index if .se. and bright (SNR >= 5.5)
            if chosen["is_se"] and snr >= 5.5:
                urls = chosen["urls"]
                m_tt1 = urls.str.contains(r"\.I\.iter\d+\.image\.pbcor\.tt1\.subim\.fits$", regex=True)
                if m_tt1.any():
                    f1 = urls[m_tt1].iloc[0].split("/")[-1]
                    rc1 = sess.get(CADC_SODA, params={"ID": f"nrao:VLASS/{f1}", "CIRCLE": f"{ra:.6f} {dec:.6f} 0.007"}, timeout=18)
                    if rc1.status_code == 200 and rc1.content[:6] == b"SIMPLE":
                        with fits.open(io.BytesIO(rc1.content), memmap=False) as h1:
                            d1 = np.squeeze(np.asarray(h1[0].data, dtype=float)) * 1000.0
                        pidx = int(np.nanargmax(np.where(nuc, d_sub, -1e9)))
                        py, px = divmod(pidx, d_sub.shape[1])
                        rms1 = 1.4826 * float(np.median(np.abs(d1[bkg] - np.median(d1[bkg]))))
                        pk0 = d_sub[py, px]
                        pk1 = d1[py, px]
                        if pk0 > 0:
                            ep_rec["alpha_se"] = round(float(pk1 / pk0), 2)
                            ep_rec["alpha_se_err"] = round(float(abs(rms1 / pk0)), 2)

            out["epochs"][ep_tag] = ep_rec
        except Exception:
            continue
    return out


def summarize_and_save_master(df: pd.DataFrame, vlass_map: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Merge 4-epoch VLASS photometry with unified catalog + RACS + archival NVSS/FIRST and flag ALL variables!"""
    rows = []
    for _, r in df.iterrows():
        nm = str(r["name"])
        vr = vlass_map.get(nm, {"epochs": {}})
        eps = vr.get("epochs", {})

        def get_cyc(cyc: str):
            for k in sorted(eps.keys()):
                if k.startswith(f"VLASS{cyc}."):
                    return eps[k]
            return None

        e1, e2, e3, e4 = get_cyc("1"), get_cyc("2"), get_cyc("3"), get_cyc("4")
        pks = [e["peak_mjy"] if e else np.nan for e in (e1, e2, e3, e4)]
        r3s = [e["r3_int_mjy"] if e else np.nan for e in (e1, e2, e3, e4)]
        rms = [e["rms_mjy"] if e else np.nan for e in (e1, e2, e3, e4)]
        mjds = [e["mjd"] if e else np.nan for e in (e1, e2, e3, e4)]

        valid = [(p, re_, m, idx + 1) for idx, (p, re_, m) in enumerate(zip(pks, rms, mjds)) if np.isfinite(p) and np.isfinite(re_)]
        n_ep = len(valid)
        if n_ep >= 2:
            vmax, emax, _, cmax = max(valid, key=lambda t: t[0])
            vmin, emin, _, cmin = min(valid, key=lambda t: t[0])
            # Significance of max-min variability (including 5% flux-scale systematic uncertainty in quadrature!)
            sig_stat = (vmax - vmin) / math.hypot(emax, emin)
            sig_sys = (vmax - vmin) / math.hypot(math.hypot(emax, 0.05 * max(vmax, 0)), math.hypot(emin, 0.05 * max(vmin, 0)))
            ratio_max_min = vmax / max(vmin, 0.15)
            # Trend classification
            seq = [t[0] for t in valid]
            if vmax < 0.65:
                v_trend = "3GHz_QUIET"
            elif sig_sys < 3.0 or ratio_max_min < 1.35:
                v_trend = "3GHz_STEADY"
            else:
                if seq[0] == vmax and seq[-1] < 0.75 * vmax:
                    v_trend = "3GHz_FADE"
                elif seq[-1] == vmax and seq[0] < 0.75 * vmax:
                    v_trend = "3GHz_DELAYED_RISE"
                else:
                    v_trend = "3GHz_RISE_AND_FALL"
        else:
            vmax = vmin = sig_stat = sig_sys = ratio_max_min = np.nan
            v_trend = "OUTSIDE_VLASS" if not r["in_vlass"] else "INSUFF_EPOCHS"

        # Collect SE alpha
        se_a = [f"{k[-3:]}:{e['alpha_se']:+.2f}±{e['alpha_se_err']:.2f}" for k, e in sorted(eps.items()) if "alpha_se" in e]

        # Best time-matched alpha(2020-21: 1.37 -> 3.0 GHz) & alpha(2023-25: 0.94 -> 3.0 GHz)
        rm = r.get("racs_mid1_tot", np.nan)
        rl2 = r.get("racs_low2_tot", np.nan)
        v2 = pks[1]
        v_late = pks[2] if np.isfinite(pks[2]) else pks[3]
        a21 = round(math.log(max(v2, 0.35) / rm) / math.log(3.0 / 1.3675), 2) if (np.isfinite(rm) and rm > 0 and np.isfinite(v2)) else np.nan
        a24 = round(math.log(max(v_late, 0.35) / rl2) / math.log(3.0 / 0.9435), 2) if (np.isfinite(rl2) and rl2 > 0 and np.isfinite(v_late)) else np.nan

        rec = r.to_dict()
        rec.update({
            "n_vlass_ep": n_ep,
            "VLASS1_pk": pks[0], "VLASS2_pk": pks[1], "VLASS3_pk": pks[2], "VLASS4_pk": pks[3],
            "VLASS1_r3": r3s[0], "VLASS2_r3": r3s[1], "VLASS3_r3": r3s[2], "VLASS4_r3": r3s[3],
            "VLASS1_rms": rms[0], "VLASS2_rms": rms[1], "VLASS3_rms": rms[2], "VLASS4_rms": rms[3],
            "VLASS1_mjd": mjds[0], "VLASS2_mjd": mjds[1], "VLASS3_mjd": mjds[2], "VLASS4_mjd": mjds[3],
            "vlass_max_mjy": round(vmax, 3) if np.isfinite(vmax) else np.nan,
            "vlass_min_mjy": round(vmin, 3) if np.isfinite(vmin) else np.nan,
            "vlass_var_sig_stat": round(sig_stat, 1) if np.isfinite(sig_stat) else np.nan,
            "vlass_var_sig_sys": round(sig_sys, 1) if np.isfinite(sig_sys) else np.nan,
            "vlass_ratio": round(ratio_max_min, 2) if np.isfinite(ratio_max_min) else np.nan,
            "vlass_trend": v_trend,
            "alpha_2021_raw": a21,
            "alpha_2024_raw": a24,
            "vlass_se_alpha": "; ".join(se_a),
        })
        rows.append(rec)

    df_m = pd.DataFrame(rows)
    df_m.to_csv(OUT_DIR / "full_mirong_radio_census_master.csv", index=False)
    return df_m


def main() -> None:
    t_start = time.time()
    print("=" * 100)
    print("CAMPAIGN 4E: FULL-POPULATION 4-EPOCH VLASS (2017–2025) + ASKAP RACS CENSUS (~155 DUSTY TDEs/MirONGs)")
    print("=" * 100)

    print("\n[STAGE 1] Building deduplicated unified catalog (Jiang+21 + Masterson+24 + Track 4B + Bench)...")
    df = build_unified_catalog()

    print("\n[STAGE 2] Batch cross-matching ASKAP RACS (4 bands + compactness) & VizieR (NVSS/FIRST/VLASS1)...")
    df = batch_casda_racs_all(df)
    df = parallel_vizier_archival(df)
    df.to_csv(OUT_DIR / "unified_catalog_with_racs_archival.csv", index=False)

    # Load any existing JSONL checkpoints so sweep is 100% resumable!
    ckpt_path = OUT_DIR / "vlass_4epoch_checkpoints.jsonl"
    vlass_map: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                vlass_map[obj["name"]] = obj
        print(f"\n[STAGE 3] Loaded {len(vlass_map)} existing VLASS checkpoints from {ckpt_path.name}")

    todo = df[df["in_vlass"] & ~df["name"].isin(vlass_map.keys())].copy()
    print(f"[STAGE 3] Sweeping DIRECT 4-Epoch VLASS (SE-preferred) on {len(todo)} remaining targets (total VLASS={int(df['in_vlass'].sum())})...")

    lock = threading.Lock()
    done_cnt = len(vlass_map)
    total_v = int(df["in_vlass"].sum())

    if len(todo) > 0:
        with ckpt_path.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=10) as ex:
                futs = {
                    ex.submit(measure_vlass_4epoch_homogeneous, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"])
                    for _, r in todo.iterrows()
                }
                for fut in as_completed(futs):
                    res = fut.result()
                    with lock:
                        vlass_map[res["name"]] = res
                        fout.write(json.dumps(res) + "\n")
                        fout.flush()
                        done_cnt += 1
                        if done_cnt % 15 == 0 or done_cnt == total_v:
                            dt = time.time() - t_start
                            # Highlight any live >=3-sigma hits found so far!
                            n_ep = len(res.get("epochs", {}))
                            print(f"  Progress: {done_cnt}/{total_v} targets ({dt:.0f}s elapsed) | latest={res['name']} ({n_ep} epochs)", flush=True)

    print("\n[STAGE 4] Assembling full master table & surfacing ALL 3 GHz radio variables...")
    df_m = summarize_and_save_master(df, vlass_map)

    # Print executive summary of ALL variable 3 GHz detections!
    var_all = df_m[df_m["vlass_trend"].isin(["3GHz_FADE", "3GHz_DELAYED_RISE", "3GHz_RISE_AND_FALL"])].sort_values(
        "vlass_var_sig_sys", ascending=False
    )
    print("\n" + "=" * 120)
    print(f"ALL CONFIRMED >=3-SIGMA (INCL. 5% CALIBRATION SYS) 3 GHz VLASS VARIABLES: {len(var_all)} / {int(df_m['in_vlass'].sum())} TARGETS!")
    print("=" * 120)
    cols = ["name", "alt_name", "sample", "host_type", "z", "nvss_cat", "first_int", "racs_low2_tot", "racs_mid1_tot",
            "VLASS1_pk", "VLASS2_pk", "VLASS3_pk", "VLASS4_pk", "vlass_var_sig_sys", "vlass_ratio", "vlass_trend", "vlass_se_alpha"]
    print(var_all[cols].to_string(index=False))

    # Breakdown by host type & sample!
    print("\n=== SUMMARY BY TREND ===")
    print(df_m["vlass_trend"].value_counts().to_string())

    print("\n=== VARIABLE RATE BY HOST TYPE (VLASS-COVERED TARGETS) ===")
    v_sub = df_m[df_m["in_vlass"]].copy()
    v_sub["is_var"] = v_sub["vlass_trend"].isin(["3GHz_FADE", "3GHz_DELAYED_RISE", "3GHz_RISE_AND_FALL"])
    grp = v_sub.groupby("host_type")["is_var"].agg(["count", "sum", "mean"])
    grp["pct"] = (grp["mean"] * 100.0).round(1)
    print(grp[["count", "sum", "pct"]].to_string())

    print(f"\nDONE in {time.time() - t_start:.1f}s! Master catalog saved to {OUT_DIR / 'full_mirong_radio_census_master.csv'}")


if __name__ == "__main__":
    main()
