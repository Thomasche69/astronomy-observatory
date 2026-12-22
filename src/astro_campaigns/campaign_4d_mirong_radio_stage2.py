#!/usr/bin/env python3
"""
Campaign 4D (Pilot Stage 2) — Direct 4-Epoch VLASS (3 GHz, 2018–2025) FITS Cutouts +
Time-Matched Broadband Spectral Index Analysis Across Dust-Obscured TDEs / MirONGs
(Jiang+21 MirONGs + Masterson+24 WTP Gold/Silver TDEs + Track 4B Flagship CGCG 009-041).

Eliminates the extended-disk resolution bias by:
  1. Comparing 10"-beam ASKAP RACS-mid (1.37 GHz) against 45"-beam pre-flare NVSS (1.40 GHz).
  2. Measuring exact same-beam (~2.5") 4-epoch VLASS 1.1 -> 2.1 -> 3.1 -> 4.1 (2018–2025)
     nuclear light curves via CADC SODA FITS cutouts.
  3. Computing quasi-simultaneous, time-matched host-subtracted spectral indices:
       - alpha(2020–2021): RACS-mid (1.37 GHz) vs VLASS 2.1 (3.00 GHz)
       - alpha(2023–2025): RACS-low2 (0.94 GHz) vs VLASS 3.1/4.1 (3.00 GHz)
  4. Testing whether the steep-spectrum cutoff (alpha < -1.5, failure of canonical p=2.5 DSA)
     found in CGCG 009-041 is a POPULATION-WIDE phenomenon (Branch A) or an outlier (Branch B).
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

# Masterson et al. (2024, ApJ 961, 211 / arXiv:2401.01403) WTP dust-obscured TDEs in ASKAP+VLASS overlap (-40 < Dec < +40)
WTP_OVERLAP = [
    {"name": "WTP14abnpgk", "host_type": "WTP_TDE", "ra": 251.477888, "dec": -23.451942, "z": 0.02035, "mjd_peak": 56901},
    {"name": "WTP14acnjbu", "host_type": "WTP_TDE", "ra": 264.328943, "dec":  19.292112, "z": 0.02600, "mjd_peak": 57823},
    {"name": "WTP14adbjsh", "host_type": "WTP_TDE", "ra": 342.953459, "dec": -20.608018, "z": 0.01060, "mjd_peak": 57070},
    {"name": "WTP15acbuuv", "host_type": "WTP_TDE", "ra": 154.672586, "dec": -13.001884, "z": 0.03059, "mjd_peak": 57277},
    {"name": "WTP16aatsnw", "host_type": "WTP_TDE", "ra": 254.844458, "dec":  20.829800, "z": 0.04513, "mjd_peak": 57495},
    {"name": "WTP17aaldjb", "host_type": "WTP_TDE", "ra": 197.064964, "dec":   4.485906, "z": 0.04832, "mjd_peak": 57765},
    {"name": "WTP17aalzpx", "host_type": "WTP_TDE", "ra":  50.856858, "dec":  -2.046782, "z": 0.03725, "mjd_peak": 57972},
    {"name": "WTP17aamzew", "host_type": "WTP_TDE", "ra": 146.235700, "dec":  31.097848, "z": 0.03465, "mjd_peak": 57944},
    {"name": "WTP18aajkmk", "host_type": "WTP_TDE", "ra":  40.099143, "dec":  -2.728314, "z": 0.02870, "mjd_peak": 57991},
    {"name": "WTP18aampwj", "host_type": "WTP_TDE", "ra":  26.676815, "dec":  32.508168, "z": 0.03750, "mjd_peak": 58324},
]


def crossmatch_wtp_fast() -> pd.DataFrame:
    """Fast parallel cross-match of the 10 Masterson+24 WTP TDEs in ASKAP+VLASS overlap."""
    df = pd.DataFrame(WTP_OVERLAP)
    sc_s = SkyCoord(df["ra"].values * u.deg, df["dec"].values * u.deg)

    for prefix, tname, fc, pc, max_sep in [
        ("racs_low1_tot",  "AS110.racs_dr1_sources_galacticcut_v2021_08_v02", "total_flux_source", "peak_flux", 12.0),
        ("racs_mid1_tot",  "AS110.racs_mid_sources_v01", "total_flux", "peak_flux", 8.0),
        ("racs_high1_tot", "AS110.racs_high_sources_v01", "total_flux", "peak_flux", 8.0),
        ("racs_low2_tot",  "AS110.racs_low2_v02", "total_flux", "peak_flux", 10.0),
    ]:
        conds = [f"(ra BETWEEN {r['ra']-0.005:.5f} AND {r['ra']+0.005:.5f} AND dec BETWEEN {r['dec']-0.005:.5f} AND {r['dec']+0.005:.5f})"
                 for _, r in df.iterrows()]
        q = f"SELECT ra, dec, {fc} AS flux FROM {tname} WHERE " + " OR ".join(conds)
        vals = np.full(len(df), np.nan)
        try:
            r = requests.post(CASDA_TAP, data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q}, timeout=25)
            if r.status_code == 200 and not r.text.startswith("<") and len(r.text.splitlines()) > 1:
                dfr = pd.read_csv(io.StringIO(r.text))
                sc_r = SkyCoord(pd.to_numeric(dfr["ra"]).values * u.deg, pd.to_numeric(dfr["dec"]).values * u.deg)
                idx, sep, _ = sc_s.match_to_catalog_sky(sc_r)
                for i in range(len(df)):
                    if sep[i].arcsec <= max_sep:
                        vals[i] = round(float(dfr.iloc[idx[i]]["flux"]), 3)
        except Exception:
            pass
        df[prefix] = vals

    def viz_one(i: int, ra: float, dec: float):
        out = {}
        for col, cat, rad, fld in [
            ("nvss_1p4", "VIII/65/nvss", 18, "S1.4"),
            ("first_int", "VIII/92/first14", 6, "Fint"),
            ("vlass1_pk", "J/ApJS/255/30/comp", 5, "Fpeak"),
        ]:
            val = np.nan
            try:
                r = requests.get(VIZIER_CFA, params={"-source": cat, "-c": f"{ra:.5f} {dec:+.5f}", "-c.rs": str(rad), "-out.max": "2", "-out": fld}, timeout=12)
                lns = [l for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
                if len(lns) >= 4 and not lns[0].startswith("<"):
                    val = float(pd.to_numeric(lns[3].strip(), errors="coerce"))
            except Exception:
                pass
            out[col] = round(val, 3) if np.isfinite(val) else np.nan
        return i, out

    with ThreadPoolExecutor(max_workers=10) as ex:
        for i, res in ex.map(lambda args: viz_one(*args), [(i, r["ra"], r["dec"]) for i, r in df.iterrows()]):
            for k, v in res.items():
                df.loc[i, k] = v

    df.to_csv(OUT_DIR / "masterson24_wtp_radio_crossmatch.csv", index=False)
    return df


def measure_vlass_4epoch_fast(name: str, ra: float, dec: float) -> dict[str, Any]:
    """Direct CADC SIAv2 + SODA 4-epoch VLASS 3 GHz nuclear peak photometry (2018–2025) + SE alpha if available."""
    out: dict[str, Any] = {"name": name, "ra": ra, "dec": dec, "epochs": {}, "alpha_se": {}}
    try:
        r = requests.get(CADC_SIA, params={"COLLECTION": "VLASS", "POS": f"CIRCLE {ra:.5f} {dec:.5f} 0.02"}, timeout=25)
        tbl = parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
    except Exception as exc:
        out["error"] = str(exc)
        return out

    # Prefer 'se' over 'ql' if both exist for an epoch, or record ql/se cleanly!
    # Sort so 'se' rows come first if distinguishable, else inspect datalink
    seen_ep: set[str] = set()
    for _, row in tbl.iterrows():
        oid = str(row["obs_id"])
        acc = str(row["access_url"])
        parts = oid.split(".")
        if len(parts) < 2:
            continue
        ep_tag = parts[0] + "." + parts[1]
        if ep_tag in seen_ep:
            continue
        try:
            rdl = requests.get(CADC_DL, params={"ID": acc}, timeout=18)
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
            rc = requests.get(CADC_SODA, params={"ID": f"nrao:VLASS/{fname}", "CIRCLE": f"{ra:.6f} {dec:.6f} 0.007"}, timeout=25)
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
            nuc = rr <= 3.2
            bkg = (rr >= 8.0) & (rr <= 20.0) & np.isfinite(d)
            bkg_med = float(np.median(d[bkg]))
            rms_mjy = 1.4826 * float(np.median(np.abs(d[bkg] - bkg_med))) * 1000.0
            d_sub = (d - bkg_med) * 1000.0
            peak_mjy = float(np.nanmax(d_sub[nuc]))
            snr = peak_mjy / max(rms_mjy, 1e-6)

            seen_ep.add(ep_tag)
            out["epochs"][ep_tag] = {
                "date": dob,
                "peak_mjy": round(peak_mjy, 3),
                "rms_mjy": round(rms_mjy, 3),
                "snr": round(snr, 1),
                "is_se": (".se." in fname),
            }

            # If Single-Epoch (.se.) and peak SNR >= 6, also pull tt1 for in-band 2-4 GHz alpha!
            if ".se." in fname and snr >= 6.0:
                m_tt1 = urls.str.contains(r"\.I\.iter\d+\.image\.pbcor\.tt1\.subim\.fits$", regex=True)
                if m_tt1.any():
                    f1 = urls[m_tt1].iloc[0].split("/")[-1]
                    rc1 = requests.get(CADC_SODA, params={"ID": f"nrao:VLASS/{f1}", "CIRCLE": f"{ra:.6f} {dec:.6f} 0.007"}, timeout=20)
                    if rc1.status_code == 200 and rc1.content[:6] == b"SIMPLE":
                        with fits.open(io.BytesIO(rc1.content), memmap=False) as h1:
                            d1 = np.squeeze(np.asarray(h1[0].data, dtype=float)) * 1000.0
                        pidx = int(np.nanargmax(np.where(nuc, d_sub, -1e9)))
                        py, px = divmod(pidx, d_sub.shape[1])
                        rms1 = 1.4826 * float(np.median(np.abs(d1[bkg] - np.median(d1[bkg]))))
                        pk0 = d_sub[py, px]
                        pk1 = d1[py, px]
                        out["alpha_se"][ep_tag] = {
                            "alpha": round(float(pk1 / pk0), 2),
                            "err": round(float(abs(rms1 / pk0)), 2),
                        }
        except Exception:
            continue
    return out


def main() -> None:
    print("=" * 88)
    print("CAMPAIGN 4D PILOT STAGE 2: 4-EPOCH VLASS + TIME-MATCHED ASKAP BROADBAND SPECTRAL CENSUS")
    print("=" * 88)

    # 1. Cross-match 10 Masterson+24 WTP TDEs in ASKAP+VLASS overlap
    print("\n[1] Cross-matching 10 Masterson+24 WTP Gold/Silver Dust-Obscured TDEs (-40 < Dec < +40)...")
    df_wtp = crossmatch_wtp_fast()
    print(df_wtp[["name", "z", "mjd_peak", "nvss_1p4", "first_int", "racs_low1_tot", "racs_low2_tot", "racs_mid1_tot", "racs_high1_tot", "vlass1_pk"]].to_string(index=False))

    # 2. Load Stage 1 Jiang+21 + Track 4B cross-match and select ALL genuine/candidate radio-transient targets
    df_j = pd.read_csv(OUT_DIR / "mirong_radio_crossmatch_stage1.csv")

    # Select priority sample for direct 4-epoch VLASS FITS photometry:
    #   (a) All clean resolution-proof Jiang+21/Track4B radio turn-ons & jumps (excluding obvious 330 mJy cluster lobe J132848)
    #   (b) All Masterson+24 WTP TDEs with ANY RACS or VLASS detection (plus all nearby z < 0.04 WTPs to catch delayed 2020-2025 turn-ons!)
    j_names = [
        "CGCG_009-041",
        "J010320.42+140149.8",
        "J120057.93+064823.1",
        "J215648.45+004110.6",
        "J140950.27+105740.2",
        "J100955.70+220949.3",
        "J020552.16+000411.8",
        "J154843.06+220812.6",   # VT J1548 (famous delayed radio MirONG benchmark!)
        "J112446.21+045525.4",
        "J134123.20+151650.4",
        "J151345.76+311125.0",
        "J120942.22+320258.8",
        "J142808.89-023124.8",
        "J112018.31+193345.8",
        "IC_1011",
    ]
    sub_j = df_j[df_j["name"].isin(j_names)][
        ["name", "host_type", "ra", "dec", "z", "nvss_1p4", "first_int", "racs_low1_tot", "racs_low2_tot", "racs_mid1_tot", "racs_high1_tot"]
    ].copy()
    sub_w = df_wtp[
        ["name", "host_type", "ra", "dec", "z", "nvss_1p4", "first_int", "racs_low1_tot", "racs_low2_tot", "racs_mid1_tot", "racs_high1_tot"]
    ].copy()
    # Avoid duplicating WTP16aatsnw = J165922.65+204947.4
    targets = pd.concat([sub_j, sub_w], ignore_index=True)

    print(f"\n[2] Measuring DIRECT 4-Epoch VLASS (1.1 -> 2.1 -> 3.1 -> 4.1, 2018–2025) FITS Cutouts on {len(targets)} Dust-Obscured TDEs / MirONGs...")
    vlass_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(measure_vlass_4epoch_fast, str(r["name"]), float(r["ra"]), float(r["dec"])): str(r["name"])
                for _, r in targets.iterrows()}
        for fut in as_completed(futs):
            res = fut.result()
            vlass_results[res["name"]] = res

    # Assemble master population table with time-matched spectral indices and variability metrics!
    rows = []
    for _, r in targets.iterrows():
        nm = str(r["name"])
        vr = vlass_results.get(nm, {"epochs": {}, "alpha_se": {}})
        eps = vr.get("epochs", {})

        def ep_val(tag):
            if tag not in eps:
                return np.nan, np.nan, np.nan
            e = eps[tag]
            return e["peak_mjy"], e["rms_mjy"], e["snr"]

        # Note VLASS epochs can be 1.1/1.2, 2.1/2.2, 3.1/3.2, 4.1
        def get_cycle(cyc: str):
            for k in sorted(eps.keys()):
                if k.startswith(f"VLASS{cyc}."):
                    return eps[k]
            return None

        e1, e2, e3, e4 = get_cycle("1"), get_cycle("2"), get_cycle("3"), get_cycle("4")
        v1 = e1["peak_mjy"] if e1 else np.nan
        v1e = e1["rms_mjy"] if e1 else np.nan
        v2 = e2["peak_mjy"] if e2 else np.nan
        v2e = e2["rms_mjy"] if e2 else np.nan
        v3 = e3["peak_mjy"] if e3 else np.nan
        v3e = e3["rms_mjy"] if e3 else np.nan
        v4 = e4["peak_mjy"] if e4 else np.nan
        v4e = e4["rms_mjy"] if e4 else np.nan

        # Check significant 3 GHz VLASS variability (max - min) / sqrt(e_max^2 + e_min^2)
        v_list = [(x, xe) for x, xe in [(v1, v1e), (v2, v2e), (v3, v3e), (v4, v4e)] if np.isfinite(x) and np.isfinite(xe)]
        if len(v_list) >= 2:
            vmax, emax = max(v_list, key=lambda t: t[0])
            vmin, emin = min(v_list, key=lambda t: t[0])
            v_var_sig = (vmax - vmin) / math.hypot(emax, emin)
            # Determine trend: RISE vs FADE vs PEAK_MID vs STEADY vs QUIET
            if vmax < 0.65:
                v_trend = "3GHz_QUIET"
            elif v_var_sig < 3.0:
                v_trend = "3GHz_STEADY"
            else:
                vals_seq = [x for x, _ in v_list]
                if vals_seq[0] == vmax and vals_seq[-1] < 0.75 * vmax:
                    v_trend = "3GHz_FADE"
                elif vals_seq[-1] == vmax and vals_seq[0] < 0.75 * vmax:
                    v_trend = "3GHz_DELAYED_RISE"
                else:
                    v_trend = "3GHz_RISE_AND_FALL"
        else:
            v_var_sig = np.nan
            v_trend = "INSUFF"

        # Quasi-simultaneous spectral indices!
        # 1) 2020-2021: RACS-mid1 (1.368 GHz) vs VLASS 2.x (3.00 GHz) — raw total/peak AND upper limit if VLASS2 < 3*rms
        rm = r["racs_mid1_tot"]
        rl2 = r["racs_low2_tot"]
        rl1 = r["racs_low1_tot"]
        rh = r["racs_high1_tot"]
        pre14 = r["first_int"] if np.isfinite(r["first_int"]) else r["nvss_1p4"]

        # Time-matched alpha(2020-21: 1.37 -> 3.00 GHz)
        alpha_2021 = np.nan
        alpha_2021_is_ul = False
        if np.isfinite(rm) and np.isfinite(v2):
            if v2 >= 3.0 * v2e:
                alpha_2021 = math.log(v2 / rm) / math.log(3.0 / 1.3675)
            else:
                alpha_2021 = math.log((3.0 * v2e) / rm) / math.log(3.0 / 1.3675)
                alpha_2021_is_ul = True

        # Time-matched alpha(2023-24: 0.944 -> 3.00 GHz)
        alpha_2024 = np.nan
        alpha_2024_is_ul = False
        v_late = v3 if np.isfinite(v3) else v4
        v_late_e = v3e if np.isfinite(v3) else v4e
        if np.isfinite(rl2) and np.isfinite(v_late):
            if v_late >= 3.0 * v_late_e:
                alpha_2024 = math.log(v_late / rl2) / math.log(3.0 / 0.9435)
            else:
                alpha_2024 = math.log((3.0 * v_late_e) / rl2) / math.log(3.0 / 0.9435)
                alpha_2024_is_ul = True

        # Host-subtracted transient alpha for confirmed variable/new-turnon objects (where pre14 is known or <1 mJy)
        pre_host = pre14 if np.isfinite(pre14) else 0.0
        alpha_trans_2021 = np.nan
        if np.isfinite(rm) and (rm - pre_host > 1.2) and np.isfinite(v2):
            host_3g = pre_host * (2.04 / 2.78) * ((3.0 / 1.40) ** (-0.75)) if pre_host > 0 else 0.0
            exc_3g = max(v2 - host_3g, 2.0 * v2e)
            alpha_trans_2021 = math.log(exc_3g / (rm - pre_host)) / math.log(3.0 / 1.3675)

        alpha_se_str = "; ".join(f"{k}:{v['alpha']:+.2f}±{v['err']:.2f}" for k, v in vr.get("alpha_se", {}).items())

        rows.append({
            "name": nm,
            "host_type": r["host_type"],
            "z": round(float(r["z"]), 4),
            "nvss_1p4": r["nvss_1p4"],
            "first_1p4": r["first_int"],
            "racs_low1": rl1,
            "racs_low2": rl2,
            "racs_mid1": rm,
            "racs_high1": rh,
            "VLASS1": v1,
            "VLASS2": v2,
            "VLASS3": v3,
            "VLASS4": v4,
            "vlass_var_sig": round(v_var_sig, 1) if np.isfinite(v_var_sig) else np.nan,
            "vlass_trend": v_trend,
            "alpha_2021": round(alpha_2021, 2) if np.isfinite(alpha_2021) else np.nan,
            "alpha_2021_ul": alpha_2021_is_ul,
            "alpha_2024": round(alpha_2024, 2) if np.isfinite(alpha_2024) else np.nan,
            "alpha_2024_ul": alpha_2024_is_ul,
            "alpha_trans_2021": round(alpha_trans_2021, 2) if np.isfinite(alpha_trans_2021) else np.nan,
            "vlass_se_alpha": alpha_se_str,
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "pilot_stage2_4epoch_vlass_askap_table.csv", index=False)
    (OUT_DIR / "pilot_stage2_vlass_raw.json").write_text(json.dumps(vlass_results, indent=2), encoding="utf-8")

    print("\n" + "=" * 105)
    print("STAGE 2 MASTER POPULATION TABLE: 4-EPOCH VLASS (3 GHz) + TIME-MATCHED ASKAP RACS (0.89–1.66 GHz)")
    print("=" * 105)
    show_c = ["name", "host_type", "z", "nvss_1p4", "first_1p4", "racs_low1", "racs_low2", "racs_mid1",
              "VLASS1", "VLASS2", "VLASS3", "VLASS4", "vlass_var_sig", "vlass_trend", "alpha_2021", "alpha_2024", "vlass_se_alpha"]
    print(df_out[show_c].to_string(index=False))

    # Print decisive Branch A vs Branch B summary!
    var_3g = df_out[df_out["vlass_var_sig"] >= 3.0]
    steep_2021 = df_out[df_out["alpha_2021"] <= -1.3]
    steep_2024 = df_out[df_out["alpha_2024"] <= -1.3]
    print("\n=== PILOT VERDICT DIAGNOSTICS ===")
    print(f"  Total targets with direct 4-epoch VLASS measured: {len(df_out)}")
    print(f"  Confirmed >=3-sigma 3 GHz VLASS variables:        {len(var_3g)} -> {var_3g['name'].tolist()}")
    print(f"  Objects with time-matched alpha(2021) <= -1.3:    {len(steep_2021)} -> {steep_2021['name'].tolist()}")
    print(f"  Objects with time-matched alpha(2024) <= -1.3:    {len(steep_2024)} -> {steep_2024['name'].tolist()}")

    # Generate quick-look Pilot Population Diagnostic Figure!
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=155, facecolor="#0e1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.18, color="#8b949e")

    fig.suptitle("CAMPAIGN 4D PILOT: MULTI-FREQUENCY RADIO OUTFLOW SPECTRUM OF DUST-OBSCURED TDEs / MirONGs",
                 color="#f0f4f8", fontsize=12.0, fontweight="bold", y=0.965)

    # Panel A: Time-matched 2020-21 spectral index alpha(1.37 -> 3.0 GHz) vs 2023-24 alpha(0.94 -> 3.0 GHz)
    m_both = df_out["alpha_2021"].notna() | df_out["alpha_2024"].notna()
    sub_p = df_out[m_both].copy()
    x_v = sub_p["alpha_2021"].fillna(sub_p["alpha_2024"])
    y_v = sub_p["alpha_2024"].fillna(sub_p["alpha_2021"])
    for _, rw in sub_p.iterrows():
        xv = rw["alpha_2021"] if np.isfinite(rw["alpha_2021"]) else rw["alpha_2024"]
        yv = rw["alpha_2024"] if np.isfinite(rw["alpha_2024"]) else rw["alpha_2021"]
        is_var = np.isfinite(rw["vlass_var_sig"]) and rw["vlass_var_sig"] >= 3.0
        col = "#ff7b72" if rw["name"] == "CGCG_009-041" else ("#ffa657" if is_var else ("#3fb950" if "WTP" in rw["host_type"] else "#58a6ff"))
        mk = "*" if rw["name"] == "CGCG_009-041" else ("D" if is_var else "o")
        sz = 240 if rw["name"] == "CGCG_009-041" else (85 if is_var else 55)
        ax1.scatter([xv], [yv], c=col, marker=mk, s=sz, edgecolors="#f0f4f8", lw=0.7, zorder=6)
        if is_var or xv < -1.2 or yv < -1.4:
            ax1.text(xv + 0.05, yv + 0.04, rw["name"][:11], color=col, fontsize=7.0, fontweight="bold" if is_var else "normal")
    ax1.axvline(-0.75, color="#8b949e", ls="--", lw=1.2, label="Canonical Fermi DSA p=2.5 (α = −0.75)")
    ax1.axhline(-0.75, color="#8b949e", ls="--", lw=1.2)
    ax1.axvline(-1.25, color="#d2a8ff", ls=":", lw=1.2, label="DSA + Continuous Cool (α = −1.25)")
    ax1.axhline(-1.25, color="#d2a8ff", ls=":", lw=1.2)
    ax1.axvspan(-3.5, -1.35, color="#ff7b72", alpha=0.07, label="Ultra-Steep / Thermal-Cutoff Zone (α < −1.35)")
    ax1.set_xlim(-3.2, 1.2)
    ax1.set_ylim(-3.2, 1.2)
    ax1.set_xlabel("Time-Matched α (2020–21: RACS-mid 1.37 → VLASS 2 3.0 GHz)")
    ax1.set_ylabel("Time-Matched α (2023–25: RACS-low2 0.94 → VLASS 3/4 3.0 GHz)")
    ax1.set_title("A. Time-Matched Population Radio Spectral Indices", fontsize=10.2, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.2, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Panel B: 4-Epoch VLASS 3 GHz Light Curves of ALL >=3-sigma Variable Dust-Obscured TDEs / MirONGs!
    ep_yrs = [2018.1, 2020.7, 2023.2, 2025.8]
    palette = ["#ff7b72", "#3fb950", "#ffa657", "#58a6ff", "#d2a8ff", "#ffdf5d", "#79c0ff", "#a5d6ff"]
    for idx_v, (_, rw) in enumerate(var_3g.sort_values("vlass_var_sig", ascending=False).head(8).iterrows()):
        ys = [rw["VLASS1"], rw["VLASS2"], rw["VLASS3"], rw["VLASS4"]]
        col = palette[idx_v % len(palette)]
        ax2.plot(ep_yrs, ys, marker="o", lw=2.0, ms=6.0, color=col,
                 label=f"{rw['name']} ({rw['host_type'][:6]}, {rw['vlass_var_sig']:.1f}σ, {rw['vlass_trend'].replace('3GHz_','')})")
    ax2.set_xlabel("VLASS Epoch (Approximate Year)")
    ax2.set_ylabel("3.0 GHz Nuclear Peak Flux (mJy/beam)")
    ax2.set_title("B. 4-Epoch Same-Beam VLASS 3 GHz Variables (2018–2025)", fontsize=10.2, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.2, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(PLOT_DIR / "fig1_pilot_mirong_radio_population.png", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved Stage 2 table & figure to {OUT_DIR}")


if __name__ == "__main__":
    main()
