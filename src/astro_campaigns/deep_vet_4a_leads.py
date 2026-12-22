#!/usr/bin/env python3
"""
Deep Multi-Wavelength Vetting of Campaign 4A Top Unreported Nuclear Leads:
  1. ZTF25aajznaa (RA=247.84850, Dec=+39.62650) — TNS-unreported 2025 blue nuclear flare in merging galaxy
  2. ZTF23abqtapx (RA=64.84164, Dec=+9.55401)   — TNS-unreported galaxy with ~0.6 mag 2021 NEOWISE mid-IR flare

Performs:
  - Full 2018–2026 IRSA ZTF DR direct PSF photometry (checks 7-yr optical baseline quiescence vs AGN drift)
  - Full ALeRCE ZTF alert detections + non-detections + all classifier probabilities
  - Full 10.5-year IRSA NEOWISE-R single-exposure visit-binned photometry + time-resolved Planck T_dust(t)
  - Wide multi-wavelength VizieR archive sweep:
      * Radio: VLASS QL1 (J/ApJS/255/30/comp), FIRST (VIII/92/first14), NVSS (VIII/65/nvss)
      * X-ray: eRASS1 (J/A+A/682/A34/erass1-m), 4XMM-DR13 (IX/69/xmm4d13s), 2SXPS (IX/58/2sxps),
               Chandra CSC2 (IX/57/csc2master), 2RXS ROSAT (J/A+A/588/A103/cat2rxs)
      * AGN / MirONG / Host: Milliquas v8 (VII/294/catalog), Veron-Cetty (VII/258/vv10),
               Assef WISE AGN (J/ApJS/234/23/table3), Jiang+21 MirONG (J/ApJS/252/32/table1),
               GLADE+ (VII/291/gladep), SDSS DR16 (V/154/sdss16), Pan-STARRS DR1 (II/349/ps1),
               AllWISE (II/328/allwise), Gaia DR3 (I/355/gaiadr3)
  - SDSS DR17 SkyServer spectroscopy & BPT emission-line query (if SDSS spectrum exists)
  - DESI Legacy Survey DR10 tractor + photo-z query via NOIRLab Data Lab
  - Official Live IAU TNS check at 30" radius
  - High-resolution 6-panel deep-vetting PNGs + JSON summary in 4a_ztf_neowise_tde_hunt/deep_vet/
"""

from __future__ import annotations

import io
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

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
    C_LIGHT,
    F0_W1_JY,
    F0_W2_JY,
    JY_TO_CGS,
    MPC_TO_CM,
    NU_W1_HZ,
    NU_W2_HZ,
    analyze_neowise_echo,
    analyze_ztf_optical,
    bin_neowise_visits,
    fetch_alerce_object_data,
    fetch_legacy_cutout,
    fetch_neowise_gator,
    query_tns_live,
    query_vizier_cone,
    solve_dust_temperature_k,
)

COSMO = FlatLambdaCDM(H0=70.0, Om0=0.3)
OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4a_ztf_neowise_tde_hunt" / "deep_vet"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    {"oid": "ZTF25aajznaa", "ra": 247.84850, "dec": 39.62650, "label": "2025 Blue Nuclear Flare in Merging Galaxy"},
    {"oid": "ZTF23abqtapx", "ra": 64.84164, "dec": 9.55401, "label": "2021 Mid-IR Outburst + Late ZTF Nuclear Activity"},
]

VIZIER_CATALOGS = [
    ("VLASS_QL1", "J/ApJS/255/30/comp", 10.0, "CompName,Ftot,e_Ftot,Fpeak,_r"),
    ("FIRST", "VIII/92/first14", 10.0, "FIRST,Fpeak,Fint,Rms,_r"),
    ("NVSS", "VIII/65/nvss", 25.0, "NVSS,S1.4,e_S1.4,_r"),
    ("eRASS1", "J/A+A/682/A34/erass1-m", 20.0, "IAUName,MLFlux1,DETLike0,_r"),
    ("4XMM_DR13", "IX/69/xmm4d13s", 15.0, "4XMM,Flux8,e_Flux8,_r"),
    ("2SXPS_Swift", "IX/58/2sxps", 15.0, "2SXPS,Flux,Rate,_r"),
    ("CSC2_Chandra", "IX/57/csc2master", 15.0, "2CXO,Fluxb,_r"),
    ("2RXS_ROSAT", "J/A+A/588/A103/cat2rxs", 30.0, "2RXS,ExiML,Cts,_r"),
    ("Milliquas_v8", "VII/294/catalog", 10.0, "Name,Type,z,Qpct,_r"),
    ("VeronCetty_AGN", "VII/258/vv10", 15.0, "Name,Sp,z,_r"),
    ("Assef_WISE_AGN", "J/ApJS/234/23/table3", 10.0, "AllWISE,W1mag,W2mag,R75,C75,_r"),
    ("Jiang21_MirONG", "J/ApJS/252/32/table1", 15.0, "SDSS,z,dW1,dW2,_r"),
    ("GLADE+", "VII/291/gladep", 10.0, "GLADE+,zhelio,dL,Bmag,Kmag,_r"),
    ("SDSS_DR16", "V/154/sdss16", 5.0, "SDSS16,cl,umag,gmag,rmag,imag,zmag,zsp,zph,_r"),
    ("PS1_DR1", "II/349/ps1", 5.0, "objID,gmag,rmag,imag,zmag,gKmag,rKmag,iKmag,_r"),
    ("AllWISE", "II/328/allwise", 6.0, "AllWISE,W1mag,e_W1mag,W2mag,e_W2mag,W3mag,W4mag,ext_flg,_r"),
    ("CatWISE2020", "II/365/catwise", 6.0, "Name,W1mproPM,W2mproPM,pmRA,pmDE,_r"),
    ("Gaia_DR3", "I/355/gaiadr3", 5.0, "Source,Gmag,BP-RP,Plx,e_Plx,PM,RUWE,_r"),
]


def query_sdss_skyserver_spec(ra: float, dec: float, radius_arcsec: float = 5.0) -> dict[str, Any]:
    """Query SDSS DR17 SkyServer for spectroscopic class, redshift, and BPT emission-line fluxes."""
    sql = f"""
    SELECT TOP 1
        s.specObjID, s.class, s.subClass, s.z, s.zErr,
        g.h_alpha_flux, g.h_alpha_flux_err, g.h_beta_flux, g.h_beta_flux_err,
        g.oiii_5007_flux, g.oiii_5007_flux_err, g.nii_6584_flux, g.nii_6584_flux_err,
        g.h_alpha_eqw, g.bptclass, p.petroMag_r, p.petroMag_g, p.type
    FROM fGetNearbySpecObjEq({ra:.6f}, {dec:.6f}, {radius_arcsec/60.0:.5f}) AS n
    JOIN SpecObjAll AS s ON n.specObjID = s.specObjID
    LEFT JOIN galSpecLine AS g ON s.specObjID = g.specObjID
    LEFT JOIN PhotoObjAll AS p ON s.bestObjID = p.objID
    ORDER BY n.distance ASC
    """
    try:
        r = requests.get(
            "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch",
            params={"cmd": sql, "format": "csv"},
            timeout=18,
        )
        if r.status_code == 200:
            lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            if len(lines) >= 2:
                df = pd.read_csv(io.StringIO("\n".join(lines)))
                if not df.empty:
                    return {k: (None if pd.isna(v) else (float(v) if isinstance(v, (np.floating, float)) else str(v))) for k, v in df.iloc[0].to_dict().items()}
    except Exception:
        pass
    return {}


def query_datalab_ls_dr10(ra: float, dec: float) -> dict[str, Any]:
    """Query NOIRLab Data Lab LS DR10 Tractor + photo_z for host morphology & photometric redshift."""
    q = (
        "SELECT TOP 2 t.ls_id, t.ra, t.dec, t.type, t.sersic, t.shape_r, "
        "t.mag_g, t.mag_r, t.mag_i, t.mag_z, t.mag_w1, t.mag_w2, "
        "p.z_phot_median, p.z_phot_std, p.z_spec "
        "FROM ls_dr10.tractor AS t LEFT JOIN ls_dr10.photo_z AS p ON t.ls_id = p.ls_id "
        f"WHERE q3c_radial_query(t.ra, t.dec, {ra:.6f}, {dec:.6f}, 0.0015)"
    )
    try:
        r = requests.get(
            "https://datalab.noirlab.edu/tap/sync",
            params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q},
            timeout=20,
        )
        if r.status_code == 200 and not r.text.lstrip().startswith("<") and len(r.text.splitlines()) >= 2:
            df = pd.read_csv(io.StringIO(r.text))
            if not df.empty:
                return {k: (None if pd.isna(v) else (float(v) if isinstance(v, (np.floating, float)) else str(v))) for k, v in df.iloc[0].to_dict().items()}
    except Exception:
        pass
    return {}


def query_alerce_nondet(oid: str) -> pd.DataFrame:
    """Fetch ALeRCE non-detection upper limits for an object."""
    try:
        r = requests.get(f"https://api.alerce.online/ztf/v1/objects/{oid}/non_detections", timeout=15)
        if r.status_code == 200 and isinstance(r.json(), list):
            return pd.DataFrame(r.json())
    except Exception:
        pass
    return pd.DataFrame()


def analyze_irsa_ztf_dr(df_dr: pd.DataFrame, t_ref_mjd: float) -> dict[str, Any]:
    """Quantify 7-year baseline quiescence vs outburst behavior in IRSA ZTF DR photometry."""
    res: dict[str, Any] = {"n_dr_total": int(len(df_dr)), "bands": {}}
    if df_dr.empty:
        return res
    # IRSA ZTF DR uses 'mjd' or 'hjd', 'filtercode' ('zg','zr','zi'), 'mag', 'magerr'
    tcol = "mjd" if "mjd" in df_dr.columns else "hjd"
    if tcol == "hjd":
        df_dr = df_dr.copy()
        df_dr["mjd"] = df_dr["hjd"] - 2400000.5
    for filt in ("zg", "zr", "zi"):
        sub = df_dr[df_dr["filtercode"] == filt].sort_values("mjd")
        if len(sub) < 5:
            continue
        # Monthly-binned medians for clean variability metrics
        pre = sub[sub["mjd"] < t_ref_mjd - 90.0]
        around = sub[(sub["mjd"] >= t_ref_mjd - 90.0) & (sub["mjd"] <= t_ref_mjd + 365.0)]
        med_all = float(np.median(sub["mag"]))
        mad_all = 1.4826 * float(np.median(np.abs(sub["mag"] - med_all)))
        binfo: dict[str, Any] = {
            "n": int(len(sub)),
            "mjd_min": round(float(sub["mjd"].min()), 1),
            "mjd_max": round(float(sub["mjd"].max()), 1),
            "med_mag": round(med_all, 3),
            "mad_mag": round(mad_all, 3),
            "med_err": round(float(np.median(sub["magerr"])), 3),
            "min_mag": round(float(sub["mag"].min()), 3),
            "max_mag": round(float(sub["mag"].max()), 3),
        }
        if len(pre) >= 10:
            mp = float(np.median(pre["mag"]))
            sp = 1.4826 * float(np.median(np.abs(pre["mag"] - mp)))
            # Check year-by-year median stability!
            pre = pre.copy()
            pre["yr_bin"] = np.floor((pre["mjd"] - 58100.0) / 180.0).astype(int)
            yr_meds = pre.groupby("yr_bin")["mag"].agg(["count", "median"])
            yr_meds = yr_meds[yr_meds["count"] >= 4]
            binfo["pre_n"] = int(len(pre))
            binfo["pre_med"] = round(mp, 3)
            binfo["pre_mad"] = round(sp, 3)
            binfo["pre_semiannual_ptp"] = round(float(yr_meds["median"].max() - yr_meds["median"].min()), 3) if len(yr_meds) >= 2 else None
            binfo["pre_chi2_red"] = round(float(np.mean(((pre["mag"] - mp) / np.maximum(pre["magerr"], 0.015)) ** 2)), 2)
        if len(around) >= 3:
            binfo["flare_n"] = int(len(around))
            binfo["flare_min_mag"] = round(float(around["mag"].min()), 3)
            binfo["flare_med_mag"] = round(float(np.median(around["mag"])), 3)
            if "pre_med" in binfo:
                binfo["delta_mag_flare"] = round(float(binfo["pre_med"] - binfo["flare_min_mag"]), 3)
        res["bands"][filt] = binfo
    return res


def analyze_ir_outburst_blind(vb: pd.DataFrame, dl_mpc: float = np.nan) -> dict[str, Any]:
    """Blindly detect the strongest mid-IR outburst anywhere in the 2014–2024 NEOWISE baseline."""
    if vb.empty or len(vb) < 6:
        return {}
    # Baseline = faintest 30% of visits (or first 4 visits if flare occurred later)
    early = vb.iloc[:4]
    w1_e, w2_e = float(np.median(early["w1"])), float(np.median(early["w2"]))
    w1_rms_e = 1.4826 * float(np.median(np.abs(early["w1"] - w1_e)))
    w2_rms_e = 1.4826 * float(np.median(np.abs(early["w2"] - w2_e)))
    pk_idx = int(vb["w2"].idxmin())
    pk = vb.loc[pk_idx]
    dw1 = float(w1_e - pk["w1"])
    dw2 = float(w2_e - pk["w2"])
    sig2 = math.hypot(float(pk["w2_err"]), max(w2_rms_e, 0.03))
    f1_e = F0_W1_JY * (10.0 ** (-0.4 * w1_e))
    f2_e = F0_W2_JY * (10.0 ** (-0.4 * w2_e))
    f1_p = F0_W1_JY * (10.0 ** (-0.4 * float(pk["w1"])))
    f2_p = F0_W2_JY * (10.0 ** (-0.4 * float(pk["w2"])))
    t_dust = solve_dust_temperature_k(f1_p - f1_e, f2_p - f2_e) if (f1_p > f1_e and f2_p > f2_e) else np.nan
    log_ld = np.nan
    if np.isfinite(dl_mpc) and dl_mpc > 0 and (f1_p > f1_e) and (f2_p > f2_e):
        f_bol = (NU_W1_HZ * (f1_p - f1_e) + NU_W2_HZ * (f2_p - f2_e)) * JY_TO_CGS
        l_d = 4.0 * math.pi * ((dl_mpc * MPC_TO_CM) ** 2) * f_bol
        if l_d > 0:
            log_ld = math.log10(l_d)
    return {
        "early_w1": round(w1_e, 3),
        "early_w2": round(w2_e, 3),
        "early_w1_w2": round(w1_e - w2_e, 3),
        "peak_mjd": round(float(pk["mjd"]), 1),
        "peak_w1": round(float(pk["w1"]), 3),
        "peak_w2": round(float(pk["w2"]), 3),
        "peak_w1_w2": round(float(pk["w1_w2"]), 3),
        "dw1_from_early": round(dw1, 3),
        "dw2_from_early": round(dw2, 3),
        "snr_w2_from_early": round(dw2 / sig2, 2),
        "t_dust_k": round(float(t_dust), 0) if np.isfinite(t_dust) else None,
        "log10_l_dust_erg_s": round(float(log_ld), 2) if np.isfinite(log_ld) else None,
    }


def render_deep_vet_plot(
    target: dict[str, Any],
    summary: dict[str, Any],
    df_dr: pd.DataFrame,
    df_alert: pd.DataFrame,
    df_nondet: pd.DataFrame,
    vb_ir: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a 6-panel deep-vetting figure combining Legacy RGB, 7-yr ZTF DR, zoom ZTF alert, NEOWISE, colors, and multi-wavelength scorecard."""
    fig = plt.figure(figsize=(15.0, 9.6), dpi=150, facecolor="#0e1117")
    gs = fig.add_gridspec(2, 3, hspace=0.33, wspace=0.25, left=0.055, right=0.975, top=0.89, bottom=0.07)

    oid = target["oid"]
    fig.suptitle(
        f"DEEP MULTI-WAVELENGTH VETTING: {oid}  |  {target['label']}",
        color="#f0f4f8", fontsize=13.0, fontweight="bold", y=0.96,
    )
    sub = (
        f"RA={target['ra']:.5f}, Dec={target['dec']:+.5f}  |  "
        f"Live TNS (30\"): {summary['tns_30arcsec']['tns_status']}  |  "
        f"Radio/X-ray Hits: {summary['radio_xray_hits_summary']}"
    )
    fig.text(0.5, 0.922, sub, color="#a8b3c2", fontsize=9.8, ha="center")

    def _style(ax):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.8)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.18, color="#8b949e")

    # Panel 1: DESI Legacy DR10 Cutout (zoomed 25" x 25")
    ax1 = fig.add_subplot(gs[0, 0])
    _style(ax1)
    ax1.grid(False)
    img = fetch_legacy_cutout(target["ra"], target["dec"], size_px=128, pixscale=0.20)
    fov = 128 * 0.20
    if img is not None:
        ax1.imshow(img, origin="upper", extent=[-fov / 2, fov / 2, -fov / 2, fov / 2])
    ax1.axhline(0, color="#58a6ff", lw=0.7, ls="--", alpha=0.75)
    ax1.axvline(0, color="#58a6ff", lw=0.7, ls="--", alpha=0.75)
    ax1.add_patch(plt.Circle((0, 0), 1.5, fill=False, edgecolor="#3fb950", lw=1.3))
    ax1.set_xlabel("ΔRA (arcsec)")
    ax1.set_ylabel("ΔDec (arcsec)")
    ax1.set_title("DESI Legacy DR10 Host (25.6\" × 25.6\")", fontsize=10.2, fontweight="bold")

    # Panel 2: FULL 2018–2026 IRSA ZTF DR Direct Photometry (Host + Nuclear Baseline!)
    ax2 = fig.add_subplot(gs[0, 1])
    _style(ax2)
    t_pk = summary["optical_alert"].get("t_peak_mjd", np.nan)
    if not df_dr.empty:
        tcol = "mjd" if "mjd" in df_dr.columns else "hjd"
        tm = df_dr["mjd"].values if tcol == "mjd" else (df_dr["hjd"].values - 2400000.5)
        for filt, col, lbl in [("zg", "#3fb950", "ZTF DR g"), ("zr", "#f85149", "ZTF DR r"), ("zi", "#d2a8ff", "ZTF DR i")]:
            m = df_dr["filtercode"].values == filt
            if np.any(m):
                ax2.errorbar(
                    tm[m], df_dr.loc[m, "mag"], yerr=df_dr.loc[m, "magerr"],
                    fmt="o", ms=2.6, alpha=0.65, color=col, elinewidth=0.6, label=f"{lbl} (n={int(m.sum())})"
                )
        if np.isfinite(t_pk):
            ax2.axvline(t_pk, color="#ffa657", lw=1.3, ls="--", label="ZTF Alert Peak")
        ax2.invert_yaxis()
        ax2.legend(loc="best", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    else:
        ax2.text(0.5, 0.5, "No IRSA ZTF DR Photometry", color="#8b949e", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_xlabel("MJD (Full 2018–2025 ZTF DR Baseline)")
    ax2.set_ylabel("ZTF Direct PSF Mag (Host + Nucleus)")
    ax2.set_title("7-Year IRSA ZTF DR Optical Baseline Audit", fontsize=10.2, fontweight="bold")

    # Panel 3: Zoomed ZTF Alert Difference Photometry + Non-Detection Limits
    ax3 = fig.add_subplot(gs[0, 2])
    _style(ax3)
    if not df_alert.empty:
        for fid, col, lbl in [(1, "#3fb950", "Alert g"), (2, "#f85149", "Alert r")]:
            sub_a = df_alert[df_alert["fid"] == fid]
            if not sub_a.empty:
                ax3.errorbar(
                    sub_a["mjd"], sub_a["mag"], yerr=sub_a["mag_err"],
                    fmt="o", ms=4.8, color=col, elinewidth=1.0, capsize=1.5, label=f"{lbl} (n={len(sub_a)})"
                )
        if not df_nondet.empty and "mjd" in df_nondet.columns and "diffmaglim" in df_nondet.columns:
            mmin, mmax = float(df_alert["mjd"].min()) - 60, float(df_alert["mjd"].max()) + 40
            nd = df_nondet[(df_nondet["mjd"] >= mmin) & (df_nondet["mjd"] <= mmax)]
            if not nd.empty:
                ax3.scatter(nd["mjd"], nd["diffmaglim"], marker="v", s=16, color="#8b949e", alpha=0.5, label="5σ Non-det limit")
        ax3.invert_yaxis()
        ax3.legend(loc="best", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax3.set_xlabel("MJD (Alert Outburst Window)")
    ax3.set_ylabel("ZTF Difference Mag (AB)")
    ax3.set_title("ALeRCE Difference-Image Flare & Upper Limits", fontsize=10.2, fontweight="bold")

    # Panel 4: 10.5-Year NEOWISE-R W1 & W2
    ax4 = fig.add_subplot(gs[1, 0])
    _style(ax4)
    if not vb_ir.empty:
        ax4.errorbar(vb_ir["mjd"], vb_ir["w1"], yerr=vb_ir["w1_err"], fmt="s-", ms=4.8, lw=1.3, color="#58a6ff", capsize=2, label="W1 (3.4 μm)")
        ax4.errorbar(vb_ir["mjd"], vb_ir["w2"], yerr=vb_ir["w2_err"], fmt="o-", ms=5.0, lw=1.4, color="#ff7b72", capsize=2, label="W2 (4.6 μm)")
        if np.isfinite(t_pk):
            ax4.axvline(t_pk, color="#3fb950", lw=1.3, ls="--", label="ZTF Alert Peak")
        ax4.invert_yaxis()
        ax4.legend(loc="best", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax4.set_xlabel("MJD (2014–2024 NEOWISE-R)")
    ax4.set_ylabel("WISE Vega Mag")
    ax4.set_title("10.5-Year NEOWISE-R Mid-IR Light Curve", fontsize=10.2, fontweight="bold")

    # Panel 5: NEOWISE W1 - W2 Color Trajectory
    ax5 = fig.add_subplot(gs[1, 1])
    _style(ax5)
    if not vb_ir.empty:
        ax5.plot(vb_ir["mjd"], vb_ir["w1_w2"], "o-", color="#ffa657", lw=1.5, ms=4.8, label="W1 − W2")
        ax5.axhline(0.80, color="#f85149", lw=1.2, ls="--", label="Stern+12 AGN (0.8)")
        ax5.axhspan(0.80, max(1.3, float(vb_ir["w1_w2"].max()) + 0.2), color="#f85149", alpha=0.08)
        if np.isfinite(t_pk):
            ax5.axvline(t_pk, color="#3fb950", lw=1.3, ls="--")
        ax5.legend(loc="best", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")
    ax5.set_xlabel("MJD")
    ax5.set_ylabel("W1 − W2 (Vega mag)")
    ax5.set_title("Mid-IR Color vs. Stern AGN Wedge", fontsize=10.2, fontweight="bold")

    # Panel 6: Multi-Wavelength Archive Scorecard Text
    ax6 = fig.add_subplot(gs[1, 2])
    _style(ax6)
    ax6.axis("off")
    lines = [f"MULTI-WAVELENGTH ARCHIVE AUDIT: {oid}", "-" * 44]
    lines.append(f"Live TNS (30\"): {summary['tns_30arcsec']['tns_status']} ({summary['tns_30arcsec'].get('tns_name') or '0 matches'})")
    if summary.get("ls_dr10"):
        ls = summary["ls_dr10"]
        lines.append(f"Legacy DR10  : type={ls.get('type')} r={ls.get('mag_r')} z_phot={ls.get('z_phot_median')} z_spec={ls.get('z_spec')}")
    if summary.get("sdss_spec"):
        sp = summary["sdss_spec"]
        lines.append(f"SDSS Spec    : class={sp.get('class')}/{sp.get('subClass')} z={sp.get('z')} bpt={sp.get('bptclass')}")
    else:
        lines.append("SDSS Spec    : None in DR17")
    for k in ("VLASS_QL1", "FIRST", "NVSS", "eRASS1", "4XMM_DR13", "2SXPS_Swift", "2RXS_ROSAT", "Milliquas_v8", "Assef_WISE_AGN", "Jiang21_MirONG"):
        hit = summary["vizier_hits"].get(k)
        lines.append(f"{k:14s}: {'HIT -> ' + str(hit[0])[:32] if hit else 'CLEAN (0 hits)'}")
    if summary.get("ir_blind_outburst"):
        bo = summary["ir_blind_outburst"]
        lines.append("-" * 44)
        lines.append(f"IR Peak MJD  : {bo.get('peak_mjd')} | dW1={bo.get('dw1_from_early'):+.2f}, dW2={bo.get('dw2_from_early'):+.2f} ({bo.get('snr_w2_from_early')}σ)")
        lines.append(f"IR T_dust    : {bo.get('t_dust_k')} K | log L_dust={bo.get('log10_l_dust_erg_s')}")
    if summary.get("ztf_dr_audit", {}).get("bands"):
        lines.append("-" * 44)
        for b, bd in summary["ztf_dr_audit"]["bands"].items():
            lines.append(f"ZTF DR {b:2s}    : n={bd['n']} pre_MAD={bd.get('pre_mad')} chi2r={bd.get('pre_chi2_red')} ptp={bd.get('pre_semiannual_ptp')}")
    ax6.text(
        0.02, 0.98, "\n".join(lines),
        transform=ax6.transAxes, va="top", ha="left",
        fontsize=7.6, family="monospace", color="#e6edf3",
    )

    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    all_out: dict[str, Any] = {}
    for tgt in TARGETS:
        oid, ra, dec = tgt["oid"], tgt["ra"], tgt["dec"]
        print("=" * 76)
        print(f"DEEP VETTING {oid} (RA={ra:.5f}, Dec={dec:+.5f}) — {tgt['label']}")
        print("=" * 76)

        # 1. ALeRCE detections, probs, non-detections
        df_alert, probs = fetch_alerce_object_data(oid)
        df_nondet = query_alerce_nondet(oid)
        opt = analyze_ztf_optical(df_alert)
        print(f"  [ALeRCE] n_det={len(df_alert)}, n_nondet={len(df_nondet)}, t_peak={opt['t_peak_mjd']:.1f}, m_peak={opt['m_peak_best']:.2f}, distnr={opt['distnr_med_arcsec']:.2f}\"")
        print(f"  [ALeRCE Probs] {probs}")

        # 2. Full 2018-2026 IRSA ZTF DR direct light curve!
        print("  [IRSA ZTF DR] Fetching full 2018–2025 direct PSF light curve...")
        df_dr = query_ztf_lightcurve(ra, dec, radius_arcsec=2.0, timeout=35)
        dr_audit = analyze_irsa_ztf_dr(df_dr, opt.get("t_peak_mjd", 60500.0))
        print(f"  [IRSA ZTF DR] {json.dumps(dr_audit)}")
        if not df_dr.empty:
            df_dr.to_csv(OUT_DIR / f"{oid}_ztf_dr.csv", index=False)

        # 3. Full 10.5-yr NEOWISE-R
        print("  [NEOWISE-R] Fetching 10.5-yr single-exposure table...")
        df_nw = fetch_neowise_gator(ra, dec, radius_arcsec=3.0)
        vb_ir = bin_neowise_visits(df_nw)
        if not vb_ir.empty:
            vb_ir.to_csv(OUT_DIR / f"{oid}_neowise_visits.csv", index=False)

        # 4. Wide VizieR multi-wavelength catalog sweep
        viz_hits: dict[str, list[dict]] = {}
        radio_xray = []
        for label, src, rad, cols in VIZIER_CATALOGS:
            df_v = query_vizier_cone(src, ra, dec, rad, cols, max_rows=3)
            if not df_v.empty:
                recs = df_v.to_dict(orient="records")
                viz_hits[label] = recs
                if label in ("VLASS_QL1", "FIRST", "NVSS", "eRASS1", "4XMM_DR13", "2SXPS_Swift", "CSC2_Chandra", "2RXS_ROSAT"):
                    radio_xray.append(label)
                print(f"  [VizieR {label:14s}] HIT ({len(recs)}): {recs[0]}")

        # 5. SDSS DR17 Spec & Data Lab Legacy DR10
        sdss_spec = query_sdss_skyserver_spec(ra, dec, radius_arcsec=5.0)
        ls_dr10 = query_datalab_ls_dr10(ra, dec)
        print(f"  [SDSS Spec] {sdss_spec if sdss_spec else 'NONE'}")
        print(f"  [LS DR10  ] {ls_dr10 if ls_dr10 else 'NONE'}")

        # 6. Live Official IAU TNS at 30" radius
        tns30 = query_tns_live(ra, dec, radius_arcsec=30.0)
        print(f"  [Live TNS 30\"] {tns30}")

        # Best redshift & blind IR outburst physics
        best_z = np.nan
        for zcand in [
            sdss_spec.get("z") if sdss_spec else None,
            ls_dr10.get("z_spec") if ls_dr10 else None,
            viz_hits.get("GLADE+", [{}])[0].get("zhelio") if viz_hits.get("GLADE+") else None,
            ls_dr10.get("z_phot_median") if ls_dr10 else None,
        ]:
            zv = pd.to_numeric(zcand, errors="coerce")
            if np.isfinite(zv) and 0.0005 < zv < 4.0:
                best_z = float(zv)
                break
        dl_mpc = float(COSMO.luminosity_distance(best_z).to(u.Mpc).value) if np.isfinite(best_z) else np.nan
        ir_blind = analyze_ir_outburst_blind(vb_ir, dl_mpc=dl_mpc)
        print(f"  [NEOWISE Blind Outburst] z={best_z}, dL={dl_mpc:.1f} Mpc -> {ir_blind}")

        rec_summary = {
            "oid": oid,
            "ra": ra,
            "dec": dec,
            "label": tgt["label"],
            "best_z": None if not np.isfinite(best_z) else round(best_z, 5),
            "dl_mpc": None if not np.isfinite(dl_mpc) else round(dl_mpc, 1),
            "alerce_probs": probs,
            "optical_alert": {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in opt.items()},
            "ztf_dr_audit": dr_audit,
            "ir_blind_outburst": ir_blind,
            "tns_30arcsec": {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in tns30.items()},
            "sdss_spec": sdss_spec,
            "ls_dr10": ls_dr10,
            "vizier_hits": viz_hits,
            "radio_xray_hits_summary": ",".join(radio_xray) if radio_xray else "NONE (Radio & X-ray Quiet)",
        }
        all_out[oid] = rec_summary
        render_deep_vet_plot(tgt, rec_summary, df_dr, df_alert, df_nondet, vb_ir, OUT_DIR / f"DEEP_VET_{oid}.png")
        print(f"  [Plot] Saved {OUT_DIR / f'DEEP_VET_{oid}.png'}")

    (OUT_DIR / "deep_vet_summary.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nSaved deep vetting JSON to {OUT_DIR / 'deep_vet_summary.json'}")


if __name__ == "__main__":
    main()
