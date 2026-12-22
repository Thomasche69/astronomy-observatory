#!/usr/bin/env python3
"""
Build Publication-Ready Canonical Data, Machine-Readable Catalog, and Unified Figures
for Track 4 (Campaigns 4A & 4B: Extragalactic Transients & Dust-Obscured TDE/MirONG Hunt).

Outputs everything cleanly into:
  campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/
    - canonical_manuscript_data.json
    - catalog_5_mirong_discoveries.csv
    - figures/fig1_survey_discovery_space.png
    - figures/fig2_cgcg009_multiband_evolution.png
    - figures/fig3_cgcg009_pixel_vlass_stamps.png
    - figures/fig4_cgcg009_spec_bpt.png
    - figures/fig5_sdss_j112306_multiband.png
    - figures/fig6_sdss_j112306_pixel_diff.png
    - figures/fig7_sdss_j112306_spectrum.png
    - figures/fig8_ztf25aajznaa_companion.png
"""

from __future__ import annotations

import io
import json
import math
import shutil
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from scipy.stats import poisson

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR, TARGETS_DIR
from astro_campaigns.campaign_4a_ztf_neowise_tde_hunt import fetch_legacy_cutout

C4A_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4a_ztf_neowise_tde_hunt"
C4B_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4b_neowise_mirong_tde_hunt"
SUB_DIR = C4B_DIR / "submission_package"
FIG_DIR = SUB_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CGCG_VAL_DIR = TARGETS_DIR / "CGCG_009-041_IRAS10243" / "validation"
SDSS_VAL_DIR = TARGETS_DIR / "SDSS_J112306_020254" / "validation"

DARK_BG = "#0D1117"
PANEL_BG = "#131922"
GRID_C = "#263040"
TEXT_C = "#E6EDF3"
MUTED_C = "#8B949E"


def apply_dark_style(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(color=GRID_C, linestyle="-", linewidth=0.6, alpha=0.75)
    ax.tick_params(colors=TEXT_C, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#30363D")
        sp.set_linewidth(0.8)
    ax.xaxis.label.set_color(TEXT_C)
    ax.yaxis.label.set_color(TEXT_C)
    ax.title.set_color(TEXT_C)


def fetch_ztf_dr_csv(ra: float, dec: float, radius_deg: float = 0.0007) -> pd.DataFrame:
    """Fetch IRSA ZTF DR direct PSF light curve."""
    r = requests.get(
        "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves",
        params={"POS": f"CIRCLE {ra:.6f} {dec:.6f} {radius_deg}", "BAD_CATFLAGS_MASK": 32768, "FORMAT": "CSV"},
        timeout=40,
    )
    if r.ok and len(r.text) > 100 and "mjd" in r.text.splitlines()[0].lower():
        df = pd.read_csv(io.StringIO(r.text))
        df = df[np.isfinite(df["mjd"]) & np.isfinite(df["mag"]) & (df["magerr"] < 0.5)].copy()
        return df
    return pd.DataFrame()


def summarize_ztf_seasons(df: pd.DataFrame, season_bins: list[tuple[str, float, float]]) -> list[dict[str, Any]]:
    out = []
    for label, m0, m1 in season_bins:
        sub = df[(df["mjd"] >= m0) & (df["mjd"] <= m1)]
        g = sub[sub["filtercode"] == "zg"]
        r = sub[sub["filtercode"] == "zr"]
        out.append({
            "season": label,
            "mjd_min": round(float(sub["mjd"].min()), 1) if len(sub) else None,
            "mjd_max": round(float(sub["mjd"].max()), 1) if len(sub) else None,
            "n_g": int(len(g)),
            "med_g": round(float(g["mag"].median()), 3) if len(g) else None,
            "mad_g": round(float(1.4826 * np.median(np.abs(g["mag"] - g["mag"].median()))), 3) if len(g) > 2 else None,
            "n_r": int(len(r)),
            "med_r": round(float(r["mag"].median()), 3) if len(r) else None,
            "mad_r": round(float(1.4826 * np.median(np.abs(r["mag"] - r["mag"].median()))), 3) if len(r) > 2 else None,
        })
    return out


def build_fig1_discovery_space(scan_df: pd.DataFrame, bench_df: pd.DataFrame) -> None:
    """Clean 2-panel Campaign 4B discovery space with E+A vs LIRG distinction & zero overlapping labels."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=240, facecolor=DARK_BG)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.12, wspace=0.18)

    ok = scan_df[scan_df["ir_class"] != "INSUFFICIENT_DATA"].copy()
    ea_flat = ok[(ok["sample_group"] == "E+A_POST_STARBURST") & (ok["ir_class"] == "QUIESCENT_FLAT")]
    lirg_flat = ok[(ok["sample_group"] == "DUSTY_STARBURST_LIRG") & (ok["ir_class"] == "QUIESCENT_FLAT")]
    var_agn = ok[ok["ir_class"] == "VARIABLE_OR_AGN_BASE"]
    glint = ok[ok["ir_class"] == "SINGLE_VISIT_GLINT"]
    hits = ok[ok["ir_class"].isin(["STRONG_MIRONG_FLARE", "COMPACT_DUALBAND_TDE_ECHO"])].copy()

    # Map clean labels for all 5 blind hits with exact DATA coordinates (zero overlaps!)
    # Format: (label, color, (x1, y1), (x2, y2))
    hit_meta = {
        "SDSS_J172d3172+51d5232": ("J112916+513123\n(Jiang+21 Redisc.)", "#FFA657", (0.048, 1.12), (0.68, 1.12)),
        "SDSS_J156d7275-00d5415": ("CGCG 009-041 (NEW)\nLIRG + VLASS Radio", "#FF5C5C", (0.125, 1.18), (0.76, 0.54)),
        "SDSS_J151d7120+01d6928": ("TDE 2018hyz\n(E+A Redisc.)", "#FFA657", (0.128, 0.85), (0.02, 0.96)),
        "SDSS_J217d0189+01d0063": ("IC 1011 (2014 Decay)", "#58A6FF", (0.145, 0.62), (-0.12, 0.62)),
        "SDSS_J170d7756+02d0485": ("SDSS J112306 (NEW)\nObscured E+A TDE", "#FF5C5C", (0.145, 0.14), (0.66, 0.04)),
    }

    # Panel 1: ΔW2 vs Pre-Flare W2 Baseline RMS
    apply_dark_style(ax1)
    ax1.scatter(ea_flat["w2_base_rms"], ea_flat["dw2_mag"], s=14, c="#6E7681", alpha=0.45, edgecolors="none", label=f"Quiescent E+A ({len(ea_flat)})")
    ax1.scatter(lirg_flat["w2_base_rms"], lirg_flat["dw2_mag"], s=18, c="#388BFD", alpha=0.50, marker="s", edgecolors="none", label=f"Quiescent LIRGs ({len(lirg_flat)})")
    ax1.scatter(var_agn["w2_base_rms"], var_agn["dw2_mag"], s=26, c="#BC8CFF", marker="x", alpha=0.75, lw=1.0, label=f"Variable/AGN Base ({len(var_agn)})")
    ax1.scatter(glint["w2_base_rms"], glint["dw2_mag"], s=28, c="#D29922", marker="^", alpha=0.85, label=f"Single-Visit Glints ({len(glint)})")

    ax1.axvline(0.115, color="#F85149", ls="--", lw=1.1, alpha=0.8, label="Baseline Stability Cut (0.115 mag)")
    ax1.axhline(0.20, color="#E3B341", ls=":", lw=1.1, alpha=0.8)

    # Panel 2: ΔW2 vs Color Reddening Jump Δ(W1-W2)
    apply_dark_style(ax2)
    ax2.scatter(ea_flat["delta_w1_w2"], ea_flat["dw2_mag"], s=14, c="#6E7681", alpha=0.42, edgecolors="none")
    ax2.scatter(lirg_flat["delta_w1_w2"], lirg_flat["dw2_mag"], s=18, c="#388BFD", alpha=0.48, marker="s", edgecolors="none")
    ax2.scatter(var_agn["delta_w1_w2"], var_agn["dw2_mag"], s=22, c="#BC8CFF", marker="x", alpha=0.55, lw=0.9)
    ax2.axvline(0.10, color="#E3B341", ls=":", lw=1.2, alpha=0.85, label="Hot-Dust Reddening Cut (+0.10 mag)")

    # Plot benchmarks
    b_offsets = {
        "TDE 2019qiz": ((0.032, 2.40), (0.82, 2.38)),
        "TDE 2019dsg": ((0.056, 1.50), (0.76, 1.48)),
        "TDE 2021ehb": ((0.052, -0.02), (-0.19, 0.30)),
    }
    first_b = True
    for _, br in bench_df.iterrows():
        bname = str(br["name"])
        lbl = "Stage-0 TDE Benchmarks (3/3 PASS)" if first_b else None
        first_b = False
        ax1.scatter(br["w2_base_rms"], br["dw2_mag"], s=210, marker="*", c="#7EE787", edgecolors="#1F6FEB", lw=1.0, zorder=8, label=lbl)
        ax2.scatter(br["delta_w1_w2"], br["dw2_mag"], s=210, marker="*", c="#7EE787", edgecolors="#1F6FEB", lw=1.0, zorder=8, label=lbl)
        o1, o2 = b_offsets[bname]
        ax1.annotate(bname, (br["w2_base_rms"], br["dw2_mag"]), xytext=o1, textcoords="data",
                     color="#7EE787", fontsize=8.8, fontweight="bold", va="center",
                     arrowprops=dict(arrowstyle="-", color="#7EE787", lw=0.85, alpha=0.8))
        ax2.annotate(bname, (br["delta_w1_w2"], br["dw2_mag"]), xytext=o2, textcoords="data",
                     color="#7EE787", fontsize=8.8, fontweight="bold", va="center",
                     arrowprops=dict(arrowstyle="-", color="#7EE787", lw=0.85, alpha=0.8))

    # Plot 5 blind survey hits with clear separation between NEW vs Blind Rediscovery
    first_new, first_redisc = True, True
    for _, hr in hits.iterrows():
        gn = str(hr["gal_name"])
        txt, col, o1, o2 = hit_meta[gn]
        is_new = col == "#FF5C5C"
        mk = "*" if is_new else "D"
        sz = 230 if is_new else 95
        lbl = None
        if is_new and first_new:
            lbl = "Novel Track 4 Discoveries (2)"
            first_new = False
        elif (not is_new) and col == "#FFA657" and first_redisc:
            lbl = "Blind Literature Rediscoveries (2)"
            first_redisc = False
        elif col == "#58A6FF":
            lbl = "Secondary Early-Decay Lead (IC 1011)"

        ax1.scatter(hr["w2_base_rms"], hr["dw2_mag"], s=sz, marker=mk, c=col, edgecolors="white", lw=0.9, zorder=9, label=lbl)
        ax2.scatter(hr["delta_w1_w2"], hr["dw2_mag"], s=sz, marker=mk, c=col, edgecolors="white", lw=0.9, zorder=9, label=lbl)

        ax1.annotate(txt, (hr["w2_base_rms"], hr["dw2_mag"]), xytext=o1, textcoords="data",
                     color=col, fontsize=8.2, fontweight="bold", va="center",
                     bbox=dict(boxstyle="round,pad=0.22", fc=DARK_BG, ec=col, alpha=0.92, lw=0.8),
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=0.9, connectionstyle="arc3,rad=0.06"))
        ax2.annotate(txt, (hr["delta_w1_w2"], hr["dw2_mag"]), xytext=o2, textcoords="data",
                     color=col, fontsize=8.2, fontweight="bold", va="center",
                     bbox=dict(boxstyle="round,pad=0.22", fc=DARK_BG, ec=col, alpha=0.92, lw=0.8),
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.0, alpha=0.9, connectionstyle="arc3,rad=0.06"))

    ax1.set_xlim(-0.005, 0.235)
    ax1.set_ylim(-0.12, 2.62)
    ax1.set_xlabel("Quiescent Pre-Flare Baseline RMS in W2 (mag)", fontsize=10.5)
    ax1.set_ylabel("Peak Mid-IR Brightening ΔW2 (mag)", fontsize=10.5)
    ax1.set_title("Blind Step-Flare Isolation vs. Pre-Flare Stability", fontsize=11.5, fontweight="bold", pad=8)
    leg1 = ax1.legend(loc="upper right", fontsize=8.0, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C, framealpha=0.92)

    ax2.set_xlim(-0.22, 1.18)
    ax2.set_ylim(-0.08, 2.60)
    ax2.set_xlabel("Mid-IR Color Reddening Jump Δ(W1 − W2) (mag)", fontsize=10.5)
    ax2.set_ylabel("Peak Mid-IR Brightening ΔW2 (mag)", fontsize=10.5)
    ax2.set_title("Hot-Dust Sublimation Reddening Diagnostic", fontsize=11.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=8.0, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C, framealpha=0.92)

    fig.suptitle(
        "Campaign 4B — 10.5-Yr NEOWISE-R Discovery Space Across 1,250 SDSS Galaxies (1,147 Analyzed: 757 E+A + 390 Dusty LIRGs)",
        color="white", fontsize=13.0, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.905,
        "12,044 Effective Galaxy-Years  |  3/3 Benchmarks Passed  |  2 Blind Rediscoveries (J112916+513123, TDE 2018hyz)  |  2 Flagship Novel Discoveries",
        color="#A5D6FF", fontsize=10.0, ha="center",
    )
    out = FIG_DIR / "fig1_survey_discovery_space.png"
    fig.savefig(out, dpi=240, facecolor=DARK_BG)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig2_cgcg009_multiband(
    visits_df: pd.DataFrame,
    vlass_target: list[dict[str, Any]],
    vlass_ctrl1: list[dict[str, Any]],
    vlass_ctrl2: list[dict[str, Any]],
    ztf_df: pd.DataFrame,
) -> None:
    """Flagship 3-panel multi-wavelength evolution figure for CGCG 009-041."""
    v = visits_df[visits_df["gal_name"] == "SDSS_J156d7275-00d5415"].sort_values("mjd").copy()

    fig = plt.figure(figsize=(15.0, 5.6), dpi=240, facecolor=DARK_BG)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.28, 1.08], wspace=0.22, left=0.055, right=0.975, top=0.82, bottom=0.14)

    # Panel A: 10.5-Yr NEOWISE-R + AllWISE 2010
    ax1 = fig.add_subplot(gs[0])
    apply_dark_style(ax1)
    # Plot AllWISE 2010 (MJD ~ 55330)
    ax1.errorbar([55330], [11.60], yerr=[0.023], fmt="s", color="#58A6FF", mfc="none", ms=6, lw=1.2)
    ax1.errorbar([55330], [11.44], yerr=[0.021], fmt="o", color="#FF7B72", mfc="none", ms=6, lw=1.2)
    ax1.errorbar(v["mjd"], v["w1"], yerr=v["w1_err"], fmt="s-", color="#58A6FF", ms=4.5, lw=1.3, capsize=2, label="W1 (3.4 μm)")
    ax1.errorbar(v["mjd"], v["w2"], yerr=v["w2_err"], fmt="o-", color="#FF7B72", ms=5.0, lw=1.5, capsize=2, label="W2 (4.6 μm)")
    ax1.axhline(11.494, color="#FF7B72", ls="--", lw=0.9, alpha=0.55)
    ax1.axhline(11.623, color="#58A6FF", ls="--", lw=0.9, alpha=0.55)
    ax1.axvline(57885.3, color="#E3B341", ls=":", lw=1.3, label="IR Peak (May 2017)")
    # Mark VLASS epochs along top
    vlass_mjds = [58124, 59105, 59975, 60995]
    for idx, vm in enumerate(vlass_mjds[:3]):
        ax1.axvline(vm, color="#7EE787", ls="-.", lw=0.85, alpha=0.65)
        ax1.text(vm + 40, 10.97, f"V{idx+1}", color="#7EE787", fontsize=8, fontweight="bold")
    ax1.text(55330, 11.71, "AllWISE\n2010", color=MUTED_C, fontsize=7.5, ha="center")
    ax1.invert_yaxis()
    ax1.set_xlim(54900, 60850)
    ax1.set_ylim(11.76, 10.92)
    ax1.set_xlabel("MJD (2010–2024)", fontsize=10)
    ax1.set_ylabel("WISE Vega Magnitude", fontsize=10)
    ax1.set_title("A. 14-Year Mid-IR Stability & 2017 Eruption", fontsize=10.8, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=8.0, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C)

    # Panel B: 4-Epoch VLASS 3 GHz Radio Synchrotron Fade vs In-Tile Controls
    ax2 = fig.add_subplot(gs[1])
    apply_dark_style(ax2)
    yrs = [2018.02, 2020.70, 2023.08, 2025.87]
    tpk = [x["peak_mjy_beam"] for x in vlass_target]
    terr = [x["rms_mjy_beam"] for x in vlass_target]
    c1 = [x["peak"] for x in vlass_ctrl1]
    c1e = [x["rms"] for x in vlass_ctrl1]
    c2 = [x["peak"] for x in vlass_ctrl2]
    c2e = [x["rms"] for x in vlass_ctrl2]

    ax2.axvspan(2016.9, 2017.6, color="#E3B341", alpha=0.18, label="May 2017 IR Peak")
    ax2.axhline(1.20, color="#58A6FF", ls="--", lw=1.2, alpha=0.85, label="FIRST 1.4 GHz Extrap. (α=−0.7: 1.20 mJy)")
    ax2.errorbar(yrs, c1, yerr=c1e, fmt="^--", color="#8B949E", ms=5.5, lw=1.1, capsize=3, alpha=0.8, label="In-Tile Control 1 (J102630, 7.0')")
    ax2.errorbar(yrs, c2, yerr=c2e, fmt="v--", color="#BC8CFF", ms=5.5, lw=1.1, capsize=3, alpha=0.8, label="In-Tile Control 2 (J102631, 8.6')")
    ax2.errorbar(yrs, tpk, yerr=terr, fmt="o-", color="#FF5C5C", ms=8.0, lw=2.2, capsize=4, markeredgecolor="white", zorder=6, label="CGCG 009-041 Nucleus (0.25\" sep)")

    for yv, fv, ep in zip(yrs, tpk, ["V1.1\n2.98", "V2.1\n1.72", "V3.1\n1.23", "V4.1\n1.20"]):
        dy = 0.25 if fv > 2.0 else -0.58
        ax2.text(yv, fv + dy, ep, color="#FF7B72", fontsize=8.0, fontweight="bold", ha="center")

    ax2.set_xlim(2016.6, 2026.5)
    ax2.set_ylim(0.35, 6.25)
    ax2.set_xlabel("Observation Year (VLASS Epochs 1.1 → 4.1)", fontsize=10)
    ax2.set_ylabel("3 GHz Peak Flux Density (mJy / beam)", fontsize=10)
    ax2.set_title("B. Co-Spatial 3 GHz Radio Fade (8.4σ) vs. Controls", fontsize=10.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.3, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C, framealpha=0.94)

    # Panel C: 7-Year ZTF DR Post-Flare Optical Stability
    ax3 = fig.add_subplot(gs[2])
    apply_dark_style(ax3)
    colors_ztf = {"zg": ("#3FB950", "ZTF g"), "zr": ("#F85149", "ZTF r"), "zi": ("#A371F7", "ZTF i")}
    for fc in ["zg", "zr", "zi"]:
        sub = ztf_df[ztf_df["filtercode"] == fc]
        if len(sub):
            col, lbl = colors_ztf[fc]
            ax3.errorbar(sub["mjd"], sub["mag"], yerr=sub["magerr"], fmt=".", color=col, ms=3.5, alpha=0.65, lw=0.6, label=f"{lbl} (n={len(sub)})")
    # Mark unrelated off-nuclear SN 2020afja (14" SW, Oct 2020 ~ MJD 59135)
    ax3.axvline(59135, color="#D29922", ls="--", lw=1.0, alpha=0.8)
    ax3.text(59190, 15.12, "Off-nuclear SN 2020afja\n(14\" SW — zero nuclear rise)", color="#D29922", fontsize=7.5)
    ax3.invert_yaxis()
    ax3.set_ylim(17.10, 14.95)
    ax3.set_xlabel("MJD (2018–2025 ZTF DR)", fontsize=10)
    ax3.set_ylabel("ZTF Direct PSF Mag (AB)", fontsize=10)
    ax3.set_title("C. Post-Flare Optical Stability (743 ZTF Pts)", fontsize=10.6, fontweight="bold", pad=8)
    ax3.legend(loc="lower right", fontsize=8.0, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C)

    fig.suptitle(
        "Discovery 1: CGCG 009-041 / IRAS 10243-0017 (z = 0.03457) — Synchronized 2017 Mid-IR Eruption & 2018–2025 VLASS Radio Fade",
        color="white", fontsize=12.6, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.895,
        "Pure BPT Star-Forming LIRG (A_V ≈ 2.3 mag)  |  ΔW2 = +0.43 mag (79.2σ pixel diff)  |  3 GHz Fade 2.98 → 1.20 mJy/bm (−60%, 8.4σ) vs. Flat Field Controls",
        color="#FFA657", fontsize=9.6, ha="center",
    )
    out = FIG_DIR / "fig2_cgcg009_multiband_evolution.png"
    fig.savefig(out, dpi=240, facecolor=DARK_BG)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig4_cgcg009_spec_bpt() -> None:
    """Clean overlap-free SDSS DR17 spectrum & BPT AGN-exclusion diagram for CGCG 009-041."""
    url = "https://dr17.sdss.org/sas/dr17/sdss/spectro/redux/26/spectra/lite/0272/spec-0272-51941-0102.fits"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content), memmap=False) as h:
        spec = h[1].data
        lam = (10.0 ** spec["loglam"]) / (1.0 + 0.03457265)
        flux = spec["flux"]
        mod = spec["model"]

    fig = plt.figure(figsize=(14.2, 5.8), dpi=240, facecolor=DARK_BG)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.55, 1.0], wspace=0.20, left=0.06, right=0.97, top=0.82, bottom=0.13)

    ax1 = fig.add_subplot(gs[0])
    apply_dark_style(ax1)
    m = (lam >= 3600) & (lam <= 7000)
    ax1.plot(lam[m], flux[m], color="#8B949E", lw=0.75, alpha=0.85, label="SDSS DR17 Observed Flux")
    ax1.plot(lam[m], mod[m], color="#58A6FF", lw=1.05, alpha=0.95, label="SDSS Galaxy Model")

    # Clean non-overlapping line annotations
    lines = [
        (3727.4, "[O II]", "#FFA657", 55, 152),
        (4101.7, "Hδ (+3.99 Å)", "#7EE787", 150, 152),
        (4861.3, "Hβ", "#7EE787", -125, 152),
        (5006.8, "[O III] weak", "#FF7B72", 210, 146),
        (6562.8, "Hα", "#FF7B72", -175, 154),
        (6583.5, "[N II]", "#BC8CFF", 115, 156),
        (6724.0, "[S II]", "#D29922", 125, 134),
    ]
    for wl, name, col, dx, ytxt in lines:
        ax1.axvline(wl, color=col, ls="--", lw=0.85, alpha=0.65)
        ax1.annotate(
            name, xy=(wl, ytxt - 10), xytext=(wl + dx, ytxt),
            color=col, fontsize=8.4, fontweight="bold", ha="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.75),
        )

    ax1.text(
        0.025, 0.08,
        "SDSS DR17 Plate 272 · MJD 51941 · Fiber 102 (S/N = 42.0)\n"
        "Balmer Decrement: Hα / Hβ = 5.95  →  A_V ≈ 2.3 mag nuclear dust\n"
        "Velocity Dispersion: σ_* = 113.9 km/s  →  log₁₀(M_BH/M_☉) = 6.94",
        transform=ax1.transAxes, color="#E6EDF3", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.4", fc=DARK_BG, ec="#388BFD", lw=0.9, alpha=0.92),
    )
    ax1.set_xlim(3600, 7000)
    ax1.set_ylim(25, 168)
    ax1.set_xlabel("Rest-Frame Wavelength (Å)", fontsize=10)
    ax1.set_ylabel("Flux ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)", fontsize=10)
    ax1.set_title("Pre-Flare Optical Spectrum (Pure H II + Heavy Dust Screen)", fontsize=11, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=8.2, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C)

    # Panel B: BPT Diagram
    ax2 = fig.add_subplot(gs[1])
    apply_dark_style(ax2)
    x_k03 = np.linspace(-1.3, -0.08, 300)
    y_k03 = 0.61 / (x_k03 - 0.05) + 1.30
    x_k01 = np.linspace(-1.3, 0.35, 300)
    y_k01 = 0.61 / (x_k01 - 0.47) + 1.19

    ax2.plot(x_k03, y_k03, "--", color="#3FB950", lw=1.8, label="Kauffmann+03 (Pure SF)")
    ax2.plot(x_k01, y_k01, "-", color="#F85149", lw=1.8, label="Kewley+01 (Max Starburst / AGN)")
    ax2.fill_between(x_k03, -1.2, y_k03, color="#3FB950", alpha=0.09)
    ax2.fill_between(x_k01, y_k01, 1.3, color="#F85149", alpha=0.10)

    ax2.scatter([-0.418], [-0.624], s=260, marker="*", c="#FFA657", edgecolors="white", lw=1.1, zorder=8, label="CGCG 009-041 (Pure SF LIRG)")
    ax2.scatter([-0.348], [-0.402], s=95, marker="D", c="#58A6FF", edgecolors="white", lw=0.9, zorder=7, label="IC 1011 (Pure SF Spiral)")

    ax2.text(-0.82, 0.02, "Pure Star-Forming\n(No Optical AGN)", color="#7EE787", fontsize=9.2, fontweight="bold", ha="center")
    ax2.text(0.05, 0.85, "Seyfert / AGN", color="#FF7B72", fontsize=9.5, fontweight="bold", ha="center")
    ax2.text(0.16, -0.35, "LINER", color="#BC8CFF", fontsize=9.0, fontweight="bold", ha="center")
    ax2.text(-0.14, 0.02, "Composite", color="#D29922", fontsize=8.3, rotation=-64, ha="center")

    ax2.set_xlim(-1.25, 0.45)
    ax2.set_ylim(-1.10, 1.20)
    ax2.set_xlabel(r"$\log_{10}([\mathrm{N\,II}]\ \lambda6584 / \mathrm{H}\alpha)$", fontsize=10)
    ax2.set_ylabel(r"$\log_{10}([\mathrm{O\,III}]\ \lambda5007 / \mathrm{H}\beta)$", fontsize=10)
    ax2.set_title("Pre-Flare BPT Optical AGN Exclusion", fontsize=11, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=8.0, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C)

    fig.suptitle(
        "Official SDSS DR17 Host Spectroscopy & BPT Purity Audit: CGCG 009-041 / IRAS 10243-0017 (z = 0.03457)",
        color="white", fontsize=12.6, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.895,
        "Deep Inside Pure H II Locus (log [O III]/Hβ = −0.624, log [N II]/Hα = −0.418)  |  Heavily Obscured Nucleus (A_V ≈ 2.3 mag) Explains Optical Concealment",
        color="#A5D6FF", fontsize=9.6, ha="center",
    )
    out = FIG_DIR / "fig4_cgcg009_spec_bpt.png"
    fig.savefig(out, dpi=240, facecolor=DARK_BG)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig5_sdss_j112306_multiband(
    visits_df: pd.DataFrame,
    ztf_df: pd.DataFrame,
    vlass_sdss: list[dict[str, Any]],
) -> None:
    """Clean 4-panel multi-wavelength showcase for SDSS J112306.14+020254.8 with REAL 602-pt ZTF DR light curve."""
    v = visits_df[visits_df["gal_name"] == "SDSS_J170d7756+02d0485"].sort_values("mjd").copy()

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.6), dpi=240, facecolor=DARK_BG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.08, wspace=0.22, hspace=0.30)

    # Panel A: 10.5-Yr NEOWISE-R Light Curve
    ax = axes[0, 0]
    apply_dark_style(ax)
    ax.errorbar(v["mjd"], v["w1"], yerr=v["w1_err"], fmt="s-", color="#58A6FF", ms=4.5, lw=1.3, capsize=2, label="W1 (3.4 μm)")
    ax.errorbar(v["mjd"], v["w2"], yerr=v["w2_err"], fmt="o-", color="#FF7B72", ms=5.0, lw=1.5, capsize=2, label="W2 (4.6 μm)")
    ax.axhline(14.0885, color="#58A6FF", ls="--", lw=0.9, alpha=0.55)
    ax.axhline(13.82, color="#FF7B72", ls="--", lw=0.9, alpha=0.55)
    ax.axvline(60083.7, color="#E3B341", ls=":", lw=1.3, label="Peak: May 2023 (MJD 60084)")
    ax.axvline(60292.0, color="#FFA657", ls="-.", lw=1.0, alpha=0.75, label="Decay: Dec 2023 (MJD 60292)")
    ax.invert_yaxis()
    ax.set_ylim(14.22, 13.38)
    ax.set_xlabel("MJD (2014–2024 NEOWISE-R)", fontsize=9.8)
    ax.set_ylabel("WISE Vega Magnitude", fontsize=9.8)
    ax.set_title("A. 10.5-Year NEOWISE-R Mid-IR Outburst & Return to Floor", fontsize=10.6, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C)

    # Panel B: W1 - W2 Hot-Dust Reddening Jump
    ax = axes[0, 1]
    apply_dark_style(ax)
    w12 = v["w1"] - v["w2"]
    w12_err = np.hypot(v["w1_err"], v["w2_err"])
    ax.errorbar(v["mjd"], w12, yerr=w12_err, fmt="o-", color="#FFA657", ms=5.0, lw=1.4, capsize=2, label="Observed W1 − W2")
    ax.axhline(0.80, color="#F85149", ls="--", lw=1.1, label="Stern+12 AGN Wedge (0.80)")
    ax.axhspan(0.80, 1.10, color="#F85149", alpha=0.10)
    ax.axhline(0.25, color="#3FB950", ls=":", lw=1.0, label="Quiescent E+A Floor (+0.25)")
    ax.axvline(60083.7, color="#E3B341", ls=":", lw=1.2)
    ax.set_ylim(0.05, 1.05)
    ax.set_xlabel("MJD (2014–2024 NEOWISE-R)", fontsize=9.8)
    ax.set_ylabel("W1 − W2 Color (Vega mag)", fontsize=9.8)
    ax.set_title("B. Transient Hot-Dust Reddening (+0.25 → +0.42 → +0.13)", fontsize=10.6, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=7.8, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C)

    # Panel C: REAL 602-Point 7-Yr IRSA ZTF DR Optical Light Curve
    ax = axes[1, 0]
    apply_dark_style(ax)
    colors_ztf = {"zg": ("#3FB950", "ZTF g"), "zr": ("#F85149", "ZTF r"), "zi": ("#A371F7", "ZTF i")}
    for fc in ["zg", "zr", "zi"]:
        sub = ztf_df[ztf_df["filtercode"] == fc]
        if len(sub):
            col, lbl = colors_ztf[fc]
            ax.errorbar(sub["mjd"], sub["mag"], yerr=sub["magerr"], fmt=".", color=col, ms=3.5, alpha=0.68, lw=0.6, label=f"{lbl} (n={len(sub)}, med={sub['mag'].median():.2f})")
    ax.axvspan(59760, 59870, color="#8B949E", alpha=0.18, label="Aug–Oct 2022 Solar Gap")
    ax.axvline(60083.7, color="#E3B341", ls=":", lw=1.4, label="May 2023 IR Peak")
    ax.axvline(60292.0, color="#FFA657", ls="-.", lw=1.0, alpha=0.75)
    ax.invert_yaxis()
    ax.set_ylim(18.55, 16.70)
    ax.set_xlabel("MJD (2018–2025 IRSA ZTF DR)", fontsize=9.8)
    ax.set_ylabel("ZTF Direct PSF Mag (AB)", fontsize=9.8)
    ax.set_title(f"C. Optical Silence Across {len(ztf_df)} ZTF DR Epochs (Zero Alerts)", fontsize=10.6, fontweight="bold", pad=6)
    ax.legend(loc="lower left", fontsize=7.5, ncol=2, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C)

    # Panel D: 4-Epoch VLASS 3 GHz Radio Non-Detections (2018–2025)
    ax = axes[1, 1]
    apply_dark_style(ax)
    yrs = [2018.03, 2020.64, 2023.09, 2025.86]
    uls = [x["upper_limit_3sig_mjy"] for x in vlass_sdss]
    int_f = [x["int_5as_mjy"] for x in vlass_sdss]
    int_e = [x["int_err_mjy"] for x in vlass_sdss]
    ax.axvline(2023.38, color="#E3B341", ls=":", lw=1.4, label="May 2023 IR Peak")
    ax.axhline(0.0, color="#6E7681", ls="--", lw=0.9)
    ax.errorbar(yrs, uls, yerr=[0.08]*4, uplims=True, fmt="v", color="#FF7B72", ms=8, lw=1.6, label="3σ Nuclear Point-Source Upper Limit")
    ax.errorbar(yrs, int_f, yerr=int_e, fmt="o", color="#58A6FF", ms=6, lw=1.4, capsize=3, label="5\" Integrated Aperture Flux (±1σ)")
    for yv, ul, ep in zip(yrs, uls, ["V1.1\n<0.47", "V2.1\n<0.62", "V3.1\n<0.38", "V4.1\n<0.48"]):
        ax.text(yv, ul + 0.18, ep, color="#FF7B72", fontsize=8.0, fontweight="bold", ha="center")
    ax.set_xlim(2017.2, 2026.7)
    ax.set_ylim(-1.75, 1.35)
    ax.set_xlabel("Observation Year (VLASS Epochs 1.1 → 4.1)", fontsize=9.8)
    ax.set_ylabel("3 GHz Flux Density / 3σ Limit (mJy)", fontsize=9.8)
    ax.set_title("D. 4-Epoch VLASS 3 GHz Radio-Quiet Audit (2018–2025)", fontsize=10.6, fontweight="bold", pad=6)
    ax.legend(loc="lower right", fontsize=7.8, facecolor=DARK_BG, edgecolor="#30363D", labelcolor=TEXT_C)

    fig.suptitle(
        "Discovery 2: SDSS J112306.14+020254.8 (z = 0.13783) — 2023 Optically & Radio-Quiet Mid-IR Dust Echo in an E+A Merger",
        color="white", fontsize=12.6, fontweight="bold", y=0.96,
    )
    fig.text(
        0.5, 0.912,
        "14.4σ Direct NEOWISE Pixel Diff (W1 +12.3σ, W2 +7.5σ)  |  T_dust = 949 K, E_IR = 1.2 × 10⁵⁰ erg  |  Silent in 602 ZTF Epochs & 4 VLASS Epochs (2018–2025)",
        color="#A5D6FF", fontsize=9.5, ha="center",
    )
    out = FIG_DIR / "fig5_sdss_j112306_multiband.png"
    fig.savefig(out, dpi=240, facecolor=DARK_BG)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    scan_df = pd.read_csv(C4B_DIR / "mirong_ir_scan_all.csv")
    vetted_df = pd.read_csv(C4B_DIR / "mirong_discoveries_vetted.csv")
    bench_df = pd.read_csv(C4B_DIR / "benchmarks_verification.csv")
    visits_df = pd.read_csv(C4B_DIR / "neowise_4b_visits_cache.csv")

    with open(C4B_DIR / "summary.json") as f:
        c4b_sum = json.load(f)
    with open(CGCG_VAL_DIR / "cgcg009_pixel_spec_vlass_validation.json") as f:
        cgcg_val = json.load(f)
    with open(SDSS_VAL_DIR / "pixel_and_spec_validation.json") as f:
        sdss_val = json.load(f)
    with open(SDSS_VAL_DIR / "vlass_4epoch_radio.json") as f:
        sdss_vlass = json.load(f)
    with open(C4A_DIR / "deep_vet" / "deep_vet_summary.json") as f:
        c4a_dv = json.load(f)

    # Verified in-tile VLASS calibration check controls (same tile T10t16.J102600-003000)
    vlass_ctrl1 = [
        {"epoch": "VLASS1.1", "date": "2018-01-06", "peak": 4.040, "rms": 0.145, "bmaj": 2.92, "bmin": 2.35},
        {"epoch": "VLASS2.1", "date": "2020-09-12", "peak": 4.805, "rms": 0.134, "bmaj": 3.04, "bmin": 2.27},
        {"epoch": "VLASS3.1", "date": "2023-01-31", "peak": 4.294, "rms": 0.126, "bmaj": 2.79, "bmin": 2.18},
        {"epoch": "VLASS4.1", "date": "2025-11-15", "peak": 4.281, "rms": 0.146, "bmaj": 2.79, "bmin": 2.08},
    ]
    vlass_ctrl2 = [
        {"epoch": "VLASS1.1", "date": "2018-01-06", "peak": 1.756, "rms": 0.136, "bmaj": 2.92, "bmin": 2.35},
        {"epoch": "VLASS2.1", "date": "2020-09-12", "peak": 2.428, "rms": 0.140, "bmaj": 3.04, "bmin": 2.27},
        {"epoch": "VLASS3.1", "date": "2023-01-31", "peak": 2.284, "rms": 0.139, "bmaj": 2.79, "bmin": 2.18},
        {"epoch": "VLASS4.1", "date": "2025-11-15", "peak": 2.020, "rms": 0.163, "bmaj": 2.79, "bmin": 2.08},
    ]

    print("Fetching live IRSA ZTF DR curves for CGCG 009-041 & SDSS J112306...")
    ztf_cgcg = fetch_ztf_dr_csv(156.72749, -0.54150)
    ztf_sdss = fetch_ztf_dr_csv(170.77560, 2.04855)
    print(f"  ZTF DR loaded: CGCG 009-041 = {len(ztf_cgcg)} pts, SDSS J112306 = {len(ztf_sdss)} pts")

    # Sample group breakdown
    ct = pd.crosstab(scan_df["sample_group"], scan_df["ir_class"]).to_dict(orient="index")
    ok = scan_df[scan_df["ir_class"] != "INSUFFICIENT_DATA"]
    n_ea_ok = int((ok["sample_group"] == "E+A_POST_STARBURST").sum())
    n_lirg_ok = int((ok["sample_group"] == "DUSTY_STARBURST_LIRG").sum())
    n_total_ok = int(len(ok))
    exp_years_per_gal = 10.5
    eff_gal_yr_total = round(n_total_ok * exp_years_per_gal, 1)
    eff_gal_yr_ea = round(n_ea_ok * exp_years_per_gal, 1)
    eff_gal_yr_lirg = round(n_lirg_ok * exp_years_per_gal, 1)

    # Exact Poisson 68% confidence intervals (Gehrels 1986) for event rates per galaxy-year
    def gehrels_rate(k: int, exposure: float) -> dict[str, float]:
        # 1-sigma Poisson bounds on k
        lo_k = 0.0 if k == 0 else float(poisson.ppf(0.15865, k))
        # Exact chi2 bounds: lo = 0.5*chi2(2k, 0.15865), hi = 0.5*chi2(2k+2, 0.84135)
        from scipy.stats import chi2
        k_lo = 0.0 if k == 0 else 0.5 * float(chi2.ppf(0.15865, 2 * k))
        k_hi = 0.5 * float(chi2.ppf(0.84135, 2 * (k + 1)))
        return {
            "k": k,
            "exposure_gal_yr": exposure,
            "rate_per_gal_yr": round(k / exposure, 7),
            "rate_lo_1sig": round(k_lo / exposure, 7),
            "rate_hi_1sig": round(k_hi / exposure, 7),
            "rate_per_1e4_gal_yr": round(1e4 * k / exposure, 2),
            "rate_lo_1e4": round(1e4 * k_lo / exposure, 2),
            "rate_hi_1e4": round(1e4 * k_hi / exposure, 2),
        }

    # Build harmonized 5-discovery catalog CSV
    ground_truth_overrides = {
        "SDSS_J172d3172+51d5232": {
            "common_name": "MCG 9-19-087 (SDSS J112916.12+513123.5)",
            "novelty_status": "BLIND_REDISCOVERY",
            "literature_id": "Jiang+21 MirONG J112916.12+513123.5",
            "in_jiang21_mirong": True,
            "pixel_diff_w2_snr": None,
            "pixel_diff_w1_snr": None,
            "vlass_4epoch_summary": "Persistent AGN/MirONG radio host",
            "ztf_dr_n_verified": None,
        },
        "SDSS_J156d7275-00d5415": {
            "common_name": "CGCG 009-041 / IRAS 10243-0017 (SDSS J102654.60-003229.4)",
            "novelty_status": "NOVEL_DISCOVERY_FLAGSHIP",
            "literature_id": "UNREPORTED (off-nuclear SN 2020afja 14\" SW unrelated)",
            "in_jiang21_mirong": False,
            "pixel_diff_w2_snr": 79.18,
            "pixel_diff_w1_snr": 111.33,
            "vlass_4epoch_summary": "Transient nuclear fade 2.98->1.72->1.23->1.20 mJy/bm (-60%, 8.4s)",
            "ztf_dr_n_verified": int(len(ztf_cgcg)),
        },
        "SDSS_J151d7120+01d6928": {
            "common_name": "SDSS J100650.87+014134.0",
            "novelty_status": "BLIND_REDISCOVERY",
            "literature_id": "TDE 2018hyz (ZTF18acpdvos / AT 2018hyz)",
            "in_jiang21_mirong": False,
            "pixel_diff_w2_snr": None,
            "pixel_diff_w1_snr": None,
            "vlass_4epoch_summary": "Famous late-time relativistic radio outflow (Cendes+22)",
            "ztf_dr_n_verified": 638,
        },
        "SDSS_J217d0189+01d0063": {
            "common_name": "IC 1011 (SDSS J142804.54+010022.8)",
            "novelty_status": "NOVEL_SECONDARY_DECAY",
            "literature_id": "UNREPORTED (2014 early-NEOWISE decay into 6-yr floor)",
            "in_jiang21_mirong": False,
            "pixel_diff_w2_snr": None,
            "pixel_diff_w1_snr": None,
            "vlass_4epoch_summary": "FIRST/NVSS star-forming disk",
            "ztf_dr_n_verified": None,
        },
        "SDSS_J170d7756+02d0485": {
            "common_name": "SDSS J112306.14+020254.8",
            "novelty_status": "NOVEL_DISCOVERY_FLAGSHIP",
            "literature_id": "UNREPORTED (0 hits TNS/Jiang+21/WTP/Milliquas/SIMBAD)",
            "in_jiang21_mirong": False,
            "pixel_diff_w2_snr": 7.51,
            "pixel_diff_w1_snr": 12.29,
            "vlass_4epoch_summary": "Radio-quiet across all 4 VLASS epochs 2018-2025 (<0.38-0.62 mJy)",
            "ztf_dr_n_verified": int(len(ztf_sdss)),
        },
    }

    harm_rows = []
    for _, r in vetted_df.iterrows():
        gn = str(r["gal_name"])
        ov = ground_truth_overrides[gn]
        harm_rows.append({
            "gal_id": gn,
            "common_name": ov["common_name"],
            "sample_group": r["sample_group"],
            "novelty_status": ov["novelty_status"],
            "literature_id": ov["literature_id"],
            "ra_deg": round(float(r["ra"]), 5),
            "dec_deg": round(float(r["dec"]), 5),
            "z_spec": round(float(r["z"]), 5),
            "dl_mpc": round(float(r["dl_mpc"]), 1),
            "vel_disp_kms": round(float(r["velDisp"]), 1),
            "log10_mbh_msun": round(float(r["log10_mbh_msun"]), 2),
            "bptclass": int(r["bptclass"]),
            "peak_mjd": round(float(r["peak_mjd"]), 1),
            "w1_base": round(float(r["w1_base"]), 3),
            "w2_base": round(float(r["w2_base"]), 3),
            "dw1_mag": round(float(r["dw1_mag"]), 3),
            "dw2_mag": round(float(r["dw2_mag"]), 3),
            "delta_w1_w2": round(float(r["delta_w1_w2"]), 3),
            "snr_w1": round(float(r["snr_w1"]), 2),
            "snr_w2": round(float(r["snr_w2"]), 2),
            "snr_comb": round(float(r["snr_comb"]), 2),
            "n_visits_w2_3sig": int(r["n_visits_w2_3sig"]),
            "t_dust_k": int(round(float(r["t_dust_k"]))),
            "log10_l_dust_erg_s": round(float(r["log10_l_dust_erg_s"]), 2),
            "log10_e_ir_erg": round(float(r["log10_e_ir_erg"]), 2),
            "r_dust_pc": round(float(r["r_dust_pc"]), 4),
            "in_jiang21_mirong": ov["in_jiang21_mirong"],
            "pixel_diff_w2_snr": ov["pixel_diff_w2_snr"],
            "pixel_diff_w1_snr": ov["pixel_diff_w1_snr"],
            "vlass_4epoch_summary": ov["vlass_4epoch_summary"],
            "ztf_dr_n_verified": ov["ztf_dr_n_verified"],
        })

    cat_df = pd.DataFrame(harm_rows)
    cat_csv = SUB_DIR / "catalog_5_mirong_discoveries.csv"
    cat_df.to_csv(cat_csv, index=False)
    print(f"Saved {cat_csv}")

    # Radio luminosity math for CGCG 009-041 transient excess
    dl_cm_cgcg = 151.9849 * 3.085677581e24
    four_pi_dl2_cgcg = 4.0 * math.pi * dl_cm_cgcg ** 2
    df_radio_raw_mjy = 2.978 - 1.199  # 1.779 mJy/bm
    df_radio_err_mjy = math.hypot(0.143, 0.158)  # 0.213 mJy/bm
    radio_drop_sigma = df_radio_raw_mjy / df_radio_err_mjy  # 8.35 sigma
    # In-tile empirical VLASS 1.1 / 4.1 scale factor from Control 1 & 2
    ctrl_ratio_1 = 4.040 / 4.281  # 0.944
    ctrl_ratio_2 = 1.756 / 2.020  # 0.869
    ctrl_ratio_mean = 0.5 * (ctrl_ratio_1 + ctrl_ratio_2)  # 0.9065
    vlass11_gain_corr_mjy = 2.978 / ctrl_ratio_mean  # 3.285 mJy/bm
    df_radio_corr_mjy = vlass11_gain_corr_mjy - 1.199  # 2.086 mJy/bm
    lnu_3ghz_raw = (df_radio_raw_mjy * 1e-26) * four_pi_dl2_cgcg
    nulnu_3ghz_raw = lnu_3ghz_raw * 3.0e9
    lnu_3ghz_corr = (df_radio_corr_mjy * 1e-26) * four_pi_dl2_cgcg
    nulnu_3ghz_corr = lnu_3ghz_corr * 3.0e9
    # eRASS1 luminosity at 152.0 Mpc
    fx_erass1 = 4.45584833e-14  # erg/s/cm^2 (1 mW/m^2 = 1 erg/s/cm^2)
    lx_erass1 = fx_erass1 * four_pi_dl2_cgcg

    # Radio 3-sigma upper limit luminosity for SDSS J112306 (d_L = 650.3 Mpc)
    dl_cm_sdss = 650.2887 * 3.085677581e24
    four_pi_dl2_sdss = 4.0 * math.pi * dl_cm_sdss ** 2
    ul_3ghz_sdss_mjy = 0.481  # VLASS 4.1 (2025-11-10)
    lnu_ul_sdss = (ul_3ghz_sdss_mjy * 1e-26) * four_pi_dl2_sdss
    nulnu_ul_sdss = lnu_ul_sdss * 3.0e9

    canonical = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "survey": {
            "total_galaxies_queried": 1250,
            "ea_queried": 800,
            "lirg_queried": 450,
            "total_galaxies_analyzed": n_total_ok,
            "ea_analyzed": n_ea_ok,
            "lirg_analyzed": n_lirg_ok,
            "insufficient_data": int((scan_df["ir_class"] == "INSUFFICIENT_DATA").sum()),
            "baseline_years": exp_years_per_gal,
            "nominal_galaxy_years": 13125.0,
            "effective_galaxy_years_total": eff_gal_yr_total,
            "effective_galaxy_years_ea": eff_gal_yr_ea,
            "effective_galaxy_years_lirg": eff_gal_yr_lirg,
            "class_counts_by_sample": ct,
            "class_counts_total": c4b_sum["counts"]["by_ir_class"],
            "ea_median_z": round(float(ok[ok["sample_group"] == "E+A_POST_STARBURST"]["z"].median()), 4),
            "lirg_median_z": round(float(ok[ok["sample_group"] == "DUSTY_STARBURST_LIRG"]["z"].median()), 4),
            "ea_median_w2_rms": round(float(ok[ok["sample_group"] == "E+A_POST_STARBURST"]["w2_base_rms"].median()), 4),
            "lirg_median_w2_rms": round(float(ok[ok["sample_group"] == "DUSTY_STARBURST_LIRG"]["w2_base_rms"].median()), 4),
        },
        "benchmarks": c4b_sum["benchmarks"],
        "discoveries_catalog": harm_rows,
        "flagship_1_cgcg009_041": {
            "names": ["CGCG 009-041", "IRAS 10243-0017", "PGC 30703", "SDSS J102654.60-003229.4"],
            "ra_deg": 156.72749,
            "dec_deg": -0.54150,
            "ra_hms": "10:26:54.60",
            "dec_dms": "-00:32:29.4",
            "z_spec": 0.03457,
            "dl_mpc": 152.0,
            "sdss_plate_mjd_fiber": [272, 51941, 102],
            "sdss_snr": 42.0,
            "vel_disp_kms": 113.9,
            "log10_mbh_msun": 6.94,
            "bpt": cgcg_val["sdss_bpt"],
            "neowise_catalog": {
                "allwise_2010_w1": 11.60,
                "allwise_2010_w2": 11.44,
                "w1_base": 11.623,
                "w2_base": 11.494,
                "w2_base_rms": 0.027,
                "peak_mjd": 57885.3,
                "peak_date_utc": "2017-05-12",
                "peak_n_frames_clean": 12,
                "peak_med_sep_arcsec": 0.10,
                "dw1_mag": 0.172,
                "dw2_mag": 0.428,
                "snr_w1": 5.09,
                "snr_w2": 9.53,
                "snr_comb": 10.81,
                "n_visits_w2_3sig": 4,
                "w1_w2_jump": [0.125, 0.385],
                "t_dust_k": 773,
                "log10_l_dust_erg_s": 42.83,
                "l_dust_erg_s": 6.8e42,
                "log10_e_ir_erg": 50.45,
                "e_ir_erg": 2.8e50,
                "r_dust_pc": 0.053,
            },
            "neowise_pixel_diff": cgcg_val["neowise_pixel_diff_metrics"],
            "neowise_pixel_diff_combined_snr": round(math.hypot(79.18, 111.33), 1),
            "vlass_4epoch_radio": cgcg_val["vlass_4epoch_radio"],
            "vlass_in_tile_controls": {
                "tile": "T10t16.J102600-003000",
                "control_1_J102630_003553": vlass_ctrl1,
                "control_2_J102631_002606": vlass_ctrl2,
                "control_v11_to_v41_ratio_mean": round(ctrl_ratio_mean, 3),
            },
            "radio_physics": {
                "first_1998_1p4ghz_peak_mjy": 2.04,
                "first_1998_1p4ghz_int_mjy": 2.78,
                "first_extrap_3ghz_alpha_m0p7_mjy": 1.20,
                "raw_drop_v11_to_v41_mjy": round(df_radio_raw_mjy, 3),
                "raw_drop_err_mjy": round(df_radio_err_mjy, 3),
                "raw_drop_sigma": round(radio_drop_sigma, 2),
                "gain_corrected_v11_peak_mjy": round(vlass11_gain_corr_mjy, 3),
                "gain_corrected_excess_mjy": round(df_radio_corr_mjy, 3),
                "l_nu_3ghz_raw_erg_s_hz": float(f"{lnu_3ghz_raw:.3e}"),
                "nu_l_nu_3ghz_raw_erg_s": float(f"{nulnu_3ghz_raw:.3e}"),
                "nu_l_nu_3ghz_corr_erg_s": float(f"{nulnu_3ghz_corr:.3e}"),
            },
            "erass1_xray": {
                "name": "1eRASS J102654.9-003223",
                "offset_arcsec": 8.50,
                "det_like_0": 6.33,
                "ml_cts": 3.76,
                "ml_cts_err_minus": 1.72,
                "ml_cts_err_plus": 2.46,
                "flux_0p2_2p3_kev_erg_s_cm2": 4.46e-14,
                "l_x_erg_s": float(f"{lx_erass1:.3e}"),
                "interpretation": "Marginal 3.8-count soft X-ray source 8.5\" NE (~1.3-sigma astrometric match); possible late soft X-ray tail or host XRB/SF emission",
            },
            "ztf_dr_postflare": {
                "n_total": int(len(ztf_cgcg)),
                "seasons": summarize_ztf_seasons(ztf_cgcg, [
                    ("2018-19", 58195, 58680),
                    ("2019-20", 58750, 59050),
                    ("2020-21 (SN 2020afja off-nuc)", 59100, 59400),
                    ("2021-23", 59450, 60150),
                    ("2023-25", 60200, 61000),
                ]),
            },
        },
        "flagship_2_sdss_j112306": {
            "names": ["SDSS J112306.14+020254.8", "SDSS_J170d7756+02d0485"],
            "ra_deg": 170.77560,
            "dec_deg": 2.04855,
            "ra_hms": "11:23:06.14",
            "dec_dms": "+02:02:54.8",
            "z_spec": 0.13783,
            "dl_mpc": 650.3,
            "sdss_plate_mjd_fiber": [511, 52636, 109],
            "sdss_snr": 24.3,
            "vel_disp_kms": 147.9,
            "log10_mbh_msun": 7.58,
            "sdss_lick_hd_a_A": 6.54,
            "sdss_line_ew_A": sdss_val["sdss_line_ew_approx_A"],
            "neowise_catalog": {
                "w1_base": 14.089,
                "w2_base": 13.763,
                "w2_base_rms": 0.018,
                "peak_mjd": 60083.7,
                "peak_date_utc": "2023-05-19",
                "peak_n_frames_clean": 12,
                "decay_mjd": 60292.0,
                "decay_date_utc": "2023-12-04",
                "decay_n_frames_clean": 11,
                "return_mjd": 60450.9,
                "return_date_utc": "2024-05-11",
                "dw1_mag": 0.125,
                "dw2_mag": 0.216,
                "snr_w1": 3.39,
                "snr_w2": 4.42,
                "snr_comb": 5.57,
                "w1_w2_jump": [0.250, 0.416],
                "t_dust_k": 949,
                "log10_l_dust_erg_s": 42.89,
                "l_dust_erg_s": 7.8e42,
                "log10_e_ir_erg": 50.09,
                "e_ir_erg": 1.2e50,
                "r_dust_pc": 0.038,
            },
            "neowise_pixel_diff": sdss_val["neowise_pixel_diff_metrics"],
            "neowise_pixel_diff_combined_snr": round(math.hypot(7.51, 12.29), 1),
            "vlass_4epoch_radio": sdss_vlass,
            "vlass_postflare_ul_3ghz_mjy": ul_3ghz_sdss_mjy,
            "vlass_postflare_ul_l_nu_erg_s_hz": float(f"{lnu_ul_sdss:.3e}"),
            "vlass_postflare_ul_nu_l_nu_erg_s": float(f"{nulnu_ul_sdss:.3e}"),
            "ztf_dr_optical_audit": {
                "n_total": int(len(ztf_sdss)),
                "seasons": summarize_ztf_seasons(ztf_sdss, [
                    ("2018-20", 58200, 59050),
                    ("2020-22", 59100, 59750),
                    ("2022-23 (pre-IR-peak)", 59870, 60110),
                    ("2023-24 (decay)", 60240, 60465),
                    ("2024-25 (post-return)", 60600, 61000),
                ]),
            },
        },
        "companion_4a_ztf25aajznaa": {
            "oid": "ZTF25aajznaa",
            "host_name": "SDSS J163123.64+393735.4 (GLADE+ 16331728)",
            "ra_deg": 247.84850,
            "dec_deg": 39.62650,
            "ra_hms": "16:31:23.64",
            "dec_dms": "+39:37:35.4",
            "z": 0.2399,
            "dl_mpc": 1202.6,
            "nuclear_offset_arcsec": 0.29,
            "ztf_dr_n_total": 4437,
            "ztf_dr_delta_g": 0.982,
            "ztf_dr_delta_r": 0.545,
            "peak_mjd": 60750.5,
            "peak_date_utc": "2025-03-16",
            "alert_peak_r_ab": 19.91,
            "m_abs_r_peak": -20.26,
            "log10_l_opt_erg_s": 43.48,
            "neowise_onset_mjd": 60516.3,
            "neowise_dw2": 0.207,
            "neowise_t_dust_k": 643,
            "tns_30arcsec_status": "TNS_UNREPORTED",
            "radio_xray_agn_status": "CLEAN across 18 catalogs (VLASS/FIRST/NVSS/eRASS1/4XMM/Milliquas)",
            "classification": "Candidate Changing-Look AGN (CL-AGN) turn-on / Ambiguous Nuclear Transient (ANT)",
        },
        "rate_constraints": {
            "ea_all_mir_echoes_k2": gehrels_rate(2, eff_gal_yr_ea),
            "lirg_strong_mirongs_k2": gehrels_rate(2, eff_gal_yr_lirg),
            "lirg_all_flares_k3": gehrels_rate(3, eff_gal_yr_lirg),
            "combined_all_flares_k5": gehrels_rate(5, eff_gal_yr_total),
        },
    }

    canon_path = SUB_DIR / "canonical_manuscript_data.json"
    with open(canon_path, "w") as f:
        json.dump(canonical, f, indent=2)
    print(f"Saved {canon_path}")

    # Generate new unified figures
    build_fig1_discovery_space(scan_df, bench_df)
    build_fig2_cgcg009_multiband(visits_df, cgcg_val["vlass_4epoch_radio"], vlass_ctrl1, vlass_ctrl2, ztf_cgcg)
    build_fig4_cgcg009_spec_bpt()
    build_fig5_sdss_j112306_multiband(visits_df, ztf_sdss, sdss_vlass)

    # Copy already publication-grade validation figures into submission_package/figures/
    copies = [
        (CGCG_VAL_DIR / "cgcg009_neowise_diff_and_vlass_4epoch.png", FIG_DIR / "fig3_cgcg009_pixel_vlass_stamps.png"),
        (SDSS_VAL_DIR / "neowise_pixel_difference_imaging.png", FIG_DIR / "fig6_sdss_j112306_pixel_diff.png"),
        (SDSS_VAL_DIR / "sdss_dr17_ea_host_spectrum.png", FIG_DIR / "fig7_sdss_j112306_spectrum.png"),
        (C4A_DIR / "deep_vet" / "DEEP_VET_ZTF25aajznaa.png", FIG_DIR / "fig8_ztf25aajznaa_companion.png"),
    ]
    for src, dst in copies:
        shutil.copy2(src, dst)
        print(f"Copied {src.name} -> {dst.name}")

    print("\nALL TRACK 4 PUBLICATION ASSETS BUILT SUCCESSFULLY.")


if __name__ == "__main__":
    main()
