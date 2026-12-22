#!/usr/bin/env python3
"""
Campaign 4E — Publication-Grade Paper II Master Figures:
  Fig 1: Full-Population Resolution-Trap Audit (N=114), Host-Class Dichotomy (0/39 Seyferts,
         N=150), and Redshift-Controlled Mid-IR Amplitude (DelW2, p=0.034) Correlation.
  Fig 2: Complete 4-Epoch Same-Beam VLASS 3 GHz Outflow Atlas (2017–2025) & Complete
         Population Spectral Index (VLASS-SE / VLA) Stress Test of Canonical Fermi DSA.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import EXTRAGALACTIC_TRANSIENTS_DIR

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4e_full_mirong_radio_census"
PLOT_DIR = OUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def wilson_ci(k: int, n: int, z: float = 1.0) -> tuple[float, float]:
    """1-sigma (68%) Wilson score interval in percent."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (cen - half) * 100.0), min(100.0, (cen + half) * 100.0)


def make_fig1(df: pd.DataFrame, stats: dict) -> None:
    fig = plt.figure(figsize=(17.6, 5.9), dpi=165, facecolor="#0e1117")
    gs = fig.add_gridspec(1, 3, wspace=0.26, left=0.055, right=0.985, top=0.835, bottom=0.14)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.6)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.16, color="#8b949e")

    fig.suptitle(
        "CAMPAIGN 4E: COMPLETE 154-TARGET DUST-OBSCURED TDE & MirONG 30-YEAR RADIO CENSUS",
        color="#f0f4f8", fontsize=12.6, fontweight="bold", y=0.955,
    )
    fig.text(
        0.52, 0.903,
        "137 Jiang+21 MIRONGs + 18 Masterson+24 WTP TDEs + Track 4B (150 VLASS-Monitored, 114 ASKAP-Overlap, 100% Multi-Epoch Complete)",
        ha="center", color="#8b949e", fontsize=9.1,
    )

    # ------------------------------------------------------------------
    # PANEL A: Full-Population Resolution-Trap Audit (N=114 ASKAP Overlap)
    # ------------------------------------------------------------------
    ask = df[df["in_askap"] & (df["sample"] != "Optical_TDE_Bench")].copy()
    ask["alpha_best"] = ask["alpha_2021_raw"].fillna(ask["alpha_2024_raw"])
    sub = ask[ask["racs_best_totpk"].notna() & ask["alpha_best"].notna()].copy()

    ax1.axhspan(1.35, 5.0, color="#8b949e", alpha=0.11, zorder=1)
    ax1.axvspan(-3.6, -1.30, color="#ff7b72", alpha=0.06, zorder=1)
    ax1.axhline(1.35, color="#8b949e", ls="--", lw=1.1, zorder=2)
    ax1.axvline(-0.75, color="#58a6ff", ls="--", lw=1.1, label="Canonical DSA p=2.5 (α=−0.75)")
    ax1.axvline(-1.30, color="#ff7b72", ls=":", lw=1.1, label="Naive Steep Threshold (α=−1.30)")

    # Plot points
    for _, rw in sub.iterrows():
        nm = str(rw["name"])
        xv, yv = float(rw["alpha_best"]), float(rw["racs_best_totpk"])
        if yv > 4.4 or xv < -3.35:
            continue
        is_out = rw["final_class"] == "CONFIRMED_COMPACT_3GHz_OUTFLOW"
        is_agn = rw["final_class"] == "PERSISTENT_RADIO_AGN_VAR"
        is_steep_fp = (xv <= -1.30) and (not is_out)
        if nm == "CGCG_009-041":
            ax1.scatter([xv], [yv], c="#ff7b72", marker="*", s=230, edgecolors="#f0f4f8", lw=0.8, zorder=9)
        elif is_out:
            ax1.scatter([xv], [yv], c="#ffa657", marker="D", s=88, edgecolors="#f0f4f8", lw=0.8, zorder=8)
        elif is_agn:
            ax1.scatter([xv], [yv], c="#d2a8ff", marker="^", s=78, edgecolors="#f0f4f8", lw=0.8, zorder=7)
        elif is_steep_fp:
            ax1.scatter([xv], [yv], c="#8b949e", marker="x", s=46, lw=1.5, zorder=5)
        else:
            ax1.scatter([xv], [yv], c="#58a6ff", marker="o", s=38, alpha=0.8, edgecolors="#0e1117", lw=0.4, zorder=4)

    ax1.text(-3.28, 4.18, "RESOLUTION-TRAP FALSE POSITIVES\n16 / 17 (94.1%) of naive α ≤ −1.3 hits\nare extended SF host disks!",
             color="#f0f4f8", fontsize=7.6, fontweight="bold", va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#21262d", ec="#30363d", alpha=0.92))
    ax1.text(-3.28, 0.67, "COMPACT NUCLEAR ZONE", color="#3fb950", fontsize=7.4, fontweight="bold")
    ax1.annotate("CGCG 009-041\n(sole steep compact\noutflow: 1/17)", xy=(-1.58, 1.23), xytext=(-3.22, 1.72),
                 color="#ff7b72", fontsize=7.3, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#ff7b72", lw=1.1))
    ax1.annotate("WTP15acbuuv\n(16σ fade, DSA)", xy=(0.29, 1.01), xytext=(-0.18, 1.85),
                 color="#ffa657", fontsize=7.3, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#ffa657", lw=1.0))
    ax1.annotate("J134849\n(newborn\nLINER jet)", xy=(-0.53, 1.03), xytext=(-0.38, 2.55),
                 color="#d2a8ff", fontsize=7.0, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#d2a8ff", lw=0.9))

    ax1.set_xlim(-3.40, 0.72)
    ax1.set_ylim(0.55, 4.45)
    ax1.set_xlabel("Apparent Spectral Index α (RACS 10\"–14\" → VLASS 2.5\")")
    ax1.set_ylabel("ASKAP RACS Compactness (S_total / S_peak)")
    ax1.set_title("A. Full-Population Resolution Trap (94.1% FP Rate)", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=6.9, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # ------------------------------------------------------------------
    # PANEL B: Host-Class Outflow Rate (Full N=150 vs Volume-Limited z<0.07)
    # ------------------------------------------------------------------
    pop = df[df["in_vlass"] & (df["sample"] != "Optical_TDE_Bench")].copy()
    pop["is_out"] = pop["final_class"] == "CONFIRMED_COMPACT_3GHz_OUTFLOW"

    cats = [
        ("WTP Gold\n(Masterson+24)", lambda d: d["host_type"] == "WTP_Gold"),
        ("Non-AGN\n(SF/E+A/WTP_G)", lambda d: d["host_type"].astype(str).str.contains("Star-forming|WTP_Gold|E\\+A")),
        ("Composite /\nWTP Silver",  lambda d: d["host_type"].astype(str).str.contains("Composite|WTP_Silver")),
        ("LINER",                    lambda d: d["host_type"] == "LINER"),
        ("Seyfert\n(AGN Control)",   lambda d: d["host_type"] == "Seyfert"),
    ]
    x = np.arange(len(cats))
    w = 0.36
    pop_vl = pop[pop["z"] < 0.07]

    full_pcts, full_lo, full_hi, full_lbl = [], [], [], []
    vl_pcts, vl_lo, vl_hi, vl_lbl = [], [], [], []
    for _, fn in cats:
        s1 = pop[fn(pop)]
        k1, n1 = int(s1["is_out"].sum()), len(s1)
        p1 = 100.0 * k1 / max(n1, 1)
        lo1, hi1 = wilson_ci(k1, n1)
        full_pcts.append(p1); full_lo.append(p1 - lo1); full_hi.append(hi1 - p1); full_lbl.append(f"{k1}/{n1}")

        s2 = pop_vl[fn(pop_vl)]
        k2, n2 = int(s2["is_out"].sum()), len(s2)
        p2 = 100.0 * k2 / max(n2, 1)
        lo2, hi2 = wilson_ci(k2, n2)
        vl_pcts.append(p2); vl_lo.append(p2 - lo2); vl_hi.append(hi2 - p2); vl_lbl.append(f"{k2}/{n2}")

    b1 = ax2.bar(x - w/2, full_pcts, width=w, yerr=[full_lo, full_hi], capsize=3, color="#58a6ff", alpha=0.88,
                 edgecolor="#f0f4f8", lw=0.6, error_kw=dict(ecolor="#c9d1d9", lw=1.0), label="All VLASS (N = 150)")
    b2 = ax2.bar(x + w/2, vl_pcts, width=w, yerr=[vl_lo, vl_hi], capsize=3, color="#ffa657", alpha=0.92,
                 edgecolor="#f0f4f8", lw=0.6, error_kw=dict(ecolor="#c9d1d9", lw=1.0), label="Volume-Limited z < 0.07 (N = 48)")

    for i in range(len(cats)):
        ax2.text(x[i] - w/2, full_pcts[i] + full_hi[i] + 1.0, full_lbl[i], ha="center", va="bottom", color="#79c0ff", fontsize=7.1, fontweight="bold")
        ax2.text(x[i] + w/2, vl_pcts[i] + vl_hi[i] + 1.0, vl_lbl[i], ha="center", va="bottom", color="#ffa657", fontsize=7.1, fontweight="bold")

    ax2.annotate("SEYFERT DESERT:\n0 / 39 (0.0%)\nvs Non-Seyfert 10/111 (9.0%)\n(z<0.07: 8/37 = 21.6%)\nFisher p₁ = 0.044",
                 xy=(4.0, 2.5), xytext=(2.45, 51.0),
                 color="#ff7b72", fontsize=7.2, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#21262d", ec="#ff7b72", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#ff7b72", lw=1.1))

    ax2.set_xticks(x)
    ax2.set_xticklabels([c[0] for c in cats], fontsize=7.6)
    ax2.set_ylim(0, 64)
    ax2.set_ylabel("Luminous 3 GHz Outflow Rate (%) [1σ Wilson]")
    ax2.set_title("B. Radio Outflow Rate by Host Class (Seyfert Desert)", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.2, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # ------------------------------------------------------------------
    # PANEL C: Redshift vs Mid-IR Flare Amplitude (DelW2) — z-Controlled Correlation!
    # ------------------------------------------------------------------
    # Homogeneous Jiang+21 DelW2 sample (exact dataset used in the z-controlled Mann-Whitney U test!)
    p3 = pop[pop["DelW2"].notna() & pop["z"].notna()].copy()

    q_non = p3[(~p3["is_out"]) & (p3["host_type"] != "Seyfert")]
    q_sey = p3[(~p3["is_out"]) & (p3["host_type"] == "Seyfert")]
    o_all = p3[p3["is_out"]]

    ax3.axvspan(0.0, 0.08, color="#3fb950", alpha=0.06, zorder=1)
    ax3.axvline(0.08, color="#3fb950", ls="--", lw=1.0, alpha=0.8)
    ax3.text(0.005, 3.38, "VLASS Sensitive Volume\n(z < 0.08: ΔW2 p = 0.034)", color="#3fb950", fontsize=7.3, fontweight="bold", va="top")

    ax3.scatter(q_non["z"], q_non["DelW2"], c="#6e7681", s=26, alpha=0.65, label="Radio-Quiet Non-Seyfert (Jiang+21)", zorder=3)
    ax3.scatter(q_sey["z"], q_sey["DelW2"], c="#58a6ff", marker="x", s=34, alpha=0.75, lw=1.1, label="Radio-Quiet Seyfert (0 outflows)", zorder=4)
    ax3.scatter(o_all["z"], o_all["DelW2"], c="#ffa657", marker="D", s=78, edgecolors="#f0f4f8", lw=0.8, label="Confirmed 3 GHz Outflow (n=7)", zorder=7)

    # Clean labels for outflow points
    c_lbl = {
        "J154843.06+220812.6": (+0.005, -0.17, "VT J1548", "#ffa657"),
        "J144227.57+555846.3": (+0.006, +0.02, "J144227", "#ffa657"),
        "J083536.49+493542.7": (-0.006, +0.11, "J083536", "#ffa657"),
        "J155437.26+525526.4": (+0.005, +0.10, "J155437", "#ffa657"),
        "J114922.02+544151.4": (+0.006, -0.05, "J114922", "#ffa657"),
        "J113355.93+670107.0": (+0.006, -0.09, "J113355", "#ffa657"),
        "J132259.94+330121.9": (+0.006, -0.05, "J132259", "#ffa657"),
    }
    for _, rw in o_all.iterrows():
        nm = str(rw["name"])
        if nm in c_lbl:
            dx, dy, txt, col = c_lbl[nm]
            ax3.text(float(rw["z"]) + dx, float(rw["DelW2"]) + dy, txt, color=col, fontsize=6.9, fontweight="bold", zorder=8)

    # Median horizontal lines inside z < 0.08
    ax3.hlines(1.35, 0.005, 0.078, colors="#ffa657", linestyles=":", lw=1.4)
    ax3.hlines(0.83, 0.005, 0.078, colors="#8b949e", linestyles=":", lw=1.2)
    ax3.text(0.112, 1.54, "Outflow med = 1.35 mag", color="#ffa657", fontsize=6.8, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="#0e1117", ec="#ffa657", alpha=0.85))
    ax3.text(0.112, 0.90, "Quiet med = 0.83 mag", color="#8b949e", fontsize=6.8,
             bbox=dict(boxstyle="round,pad=0.2", fc="#0e1117", ec="#30363d", alpha=0.85))

    ax3.set_xlim(0.0, 0.24)
    ax3.set_ylim(0.35, 3.48)
    ax3.set_xlabel("Host Galaxy Redshift z")
    ax3.set_ylabel("Mid-IR Flare Amplitude ΔW2 (mag)")
    ax3.set_title("C. High-Amplitude IR Eruptions Drive Radio Outflows", fontsize=9.8, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=6.9, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    out = PLOT_DIR / "fig1_4e_population_census_and_host_dichotomy.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2(df: pd.DataFrame) -> None:
    from astropy.cosmology import FlatLambdaCDM
    import astropy.units as u
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3)

    upg_p = OUT_DIR / "campaign_4e_archival_upgrades.json"
    upg = json.loads(upg_p.read_text()) if upg_p.exists() else {}
    ir_onset_map = {r["name"]: float(r["yr_ir_onset"]) for r in upg.get("upgrade1_neowise_delays", []) if r.get("yr_ir_onset") is not None}
    # Use Campaign 4C exact reverberation t0=2016.36 for CGCG 009-041 and published onset for TDE 2018hyz
    ir_onset_map["CGCG_009-041"] = 2016.36
    ir_onset_map["TDE_2018hyz_Bench"] = 2018.85

    fig = plt.figure(figsize=(18.4, 6.4), dpi=165, facecolor="#0e1117")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.02, 1.05], wspace=0.35, left=0.048, right=0.985, top=0.835, bottom=0.13)
    ax1, ax_dt, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])

    for ax in (ax1, ax_dt, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.4)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.16, color="#8b949e")

    fig.suptitle(
        "CAMPAIGN 4E: 4-EPOCH VLASS ATLAS, EXACT IR-TO-RADIO DELAY TIMING & SHOCK-PHYSICS TEST OF FERMI DSA",
        color="#f0f4f8", fontsize=12.4, fontweight="bold", y=0.955,
    )
    fig.text(
        0.52, 0.902,
        "10 Confirmed Compact Dust-Obscured TDE/MirONG Outflows (6 Newly Proven VLASS Transients, In-Tile Control Verified) + Newborn LINER Jet + TDE 2018hyz",
        ha="center", color="#8b949e", fontsize=8.9,
    )

    # ------------------------------------------------------------------
    # PANEL A: 4-Epoch VLASS 3 GHz Flux Light Curves (Calendar Year)
    # PANEL B (ax_dt): Canonical TDE Luminosity nu*L_nu vs Exact Delay Time dt (yr since IR onset!)
    # ------------------------------------------------------------------
    sel_names = [
        ("WTP14adeqka",         "WTP14adeqka (Gold)",       "#58a6ff", "s", "-"),
        ("TDE_2018hyz_Bench",   "TDE 2018hyz (Opt bench)",  "#8b949e", "o", "--"),
        ("WTP15acbuuv",         "WTP15acbuuv (Gold)",       "#ffa657", "D", "-"),
        ("J134849.38+155902.0", "J134849 (LINER jet)",      "#d2a8ff", "^", "--"),
        ("J154843.06+220812.6", "VT J1548 (Comp)",          "#3fb950", "^", "-"),
        ("J113355.93+670107.0", "J113355 [NEW var]",        "#ffdf5d", "v", "-"),
        ("CGCG_009-041",        "CGCG 009-041 (STEEP)",     "#ff7b72", "*", "-"),
        ("J155437.26+525526.4", "J155437 [NEW TDE]",        "#79c0ff", "p", "-"),
        ("J144227.57+555846.3", "J144227 [NEW var]",        "#56d364", "h", "-"),
        ("J132259.94+330121.9", "J132259 [NEW TDE]",        "#f778ba", "d", "-"),
        ("J114922.02+544151.4", "J114922 [NEW SF TDE]",     "#a5d6ff", "P", "-"),
        ("J083536.49+493542.7", "J083536 [NEW TDE]",        "#f0883e", "<", "-"),
    ]
    dmap = df.set_index("name")
    ax_dt.axvspan(2.0, 6.0, color="#3fb950", alpha=0.07, zorder=1)
    ax_dt.text(4.0, 4.2e40, "Cendes+24 Optical TDE\nDelayed-Outflow Window\n(Δt ≈ 2–6 yr)",
               ha="center", va="top", color="#3fb950", fontsize=7.2, fontweight="bold")

    for nm, lbl, col, mk, ls in sel_names:
        r = dmap.loc[nm]
        z_v = float(r["z"])
        dl_cm = cosmo.luminosity_distance(z_v).to(u.cm).value
        fac_lum = 4.0 * math.pi * dl_cm * dl_cm * 3.0e9 * 1e-26  # mJy -> nu*L_nu (erg/s)
        t0_yr = ir_onset_map.get(nm, np.nan)
        xs, ys, ye, dts, lums, lerr = [], [], [], [], [], []
        for c in [1, 2, 3, 4]:
            if pd.notna(r[f"VLASS{c}_pk"]) and pd.notna(r[f"VLASS{c}_mjd"]):
                yr = 2000.0 + (float(r[f"VLASS{c}_mjd"]) - 51544.5) / 365.25
                pk = float(r[f"VLASS{c}_pk"])
                re_ = float(r[f"VLASS{c}_rms"])
                xs.append(yr); ys.append(pk); ye.append(re_)
                if np.isfinite(t0_yr):
                    dts.append(max(yr - t0_yr, 0.2)); lums.append(pk * fac_lum); lerr.append(re_ * fac_lum)
        lw_v = 2.2 if nm == "CGCG_009-041" else (1.6 if ls == "-" else 1.2)
        ms_v = 9.0 if mk == "*" else 5.2
        ax1.errorbar(xs, ys, yerr=ye, marker=mk, ms=ms_v, lw=lw_v, ls=ls, color=col, capsize=2.0,
                     alpha=0.95 if ls == "-" else 0.78, label=lbl, zorder=10 if nm == "CGCG_009-041" else 6)
        if dts:
            ax_dt.errorbar(dts, lums, yerr=lerr, marker=mk, ms=ms_v, lw=lw_v, ls=ls, color=col, capsize=2.0,
                           alpha=0.95 if ls == "-" else 0.78, zorder=10 if nm == "CGCG_009-041" else 6)

    ax1.set_yscale("log")
    ax1.set_xlim(2017.2, 2026.5)
    ax1.set_ylim(0.10, 650.0)
    ax1.set_xlabel("VLASS Observation Year (Same ~2.5\" Beam)")
    ax1.set_ylabel("3.0 GHz Nuclear Peak Flux Density (mJy/beam)")
    ax1.set_title("A. 4-Epoch VLASS 3 GHz Atlas (All 12 Variables)", fontsize=9.5, fontweight="bold")
    ax1.legend(loc="upper left", ncol=2, fontsize=6.1, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9", columnspacing=0.6)

    # Panel B formatting & clean key labels
    ax_dt.set_yscale("log")
    ax_dt.set_xlim(0.4, 12.6)
    ax_dt.set_ylim(2.2e37, 6.0e40)
    ax_dt.set_xlabel("Delay Since NEOWISE-R IR Flare Onset Δt (yr)")
    ax_dt.set_ylabel("3.0 GHz Radio Luminosity νL_ν (erg s⁻¹)")
    ax_dt.set_title("B. Radio Luminosity vs. Exact IR-to-Radio Delay Δt", fontsize=9.5, fontweight="bold")
    ax_dt.text(8.1, 2.5e40, "J134849\n(AGN jet)", color="#d2a8ff", fontsize=6.8, fontweight="bold")
    ax_dt.text(7.5, 5.5e39, "TDE 2018hyz", color="#8b949e", fontsize=6.8, fontweight="bold")
    ax_dt.text(7.5, 1.4e39, "WTP14adeqka", color="#58a6ff", fontsize=6.8, fontweight="bold")
    ax_dt.text(0.8, 7.6e38, "WTP15acbuuv", color="#ffa657", fontsize=6.7, fontweight="bold")
    ax_dt.text(4.3, 1.65e39, "J132259", color="#f778ba", fontsize=6.7, fontweight="bold")
    ax_dt.text(0.7, 1.5e38, "CGCG 009-041", color="#ff7b72", fontsize=6.7, fontweight="bold")
    ax_dt.text(6.1, 3.6e38, "J114922 (SF)", color="#a5d6ff", fontsize=6.7, fontweight="bold")

    # ------------------------------------------------------------------
    # PANEL C (ax2): Forest Plot of Same-Beam Spectral Index alpha (Testing Canonical Fermi DSA!)
    # ------------------------------------------------------------------
    spec_rows = [
        ("J113355 (VLASS2.1→3.1 SE)",          +0.47, 0.27, "#ffdf5d", "v", "SSA"),
        ("J132259 (VLASS2.1 SE, peak)",        +0.46, 0.49, "#f778ba", "d", "SSA"),
        ("J134849 (VLASS3.2 SE, jet)",         +0.34, 0.09, "#d2a8ff", "^", "SSA"),
        ("WTP14adeqka (VLASS1.2 SE)",          +0.32, 0.02, "#58a6ff", "s", "SSA"),
        ("VT J1548 (VLASS3.1 SE, pk)",         +0.24, 0.25, "#3fb950", "^", "SSA"),
        ("TDE 2018hyz (VLASS3.1 SE)",          +0.12, 0.05, "#8b949e", "o", "SSA"),
        ("J114922 (VLASS2.1 SE, SF)",          -0.08, 0.82, "#a5d6ff", "P", "SSA"),
        ("J155437 (VLASS3.1 SE, fade)",        -0.62, 0.64, "#79c0ff", "p", "DSA"),
        ("WTP14adeqka (Golay+25 VLA)",         -0.66, 0.05, "#58a6ff", "s", "DSA"),
        ("WTP15acbuuv (Wołowska+24)",          -0.75, 0.06, "#ffa657", "D", "DSA"),
        ("J083536 (VLASS2.2 SE, fade)",        -0.88, 0.69, "#f0883e", "<", "DSA"),
        ("J144227 (VLASS3.1 SE, fade)",        -1.04, 0.51, "#56d364", "h", "DSA"),
        ("CGCG 009-041 (VLASS-SE ×2)",         -1.44, 0.39, "#ff7b72", "*", "OUTLIER"),
        ("CGCG 009-041 (0.9–3 GHz)",           -2.34, 0.52, "#ff7b72", "*", "OUTLIER"),
    ]

    ax2.axvspan(0.0, 1.3, color="#3fb950", alpha=0.07, label="Optically Thick SSA (α > 0)")
    ax2.axvspan(-1.00, -0.50, color="#58a6ff", alpha=0.11, label="Canonical Fermi DSA (p = 2–3)")
    ax2.axvspan(-3.1, -1.35, color="#ff7b72", alpha=0.09, label="Thermal / Cutoff (α < −1.35)")
    ax2.axvline(-0.75, color="#58a6ff", ls="--", lw=1.2)
    ax2.axvline(-1.25, color="#d2a8ff", ls=":", lw=1.1, label="DSA + Cont. Cool (α = −1.25)")
    ax2.axvline(0.0, color="#3fb950", ls="-", lw=0.8, alpha=0.5)

    y_pos = np.arange(len(spec_rows))[::-1]
    for yi, (lbl, aval, aerr, col, mk, reg) in zip(y_pos, spec_rows):
        ax2.errorbar([aval], [yi], xerr=[aerr], fmt=mk, color=col,
                     ms=9.8 if mk == "*" else 5.8, lw=1.8 if reg == "OUTLIER" else 1.3,
                     capsize=2.8, markeredgecolor="#f0f4f8", markeredgewidth=0.6, zorder=7)

    ax2.text(-2.98, 12.6, "9 / 10 (90%) OF OUTFLOWS\nOBEY CANONICAL SSA + DSA\n(p ≈ 2.3–2.6, α ∈ [−1.0, +0.5])",
             color="#e6edf3", fontsize=7.0, fontweight="bold", va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#21262d", ec="#58a6ff", lw=0.9))
    ax2.text(-1.02, 1.35, "SOLE OUTLIER (1/10):\nCGCG 009-041 (ΔBIC=−71)\nThermal / exp-cutoff!",
             color="#ff7b72", fontsize=6.9, fontweight="bold", va="top",
             bbox=dict(boxstyle="round,pad=0.3", fc="#21262d", ec="#ff7b72", lw=0.9))

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in spec_rows], fontsize=7.1)
    ax2.set_xlim(-3.10, 1.15)
    ax2.set_ylim(-0.9, len(spec_rows) - 0.1)
    ax2.set_xlabel("Same-Beam Radio Spectral Index α (F_ν ∝ ν^α)")
    ax2.set_title("C. Population Spectral Index Audit (10/10 Measured)", fontsize=9.5, fontweight="bold")
    ax2.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=6.2, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    out = PLOT_DIR / "fig2_4e_outflow_lightcurves_and_dsa_physics.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    df = pd.read_csv(OUT_DIR / "full_mirong_radio_census_final.csv")
    stats = json.loads((OUT_DIR / "campaign_4e_verified_stats.json").read_text())
    make_fig1(df, stats)
    make_fig2(df)


if __name__ == "__main__":
    main()
