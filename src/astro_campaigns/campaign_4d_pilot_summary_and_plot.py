#!/usr/bin/env python3
"""
Campaign 4D Pilot — Final Synthesis, Complete 18/18 Masterson+24 WTP Census Table,
Pilot Verdict JSON, and Publication-Grade 3-Panel Diagnostic Figure.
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

OUT_DIR = EXTRAGALACTIC_TRANSIENTS_DIR / "4d_mirong_radio_population_pilot"
PLOT_DIR = OUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def build_complete_wtp18_table() -> pd.DataFrame:
    """Assemble the complete 18/18 Masterson+24 Gold+Silver dust-obscured TDE radio census."""
    df_aud = pd.read_csv(OUT_DIR / "pilot_stage2_resolution_audit.csv")
    df_s2 = pd.read_csv(OUT_DIR / "pilot_stage2_4epoch_vlass_askap_table.csv")
    aud_map = df_aud.set_index("name").to_dict(orient="index")
    s2_map = df_s2.set_index("name").to_dict(orient="index")

    rows = []
    # 10 Overlap WTPs (-40 < Dec < +40) from Stage 2 + Resolution Audit
    for nm in ["WTP14abnpgk", "WTP14acnjbu", "WTP14adbjsh", "WTP15acbuuv", "WTP16aatsnw",
               "WTP17aaldjb", "WTP17aalzpx", "WTP17aamzew", "WTP18aajkmk", "WTP18aampwj"]:
        s = s2_map[nm]
        a = aud_map[nm]
        cls = "CONFIRMED_TDE_OUTFLOW" if nm == "WTP15acbuuv" else (
            "RESOLVED_HOST_DISK_ARTIFACT" if nm == "WTP14adbjsh" else a["verdict"]
        )
        rows.append({
            "name": nm,
            "footprint": "ASKAP+VLASS",
            "z": s["z"],
            "nvss_1p4_mjy": a["nvss_cat"] if pd.notna(a["nvss_cat"]) else a["nvss_forced"],
            "racs_mid_mjy": a["racs_mid"],
            "racs_low2_mjy": a["racs_low2"],
            "racs_tot_pk": a["RACS_tot_pk"],
            "VLASS1": s["VLASS1"],
            "VLASS2": s["VLASS2"],
            "VLASS3": s["VLASS3"],
            "VLASS4": s["VLASS4"],
            "vlass_var_sig": s["vlass_var_sig"],
            "classification": cls,
        })

    # 5 Northern WTPs (Dec >= +40, VLASS only) from direct 4-epoch CADC FITS audit
    north_rows = [
        {"name": "WTP14adbwvs", "footprint": "VLASS_North", "z": 0.0249, "nvss_1p4_mjy": np.nan, "racs_mid_mjy": np.nan, "racs_low2_mjy": np.nan, "racs_tot_pk": np.nan,
         "VLASS1": 0.25, "VLASS2": 0.47, "VLASS3": 0.37, "VLASS4": 0.50, "vlass_var_sig": 1.5, "classification": "QUIET_OR_STEADY_HOST"},
        {"name": "WTP14adeqka", "footprint": "VLASS_North", "z": 0.0190, "nvss_1p4_mjy": 5.7, "racs_mid_mjy": np.nan, "racs_low2_mjy": np.nan, "racs_tot_pk": np.nan,
         "VLASS1": 26.09, "VLASS2": 66.09, "VLASS3": 29.36, "VLASS4": np.nan, "vlass_var_sig": 226.1, "classification": "CONFIRMED_TDE_OUTFLOW (Golay+25, p=2.31)"},
        {"name": "WTP15acbgpn", "footprint": "VLASS_North", "z": 0.0337, "nvss_1p4_mjy": 9.7, "racs_mid_mjy": np.nan, "racs_low2_mjy": np.nan, "racs_tot_pk": np.nan,
         "VLASS1": 3.21, "VLASS2": 3.98, "VLASS3": 3.70, "VLASS4": 3.13, "vlass_var_sig": 3.8, "classification": "PERSISTENT_RADIO_AGN_MILD_VAR"},
        {"name": "WTP17aanbso", "footprint": "VLASS_North", "z": 0.0469, "nvss_1p4_mjy": np.nan, "racs_mid_mjy": np.nan, "racs_low2_mjy": np.nan, "racs_tot_pk": np.nan,
         "VLASS1": 0.17, "VLASS2": 0.20, "VLASS3": 0.09, "VLASS4": 0.12, "vlass_var_sig": 0.7, "classification": "QUIET_OR_STEADY_HOST"},
        {"name": "WTP18aamced", "footprint": "VLASS_North", "z": 0.0367, "nvss_1p4_mjy": np.nan, "racs_mid_mjy": np.nan, "racs_low2_mjy": np.nan, "racs_tot_pk": np.nan,
         "VLASS1": 0.21, "VLASS2": 0.18, "VLASS3": 0.17, "VLASS4": np.nan, "vlass_var_sig": 0.2, "classification": "QUIET_OR_STEADY_HOST"},
    ]
    # 3 Deep-South WTPs (Dec <= -40, ASKAP only)
    south_rows = [
        {"name": "WTP15abymdq", "footprint": "ASKAP_South", "z": 0.0374, "nvss_1p4_mjy": np.nan, "racs_mid_mjy": np.nan, "racs_low2_mjy": 11.18, "racs_tot_pk": 20.96,
         "VLASS1": np.nan, "VLASS2": np.nan, "VLASS3": np.nan, "VLASS4": np.nan, "vlass_var_sig": np.nan, "classification": "RESOLVED_HOST_DISK_ARTIFACT"},
        {"name": "WTP16aaqrcr", "footprint": "ASKAP_South", "z": 0.0151, "nvss_1p4_mjy": np.nan, "racs_mid_mjy": 3.56, "racs_low2_mjy": 2.19, "racs_tot_pk": 3.90,
         "VLASS1": np.nan, "VLASS2": np.nan, "VLASS3": np.nan, "VLASS4": np.nan, "vlass_var_sig": np.nan, "classification": "RESOLVED_HOST_DISK_ARTIFACT"},
        {"name": "WTP17aamoxe", "footprint": "ASKAP_South", "z": 0.0420, "nvss_1p4_mjy": np.nan, "racs_mid_mjy": 1.80, "racs_low2_mjy": 1.83, "racs_tot_pk": 1.68,
         "VLASS1": np.nan, "VLASS2": np.nan, "VLASS3": np.nan, "VLASS4": np.nan, "vlass_var_sig": np.nan, "classification": "RESOLVED_HOST_DISK_ARTIFACT"},
    ]
    df_wtp18 = pd.DataFrame(rows + north_rows + south_rows).sort_values("name").reset_index(drop=True)
    df_wtp18.to_csv(OUT_DIR / "masterson24_wtp_18_complete_census.csv", index=False)
    return df_wtp18


def make_pilot_figure(df_aud: pd.DataFrame, full_audit: dict) -> None:
    """Create publication-grade 3-panel pilot figure with zero label overlap."""
    fig = plt.figure(figsize=(17.2, 5.8), dpi=165, facecolor="#0e1117")
    gs = fig.add_gridspec(1, 3, wspace=0.25, left=0.055, right=0.985, top=0.84, bottom=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.6)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.17, color="#8b949e")

    fig.suptitle(
        "CAMPAIGN 4D PILOT: RESOLUTION-PROOF RADIO CENSUS & DSA STRESS TEST OF DUST-OBSCURED TDEs",
        color="#f0f4f8", fontsize=12.4, fontweight="bold", y=0.955,
    )
    fig.text(
        0.52, 0.905,
        "18/18 Masterson+24 WTP TDEs + 104 Jiang+21/Track 4B MirONGs | 1995 NVSS 45\" Forced + ASKAP RACS Compactness + 4-Epoch VLASS (2018–2025)",
        ha="center", color="#8b949e", fontsize=9.1,
    )

    # ------------------------------------------------------------------
    # PANEL A: The Resolution-Trap Audit (RACS S_tot/S_peak vs Apparent alpha)
    # ------------------------------------------------------------------
    sub = df_aud[df_aud["RACS_tot_pk"].notna() & (df_aud["alpha_2021"].notna() | df_aud["alpha_2024"].notna())].copy()
    sub["alpha_best"] = sub["alpha_2021"].fillna(sub["alpha_2024"])
    # Exclude WTP14adbjsh from plot clutter? No, clamp/annotate it with an arrow at the top-left!
    ax1.axhspan(1.35, 5.2, color="#8b949e", alpha=0.11, zorder=1)
    ax1.axhline(1.35, color="#8b949e", ls="--", lw=1.1, zorder=2)
    ax1.axvline(-0.75, color="#58a6ff", ls="--", lw=1.1, alpha=0.85, label="Canonical DSA p=2.5 (α = −0.75)")
    ax1.axvline(-1.25, color="#d2a8ff", ls=":", lw=1.1, alpha=0.85, label="DSA + Cool (α = −1.25)")
    ax1.text(-2.15, 3.88, "RESOLVED HOST-DISK TRAP\n(RACS 10\"–14\" > VLASS 2.5\"\n→ fake ultra-steep α!)",
             color="#8b949e", fontsize=7.5, style="italic", va="top")
    ax1.text(-3.28, 0.72, "COMPACT NUCLEAR ZONE", color="#3fb950", fontsize=7.5, fontweight="bold")

    # Hand-tuned clean label offsets for key points (zero overlaps!)
    label_offsets = {
        "CGCG_009-041":        (-0.26, -0.27, "CGCG 009-041\n(8.2σ fade)", "#ff7b72"),
        "WTP15acbuuv":         (-0.48, +0.16, "WTP15acbuuv\n(38.3σ fade)", "#ffa657"),
        "J010320.42+140149.8": (+0.10, +0.10, "J010320\n(NVSS=3.5mJy)", "#8b949e"),
        "WTP16aatsnw":         (-0.18, -0.34, "WTP16aatsnw\n(disk)", "#8b949e"),
        "WTP18aajkmk":         (+0.08, +0.10, "WTP18aajkmk", "#8b949e"),
        "WTP17aalzpx":         (-0.88, -0.04, "WTP17aalzpx", "#8b949e"),
        "IC_1011":             (+0.08, +0.06, "IC 1011\n(disk)", "#8b949e"),
        "J140950.27+105740.2": (-0.65, +0.08, "J140950", "#8b949e"),
        "J215648.45+004110.6": (+0.07, +0.08, "J215648\n(Seyfert)", "#58a6ff"),
        "WTP18aampwj":         (-1.05, +0.02, "WTP18aampwj\n(steady host)", "#79c0ff"),
    }

    for _, rw in sub.iterrows():
        nm = str(rw["name"])
        xv = float(rw["alpha_best"])
        yv = float(rw["RACS_tot_pk"])
        if nm == "WTP14adbjsh":
            # Out of range (alpha=-5.3, tot/pk=22.5) — annotate cleanly in upper-left corner
            ax1.annotate("WTP14adbjsh (α=−5.3, S_tot/S_pk=22.5, spiral)",
                         xy=(-3.38, 4.35), xytext=(-3.25, 4.35), color="#8b949e", fontsize=6.9,
                         arrowprops=dict(arrowstyle="->", color="#8b949e", lw=0.8), va="center")
            continue
        is_conf = rw["verdict"] == "CONFIRMED_COMPACT_3GHz_OUTFLOW"
        is_ext = (yv >= 1.35) or ("ARTIFACT" in str(rw["verdict"]))
        col = "#ff7b72" if nm == "CGCG_009-041" else ("#ffa657" if is_conf else ("#6e7681" if is_ext else "#58a6ff"))
        mk = "*" if nm == "CGCG_009-041" else ("D" if is_conf else ("x" if is_ext else "o"))
        sz = 210 if nm == "CGCG_009-041" else (85 if is_conf else 45)
        if mk == "x":
            ax1.scatter([xv], [yv], c=col, marker=mk, s=sz, lw=1.4, zorder=4)
        else:
            ax1.scatter([xv], [yv], c=col, marker=mk, s=sz, edgecolors="#f0f4f8", lw=0.8, zorder=7 if is_conf else 4)
        if nm in label_offsets:
            dx, dy, txt, tcol = label_offsets[nm]
            ax1.text(xv + dx, yv + dy, txt, color=tcol, fontsize=7.0,
                     fontweight="bold" if is_conf else "normal", zorder=8)

    ax1.set_xlim(-3.45, 0.85)
    ax1.set_ylim(0.60, 4.65)
    ax1.set_xlabel("Apparent Spectral Index α (RACS 10\"–14\" → VLASS 2.5\")")
    ax1.set_ylabel("ASKAP RACS Compactness (S_total / S_peak)")
    ax1.set_title("A. Resolution-Trap Audit (9/10 Steep Hits = Host Disks)", fontsize=9.8, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.1, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # ------------------------------------------------------------------
    # PANEL B: 4-Epoch Same-Beam VLASS 3 GHz Light Curves (ALL 4 Confirmed TDEs + Control)
    # ------------------------------------------------------------------
    curves = [
        ("WTP14adeqka (226σ, Golay+25, p=2.31)", [2019.28, 2021.92, 2024.47], [26.09, 66.09, 29.36], [0.12, 0.13, 0.14], "#58a6ff", "s", "-"),
        ("WTP15acbuuv (38.3σ fade, −90%)",       [2018.08, 2020.72, 2023.20, 2025.84], [9.69, 5.60, 1.28, 0.96], [0.14, 0.16, 0.14, 0.16], "#ffa657", "D", "-"),
        ("VT J1548 (14.6σ delayed rise/fall)",   [2017.74, 2020.54, 2023.04, 2025.66], [0.34, 1.43, 3.47, 1.86], [0.11, 0.13, 0.18, 0.14], "#3fb950", "^", "-"),
        ("CGCG 009-041 (8.2σ fade, −60%)",       [2018.01, 2020.70, 2023.08, 2025.87], [2.98, 1.73, 1.23, 1.20], [0.15, 0.15, 0.14, 0.16], "#ff7b72", "*", "-"),
        ("WTP15acbgpn (pre-flare AGN control)",  [2017.90, 2020.65, 2023.16, 2025.79], [3.21, 3.98, 3.70, 3.13], [0.14, 0.17, 0.13, 0.15], "#8b949e", "o", "--"),
    ]
    for lbl, xs, ys, ye, col, mk, ls in curves:
        ax2.errorbar(xs, ys, yerr=ye, marker=mk, ms=8.5 if mk == "*" else 5.8, lw=2.0 if ls == "-" else 1.2,
                     ls=ls, color=col, capsize=2.5, label=lbl, zorder=6 if ls == "-" else 3)
    ax2.set_yscale("log")
    ax2.set_xlim(2017.3, 2026.4)
    ax2.set_ylim(0.22, 480.0)
    ax2.set_xlabel("VLASS Observation Year (Same ~2.5\" Beam)")
    ax2.set_ylabel("3.0 GHz Nuclear Peak Flux (mJy/beam)")
    ax2.set_title("B. All 4 Confirmed Compact Dust-Obscured TDE Outflows", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.0, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # ------------------------------------------------------------------
    # PANEL C: Late-Time (t = 5–10 yr) Broadband SED Physics Comparison!
    #   WTP15acbuuv (2020-21 peak vs 2023-25 crash) + CGCG 009-041 (2021-25) vs DSA p=2.5 slope!
    # ------------------------------------------------------------------
    nu_grid = np.logspace(np.log10(0.75), np.log10(4.2), 120)
    # 1. WTP15acbuuv Early (2020-21, t=5.0-6.3 yr): 0.89(3.51), 1.37(4.37), 1.66(4.32), 3.00(5.60)
    ax3.errorbar([0.888, 1.368, 1.656, 3.00], [3.505, 4.372, 4.316, 5.596],
                 yerr=[1.01, 0.46, 0.59, 0.32], fmt="o--", color="#ffdf5d", ms=5.5, lw=1.4, capsize=2.5,
                 label="WTP15acbuuv (2019–21, t=4–6 yr: SSA peak)")
    # 2. WTP15acbuuv Late (2023-25, t=7.5-10.1 yr): 0.944(3.37), 3.00(1.28 -> 0.96)
    ax3.errorbar([0.944, 3.00, 3.08], [3.368, 1.275, 0.955],
                 yerr=[0.42, 0.16, 0.17], fmt="D-", color="#ffa657", ms=6.2, lw=2.0, capsize=2.5,
                 label="WTP15acbuuv (2023–25, t=7.5–10 yr: 3 GHz crash!)")
    # 3. CGCG 009-041 Late (2021-25, t=5-9 yr): 0.888(6.21 VAST), 0.944(5.80), 1.368(5.91), 3.00(1.73 -> 1.20)
    ax3.errorbar([0.888, 0.944, 1.368, 3.00], [6.21, 5.802, 5.908, 1.21],
                 yerr=[0.35, 0.42, 0.48, 0.15], fmt="*-", color="#ff7b72", ms=9.0, lw=2.0, capsize=2.5,
                 label="CGCG 009-041 (2020–25, t=5–9 yr: DSA fails, ΔBIC=−71)")

    # Reference slopes anchored cleanly:
    # (a) Canonical Fermi DSA p=2.5 (alpha = -0.75) anchored at CGCG 0.94 GHz = 5.8 mJy
    ax3.plot(nu_grid, 5.80 * (nu_grid / 0.944) ** (-0.75), color="#58a6ff", ls="--", lw=1.4,
             label="Canonical DSA p=2.5 (α = −0.75, WTP14adeqka)")
    # (b) Exponential cutoff / thermal slope (alpha ~ -1.8) anchored at CGCG 1.37 GHz = 5.9 mJy
    ax3.plot(nu_grid, 6.20 * (nu_grid / 1.0) ** (-0.75) * np.exp(-nu_grid / 1.8), color="#d2a8ff", ls=":", lw=1.6,
             label="Aged Cutoff / Thermal Synchrotron (ν_cut ≈ 1.8 GHz)")

    ax3.annotate("0.9 GHz stays FLAT\nwhile 3 GHz crashes!", xy=(0.94, 3.32), xytext=(0.82, 1.65),
                 color="#ffa657", fontsize=7.4, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#ffa657", lw=1.0))

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(0.75, 3.7)
    ax3.set_ylim(0.32, 15.0)
    ax3.set_xticks([0.9, 1.4, 2.0, 3.0])
    ax3.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax3.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax3.set_xlabel("Observing Frequency ν (GHz)")
    ax3.set_ylabel("Flux Density (mJy)")
    ax3.set_title("C. Dual Late-Time 0.9 GHz Plateau vs 3 GHz Crash", fontsize=9.8, fontweight="bold")
    ax3.legend(loc="lower left", fontsize=6.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    out_png = PLOT_DIR / "fig1_pilot_mirong_radio_population.png"
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved polished 3-panel pilot figure to {out_png}")


def main() -> None:
    df_wtp18 = build_complete_wtp18_table()
    df_aud = pd.read_csv(OUT_DIR / "pilot_stage2_resolution_audit.csv")
    full_audit = json.loads((OUT_DIR / "pilot_stage2_full_audit.json").read_text())

    make_pilot_figure(df_aud, full_audit)

    summary = {
        "campaign": "4d_mirong_radio_population_pilot",
        "sample_sizes": {
            "masterson24_wtp_total": 18,
            "masterson24_wtp_vlass_monitored": 15,
            "masterson24_wtp_askap_overlap": 13,
            "jiang21_plus_track4b_askap_overlap": 104,
            "stage2_deep_4epoch_vlass_audited": 30,
        },
        "masterson24_wtp_outflow_rate": {
            "confirmed_luminous_3ghz_outflows": 2,
            "vlass_monitored_denominator": 15,
            "rate_percent": 13.3,
            "sources": ["WTP14adeqka (226σ, Golay+25)", "WTP15acbuuv (38.3σ fade, this pilot)"],
            "marginal_agn_control": "WTP15acbgpn (3.8σ mild var on 9.7 mJy pre-flare NVSS AGN)",
        },
        "resolution_trap_discovery": {
            "naive_steep_alpha_candidates": 10,
            "confirmed_extended_host_disk_artifacts": 9,
            "false_positive_rate_percent": 90.0,
            "diagnosis": "ASKAP RACS (10\"-25\" beam) recovers extended 2-30 mJy star-forming host disks hiding near/below NVSS 2.5 mJy catalog completeness that are resolved out by VLASS (2.5\") and partially by FIRST (5.4\"), creating artificial ultra-steep alpha = -1.5 to -5.3.",
            "solution": "3-tier resolution-proof filter: 1995 NVSS 45\" forced photometry + RACS S_tot/S_peak compactness + same-beam 4-epoch VLASS variability.",
        },
        "theory_verdict_branch": "HYBRID_EVOLUTIONARY (Naive Branch A refuted; Branch B + late-time cutoff dichotomy supported)",
        "confirmed_compact_dusty_tde_outflows_physics": [
            {
                "name": "WTP14adeqka",
                "vlass_3ghz_mjy": [26.09, 66.09, 29.36],
                "var_sigma": 226.1,
                "dsa_verdict": "PASSES (Golay+25 VLA/VLBA: p = 2.31 ± 0.09, nu_c = 12.3 GHz, v = 0.05c)",
            },
            {
                "name": "VT J1548 (J154843.06+220812.6)",
                "vlass_3ghz_mjy": [0.34, 1.43, 3.47, 1.86],
                "var_sigma": 14.6,
                "dsa_verdict": "PASSES (young SSA peak, VLASS-SE alpha = -0.40 -> +0.24)",
            },
            {
                "name": "WTP15acbuuv",
                "vlass_3ghz_mjy": [9.69, 5.60, 1.28, 0.96],
                "var_sigma": 38.3,
                "dsa_verdict": "LATE-TIME TENSION / STEEP CRASH (2020-21 SSA alpha=+0.29 -> 2023-25 3 GHz crashes as t^-3.7 to t^-6 while 0.9 GHz stays flat 3.51->3.37 mJy; steep/cutoff improves chi2 5.54 -> 0.06-0.28, 2.3σ)",
            },
            {
                "name": "CGCG 009-041",
                "vlass_3ghz_mjy": [2.98, 1.73, 1.23, 1.20],
                "var_sigma": 8.2,
                "dsa_verdict": "FAILS CANONICAL DSA (22 pts: chi2=82.5/17 -> 5.3/15, Delta-BIC=-71; 0.89-1.37 GHz 6-yr plateau +4.7σ above 45\" NVSS vs vanished 3 GHz; VLASS-SE alpha=-1.46±0.52)",
            },
        ],
    }
    (OUT_DIR / "pilot_verdict_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved pilot_verdict_summary.json and masterson24_wtp_18_complete_census.csv")
    print("\n=== COMPLETE 18/18 MASTERSON+24 WTP CENSUS ===")
    print(df_wtp18[["name", "footprint", "z", "nvss_1p4_mjy", "racs_mid_mjy", "racs_low2_mjy", "racs_tot_pk", "VLASS1", "VLASS2", "VLASS3", "VLASS4", "vlass_var_sig", "classification"]].to_string(index=False))


if __name__ == "__main__":
    main()
