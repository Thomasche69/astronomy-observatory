#!/usr/bin/env python3
"""Build the complete ExoFOP-TESS & TFOP Outreach Submission Package:
  1. Official ExoFOP pipe-delimited bulk planet parameter file: params_planet_20261220_001.txt
  2. Official ExoFOP Observing Notes text files + bulk descriptor: obsnotes-20261220-001.txt
  3. Two clean, referee-grade 2-page PDF Vetting Dossiers (with full MCMC tables,
     NASA DV & TRICERATOPS metrics, upcoming Dec 2026-Jan 2027 transit schedules,
     and high-DPI embedded proof sheets) for TIC 72668830 (TOI-4296) and TIC 374908396 (TOI-6621).
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path("/Users/xiaomeiwang/Desktop/Astronomy")
SUB_DIR = ROOT / "results" / "submission_package"
VAL_DIR = ROOT / "results" / "nasa_validation"
ULT_DIR = ROOT / "results" / "campaign1_siblings_800" / "ultimate_vet_top3"
SUB_DIR.mkdir(parents=True, exist_ok=True)


def fmt_pm(d: dict, prec: int = 2) -> str:
    return f"{d['med']:.{prec}f} ± {d['err']:.{prec}f}"


def generate_exofop_files(params: dict):
    # 1. Official ExoFOP Bulk Planet Parameter File (exact column order from templates/params_planet_YYYYMMDD_001.txt)
    header = (
        "target|flag|disp|discovery|candname|period|period_unc|epoch|epoch_unc|"
        "depth|depth_unc|duration|duration_unc|inc|inc_unc|imp|imp_unc|"
        "r_planet|r_planet_err|ar_star|ar_star_err|radius|radius_unc|"
        "mass|mass_unc|temp|temp_unc|insol|insol_unc|dens|dens_unc|"
        "sma|sma_unc|ecc|ecc_unc|arg_peri|arg_peri_err|time_peri|time_peri_unc|"
        "vsa|vsa_unc|tag|group|prop_period|paper|notes"
    )

    rows = []
    meta_map = {
        "72668830": (
            "TIC72668830.04",
            "Inner 2.00d super-Earth in TOI-4296 (S3-S108 SPOC); MES=10.95; TRICERATOPS FPP=3.85% (0.16-0.40% multi).",
        ),
        "374908396": (
            "TIC374908396.02",
            "Inner 1.99d sub-Neptune in TOI-6621 (S87-S97 SPOC); MES=12.84; TRICERATOPS FPP=1.00%, NFPP=0.70% (4.2\" SG1).",
        ),
    }

    for tid_s, (cand_target, note_txt) in meta_map.items():
        p = params[tid_s]
        assert len(note_txt) <= 120, f"Note too long ({len(note_txt)}): {note_txt}"
        fields = [
            cand_target,
            "newctoi",
            "PC",
            "TESS",
            "",  # candname optional
            f"{p['period_d']['med']:.6f}", f"{p['period_d']['err']:.6f}",
            f"{p['t0_bjd']['med']:.5f}", f"{p['t0_bjd']['err']:.5f}",
            f"{p['depth_ppm']['med']:.1f}", f"{p['depth_ppm']['err']:.1f}",
            f"{p['duration_hr']['med']:.3f}", f"{p['duration_hr']['err']:.3f}",
            f"{p['inc_deg']['med']:.2f}", f"{p['inc_deg']['err']:.2f}",
            f"{p['b']['med']:.3f}", f"{p['b']['err']:.3f}",
            f"{p['rp_rs']['med']:.5f}", f"{p['rp_rs']['err']:.5f}",
            f"{p['a_rs']['med']:.2f}", f"{p['a_rs']['err']:.2f}",
            f"{p['rp_rearth']['med']:.2f}", f"{p['rp_rearth']['err']:.2f}",
            "", "",  # mass (not measured)
            f"{p['teq_ab0_k']['med']:.0f}", f"{p['teq_ab0_k']['err']:.0f}",
            f"{p['insol_earth']['med']:.0f}", f"{p['insol_earth']['err']:.0f}",
            f"{p['rho_star_cgs']['med']:.2f}", f"{p['rho_star_cgs']['err']:.2f}",
            f"{p['a_au']['med']:.5f}", f"{p['a_au']['err']:.5f}",
            "0", "",  # circular fit
            "", "", "", "", "", "",  # arg_peri, time_peri, vsa
            f"20261220_<YOUR_EXOFOP_USERNAME>_siblinghunt_{tid_s}",
            "",
            "0",
            "<PUBLISHED_PAPER_OR_DOI_URL>",
            note_txt,
        ]
        rows.append("|".join(fields))

    bulk_txt = (
        "\\ ExoFOP Planet Parameters Bulk Upload File (Official Caltech ExoFOP-TESS Format)\n"
        "\\ IMPORTANT: Replace <YOUR_EXOFOP_USERNAME> and <PUBLISHED_PAPER_OR_DOI_URL> before uploading.\n"
        "\\ Note: Per ExoFOP's July 2025+ policy, flag=newctoi requires an approved Published Candidate Upload Request\n"
        "\\ with a peer-reviewed paper URL (https://exofop.ipac.caltech.edu/tess/pub_candidate_upload_request.php).\n"
        f"{header}\n" + "\n".join(rows) + "\n"
    )
    (SUB_DIR / "params_planet_20261220_001.txt").write_text(bulk_txt)

    # 2. ExoFOP Observing Notes (CAN be uploaded immediately by any registered ExoFOP user!)
    p4296 = params["72668830"]
    note_4296 = f"""Uncatalogued Inner Sibling Planet Candidate in TOI-4296 (TIC 72668830)
=======================================================================
Discovery Data: TESS SPOC 2-min cadence Sectors 3, 30, 97, 105, 106, 107, 108 (8-year baseline, 79 transits)
Known TOIs masked prior to search: TOI-4296.02 (P=5.09593 d, PC) and TOI-4296.03 (P=12.49110 d, PC)

Joint Mandel-Agol MCMC Parameters (quadratic LD u=[0.42, 0.24], circular orbit, TIC v8 rho_star prior):
  Period       : {p4296['period_d']['med']:.6f} +/- {p4296['period_d']['err']:.6f} days
  Epoch (T0)   : BJD_TDB {p4296['t0_bjd']['med']:.5f} +/- {p4296['t0_bjd']['err']:.5f} (BTJD {p4296['t0_btjd']['med']:.5f})
  Depth        : {p4296['depth_ppm']['med']:.1f} +/- {p4296['depth_ppm']['err']:.1f} ppm ({p4296['depth_mmag']['med']:.3f} +/- {p4296['depth_mmag']['err']:.3f} mmag)
  Duration T14 : {p4296['duration_hr']['med']:.2f} +/- {p4296['duration_hr']['err']:.2f} hours
  Rp / R*      : {p4296['rp_rs']['med']:.5f} +/- {p4296['rp_rs']['err']:.5f}  ->  Rp = {p4296['rp_rearth']['med']:.2f} +/- {p4296['rp_rearth']['err']:.2f} R_Earth
  a / R*       : {p4296['a_rs']['med']:.2f} +/- {p4296['a_rs']['err']:.2f} | b = {p4296['b']['med']:.2f} +/- {p4296['b']['err']:.2f} | inc = {p4296['inc_deg']['med']:.2f} +/- {p4296['inc_deg']['err']:.2f} deg
  a / S / Teq  : a = {p4296['a_au']['med']:.4f} AU | S = {p4296['insol_earth']['med']:.0f} S_Earth | Teq(A_B=0) = {p4296['teq_ab0_k']['med']:.0f} K

Data Validation & Statistical Validation Summary:
  - Detection: White MES = 10.95; Pont (2006) red noise = 0.0 ppm (red/white = 0.973); Red-Noise SNR = 11.25 sigma.
  - Consistency: Positive in 7/7 sectors (PDCSAP & raw SAP); 64/78 (82.1%) individual transits positive; leave-any-sector-out >= 8.9 sigma; 0.0 min Early (2018-2025) vs Late (2026) phase drift.
  - Bootstrap FAP: 0/5,000 circular-shift trials exceeded signal (Z = 10.9 sigma, FAP < 2e-4).
  - Null Checks: Odd/Even 1.82 sigma; Phase 0.5 secondary 0.10 sigma; max all-phase secondary 2.41 sigma; ellipsoidal cos(4pi phi) 0.64 sigma; raw SAP_BKG/MOM_CENTR/POS_CORR all <= 1.73 sigma; QUALITY ratio = 1.00.
  - Pixel & Blend Vetting: 7-sector median WCS difference-image centroid offset = 4.2" (0.20 TESS pix); tight 2x2 core (+4.7 sigma) rules out only nearby Gaia star capable of dip (TIC 72668829 at 35.3", +1.0 sigma).
  - TRICERATOPS (5x10^6 MC draws + ExoFOP SOAR 4.1m HRCam 879nm speckle curve): TP=88.99%, PTP=7.29%, Target EB=0.001%; Raw FPP=3.85+/-0.13%, Raw NFPP=0.117% (from ruled-out 35.3" star -> ~0%); Multiplicity-boosted FPP (10x-25x) = 0.16%-0.40%.
  - Completes a compact, radius-ordered 3-planet system: 2.00 d (1.69 Re) -> 5.10 d (2.42 Re) -> 12.49 d (2.66 Re).
"""
    (SUB_DIR / "obsnote_TIC72668830_20261220.txt").write_text(note_4296)

    p6621 = params["374908396"]
    note_6621 = f"""Uncatalogued Inner Sibling Planet Candidate in TOI-6621 (TIC 374908396)
=======================================================================
Discovery Data: TESS SPOC 2-min cadence Sectors 87, 88, 89, 90, 93, 97 (83 transits)
Known TOI masked prior to search: TOI-6621.01 (P=4.28078 d, PC)

Joint Mandel-Agol MCMC Parameters (quadratic LD u=[0.42, 0.24], circular orbit, TIC v8 rho_star prior):
  Period       : {p6621['period_d']['med']:.6f} +/- {p6621['period_d']['err']:.6f} days
  Epoch (T0)   : BJD_TDB {p6621['t0_bjd']['med']:.5f} +/- {p6621['t0_bjd']['err']:.5f} (BTJD {p6621['t0_btjd']['med']:.5f})
  Depth        : {p6621['depth_ppm']['med']:.1f} +/- {p6621['depth_ppm']['err']:.1f} ppm ({p6621['depth_mmag']['med']:.3f} +/- {p6621['depth_mmag']['err']:.3f} mmag)
  Duration T14 : {p6621['duration_hr']['med']:.2f} +/- {p6621['duration_hr']['err']:.2f} hours
  Rp / R*      : {p6621['rp_rs']['med']:.5f} +/- {p6621['rp_rs']['err']:.5f}  ->  Rp = {p6621['rp_rearth']['med']:.2f} +/- {p6621['rp_rearth']['err']:.2f} R_Earth
  a / R*       : {p6621['a_rs']['med']:.2f} +/- {p6621['a_rs']['err']:.2f} | b = {p6621['b']['med']:.2f} +/- {p6621['b']['err']:.2f} | inc = {p6621['inc_deg']['med']:.2f} +/- {p6621['inc_deg']['err']:.2f} deg
  a / S / Teq  : a = {p6621['a_au']['med']:.4f} AU | S = {p6621['insol_earth']['med']:.0f} S_Earth | Teq(A_B=0) = {p6621['teq_ab0_k']['med']:.0f} K

Data Validation & Statistical Validation Summary:
  - Detection: White MES = 12.84; Pont (2006) red noise = 0.0 ppm (red/white = 0.932); Red-Noise SNR = 13.78 sigma.
  - Consistency: Positive in 6/6 sectors (PDCSAP & raw SAP); 73/80 (91.2%) individual transits positive; leave-any-sector-out >= 9.9 sigma.
  - Bootstrap FAP: 0/5,000 circular-shift trials exceeded signal (Z = 11.8 sigma, FAP < 2e-4).
  - Null Checks: Odd/Even 1.64 sigma; Phase 0.5 secondary 0.81 sigma; max all-phase secondary 2.18 sigma; ellipsoidal 1.26 sigma; MOM_CENTR/POS_CORR <= 0.24 sigma; median SAP_BKG shift = +0.06 e-/s.
  - Free-Density Stellar Density Proof (no density prior): rho_star_transit = 2.76 g/cm^3, matching TOI-6621.01 (2.70 g/cm^3) and TIC v8 (2.93 +/- 0.80 g/cm^3)!
  - Pixel Vetting: 6-sector median WCS difference-image centroid offset = 0.6" (0.03 TESS pix); S97 peak +6.4 sigma on target; tight 2x2 core (+12.2 sigma) matches SPOC (+12.3 sigma).
  - TRICERATOPS (5x10^6 MC draws + ExoFOP Gemini-South 8m Zorro 832nm & 562nm speckle curves): TP=92.13%, PTP=6.03%, Target EB < 0.01%; Raw FPP = 1.00+/-0.04% (zero multiplicity boost); Raw NFPP = 0.70+/-0.03%.
  - Requested SG1 Follow-up: Single ~2 hr seeing-limited transit to clear faint 4.19" NW neighbor TIC 733419808 (T=16.92, required NEB depth 4.8%). Clearing TIC 733419808 drops on-host FPP to 0.29% and NFPP to 0.00%.
"""
    (SUB_DIR / "obsnote_TIC374908396_20261220.txt").write_text(note_6621)

    obs_desc = (
        "Target|Tag|Group|Prop period|Filename\n"
        "TIC72668830|20261220_<YOUR_EXOFOP_USERNAME>_siblinghunt_72668830||0|obsnote_TIC72668830_20261220.txt\n"
        "TIC374908396|20261220_<YOUR_EXOFOP_USERNAME>_siblinghunt_374908396||0|obsnote_TIC374908396_20261220.txt\n"
    )
    (SUB_DIR / "obsnotes-20261220-001.txt").write_text(obs_desc)


def build_dossier_pdf(
    out_pdf: Path,
    p: dict,
    dv: dict,
    tri_summary: dict,
    ult_png: Path,
    dv_png: Path,
    tri_png: Path,
    subtitle: str,
    highlights: list[str],
    caveat: str,
):
    """Create a crisp, publication-grade 2-page US Letter PDF Vetting Dossier."""
    with PdfPages(out_pdf) as pdf:
        # ======================== PAGE 1: EXECUTIVE DOSSIER & PARAMETERS ========================
        fig = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")

        # Dark navy title banner
        ax_top = fig.add_axes([0.0, 0.905, 1.0, 0.095], facecolor="#0f172a")
        ax_top.set_xticks([]); ax_top.set_yticks([])
        for sp in ax_top.spines.values():
            sp.set_visible(False)
        ax_top.text(0.04, 0.64, f"TESS EXOPLANET CANDIDATE VETTING DOSSIER — {p['name']} (TIC {p['tic_id']})",
                    color="#f8fafc", fontsize=13.5, fontweight="bold", va="center")
        ax_top.text(0.04, 0.27, subtitle, color="#93c5fd", fontsize=9.5, va="center")
        ax_top.text(0.96, 0.27, "2026-12-20", color="#94a3b8", fontsize=8.5, ha="right", va="center")

        # Left column: Key Joint Mandel-Agol MCMC Parameter Table
        ax_tbl1 = fig.add_axes([0.04, 0.565, 0.43, 0.32])
        ax_tbl1.axis("off")
        ax_tbl1.text(0.0, 0.99, "1. Joint Mandel-Agol MCMC Parameters",
                     fontsize=9.5, fontweight="bold", color="#0f172a", va="top")

        rows1 = [
            ["Host Star (TIC v8)", f"TIC {p['tic_id']} ({p['name']})"],
            ["RA / Dec (ICRS)", f"{p['ra']:.5f}°, {p['dec']:.5f}°"],
            ["TESS Mag / Sectors", f"T = {p['tmag']:.2f} | {len(p['sectors'])} SPOC ({p['n_transits']} tr)"],
            ["Host R★ / M★ / Teff", f"{p['r_star']:.3f} R☉ | {p['m_star']:.2f} M☉ | {p['teff']:.0f} K"],
            ["Orbital Period (P)", f"{p['period_d']['med']:.6f} ± {p['period_d']['err']:.6f} d"],
            ["Epoch T0 (BJD_TDB)", f"{p['t0_bjd']['med']:.5f} ± {p['t0_bjd']['err']:.5f}"],
            ["Depth (LD Center)", f"{p['depth_ppm']['med']:.1f} ± {p['depth_ppm']['err']:.1f} ppm ({p['depth_mmag']['med']:.3f} mmag)"],
            ["Duration (T14)", f"{p['duration_hr']['med']:.2f} ± {p['duration_hr']['err']:.2f} hr"],
            ["Rp / R★", f"{p['rp_rs']['med']:.5f} ± {p['rp_rs']['err']:.5f}"],
            ["Planet Radius (Rp)", f"{p['rp_rearth']['med']:.2f} ± {p['rp_rearth']['err']:.2f} R⊕"],
            ["a / R★  |  Inc  |  b", f"{p['a_rs']['med']:.2f}±{p['a_rs']['err']:.2f} | {p['inc_deg']['med']:.1f}° | b={p['b']['med']:.2f}"],
            ["Orbit a / S / Teq", f"{p['a_au']['med']:.4f} AU | {p['insol_earth']['med']:.0f} S⊕ | {p['teq_ab0_k']['med']:.0f} K"],
        ]
        t1 = ax_tbl1.table(cellText=rows1, colLabels=["Parameter", "Value (1σ Uncertainty)"],
                           colWidths=[0.42, 0.58],
                           loc="upper left", bbox=[0.0, 0.0, 1.0, 0.91], cellLoc="left")
        t1.auto_set_font_size(False)
        t1.set_fontsize(7.2)
        for (r, c), cell in t1.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            cell.set_linewidth(0.5)
            cell.PAD = 0.04
            if r == 0:
                cell.set_facecolor("#1e293b")
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#f8fafc" if r % 2 == 1 else "#ffffff")
                if c == 0:
                    cell.set_text_props(fontweight="bold", color="#334155")
                else:
                    cell.set_text_props(color="#0f172a")

        # Right column: NASA DV + TRICERATOPS Scorecard + Upcoming Transits
        ax_tbl2 = fig.add_axes([0.50, 0.705, 0.46, 0.18])
        ax_tbl2.axis("off")
        ax_tbl2.text(0.0, 1.00, "2. NASA DV & TRICERATOPS Scorecard",
                     fontsize=9.5, fontweight="bold", color="#0f172a", va="top")

        rn = dv["red_noise_bootstrap"]
        hm = dv["harmonics"]
        rows2 = [
            ["MES / Red-Noise", f"MES={rn['snr_white_MES']:.2f} | Red={rn['snr_red_corrected']:.1f}σ (σ_red=0.0)"],
            ["Bootstrap (5,000)", f"{rn['bootstrap_exceed_of_5000']}/5000 exceed ({rn['bootstrap_z']:.1f}σ, FAP <2e-4)"],
            ["Sec / Ellipsoidal", f"Sec={hm['phase_0p5_snr']:+.2f}σ | OOT={rn['max_allphase_secondary_snr']:.2f}σ | Ellip={hm['ellipsoidal_snr']:.2f}σ"],
            ["Free ρ★ Density", f"Transit {dv['mcmc_new']['rho_transit_cgs'][0]:.2f} vs TIC {dv['rho_tic_cgs']:.2f}±{dv['rho_tic_err']:.2f} g/cm³"],
            ["TRICERATOPS", f"FPP={tri_summary['fpp_str']} | NFPP={tri_summary['nfpp_str']}"],
            ["Host / Multi-Boost", f"TP+PTP={tri_summary['tp_ptp_str']} | EB={tri_summary['eb_str']} | {tri_summary['mult_str']}"],
        ]
        t2 = ax_tbl2.table(cellText=rows2, colLabels=["Validation Test", "Measured Result"],
                           colWidths=[0.33, 0.67],
                           loc="upper left", bbox=[0.0, 0.0, 1.0, 0.85], cellLoc="left")
        t2.auto_set_font_size(False)
        t2.set_fontsize(6.8)
        for (r, c), cell in t2.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            cell.set_linewidth(0.5)
            cell.PAD = 0.03
            if r == 0:
                cell.set_facecolor("#0f766e")
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#f0fdfa" if r % 2 == 1 else "#ffffff")
                if c == 0:
                    cell.set_text_props(fontweight="bold", color="#134e4a")

        # Right-bottom: Upcoming Ground-Based Transit Windows (Dec 2026 - Jan 2027)
        ax_tbl3 = fig.add_axes([0.50, 0.565, 0.46, 0.132])
        ax_tbl3.axis("off")
        ax_tbl3.text(0.0, 1.02, "3. Next 6 Observable Transit Windows (UTC)",
                     fontsize=9.2, fontweight="bold", color="#0f172a", va="top")
        rows3 = [
            [u["utc_mid"], u["utc_window"], f"{u['bjd_tdb']:.4f}", f"±{u['unc_min']:.1f}m"]
            for u in p["upcoming_transits"][:6]
        ]
        t3 = ax_tbl3.table(cellText=rows3, colLabels=["Mid-Transit (UTC)", "Ingress–Egress", "BJD_TDB", "1σ"],
                           colWidths=[0.31, 0.28, 0.27, 0.14],
                           loc="upper left", bbox=[0.0, 0.0, 1.0, 0.83], cellLoc="center")
        t3.auto_set_font_size(False)
        t3.set_fontsize(6.9)
        for (r, c), cell in t3.get_celld().items():
            cell.set_edgecolor("#cbd5e1")
            cell.set_linewidth(0.5)
            cell.PAD = 0.03
            if r == 0:
                cell.set_facecolor("#334155")
                cell.set_text_props(color="#ffffff", fontweight="bold")
            else:
                cell.set_facecolor("#f8fafc" if r % 2 == 1 else "#ffffff")

        # Middle Highlights & Honest Caveats box (1 line per bullet + 2-line wrapped caveat, zero overlap!)
        ax_txt = fig.add_axes([0.04, 0.402, 0.92, 0.148], facecolor="#f8fafc")
        ax_txt.set_xticks([]); ax_txt.set_yticks([])
        for sp in ax_txt.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.9)
        y_cur = 0.94
        ax_txt.text(0.015, y_cur, "Key Vetting Highlights & Follow-Up Notes:", fontsize=8.3, fontweight="bold", color="#0f172a", va="top")
        y_cur -= 0.165
        for h in highlights:
            ax_txt.text(0.015, y_cur, f"• {h}", fontsize=6.6, color="#1e293b", va="top")
            y_cur -= 0.138
        cav_wrap = textwrap.fill(f"Follow-up / Caveat: {caveat}", width=132)
        ax_txt.text(0.015, y_cur - 0.01, cav_wrap, fontsize=6.6, fontweight="bold", color="#9a3412", va="top", linespacing=1.22)

        # Bottom Page 1: Embedded 6-panel Ultimate Forensic Proof Sheet
        ax_img1 = fig.add_axes([0.03, 0.015, 0.94, 0.378])
        ax_img1.axis("off")
        ax_img1.imshow(mpimg.imread(str(ult_png)))

        pdf.savefig(fig, dpi=200)
        plt.close(fig)

        # ======================== PAGE 2: MANDEL-AGOL MCMC & TRICERATOPS PLOTS ========================
        fig2 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
        ax_top2 = fig2.add_axes([0.0, 0.935, 1.0, 0.065], facecolor="#0f172a")
        ax_top2.set_xticks([]); ax_top2.set_yticks([])
        for sp in ax_top2.spines.values():
            sp.set_visible(False)
        ax_top2.text(0.04, 0.50, f"PAGE 2 — MANDEL-AGOL MCMC DENSITY & TRICERATOPS PROOF ({p['name']} / TIC {p['tic_id']})",
                     color="#f8fafc", fontsize=10.2, fontweight="bold", va="center")

        ax_h1 = fig2.add_axes([0.04, 0.885, 0.92, 0.04])
        ax_h1.axis("off")
        ax_h1.text(0.0, 0.5, "A. Free-Density Mandel-Agol Fit, Same-Star Density Posterior, & NASA DV Telemetry Null Checks",
                   fontsize=8.8, fontweight="bold", color="#0f172a", va="center")

        ax_i2 = fig2.add_axes([0.03, 0.525, 0.94, 0.355])
        ax_i2.axis("off")
        ax_i2.imshow(mpimg.imread(str(dv_png)))

        ax_h2 = fig2.add_axes([0.04, 0.465, 0.92, 0.04])
        ax_h2.axis("off")
        ax_h2.text(0.0, 0.5, "B. NASA TRICERATOPS (Giacalone et al. 2021) 18-Scenario Validation with ExoFOP Speckle Imaging",
                   fontsize=8.8, fontweight="bold", color="#0f172a", va="center")

        ax_i3 = fig2.add_axes([0.03, 0.085, 0.94, 0.375])
        ax_i3.axis("off")
        ax_i3.imshow(mpimg.imread(str(tri_png)))

        ax_ft = fig2.add_axes([0.04, 0.02, 0.92, 0.05])
        ax_ft.axis("off")
        ax_ft.text(0.0, 0.5,
                   "Data Sources: NASA TESS SPOC 2-min light curves & TPFs (MAST / AWS S3), ESA Gaia DR3, Caltech ExoFOP-TESS (SOAR 4.1m HRCam / Gemini-South 8m Zorro).\n"
                   "Software: wotan, transitleastsquares, batman, emcee, TRICERATOPS v1.1.0, PyTorch 1D CNN Vetter. Full reproduction scripts available on request.",
                   fontsize=7.2, color="#475569", va="center")

        pdf.savefig(fig2, dpi=200)
        plt.close(fig2)
    print(f"Generated 2-page PDF dossier: {out_pdf}")


def main():
    params = json.loads((SUB_DIR / "joint_mcmc_submission_params.json").read_text())
    dv_all = json.loads((VAL_DIR / "nasa_dv_mcmc_summary.json").read_text())
    tri6621 = json.loads((VAL_DIR / "triceratops_toi6621.json").read_text())

    generate_exofop_files(params)

    # Dossier 1: TIC 72668830 (TOI-4296)
    build_dossier_pdf(
        out_pdf=SUB_DIR / "Vetting_Dossier_TIC72668830_TOI4296_2p00d.pdf",
        p=params["72668830"],
        dv=dv_all["72668830"],
        tri_summary={
            "fpp_str": "3.85%±0.13%",
            "nfpp_str": "0.12% (→0% w/ 4.2\")",
            "tp_ptp_str": "96.3%",
            "eb_str": "0.001%",
            "mult_str": "Multi=0.16–0.40%",
        },
        ult_png=ULT_DIR / "ULTIMATE_VET_TIC_72668830_TOI-4296.png",
        dv_png=VAL_DIR / "NASA_DV_MCMC_TIC_72668830_TOI-4296.png",
        tri_png=VAL_DIR / "TRICERATOPS_TIC_72668830_TOI-4296.png",
        subtitle="Uncatalogued Inner 1.69 R⊕ Super-Earth (P = 2.000544 d) Completing a Compact 3-Planet K2V System",
        highlights=[
            "Uncatalogued in NASA TOI, ExoFOP CTOI, SPOC *_dvt.fits (S30/S97/S105/S106), and Planet Hunters TESS.",
            "Positive in 7/7 TESS sectors over 8 years (S3, S30, S97, S105–S108); 64/78 transits positive; 0.0 min Early vs. Late drift.",
            "7-sector WCS difference-image centroid = 4.2\" (0.20 pix), ruling out the only viable Gaia neighbor (TIC 72668829 at 35.3\").",
            "ExoFOP SOAR 4.1m HRCam speckle (Δ7.1 mag @ 1\") & CHIRON/TRES spectra confirm a quiet single-lined K2V host (vsini = 3.1–3.5 km/s).",
        ],
        caveat="Shallow 302 ppm depth (~0.33 mmag) makes ground-based confirmation challenging for 1m telescopes; ideal for CHEOPS or large-aperture/RV follow-up alongside TOI-4296.02 & .03.",
    )

    # Dossier 2: TIC 374908396 (TOI-6621)
    t6 = tri6621["WITH_REAL_EXOFOP_SPECKLE"]
    build_dossier_pdf(
        out_pdf=SUB_DIR / "Vetting_Dossier_TIC374908396_TOI6621_1p99d.pdf",
        p=params["374908396"],
        dv=dv_all["374908396"],
        tri_summary={
            "fpp_str": f"{t6['fpp_mean']*100:.2f}%±{t6['fpp_std']*100:.2f}%",
            "nfpp_str": f"{t6['nfpp_mean']*100:.2f}% (4.19\" star)",
            "tp_ptp_str": "98.2%",
            "eb_str": "<0.01%",
            "mult_str": "On-host=0.29%",
        },
        ult_png=ULT_DIR / "ULTIMATE_VET_TIC_374908396_TOI-6621.png",
        dv_png=VAL_DIR / "NASA_DV_MCMC_TIC_374908396_TOI-6621.png",
        tri_png=VAL_DIR / "TRICERATOPS_TIC_374908396_TOI-6621.png",
        subtitle="Uncatalogued Inner 2.43 R⊕ Sub-Neptune (P = 1.986046 d) in a 2.16:1 Pair Inside TOI-6621.01",
        highlights=[
            "Uncatalogued in NASA TOI, ExoFOP CTOI, SPOC *_dvt.fits (0 TCEs on S3), and Planet Hunters TESS; 1D CNN P(Planet) = 0.917.",
            "Positive in 6/6 sectors (S87–S90, S93, S97); 73/80 (91.2%) individual transits positive; leave-any-sector-out >= 9.9 sigma.",
            "Free-density MCMC stellar density (2.76 g/cm³) matches NASA's TOI-6621.01 (2.70 g/cm³) and TIC v8 (2.93±0.80 g/cm³).",
            "6-sector WCS centroid = 0.6\" (0.03 pix); Gemini-South 8m Zorro speckle (832/562 nm) finds 0 companions -> Raw FPP = 1.00%.",
        ],
        caveat="Faint 4.19\" NW neighbor TIC 733419808 (T=16.92, required NEB depth 4.8%) produces NFPP=0.70%. A single ~2 hr 1m SG1 transit clearing TIC 733419808 yields formal zero-boost validation (FPP=0.29%, NFPP=0.00%).",
    )

    print("ALL SUBMISSION PACKAGE ARTIFACTS BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    main()
