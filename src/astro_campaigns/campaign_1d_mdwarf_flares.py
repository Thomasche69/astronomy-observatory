#!/usr/bin/env python3
"""
Campaign 1D: M-Dwarf Superflare & Habitability Space-Weather Audit.

Quantifies flare rates, bolometric flare energies (9,000 K flare blackbody integrated
over the TESS bandpass following Günther et al. 2020 / Davenport 2016), Flare Frequency
Distribution (FFD) power-law slopes, ozone-depletion / atmospheric-stripping risk tiers,
and planet orbital-phase flare clustering (Rayleigh / Kuiper test for star-planet
magnetic interaction!) across TESS SPOC 2-min light curves of confirmed M-dwarf planet hosts.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from astro_campaigns.common import (
    BTJD_OFFSET,
    CACHE_DIR,
    CATALOGS_DIR,
    RESULTS_DIR,
    SPOCManifestIndex,
    load_stitched_spoc,
    query_nasa_tap,
)

OUT_DIR = RESULTS_DIR / "immediate_wins" / "1d_mdwarf_flares"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Physical constants (CGS)
H_CGS = 6.62607015e-27
C_CGS = 2.99792458e10
KB_CGS = 1.380649e-16
SIGMA_SB_CGS = 5.670374419e-5
R_SUN_CM = 6.957e10
T_FLARE_K = 9000.0


def _planck_lambda_cgs(lam_cm: np.ndarray, temp_k: float) -> np.ndarray:
    x = np.clip((H_CGS * C_CGS) / (lam_cm * KB_CGS * max(temp_k, 500.0)), 1e-4, 500.0)
    return (2.0 * H_CGS * C_CGS ** 2) / (lam_cm ** 5 * (np.exp(x) - 1.0))


def tess_flare_luminosity_conversion(r_star_sun: float, teff_k: float) -> float:
    """
    Compute bolometric flare energy (erg) per 1 second of TESS Equivalent Duration (ED),
    using a 9,000 K flare blackbody vs stellar blackbody across the TESS bandpass (600-1000 nm).
    E_bol = ED_sec * L_bol_per_ed  (Shibayama et al. 2013 / Günther et al. 2020 eq. 1-4).
    """
    if not (np.isfinite(r_star_sun) and np.isfinite(teff_k) and r_star_sun > 0 and teff_k > 1500):
        return np.nan
    lam_cm = np.linspace(600e-7, 1000e-7, 200)  # 600-1000 nm TESS passband
    b_star = _planck_lambda_cgs(lam_cm, teff_k)
    b_flare = _planck_lambda_cgs(lam_cm, T_FLARE_K)
    int_star = float(np.trapz(b_star, lam_cm))
    int_flare = float(np.trapz(b_flare, lam_cm))
    if int_flare <= 0:
        return np.nan
    # Effective flare area per unit relative flux: A_f / (pi R_*^2) = int_star / int_flare
    # L_bol_flare(unit amp) = sigma_SB * T_flare^4 * pi * R_*^2 * (int_star / int_flare)
    r_cm = r_star_sun * R_SUN_CM
    return float(SIGMA_SB_CGS * (T_FLARE_K ** 4) * np.pi * (r_cm ** 2) * (int_star / int_flare))


def _rayleigh_test(phases_0_1: np.ndarray) -> tuple[float, float]:
    """Rayleigh circular uniformity test for orbital-phase flare clustering. Returns (R_stat, p_val)."""
    n = len(phases_0_1)
    if n < 5:
        return np.nan, np.nan
    theta = 2.0 * np.pi * phases_0_1
    C = float(np.sum(np.cos(theta)))
    S = float(np.sum(np.sin(theta)))
    Z = (C ** 2 + S ** 2) / n
    # Accurate Berens / Zar small-sample Rayleigh p-value approximation
    p = float(np.exp(-Z) * (1.0 + (2 * Z - Z ** 2) / (4 * n) - (24 * Z - 132 * Z ** 2 + 76 * Z ** 3 - 9 * Z ** 4) / (288 * n ** 2)))
    return float(np.sqrt(C ** 2 + S ** 2) / n), float(np.clip(p, 1e-15, 1.0))


def detect_flares_in_lc(lc: dict, e_per_ed_sec: float) -> tuple[list[dict], float]:
    """
    Detect verified FRED stellar flares in TESS 2-min light curve (NO upward clipping!).
    Returns (list of flare dicts, total_monitored_days).
    """
    t = lc["time"]
    f = lc["flux"]
    sap = lc["sap_flux"]
    bkg = lc["sap_bkg"]

    dt_med = float(np.median(np.diff(t)))
    if not np.isfinite(dt_med) or dt_med <= 0:
        dt_med = 2.0 / 1440.0
    total_days = float(len(t) * dt_med)

    splits = np.where(np.diff(t) > 0.3)[0] + 1
    chunks = np.split(np.arange(len(t)), splits)

    flares = []
    for idx in chunks:
        if len(idx) < 80:
            continue
        tc = t[idx]
        fc = f[idx]
        sc = sap[idx]
        bc = bkg[idx]

        # Iterative smooth baseline (6-hr rolling median) masking upward >2.5 sigma excursions
        k = max(31, min(181, (len(fc) // 3) | 1))
        base = median_filter(fc, size=k, mode="nearest")
        res = fc - base
        sig = 1.4826 * float(np.median(np.abs(res - np.median(res))))
        if sig <= 0:
            continue
        high = res > 2.5 * sig
        if high.any() and (~high).sum() > 30:
            clean_y = np.interp(tc, tc[~high], fc[~high])
            base = median_filter(clean_y, size=k, mode="nearest")
            res = fc - base
            sig = 1.4826 * float(np.median(np.abs(res[~high] - np.median(res[~high]))))
        if sig <= 0:
            continue

        # Also compute local SAP baseline to verify flare is NOT a PDCSAP artifact
        s_base = median_filter(sc, size=k, mode="nearest")
        s_res = sc - s_base
        s_sig = 1.4826 * float(np.median(np.abs(s_res - np.median(s_res))))

        # Local SAP_BKG stability
        b_med = float(np.nanmedian(bc)) if np.isfinite(bc).any() else 0.0
        b_mad = 1.4826 * float(np.nanmedian(np.abs(bc - b_med))) if np.isfinite(bc).any() else 1.0

        # Flare criteria: >= 3 consecutive cadences > 3.0 sigma, peak > 5.5 sigma!
        above = res > 3.0 * sig
        if not np.any(above):
            continue
        # Find contiguous runs
        padded = np.concatenate([[False], above, [False]])
        starts = np.where(padded[1:] & (~padded[:-1]))[0]
        ends = np.where((~padded[1:]) & padded[:-1])[0]

        for st, en in zip(starts, ends):
            if en - st < 3:
                continue
            # Expand slightly into decay tail down to 1.0 sigma for accurate Equivalent Duration
            st_e = st
            while st_e > 0 and res[st_e - 1] > 1.0 * sig and (st - st_e) < 10:
                st_e -= 1
            en_e = en
            while en_e < len(res) and res[en_e] > 1.0 * sig and (en_e - en) < 60:
                en_e += 1

            seg_t = tc[st_e:en_e]
            seg_r = res[st_e:en_e] / np.maximum(base[st_e:en_e], 1e-6)
            pk_rel = int(np.argmax(seg_r))
            pk_idx = st_e + pk_rel
            pk_amp = float(seg_r[pk_rel])
            pk_snr = float(res[pk_idx] / sig)
            if pk_snr < 5.5 or pk_amp < 0.002:
                continue

            # Reject edge artifacts within 15 min of a chunk boundary
            if pk_idx < 6 or pk_idx > len(tc) - 7:
                continue

            # Veto 1: Verify SAP_FLUX also shows a positive flare excursion (> 3.0 sigma)
            if s_sig > 0 and (s_res[pk_idx] / s_sig) < 3.0:
                continue

            # Veto 2: Verify SAP_BKG did NOT spike simultaneously
            if np.isfinite(bc[pk_idx]) and b_mad > 0 and (bc[pk_idx] - b_med) > max(6.0 * b_mad, 0.3 * abs(b_med)):
                continue

            # Veto 3: Fast-rise / exponential-decay sanity (decay time >= rise time OR sustained >= 4 cadences)
            t_rise = float(seg_t[pk_rel] - seg_t[0])
            t_decay = float(seg_t[-1] - seg_t[pk_rel])
            if (en - st) == 3 and t_decay < 0.5 * t_rise:
                continue

            # Equivalent Duration (seconds) = integral of relative flux excess dt
            ed_sec = float(np.trapz(np.maximum(seg_r, 0.0), seg_t) * 86400.0)
            if ed_sec <= 0:
                continue
            e_bol = float(ed_sec * e_per_ed_sec) if np.isfinite(e_per_ed_sec) else np.nan

            flares.append({
                "t_peak_btjd": float(tc[pk_idx]),
                "t_peak_bjd": float(tc[pk_idx] + BTJD_OFFSET),
                "amp_frac": pk_amp,
                "peak_snr": pk_snr,
                "dur_min": float((seg_t[-1] - seg_t[0]) * 1440.0),
                "rise_min": float(t_rise * 1440.0),
                "decay_min": float(t_decay * 1440.0),
                "ed_sec": ed_sec,
                "e_bol_erg": e_bol,
                "log10_e_bol": float(np.log10(e_bol)) if (np.isfinite(e_bol) and e_bol > 0) else np.nan,
                "sector": int(lc["sector_arr"][idx[pk_idx]]),
            })

    return flares, total_days


def _parse_tic(val) -> int | None:
    if pd.isna(val):
        return None
    s = str(val).upper().replace("TIC", "").strip()
    try:
        return int(float(s))
    except Exception:
        return None


def main():
    print("=== Campaign 1D: M-Dwarf Superflare & Habitability Space-Weather Audit ===")
    q = (
        "select tic_id, hostname, pl_name, pl_orbper, pl_tranmid, pl_rade, pl_insol, pl_eqt, "
        "st_teff, st_rad, st_mass, sy_dist, sy_tmag "
        "from pscomppars "
        "where tic_id is not null and st_teff is not null and st_teff <= 3900 and st_rad <= 0.65"
    )
    md = query_nasa_tap(q, cache_path=CATALOGS_DIR / "nasa_mdwarf_hosts.csv")
    if md.empty:
        print("ERROR: Could not fetch M-dwarf planet hosts.")
        return

    md["tic_int"] = md["tic_id"].map(_parse_tic)
    md = md[md["tic_int"].notna()].copy()
    md["tic_int"] = md["tic_int"].astype(int)

    manifest_idx = SPOCManifestIndex().build_for_tics(set(md["tic_int"].unique()))
    md["n_spoc"] = md["tic_int"].map(lambda t: len(manifest_idx.get(t, [])))

    # Group by unique host star (keep innermost transiting/known planet for phase-clustering test)
    md_hosts = (
        md[md["n_spoc"] >= 1]
        .sort_values(["sy_dist", "n_spoc"], ascending=[True, False])
        .drop_duplicates(subset=["tic_int"])
        .head(45)
    )
    print(f"Auditing {len(md_hosts)} nearby confirmed M-dwarf planet hosts across TESS 2-min SPOC data...")

    host_summaries = []
    all_flares = []
    top_flare_lcs = []

    for i, (_, row) in enumerate(md_hosts.iterrows(), 1):
        tid = int(row["tic_int"])
        host = str(row["hostname"])
        pl_name = str(row["pl_name"])
        teff = float(row["st_teff"])
        rstar = float(row["st_rad"])
        dist = float(row["sy_dist"]) if pd.notna(row["sy_dist"]) else np.nan
        per_p = float(row["pl_orbper"]) if pd.notna(row["pl_orbper"]) else np.nan
        t0_p = float(row["pl_tranmid"]) if pd.notna(row["pl_tranmid"]) else np.nan
        insol = float(row["pl_insol"]) if pd.notna(row["pl_insol"]) else np.nan

        sfiles = manifest_idx.get(tid, [])
        lc = load_stitched_spoc(tid, sfiles, max_sectors=8, clip_upward=False, return_extra=True, workers=4)
        if lc is None:
            continue

        e_per_ed = tess_flare_luminosity_conversion(rstar, teff)
        flares, mon_days = detect_flares_in_lc(lc, e_per_ed)
        n_fl = len(flares)
        rate_day = n_fl / max(mon_days, 1.0)

        energies = np.array([fl["e_bol_erg"] for fl in flares if np.isfinite(fl["e_bol_erg"])])
        n_super33 = int(np.sum(energies >= 1e33))
        n_super34 = int(np.sum(energies >= 1e34))
        rate_super34 = n_super34 / max(mon_days, 1.0)
        max_log_e = float(np.log10(np.max(energies))) if len(energies) > 0 else np.nan
        med_log_e = float(np.log10(np.median(energies))) if len(energies) > 0 else np.nan

        # Estimate cumulative FFD power-law slope alpha (dN/dE ~ E^-alpha, cum N(>E) ~ E^(1-alpha))
        ffd_alpha = np.nan
        if len(energies) >= 8:
            es = np.sort(energies)[::-1]
            # Fit upper 75% above completeness roll-off
            n_fit = max(6, int(0.75 * len(es)))
            log_e = np.log10(es[:n_fit])
            log_rate = np.log10(np.arange(1, n_fit + 1) / mon_days)
            slope, _ = np.polyfit(log_e, log_rate, 1)
            ffd_alpha = float(1.0 - slope)

        # Planet orbital-phase clustering test (star-planet magnetic interaction!)
        ray_r, ray_p = np.nan, np.nan
        if n_fl >= 8 and np.isfinite(per_p) and per_p > 0:
            t_ref = t0_p if np.isfinite(t0_p) else (lc["time"][0] + BTJD_OFFSET)
            ph = np.array([((fl["t_peak_bjd"] - t_ref) / per_p) % 1.0 for fl in flares])
            ray_r, ray_p = _rayleigh_test(ph)

        # Habitability Space-Weather Risk Tier (following Günther et al. 2020 ozone-depletion threshold: >=0.1-0.4 superflares/day at 10^34 erg)
        if rate_super34 >= 0.05 or rate_day >= 1.0:
            risk_tier = "EXTREME_STRIPPING"
        elif n_super33 >= 2 or rate_day >= 0.20:
            risk_tier = "ACTIVE_MODERATE"
        elif n_fl >= 1:
            risk_tier = "LOW_ACTIVITY"
        else:
            risk_tier = "QUIET_BENIGN"

        for fl in flares:
            fl["hostname"] = host
            fl["tic_id"] = tid
            fl["teff_k"] = teff
            all_flares.append(fl)

        rec = {
            "hostname": host,
            "inner_planet": pl_name,
            "tic_id": tid,
            "dist_pc": round(dist, 2) if np.isfinite(dist) else np.nan,
            "tmag": float(row["sy_tmag"]) if pd.notna(row["sy_tmag"]) else np.nan,
            "teff_k": round(teff, 0),
            "r_star_sun": round(rstar, 3),
            "pl_orbper_d": round(per_p, 4) if np.isfinite(per_p) else np.nan,
            "pl_insol_searth": round(insol, 2) if np.isfinite(insol) else np.nan,
            "n_sectors": len(lc["sectors"]),
            "monitored_days": round(mon_days, 1),
            "n_flares": n_fl,
            "flare_rate_per_day": round(rate_day, 4),
            "n_superflares_1e33": n_super33,
            "n_superflares_1e34": n_super34,
            "max_log10_eb_erg": round(max_log_e, 2) if np.isfinite(max_log_e) else np.nan,
            "med_log10_eb_erg": round(med_log_e, 2) if np.isfinite(med_log_e) else np.nan,
            "ffd_alpha": round(ffd_alpha, 2) if np.isfinite(ffd_alpha) else np.nan,
            "phase_rayleigh_p": float(f"{ray_p:.3e}") if np.isfinite(ray_p) else np.nan,
            "space_weather_tier": risk_tier,
        }
        host_summaries.append(rec)
        print(f"  [{i:02d}/{len(md_hosts)}] {host:14s} (d={rec['dist_pc']:5.1f}pc, Teff={int(teff)}K, {mon_days:5.1f}d): {n_fl:3d} flares ({rate_day:.3f}/d), max_logE={rec['max_log10_eb_erg']} | {risk_tier} | p_phase={rec['phase_rayleigh_p']}")

        if n_fl >= 5:
            top_flare_lcs.append((rec, lc, flares))

    df_hosts = pd.DataFrame(host_summaries).sort_values(["flare_rate_per_day", "max_log10_eb_erg"], ascending=[False, False])
    df_flares = pd.DataFrame(all_flares)
    df_hosts.to_csv(OUT_DIR / "mdwarf_space_weather_catalog.csv", index=False)
    df_flares.to_csv(OUT_DIR / "individual_flares_catalog.csv", index=False)

    # Summary Figure 1: Combined FFD & Habitability Space-Weather Map
    if not df_flares.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
        ax0 = axes[0]
        # Plot FFDs for top 6 most active planet hosts
        top_hosts = df_hosts[df_hosts["n_flares"] >= 6].head(6)
        for _, hr in top_hosts.iterrows():
            sub_e = np.sort(df_flares[df_flares["hostname"] == hr["hostname"]]["e_bol_erg"].dropna().values)[::-1]
            if len(sub_e) < 3:
                continue
            cum_rate = np.arange(1, len(sub_e) + 1) / float(hr["monitored_days"])
            ax0.loglog(sub_e, cum_rate, "o-", ms=3.5, lw=1.4, label=f"{hr['hostname']} (n={len(sub_e)}, α={hr['ffd_alpha']})")
        ax0.axvline(1e34, color="red", ls="--", lw=1.2, alpha=0.8, label="Superflare threshold (10³⁴ erg)")
        ax0.axhspan(0.1, 10.0, xmin=0.55, color="red", alpha=0.07)
        ax0.set_xlabel("Bolometric Flare Energy E_bol (erg)")
        ax0.set_ylabel("Cumulative Flare Rate (> E) [day⁻¹]")
        ax0.set_title("Flare Frequency Distributions (FFDs) of M-Dwarf Planet Hosts")
        ax0.legend(fontsize=8, loc="lower left")
        ax0.grid(True, which="both", alpha=0.25)

        ax1 = axes[1]
        colors = {"EXTREME_STRIPPING": "#d62728", "ACTIVE_MODERATE": "#ff7f0e", "LOW_ACTIVITY": "#1f77b4", "QUIET_BENIGN": "#2ca02c"}
        for tier, grp in df_hosts.groupby("space_weather_tier"):
            ax1.scatter(grp["teff_k"], grp["flare_rate_per_day"] + 1e-3, s=55, alpha=0.85, color=colors.get(tier, "gray"), label=f"{tier} ({len(grp)})", edgecolors="black", linewidths=0.5)
        for _, hr in df_hosts.head(6).iterrows():
            ax1.annotate(hr["hostname"], (hr["teff_k"], hr["flare_rate_per_day"] + 1e-3), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
        ax1.set_yscale("log")
        ax1.invert_xaxis()
        ax1.set_xlabel("Host Stellar Effective Temperature T_eff (K)")
        ax1.set_ylabel("Flare Rate (day⁻¹) [+ 0.001 floor]")
        ax1.set_title("M-Dwarf Planet-Host Space Weather Map (TESS 2-min)")
        ax1.legend(fontsize=8, loc="best")
        ax1.grid(True, alpha=0.25)
        plt.tight_layout()
        fig.savefig(PLOT_DIR / "mdwarf_ffd_and_habitability_map.png", dpi=150)
        plt.close(fig)

    # Plot largest individual superflare showcase
    top_flare_lcs.sort(key=lambda x: max(fl["e_bol_erg"] for fl in x[2] if np.isfinite(fl["e_bol_erg"])), reverse=True)
    for rec, lc, fls in top_flare_lcs[:4]:
        biggest = max(fls, key=lambda fl: fl["e_bol_erg"] if np.isfinite(fl["e_bol_erg"]) else 0)
        tp = biggest["t_peak_btjd"]
        m = np.abs(lc["time"] - tp) <= 0.12
        fig, ax = plt.subplots(figsize=(8.2, 3.8))
        ax.plot((lc["time"][m] - tp) * 24.0, lc["flux"][m], "o-", ms=3, lw=1.0, color="#d62728", label="PDCSAP Flux")
        ax.plot((lc["time"][m] - tp) * 24.0, lc["sap_flux"][m], ".", ms=2.5, alpha=0.5, color="#1f77b4", label="SAP Flux (cross-check)")
        ax.set_xlabel("Hours from Flare Peak")
        ax.set_ylabel("Normalized Flux")
        ax.set_title(f"Superflare Showcase: {rec['hostname']} (TIC {rec['tic_id']}) | ΔF={biggest['amp_frac']*100:.1f}% | log10(E_bol)={biggest['log10_e_bol']:.2f} erg")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        fig.savefig(PLOT_DIR / f"SUPERFLARE_{rec['hostname'].replace(' ', '_')}_TIC{rec['tic_id']}.png", dpi=150)
        plt.close(fig)

    summary = {
        "n_hosts_audited": len(df_hosts),
        "total_flares_detected": len(df_flares),
        "tier_breakdown": df_hosts["space_weather_tier"].value_counts().to_dict(),
        "most_active_hosts": df_hosts.head(6)[["hostname", "tic_id", "n_flares", "flare_rate_per_day", "max_log10_eb_erg", "space_weather_tier", "phase_rayleigh_p"]].to_dict("records"),
        "quietest_hosts": df_hosts[df_hosts["n_flares"] == 0].head(8)[["hostname", "tic_id", "dist_pc", "monitored_days", "pl_insol_searth"]].to_dict("records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nCampaign 1D complete:", json.dumps({k: v for k, v in summary.items() if k != "most_active_hosts" and k != "quietest_hosts"}, indent=2))


if __name__ == "__main__":
    main()
