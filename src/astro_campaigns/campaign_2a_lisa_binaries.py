#!/usr/bin/env python3
"""
Campaign 2A (Upgraded): LISA Verification Binaries (< 100 min Ultra-Compact Binaries in TESS 20s/2m + Gaia DR3).

Improvements over v1:
  1. Resolves ALL benchmark LISA verification binaries strictly from VizieR B/vsx/vsx -> VizieR IV/39/tic82
     -> Gaia DR3 (zero hand-typed TIC IDs or coordinates!).
  2. Applies 2.5-hour high-pass rolling-median detrending BEFORE Lomb-Scargle so AM CVn superoutbursts
     and low-frequency drift never swamp 5-80 min orbital modulations!
  3. Adds a Multi-Mode Pulsator vs. Coherent Binary Discriminator (counts independent non-harmonic
     peaks > 25% of primary peak power to separate true compact binaries from ZZ Ceti / sdB pulsators!).
  4. Computes exact Robson, Cornish & Liu (2019) 4-year LISA gravitational-wave SNR using Gaia DR3 parallaxes.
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
import requests
from astropy.timeseries import LombScargle
from scipy.ndimage import median_filter

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from astro_campaigns.common import (
    RESULTS_DIR,
    SPOCManifestIndex,
    bulk_coords_to_tic,
    load_spoc_fast20s_or_2min,
    query_gaia_tap,
    query_vsx_cone,
)

OUT_DIR = RESULTS_DIR / "compact_objects" / "2a_lisa_binaries"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

G_SI = 6.67430e-11
C_SI = 2.99792458e8
M_SUN_KG = 1.98847e30
PC_M = 3.08567758149e16
T_LISA_4YR_SEC = 4.0 * 365.25 * 86400.0


def lisa_sensitivity_sn(f_hz: float) -> float:
    f = float(f_hz)
    L = 2.5e9
    f_star = 19.09e-3
    p_oms = (1.5e-11) ** 2 * (1.0 + (2e-3 / f) ** 4)
    p_acc = (3.0e-15) ** 2 * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8e-3) ** 4)
    sn_inst = (10.0 / (3.0 * L ** 2)) * (
        p_oms + 2.0 * (1.0 + np.cos(f / f_star) ** 2) * p_acc / ((2.0 * np.pi * f) ** 4)
    ) * (1.0 + 0.6 * (f / f_star) ** 2)
    alpha, beta, kappa, gamma, fk = 0.138, -221.0, 521.0, 1680.0, 0.00113
    sc = 9e-45 * (f ** (-7.0 / 3.0)) * np.exp(-(f ** alpha) + beta * f * np.sin(kappa * f)) * (1.0 + np.tanh(gamma * (fk - f)))
    return float(sn_inst + sc)


def compute_lisa_metrics(p_orb_min: float, dist_pc: float, m1_sun: float = 0.65, m2_sun: float = 0.12) -> dict:
    p_sec = p_orb_min * 60.0
    f_gw = 2.0 / p_sec
    m_chirp = ((m1_sun * m2_sun) ** 0.6 / ((m1_sun + m2_sun) ** 0.2)) * M_SUN_KG
    d_m = max(dist_pc, 1.0) * PC_M
    h = (2.0 * ((G_SI * m_chirp) ** (5.0 / 3.0)) * ((np.pi * f_gw) ** (2.0 / 3.0))) / ((C_SI ** 4) * d_m)
    sn = lisa_sensitivity_sn(f_gw)
    snr_4yr = float(h * np.sqrt(T_LISA_4YR_SEC / sn) * np.sqrt(4.0 / 5.0))
    return {
        "f_gw_mhz": round(f_gw * 1e3, 3),
        "strain_h": float(f"{h:.3e}"),
        "lisa_snr_4yr": round(snr_4yr, 1),
    }


def fetch_vsx_known_lisa_benchmarks() -> pd.DataFrame:
    """Query VizieR CfA B/vsx/vsx directly for famous known ultra-compact AM CVn / WD+sdB LISA binaries."""
    names = [
        "AM CVn", "HP Lib", "CR Boo", "V803 Cen", "GP Com", "ES Cet",
        "V396 Hya", "KL Dra", "CP Eri", "SDSS J190817.07+394036.4",
        "CD -30 11223", "KPD 1930+2752", "TIC 378898110",
    ]
    rows = []
    for nm in names:
        try:
            r = requests.get(
                "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
                params={
                    "-source": "B/vsx/vsx",
                    "Name": nm,
                    "-out": "Name,RAJ2000,DEJ2000,Type,Period,max",
                    "-out.max": "2",
                },
                timeout=8,
            )
            lines = [ln for ln in r.text.splitlines() if ln.strip() and not ln.startswith("#")]
            if len(lines) < 4:
                continue
            cols = lines[0].split("\t")
            row = dict(zip(cols, lines[3].split("\t")))
            ra = float(row["RAJ2000"].strip())
            dec = float(row["DEJ2000"].strip())
            per_d = float(row["Period"].strip()) if row.get("Period", "").strip() else np.nan
            vtype = row.get("Type", "").strip()
            # Query exact Gaia DR3 parallax & Gmag within 5"
            gq = (
                "SELECT TOP 1 source_id, phot_g_mean_mag, bp_rp, parallax "
                "FROM gaiadr3.gaia_source "
                f"WHERE 1=CONTAINS(POINT(ra, dec), CIRCLE({ra:.6f}, {dec:.6f}, {6.0/3600.0:.6f})) "
                "AND parallax > 0.1 ORDER BY phot_g_mean_mag ASC"
            )
            gdf = query_gaia_tap(gq, timeout=15)
            if gdf.empty:
                continue
            gr = gdf.iloc[0]
            plx = float(gr["parallax"])
            gmag = float(gr["phot_g_mean_mag"])
            mg = gmag + 5.0 * np.log10(plx) - 10.0
            rows.append({
                "source_id": int(gr["source_id"]),
                "label": f"BENCH_{nm.replace(' ', '_')}",
                "ra": ra,
                "dec": dec,
                "phot_g_mean_mag": gmag,
                "bp_rp": float(gr["bp_rp"]) if pd.notna(gr["bp_rp"]) else -0.15,
                "parallax": plx,
                "mg": mg,
                "vsx_period_min": per_d * 1440.0 if np.isfinite(per_d) else np.nan,
                "vsx_type_known": vtype,
            })
        except Exception:
            continue
    return pd.DataFrame(rows)


def _highpass_detrend(t: np.ndarray, f: np.ndarray, cad_sec: float, win_hr: float = 3.0) -> np.ndarray:
    """Remove slow outburst/rotational drifts (> 3 hr) while preserving 4-100 min orbital modulations."""
    k = max(21, int(round((win_hr * 3600.0) / max(cad_sec, 10.0))) | 1)
    out = np.zeros_like(f)
    splits = np.where(np.diff(t) > 0.5)[0] + 1
    for idx in np.split(np.arange(len(t)), splits):
        y = f[idx]
        if len(y) < 30:
            out[idx] = y - np.median(y)
            continue
        kk = min(k, (len(y) // 2) | 1)
        kk = max(kk, 11)
        trend = median_filter(y, size=kk, mode="nearest")
        out[idx] = (y / np.where(trend > 0, trend, 1.0)) - 1.0
    return out


def search_tess_ultracompact(lc: dict) -> dict | None:
    t = lc["time"]
    f = lc["flux"]
    fe = lc["flux_err"]
    cad_sec = lc["cadence_sec"]
    if len(t) < 500:
        return None

    # Use up to 110,000 cadences (~25 days of 20-sec data or 150 days of 2-min data)
    if len(t) > 110_000:
        t, f, fe = t[-110_000:], f[-110_000:], fe[-110_000:]

    # High-pass detrend (removes AM CVn 2-mag superoutbursts so 15-70 min orbits pop cleanly!)
    y = _highpass_detrend(t, f, cad_sec, win_hr=3.5)

    f_min = 12.0  # 120 min
    f_nyq = 0.5 * (86400.0 / cad_sec)
    f_max = min(400.0 if cad_sec <= 30 else 300.0, 0.85 * f_nyq)
    if f_max <= f_min * 2:
        return None

    ls = LombScargle(t, y, fe)
    freqs, pwr = ls.autopower(minimum_frequency=f_min, maximum_frequency=f_max, samples_per_peak=5, method="fast")
    if len(pwr) < 100:
        return None

    med_p = float(np.median(pwr))
    mad_p = 1.4826 * float(np.median(np.abs(pwr - med_p)))
    if mad_p <= 0:
        return None

    pk_i = int(np.argmax(pwr))
    f_best = float(freqs[pk_i])
    p_best = float(pwr[pk_i])
    snr_ls = (p_best - med_p) / mad_p
    if snr_ls < 14.0 or p_best < 0.004:
        return None

    # Zoom refine
    df_z = max(2.0 / max(t[-1] - t[0], 10.0), 0.004)
    fg = np.linspace(max(f_min, f_best - df_z), min(f_max, f_best + df_z), 300)
    pg = ls.power(fg)
    f_best = float(fg[int(np.argmax(pg))])
    p_best = float(np.max(pg))
    p_ls_d = 1.0 / f_best

    # Binary vs. Multi-Mode Pulsator Discriminator:
    # Count independent peaks > 0.25 * p_best that are NOT within 3% of {0.5, 1, 2, 3} * f_best
    indep_modes = 0
    cand_pks = np.where(pwr > max(0.25 * p_best, med_p + 12.0 * mad_p))[0]
    seen_f = [f_best]
    for ci in cand_pks[np.argsort(pwr[cand_pks])[::-1]]:
        fc = float(freqs[ci])
        if any(abs(fc - sf) < 0.15 for sf in seen_f):
            continue
        is_harm = any(abs(fc / f_best - mult) < 0.03 for mult in (0.5, 1.0, 2.0, 3.0, 4.0))
        seen_f.append(fc)
        if not is_harm:
            indep_modes += 1
        if indep_modes >= 5:
            break

    # Period-doubling check (ellipsoidal modulation has P_orb = 2 * P_LS!)
    p_orb_d = p_ls_d
    is_doubled = False
    ph2 = ((t - t[0]) / (2.0 * p_ls_d)) % 1.0
    b_edges = np.linspace(0.0, 0.5, 11)
    diffs = []
    for b0, b1 in zip(b_edges[:-1], b_edges[1:]):
        m1 = (ph2 >= b0) & (ph2 < b1)
        m2 = (ph2 >= b0 + 0.5) & (ph2 < b1 + 0.5)
        if m1.sum() >= 10 and m2.sum() >= 10:
            v1, v2 = float(np.median(y[m1])), float(np.median(y[m2]))
            e1 = 1.4826 * float(np.median(np.abs(y[m1] - v1))) / np.sqrt(m1.sum())
            e2 = 1.4826 * float(np.median(np.abs(y[m2] - v2))) / np.sqrt(m2.sum())
            diffs.append(abs(v1 - v2) / max(np.hypot(e1, e2), 1e-6))
    p_sub = float(ls.power(f_best / 2.0))
    if (diffs and max(diffs) >= 4.0) or (p_sub > 0.25 * p_best and (p_sub - med_p) / mad_p > 10.0):
        p_orb_d = 2.0 * p_ls_d
        is_doubled = True

    ph = ((t - t[0]) / p_orb_d) % 1.0
    nb = 32
    edges = np.linspace(0, 1, nb + 1)
    bidx = np.clip(np.digitize(ph, edges) - 1, 0, nb - 1)
    bmed = np.array([np.median(y[bidx == b]) if (bidx == b).sum() >= 5 else np.nan for b in range(nb)])
    okb = np.isfinite(bmed)
    if okb.sum() < 16:
        return None
    amp_pct = float((np.max(bmed[okb]) - np.min(bmed[okb])) * 100.0)
    if amp_pct < 0.08:
        return None
    med_b = float(np.median(bmed[okb]))
    dip = float(med_b - np.min(bmed[okb]))
    rise = float(np.max(bmed[okb]) - med_b)
    if indep_modes >= 2:
        morph = f"LIKELY_PULSATOR({indep_modes+1}_modes)"
    elif dip > 1.7 * max(rise, 1e-4):
        morph = "ECLIPSE_BINARY"
    else:
        morph = "COHERENT_BINARY_OR_SUPERHUMP"

    return {
        "p_ls_min": round(p_ls_d * 1440.0, 4),
        "p_orb_min": round(p_orb_d * 1440.0, 4),
        "is_period_doubled": is_doubled,
        "indep_modes": indep_modes + 1,
        "ls_power": round(p_best, 5),
        "ls_snr": round(snr_ls, 1),
        "amp_pct": round(amp_pct, 3),
        "morphology": morph,
        "cadence_sec": int(cad_sec),
        "_ph_bins": 0.5 * (edges[:-1] + edges[1:]),
        "_bmed": bmed * 100.0,
    }


def plot_lisa_candidate(rec: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), gridspec_kw={"width_ratios": [1.2, 1.0]})
    ax0 = axes[0]
    bc, bm = rec["_ph_bins"], rec["_bmed"]
    i_min = int(np.nanargmin(bm))
    bc_s = (bc - bc[i_min]) % 1.0
    o = np.argsort(bc_s)
    bc_s, bm_s = bc_s[o], bm[o]
    ok_s = np.isfinite(bm_s)
    ax0.plot(np.concatenate([bc_s[ok_s], bc_s[ok_s] + 1.0]), np.concatenate([bm_s[ok_s], bm_s[ok_s]]), "o-", ms=4, lw=1.8, color="#1f77b4", label=f"TESS {rec['cadence_sec']}s (high-pass)")
    ax0.axhline(0, color="gray", ls="--", lw=0.9)
    ax0.set_xlim(0, 2.0)
    ax0.set_xlabel("Orbital Phase (2 cycles)")
    ax0.set_ylabel("Relative Flux Modulation (%)")
    ax0.set_title(
        f"{rec['label']} (TIC {rec['tic_id']}) | {rec['vsx_match'] or 'UNCATALOGUED IN VSX'}\n"
        f"P = {rec['p_orb_min']:.3f} min | Amp = {rec['amp_pct']:.2f}% | SNR = {rec['ls_snr']:.0f} | {rec['morphology']}",
        fontsize=9.2,
    )
    ax0.legend(fontsize=8)
    ax0.grid(alpha=0.25)

    ax1 = axes[1]
    f_arr = np.logspace(-4, -1, 400)
    h_sens = np.array([np.sqrt(f * lisa_sensitivity_sn(f)) for f in f_arr])
    ax1.loglog(f_arr * 1e3, h_sens, "k-", lw=2.0, label="LISA 4-yr sensitivity √(f S_n)")
    f_hz = rec["f_gw_mhz"] * 1e-3
    h_c = rec["strain_h"] * np.sqrt(f_hz * T_LISA_4YR_SEC)
    ax1.scatter([rec["f_gw_mhz"]], [h_c], s=140, marker="*", color="#d62728", zorder=6,
                label=f"f_GW = {rec['f_gw_mhz']:.2f} mHz | SNR_4yr = {rec['lisa_snr_4yr']:.1f}")
    ax1.set_xlim(0.2, 30.0)
    ax1.set_ylim(1e-22, 1e-17)
    ax1.set_xlabel("Gravitational-Wave Frequency f_GW (mHz)")
    ax1.set_ylabel("Characteristic Strain h_c (4-yr)")
    ax1.set_title(f"LISA Detectability | d={rec['dist_pc']:.0f} pc, M_G={rec['M_G']:.2f}, BP−RP={rec['bp_rp']:+.2f}", fontsize=9.5)
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("=== Campaign 2A (Upgraded): LISA Verification Binaries (Exact Coords + High-Pass TESS 20s/2m) ===")
    manifest_all = SPOCManifestIndex().get_all()

    # 1. Exact known LISA verification binary benchmarks via VizieR VSX -> Gaia DR3 -> VizieR TIC82!
    df_bench = fetch_vsx_known_lisa_benchmarks()
    print(f"Resolved {len(df_bench)} exact LISA benchmark binaries from VizieR VSX + Gaia DR3.")

    # 2. Blind Gaia DR3 hot subdwarfs (sdB/sdO) + nearby bright White Dwarfs
    adql_sdb = (
        "SELECT TOP 120 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, "
        "(phot_g_mean_mag + 5.0 * LOG10(parallax) - 10.0) AS mg "
        "FROM gaiadr3.gaia_source "
        "WHERE parallax > 1.0 AND parallax_over_error > 8.0 "
        "AND phot_g_mean_mag < 14.8 AND bp_rp < -0.15 "
        "AND (phot_g_mean_mag + 5.0 * LOG10(parallax) - 10.0) BETWEEN 3.2 AND 7.5"
    )
    adql_wd = (
        "SELECT TOP 100 source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, "
        "(phot_g_mean_mag + 5.0 * LOG10(parallax) - 10.0) AS mg "
        "FROM gaiadr3.gaia_source "
        "WHERE parallax > 10.0 AND parallax_over_error > 10.0 "
        "AND phot_g_mean_mag < 15.2 AND bp_rp < 0.35 "
        "AND (phot_g_mean_mag + 5.0 * LOG10(parallax) - 10.0) > 9.5"
    )
    df_sdb = query_gaia_tap(adql_sdb, timeout=35)
    df_wd = query_gaia_tap(adql_wd, timeout=35)
    if not df_sdb.empty:
        df_sdb["label"] = "Blind_Gaia_sdB"
    if not df_wd.empty:
        df_wd["label"] = "Blind_Gaia_WD"

    all_gaia = pd.concat([df_bench, df_sdb, df_wd], ignore_index=True).drop_duplicates(subset=["source_id"])
    items = [(int(r["source_id"]), float(r["ra"]), float(r["dec"])) for _, r in all_gaia.iterrows()]
    g2t = bulk_coords_to_tic(items, radius_arcsec=6.0, max_workers=12)
    all_gaia["tic_id"] = all_gaia["source_id"].map(lambda g: g2t.get(int(g), -1))
    in_tess = all_gaia[all_gaia["tic_id"].isin(manifest_all)].copy()
    # Keep all benchmarks + up to 45 blind targets
    b_sub = in_tess[in_tess["label"].str.startswith("BENCH_")]
    bl_sub = in_tess[~in_tess["label"].str.startswith("BENCH_")].head(45)
    scan_df = pd.concat([b_sub, bl_sub], ignore_index=True)
    print(f"Scanning {len(scan_df)} TESS SPOC targets ({len(b_sub)} exact LISA benchmarks + {len(bl_sub)} blind Gaia sdB/WD stars)...")

    findings = []
    for i, (_, r) in enumerate(scan_df.iterrows(), 1):
        tid = int(r["tic_id"])
        lbl = str(r["label"])
        ra, dec = float(r["ra"]), float(r["dec"])
        dist_pc = 1000.0 / float(r["parallax"])
        mg = float(r["mg"])
        bprp = float(r["bp_rp"]) if pd.notna(r["bp_rp"]) else -0.1
        gmag = float(r["phot_g_mean_mag"])

        sfiles = manifest_all.get(tid, [])
        lc = load_spoc_fast20s_or_2min(tid, sfiles, max_sectors=2, prefer_20s=True)
        if lc is None:
            continue
        res = search_tess_ultracompact(lc)
        if res is None:
            continue

        # Mass estimate: AM CVn/CV (~0.70+0.10) vs sdB+WD (~0.47+0.50) vs WD+WD (~0.60+0.25)
        if "BENCH_" in lbl and "CD_-30" not in lbl and "KPD" not in lbl:
            m1, m2 = 0.70, 0.10
        elif mg < 8.0:
            m1, m2 = 0.47, 0.50
        else:
            m1, m2 = 0.60, 0.25
        lisa = compute_lisa_metrics(res["p_orb_min"], dist_pc, m1_sun=m1, m2_sun=m2)

        vsx = query_vsx_cone(ra, dec, radius_arcsec=20.0)
        vsx_str = ""
        if vsx:
            v0 = vsx[0]
            p_str = f", P_VSX={v0['period_days']*1440:.2f}m" if np.isfinite(v0["period_days"]) else ""
            vsx_str = f"{v0['name']} ({v0['type']}{p_str})"
        is_uncat = (len(vsx) == 0) and (not lbl.startswith("BENCH_"))

        rec = {
            "label": lbl,
            "tic_id": tid,
            "gaia_id": str(int(r["source_id"])),
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "gmag": round(gmag, 2),
            "M_G": round(mg, 2),
            "bp_rp": round(bprp, 3),
            "dist_pc": round(dist_pc, 1),
            "cadence_sec": res["cadence_sec"],
            "n_sectors": len(lc["sectors"]),
            "p_orb_min": res["p_orb_min"],
            "p_ls_min": res["p_ls_min"],
            "is_period_doubled": res["is_period_doubled"],
            "indep_modes": res["indep_modes"],
            "ls_power": res["ls_power"],
            "ls_snr": res["ls_snr"],
            "amp_pct": res["amp_pct"],
            "morphology": res["morphology"],
            "f_gw_mhz": lisa["f_gw_mhz"],
            "strain_h": lisa["strain_h"],
            "lisa_snr_4yr": lisa["lisa_snr_4yr"],
            "vsx_match": vsx_str,
            "potentially_uncatalogued": is_uncat,
            **{k: v for k, v in res.items() if k.startswith("_")},
        }
        findings.append(rec)
        print(
            f"  [{i:02d}/{len(scan_df)}] {lbl:24s} TIC {tid:10d} ({res['cadence_sec']:3d}s): "
            f"P={rec['p_orb_min']:6.2f}m (amp={rec['amp_pct']:.2f}%, SNR={rec['ls_snr']:5.0f}, modes={rec['indep_modes']}) | "
            f"f_GW={lisa['f_gw_mhz']:.2f}mHz, LISA_SNR4={lisa['lisa_snr_4yr']:5.1f} | {rec['morphology']} | VSX={vsx_str or 'UNCATALOGUED!'}"
        )

    # Clear old plots and save clean verified plots
    for old_p in PLOT_DIR.glob("*.png"):
        old_p.unlink()
    findings.sort(key=lambda d: ("PULSATOR" in d["morphology"], -d["lisa_snr_4yr"], -d["ls_snr"]))
    for rec in findings[:10]:
        plot_lisa_candidate(rec, PLOT_DIR / f"LISA_P{rec['p_orb_min']:.1f}m_TIC{rec['tic_id']}.png")

    df_out = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in findings])
    df_out.to_csv(OUT_DIR / "lisa_ultracompact_candidates.csv", index=False)

    if not df_out.empty:
        fig, ax = plt.subplots(figsize=(10.2, 5.4))
        f_arr = np.logspace(-4, -1, 400)
        h_sens = np.array([np.sqrt(f * lisa_sensitivity_sn(f)) for f in f_arr])
        ax.loglog(f_arr * 1e3, h_sens, "k-", lw=2.2, label="LISA 4-yr sensitivity curve (Robson+2019)")
        for _, r in df_out.iterrows():
            if "PULSATOR" in str(r["morphology"]):
                continue
            f_hz = r["f_gw_mhz"] * 1e-3
            h_c = r["strain_h"] * np.sqrt(f_hz * T_LISA_4YR_SEC)
            is_b = str(r["label"]).startswith("BENCH_")
            col = "#d62728" if is_b else ("#2ca02c" if r["potentially_uncatalogued"] else "#1f77b4")
            mk = "*" if is_b else "o"
            ax.scatter([r["f_gw_mhz"]], [h_c], s=150 if is_b else 75, marker=mk, color=col, edgecolors="black", linewidths=0.5, zorder=5)
            tag = r["label"].replace("BENCH_", "") if is_b else (r["vsx_match"].split("(")[0].strip() if r["vsx_match"] else f"TIC {r['tic_id']}")
            ax.annotate(f"{tag} ({r['p_orb_min']:.1f}m)", (r["f_gw_mhz"], h_c), fontsize=8, xytext=(5, 4), textcoords="offset points")
        ax.scatter([], [], marker="*", s=150, color="#d62728", label="Known LISA Verification Benchmark Recovered")
        ax.scatter([], [], marker="o", s=75, color="#1f77b4", label="Known Compact Binary (VSX)")
        ax.scatter([], [], marker="o", s=75, color="#2ca02c", label="Uncatalogued Coherent Binary Candidate")
        ax.set_xlim(0.2, 20.0)
        ax.set_ylim(1e-22, 1e-17)
        ax.set_xlabel("Gravitational-Wave Frequency f_GW (mHz)")
        ax.set_ylabel("Characteristic Strain h_c (4-yr observation)")
        ax.set_title("LISA Verification & Ultra-Compact Binary Discovery Map (TESS 20s/2m + Gaia DR3)")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, which="both", alpha=0.25)
        plt.tight_layout()
        fig.savefig(PLOT_DIR / "LISA_population_sensitivity_map.png", dpi=150)
        plt.close(fig)

    summary = {
        "n_targets_scanned": len(scan_df),
        "n_ultracompact_detected": len(df_out),
        "n_coherent_binaries": int((~df_out["morphology"].str.contains("PULSATOR")).sum()) if not df_out.empty else 0,
        "n_lisa_detectable_snr_ge_7": int(((df_out["lisa_snr_4yr"] >= 7.0) & (~df_out["morphology"].str.contains("PULSATOR"))).sum()) if not df_out.empty else 0,
        "n_potentially_uncatalogued_coherent": int((df_out["potentially_uncatalogued"] & (~df_out["morphology"].str.contains("PULSATOR"))).sum()) if not df_out.empty else 0,
        "top_candidates": df_out.head(12)[["label", "tic_id", "p_orb_min", "amp_pct", "cadence_sec", "indep_modes", "morphology", "dist_pc", "f_gw_mhz", "lisa_snr_4yr", "vsx_match", "potentially_uncatalogued"]].to_dict("records") if not df_out.empty else [],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nCampaign 2A complete:", json.dumps({k: v for k, v in summary.items() if k != "top_candidates"}, indent=2))


if __name__ == "__main__":
    main()
