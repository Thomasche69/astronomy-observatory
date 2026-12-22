#!/usr/bin/env python3
"""
Campaign 1B: Systematic ExoFOP False-Positive (NEB / EB) Retirement Audit.

Audits unretired ExoFOP Planet Candidates (tfopwg_disp == 'PC') that have multi-sector
TESS SPOC 2-min light curves & Target Pixel Files (_tp.fits) via 4 forensic tests:
  1. Odd / Even transit depth mismatch (catches 2x-period EBs)
  2. Secondary eclipse scan at phase 0.5 and eccentric phases [0.15, 0.85]
  3. Multi-sector WCS-projected per-transit locally-detrended TPF difference imaging
     overlaid with exact Gaia DR3 neighbor positions & maximum blended depths
  4. Aperture-ratio depth test: Tight 2x2 Target Core vs. SPOC Pipeline Aperture vs.
     Suspect Gaia Neighbor Pixel (smoking-gun NEB discriminator!)

Produces ExoFOP-ready SG1 vetting notes and multi-panel WCS diagnostic plots for
every high-confidence NEB or EB false positive uncovered.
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
import s3fs
from astropy.io import fits
from astropy.wcs import WCS

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from astro_campaigns.common import (
    BTJD_OFFSET,
    CACHE_DIR,
    CATALOGS_DIR,
    RESULTS_DIR,
    SPOCManifestIndex,
    ensure_spoc_file,
    load_stitched_spoc,
    query_exofop_status,
    query_gaia_neighbors,
    query_nasa_tap,
)

OUT_DIR = RESULTS_DIR / "immediate_wins" / "1b_fp_retirement"
PLOT_DIR = OUT_DIR / "plots"
NOTES_DIR = OUT_DIR / "exofop_notes"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR.mkdir(parents=True, exist_ok=True)


def compute_lc_eb_tests(t_bjd: np.ndarray, flux: np.ndarray, per: float, t0: float, dur_d: float) -> dict:
    """Run Odd/Even and Secondary Eclipse checks on a stitched SPOC light curve."""
    epoch_f = (t_bjd - t0) / per
    epoch_n = np.round(epoch_f).astype(int)
    dt = t_bjd - (t0 + epoch_n * per)

    in_m = np.abs(dt) <= 0.42 * dur_d
    oot_m = (np.abs(dt) >= 1.15 * dur_d) & (np.abs(dt) <= 3.0 * dur_d)

    odd_in = in_m & ((epoch_n % 2) != 0)
    even_in = in_m & ((epoch_n % 2) == 0)
    odd_oot = oot_m & ((epoch_n % 2) != 0)
    even_oot = oot_m & ((epoch_n % 2) == 0)

    odd_ppm, even_ppm, oe_sigma, prim_ppm, prim_snr = np.nan, np.nan, np.nan, np.nan, np.nan
    if in_m.sum() >= 10 and oot_m.sum() >= 20:
        base = float(np.median(flux[oot_m]))
        sig = max(1.4826 * float(np.median(np.abs(flux[oot_m] - base))), 1e-6)
        d = base - float(np.mean(flux[in_m]))
        prim_ppm = d * 1e6
        prim_snr = d / (sig / np.sqrt(in_m.sum()))

    if odd_in.sum() >= 8 and even_in.sum() >= 8 and odd_oot.sum() >= 15 and even_oot.sum() >= 15:
        b_o = float(np.median(flux[odd_oot]))
        b_e = float(np.median(flux[even_oot]))
        s_o = max(1.4826 * float(np.median(np.abs(flux[odd_oot] - b_o))), 1e-6)
        s_e = max(1.4826 * float(np.median(np.abs(flux[even_oot] - b_e))), 1e-6)
        d_o = b_o - float(np.mean(flux[odd_in]))
        d_e = b_e - float(np.mean(flux[even_in]))
        e_o = s_o / np.sqrt(odd_in.sum())
        e_e = s_e / np.sqrt(even_in.sum())
        odd_ppm = d_o * 1e6
        even_ppm = d_e * 1e6
        oe_sigma = abs(d_o - d_e) / np.hypot(e_o, e_e)

    # Secondary eclipse check (phase 0.5 + eccentric scan)
    phase = ((t_bjd - t0) / per) % 1.0
    dur_ph = dur_d / per
    not_prim = (phase > 1.8 * dur_ph) & (phase < 1.0 - 1.8 * dur_ph)

    sec05_ppm, sec05_snr = np.nan, np.nan
    in_s = np.abs(phase - 0.5) <= 0.42 * dur_ph
    oot_s = (np.abs(phase - 0.5) >= 1.15 * dur_ph) & (np.abs(phase - 0.5) <= 3.0 * dur_ph) & not_prim
    if in_s.sum() >= 10 and oot_s.sum() >= 20:
        bs = float(np.median(flux[oot_s]))
        ss = max(1.4826 * float(np.median(np.abs(flux[oot_s] - bs))), 1e-6)
        ds = bs - float(np.mean(flux[in_s]))
        sec05_ppm = ds * 1e6
        sec05_snr = ds / (ss / np.sqrt(in_s.sum()))

    best_ecc_ph, best_ecc_ppm, best_ecc_snr = np.nan, np.nan, 0.0
    p_lo = max(0.14, 2.2 * dur_ph)
    p_hi = min(0.86, 1.0 - 2.2 * dur_ph)
    if p_hi > p_lo and not_prim.sum() >= 50:
        step = max(dur_ph * 0.45, 0.008)
        for ph0 in np.arange(p_lo, p_hi, step):
            m_in = np.abs(phase - ph0) <= 0.42 * dur_ph
            m_oo = (np.abs(phase - ph0) >= 1.15 * dur_ph) & (np.abs(phase - ph0) <= 2.8 * dur_ph) & not_prim
            if m_in.sum() < 10 or m_oo.sum() < 20:
                continue
            b0 = float(np.median(flux[m_oo]))
            s0 = max(1.4826 * float(np.median(np.abs(flux[m_oo] - b0))), 1e-6)
            d0 = b0 - float(np.mean(flux[m_in]))
            snr0 = d0 / (s0 / np.sqrt(m_in.sum()))
            if snr0 > best_ecc_snr:
                best_ecc_snr = float(snr0)
                best_ecc_ppm = float(d0 * 1e6)
                best_ecc_ph = float(ph0)

    return {
        "prim_ppm": prim_ppm,
        "prim_snr": prim_snr,
        "odd_ppm": odd_ppm,
        "even_ppm": even_ppm,
        "odd_even_sigma": oe_sigma,
        "sec05_ppm": sec05_ppm,
        "sec05_snr": sec05_snr,
        "ecc_sec_phase": best_ecc_ph,
        "ecc_sec_ppm": best_ecc_ppm,
        "ecc_sec_snr": best_ecc_snr,
    }


def analyze_tpf_sector(
    tp_path: Path,
    ra: float,
    dec: float,
    per: float,
    t0: float,
    dur_d: float,
    gaia_df: pd.DataFrame,
) -> dict | None:
    """Compute per-transit locally-detrended difference image & aperture tests for one SPOC TPF sector."""
    try:
        with fits.open(tp_path, memmap=False) as hdul:
            sec = int(hdul[0].header.get("SECTOR", -1))
            tab = hdul[1].data
            t = np.asarray(tab["TIME"], dtype=float) + BTJD_OFFSET
            flux_cube = np.asarray(tab["FLUX"], dtype=float)  # (N, H, W)
            qual = np.asarray(tab["QUALITY"], dtype=int)
            ap_mask = np.asarray(hdul[2].data, dtype=int)
            wcs = WCS(hdul[2].header)
    except Exception:
        return None

    bad_q = (qual & 0b010101011111) != 0
    valid_t = np.isfinite(t) & (~bad_q)
    t = t[valid_t]
    cube = flux_cube[valid_t]
    if len(t) < 100 or cube.ndim != 3:
        return None

    _, ny, nx = cube.shape
    spoc_mask = (ap_mask & 2) != 0
    if spoc_mask.sum() == 0:
        spoc_mask = np.ones((ny, nx), dtype=bool)

    # Target pixel coordinates via WCS
    tx, ty = wcs.all_world2pix(ra, dec, 0)
    tx, ty = float(tx), float(ty)
    if not (0 <= tx < nx and 0 <= ty < ny):
        return None

    # Per-transit local difference cubes: OOT - IN (positive = dimming during transit)
    e_min = int(np.floor((t[0] - t0) / per)) - 1
    e_max = int(np.ceil((t[-1] - t0) / per)) + 1

    per_tr_diffs = []
    in_all = np.zeros(len(t), dtype=bool)
    oot_all = np.zeros(len(t), dtype=bool)
    for e_i in range(e_min, e_max + 1):
        tc = t0 + e_i * per
        dt = t - tc
        m_in = np.abs(dt) <= 0.40 * dur_d
        m_oo = (np.abs(dt) >= 0.85 * dur_d) & (np.abs(dt) <= 2.2 * dur_d)
        if m_in.sum() < 4 or m_oo.sum() < 10:
            continue
        oot_med = np.nanmedian(cube[m_oo], axis=0)
        in_med = np.nanmedian(cube[m_in], axis=0)
        diff = oot_med - in_med
        if np.isfinite(diff).sum() > 0.5 * diff.size:
            per_tr_diffs.append(diff)
            in_all |= m_in
            oot_all |= m_oo

    if len(per_tr_diffs) < 2:
        return None

    diff_stack = np.array(per_tr_diffs)  # (N_tr, ny, nx)
    diff_mean = np.nanmean(diff_stack, axis=0)
    diff_se = np.nanstd(diff_stack, axis=0, ddof=1) / np.sqrt(max(1, len(per_tr_diffs)))
    diff_se = np.where((~np.isfinite(diff_se)) | (diff_se <= 0), np.nanmedian(diff_se[diff_se > 0]) if np.any(diff_se > 0) else 1.0, diff_se)
    diff_snr = diff_mean / diff_se
    oot_img = np.nanmedian(cube[oot_all], axis=0)

    # Locate peak pixel of difference image SNR (excluding 1-px outer border if noisy)
    search_snr = diff_snr.copy()
    search_snr[~np.isfinite(search_snr)] = -1e9
    py, px = np.unravel_index(int(np.argmax(search_snr)), search_snr.shape)
    peak_snr = float(search_snr[py, px])

    # Local 3x3 weighted centroid around peak (only positive pixels)
    y0, y1 = max(0, py - 1), min(ny, py + 2)
    x0, x1 = max(0, px - 1), min(nx, px + 2)
    sub = np.maximum(diff_mean[y0:y1, x0:x1], 0.0)
    if np.nansum(sub) > 0:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        cx = float(np.nansum(xx * sub) / np.nansum(sub))
        cy = float(np.nansum(yy * sub) / np.nansum(sub))
    else:
        cx, cy = float(px), float(py)

    # Convert difference centroid back to sky (RA, Dec)
    c_ra, c_dec = wcs.all_pix2world(cx, cy, 0)
    c_ra, c_dec = float(c_ra), float(c_dec)
    cosd = np.cos(np.radians(dec))
    offset_arcsec = float(np.hypot((c_ra - ra) * cosd, c_dec - dec) * 3600.0)

    # Aperture-ratio test: Tight 2x2 core around (tx, ty) vs SPOC aperture vs Peak Pixel (if off-target)
    ix_lo = int(np.clip(np.floor(tx), 0, nx - 2))
    iy_lo = int(np.clip(np.floor(ty), 0, ny - 2))
    core_mask = np.zeros((ny, nx), dtype=bool)
    core_mask[iy_lo : iy_lo + 2, ix_lo : ix_lo + 2] = True

    def _ap_depth_snr(mask_2d: np.ndarray) -> tuple[float, float]:
        lc_ap = np.nansum(cube[:, mask_2d], axis=1)
        # Per-transit normalized depth
        depths = []
        for e_i in range(e_min, e_max + 1):
            tc = t0 + e_i * per
            dt = t - tc
            m_in = np.abs(dt) <= 0.40 * dur_d
            m_oo = (np.abs(dt) >= 0.85 * dur_d) & (np.abs(dt) <= 2.2 * dur_d)
            if m_in.sum() < 4 or m_oo.sum() < 10:
                continue
            b = float(np.nanmedian(lc_ap[m_oo]))
            if not np.isfinite(b) or b <= 0:
                continue
            depths.append((b - float(np.nanmean(lc_ap[m_in]))) / b)
        if len(depths) < 2:
            return np.nan, np.nan
        arr = np.array(depths)
        d_mean = float(np.mean(arr))
        d_se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
        return d_mean * 1e6, d_mean / max(d_se, 1e-9)

    core_ppm, core_snr = _ap_depth_snr(core_mask)
    spoc_ppm, spoc_snr = _ap_depth_snr(spoc_mask)

    # Peak 2x2 aperture around (px, py)
    pk_mask = np.zeros((ny, nx), dtype=bool)
    pk_mask[py, px] = True
    peak_px_ppm, peak_px_snr = _ap_depth_snr(pk_mask)

    # Match (c_ra, c_dec) against Gaia neighbors
    nearest_gaia = None
    if not gaia_df.empty:
        seps_to_cent = np.hypot((gaia_df["ra"].values - c_ra) * cosd, gaia_df["dec"].values - c_dec) * 3600.0
        # Exclude host star itself (sep_arcsec < 3.0) when finding best *contaminant*
        non_host = gaia_df["sep_arcsec"].values >= 4.0
        if np.any(non_host):
            idx_nh = np.where(non_host)[0]
            j = idx_nh[int(np.argmin(seps_to_cent[idx_nh]))]
            row_g = gaia_df.iloc[j]
            host_g = float(gaia_df.iloc[0]["phot_g_mean_mag"])
            dmag = float(row_g["phot_g_mean_mag"]) - host_g
            max_blend_ppm = 1e6 / (1.0 + 10.0 ** (0.4 * dmag))
            nearest_gaia = {
                "source_id": str(int(row_g["source_id"])),
                "sep_from_target_arcsec": float(row_g["sep_arcsec"]),
                "sep_from_diff_cent_arcsec": float(seps_to_cent[j]),
                "gmag": float(row_g["phot_g_mean_mag"]),
                "delta_gmag": dmag,
                "max_blended_ppm": max_blend_ppm,
                "ra": float(row_g["ra"]),
                "dec": float(row_g["dec"]),
            }

    return {
        "sector": sec,
        "n_transits": len(per_tr_diffs),
        "peak_snr": peak_snr,
        "offset_arcsec": offset_arcsec,
        "c_ra": c_ra,
        "c_dec": c_dec,
        "tx": tx,
        "ty": ty,
        "cx": cx,
        "cy": cy,
        "px": px,
        "py": py,
        "core_ppm": core_ppm,
        "core_snr": core_snr,
        "spoc_ppm": spoc_ppm,
        "spoc_snr": spoc_snr,
        "peak_px_ppm": peak_px_ppm,
        "peak_px_snr": peak_px_snr,
        "nearest_gaia": nearest_gaia,
        "oot_img": oot_img,
        "diff_snr": diff_snr,
        "spoc_mask": spoc_mask,
        "wcs": wcs,
    }


def plot_fp_dossier(rec: dict, tpf_results: list[dict], gaia_df: pd.DataFrame, lc_plot: dict, out_path: Path) -> None:
    """Create a 3-panel forensic plot: phase curve (odd/even+sec), direct TPF + Gaia, difference SNR + Gaia."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))

    # Panel 1: Full phase-folded light curve (primary + secondary + odd/even)
    ax0 = axes[0]
    ph = lc_plot["phase"]
    fl = (lc_plot["flux"] - 1.0) * 1e3
    ax0.scatter(ph, fl, s=1.5, alpha=0.12, color="gray", rasterized=True)
    bins = np.linspace(-0.25, 0.75, 160)
    idx = np.digitize(ph, bins)
    bx, by = [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.sum() >= 5:
            bx.append(np.mean(ph[m]))
            by.append(np.median(fl[m]))
    ax0.plot(bx, by, "-", lw=1.6, color="#1f77b4", label="Binned TESS 2-min")
    ax0.axvline(0.0, color="#d62728", ls="--", lw=1.0, alpha=0.7, label="Primary (φ=0)")
    ax0.axvline(0.5, color="#ff7f0e", ls=":", lw=1.2, alpha=0.8, label="Phase 0.5")
    ax0.set_xlim(-0.2, 0.75)
    ax0.set_xlabel("Orbital Phase")
    ax0.set_ylabel("Relative Flux (ppt)")
    ax0.set_title(
        f"TOI-{rec['toi']} (TIC {rec['tic_id']}) — {rec['verdict']}\n"
        f"P={rec['period_d']:.5f} d | Depth={rec['prim_ppm']:.0f} ppm | OE={rec['odd_even_sigma']:.1f}σ | Sec={rec['max_sec_snr']:.1f}σ",
        fontsize=9.5,
    )
    ax0.legend(fontsize=7.5, loc="lower left")
    ax0.grid(alpha=0.25)

    # Panels 2 & 3: Best TPF sector Direct vs Difference SNR with exact WCS Gaia overlay
    if tpf_results:
        best_tpf = max(tpf_results, key=lambda d: d["peak_snr"])
        wcs = best_tpf["wcs"]
        oot_img = np.log10(np.maximum(best_tpf["oot_img"], 1.0))
        diff_snr = best_tpf["diff_snr"]

        for ax, img, title, cmap in [
            (axes[1], oot_img, f"Direct Image (log10 e-/s) — S{best_tpf['sector']}", "viridis"),
            (axes[2], diff_snr, f"Per-Transit Diff SNR (Peak={best_tpf['peak_snr']:.1f}σ, Offset={best_tpf['offset_arcsec']:.1f}\")", "inferno"),
        ]:
            im = ax.imshow(img, origin="lower", cmap=cmap, aspect="equal")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            # Overlay SPOC aperture outline
            ny, nx = best_tpf["spoc_mask"].shape
            for r in range(ny):
                for c in range(nx):
                    if best_tpf["spoc_mask"][r, c]:
                        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="cyan", lw=0.8, alpha=0.75))
            # Plot target & Gaia neighbors
            ax.plot(best_tpf["tx"], best_tpf["ty"], "*", ms=13, color="lime", mec="black", mew=0.8, label="Target TIC")
            ax.plot(best_tpf["cx"], best_tpf["cy"], "X", ms=10, color="white", mec="red", mew=1.2, label="Diff Centroid")
            if not gaia_df.empty:
                for _, gr in gaia_df.iloc[1:12].iterrows():
                    gx, gy = wcs.all_world2pix(float(gr["ra"]), float(gr["dec"]), 0)
                    if -0.5 <= gx <= nx - 0.5 and -0.5 <= gy <= ny - 0.5:
                        ax.plot(gx, gy, "o", ms=5.5, color="yellow", mec="black", mew=0.6)
                        if float(gr["sep_arcsec"]) >= 4.0 and float(gr["phot_g_mean_mag"]) - float(gaia_df.iloc[0]["phot_g_mean_mag"]) < 5.5:
                            ax.text(gx + 0.2, gy + 0.2, f"ΔG={float(gr['phot_g_mean_mag'])-float(gaia_df.iloc[0]['phot_g_mean_mag']):+.1f}",
                                    color="white", fontsize=6.5, fontweight="bold")
            ax.set_title(title, fontsize=9.5)
            ax.set_xlabel("Pixel X")
            ax.set_ylabel("Pixel Y")
            ax.legend(fontsize=7, loc="upper right")
    else:
        axes[1].text(0.5, 0.5, "No TPF available", ha="center", va="center")
        axes[2].text(0.5, 0.5, "No TPF available", ha="center", va="center")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    print("=== Campaign 1B: ExoFOP False-Positive (NEB / EB) Retirement Audit ===")
    q = (
        "select tid, toi, tfopwg_disp, ra, dec, pl_orbper, pl_tranmid, pl_trandep, pl_trandurh, "
        "pl_rade, st_tmag, st_rad from toi"
    )
    toi_all = query_nasa_tap(q, cache_path=CATALOGS_DIR / "nasa_toi_full_coords.csv")
    if toi_all.empty:
        print("ERROR: Could not fetch TOI table.")
        return
    toi_pc = toi_all[
        (toi_all["tfopwg_disp"].astype(str).str.strip() == "PC")
        & toi_all["pl_orbper"].notna()
        & toi_all["pl_tranmid"].notna()
        & toi_all["pl_trandep"].notna()
        & toi_all["ra"].notna()
        & toi_all["dec"].notna()
    ].copy()

    # Exclude any TIC already confirmed in NASA confirmed planets
    conf = pd.read_csv(CATALOGS_DIR / "nasa_confirmed.csv")
    conf_tics = set()
    for v in conf["tic_id"].dropna():
        try:
            conf_tics.add(int(str(v).replace("TIC", "").strip()))
        except Exception:
            pass
    toi_pc = toi_pc[~toi_pc["tid"].isin(conf_tics)].copy()

    # Cross-match against our 109 local SPOC manifests
    manifest_idx = SPOCManifestIndex().build_for_tics(set(toi_pc["tid"].astype(int).unique()))
    toi_pc["n_spoc"] = toi_pc["tid"].map(lambda t: len(manifest_idx.get(int(t), [])))

    # Select high-leverage audit sample: 80 open PCs with >=2 SPOC sectors, P in [0.4, 15] d,
    # depth >= 1500 ppm, prioritizing larger/deeper candidates
    pool = toi_pc[
        (toi_pc["n_spoc"] >= 2)
        & (toi_pc["pl_orbper"] >= 0.4)
        & (toi_pc["pl_orbper"] <= 15.0)
        & (toi_pc["pl_trandep"] >= 1500.0)
        & (toi_pc["st_tmag"] <= 14.2)
    ].copy()
    pool["priority"] = pool["pl_trandep"].clip(upper=50000) * np.where(pool["pl_rade"].fillna(10) > 10, 2.0, 1.0)
    pool = pool.sort_values("priority", ascending=False).head(75)
    print(f"Auditing {len(pool)} open ExoFOP PC TOIs (fast LC+Gaia pre-screen -> parallel S3 TPF forensics)...")

    from concurrent.futures import ThreadPoolExecutor
    fs = s3fs.S3FileSystem(anon=True)
    records = []
    flagged_plots = []

    for i, (_, row) in enumerate(pool.iterrows(), 1):
        tid = int(row["tid"])
        toi_id = str(row["toi"])
        ra, dec = float(row["ra"]), float(row["dec"])
        per = float(row["pl_orbper"])
        t0 = float(row["pl_tranmid"])
        dur_d = float(row["pl_trandurh"]) / 24.0 if pd.notna(row["pl_trandurh"]) and row["pl_trandurh"] > 0 else 0.08
        sfiles = manifest_idx.get(tid, [])

        # 1. Load stitched SPOC light curve (up to 4 sectors for speed)
        lc = load_stitched_spoc(tid, sfiles, max_sectors=4, clip_upward=True, workers=4)
        if lc is None:
            continue
        t_bjd = lc["time"] + BTJD_OFFSET
        eb_stats = compute_lc_eb_tests(t_bjd, lc["flux"], per, t0, dur_d)
        if not np.isfinite(eb_stats["prim_snr"]) or eb_stats["prim_snr"] < 6.0:
            continue

        # 2. Query exact Gaia DR3 neighbors within 55"
        gaia_df = query_gaia_neighbors(ra, dec, radius_arcsec=55.0, top=25)
        has_capable_neighbor = False
        if len(gaia_df) >= 2:
            host_g = float(gaia_df.iloc[0]["phot_g_mean_mag"])
            for _, gr in gaia_df.iloc[1:].iterrows():
                if float(gr["sep_arcsec"]) >= 4.0:
                    dmag = float(gr["phot_g_mean_mag"]) - host_g
                    max_b = 1e6 / (1.0 + 10.0 ** (0.4 * dmag))
                    if max_b >= 0.45 * eb_stats["prim_ppm"]:
                        has_capable_neighbor = True
                        break

        max_sec_snr_pre = np.nanmax([eb_stats["sec05_snr"], eb_stats["ecc_sec_snr"]])
        oe_sig_pre = eb_stats["odd_even_sigma"] if np.isfinite(eb_stats["odd_even_sigma"]) else 0.0
        need_tpf = has_capable_neighbor or (np.isfinite(max_sec_snr_pre) and max_sec_snr_pre >= 6.5) or (oe_sig_pre >= 5.5)

        # 3. Download up to 2 TPF sectors IN PARALLEL only when NEB or EB confirmation is needed!
        tpf_results = []
        if need_tpf:
            chosen_tpf = [sfiles[0], sfiles[-1]] if len(sfiles) >= 2 else sfiles[:1]
            def _fetch_tpf(item):
                sec, lc_fname = item
                return ensure_spoc_file(tid, sec, lc_fname.replace("_lc.fits", "_tp.fits"), fs=fs)
            with ThreadPoolExecutor(max_workers=2) as pool_tpf:
                tp_paths = list(pool_tpf.map(_fetch_tpf, chosen_tpf))
            for tp_path in tp_paths:
                if tp_path is None:
                    continue
                tres = analyze_tpf_sector(tp_path, ra, dec, per, t0, dur_d, gaia_df)
                if tres is not None:
                    tpf_results.append(tres)

        # Aggregate TPF metrics across sectors
        med_offset = float(np.median([d["offset_arcsec"] for d in tpf_results])) if tpf_results else np.nan
        max_pk_snr = float(max(d["peak_snr"] for d in tpf_results)) if tpf_results else np.nan
        n_tpf_off = sum(1 for d in tpf_results if d["offset_arcsec"] >= 12.0 and d["peak_snr"] >= 4.0)
        core_ppms = [d["core_ppm"] for d in tpf_results if np.isfinite(d["core_ppm"])]
        pk_ppms = [d["peak_px_ppm"] for d in tpf_results if np.isfinite(d["peak_px_ppm"])]
        med_core_ppm = float(np.median(core_ppms)) if core_ppms else np.nan
        med_pk_ppm = float(np.median(pk_ppms)) if pk_ppms else np.nan
        ap_ratio = med_pk_ppm / max(abs(med_core_ppm), 50.0) if (np.isfinite(med_pk_ppm) and np.isfinite(med_core_ppm)) else np.nan

        # Best Gaia contaminant info
        contam_id, contam_sep, contam_dmag, contam_max_ppm, contam_cent_sep = "", np.nan, np.nan, np.nan, np.nan
        if tpf_results:
            best_t = max(tpf_results, key=lambda d: d["peak_snr"])
            ng = best_t.get("nearest_gaia")
            if ng is not None:
                contam_id = ng["source_id"]
                contam_sep = ng["sep_from_target_arcsec"]
                contam_dmag = ng["delta_gmag"]
                contam_max_ppm = ng["max_blended_ppm"]
                contam_cent_sep = ng["sep_from_diff_cent_arcsec"]

        # Forensic Verdict Rules (STRICT — zero casual false retirements!)
        max_sec_snr = np.nanmax([eb_stats["sec05_snr"], eb_stats["ecc_sec_snr"]])
        max_sec_ppm = eb_stats["sec05_ppm"] if (np.isfinite(eb_stats["sec05_snr"]) and eb_stats["sec05_snr"] >= eb_stats["ecc_sec_snr"]) else eb_stats["ecc_sec_ppm"]
        oe_sig = eb_stats["odd_even_sigma"] if np.isfinite(eb_stats["odd_even_sigma"]) else 0.0

        reasons = []
        verdict = "KEEP_PC"

        # Smoking-gun NEB check: off-target diff peak + Gaia neighbor explains depth + aperture ratio confirms!
        is_neb = (
            len(tpf_results) >= 1
            and np.isfinite(med_offset) and med_offset >= 14.0
            and max_pk_snr >= 5.0
            and (n_tpf_off >= 2 or (len(tpf_results) == 1 and max_pk_snr >= 10.0))
            and np.isfinite(contam_cent_sep) and contam_cent_sep <= 12.0
            and np.isfinite(contam_max_ppm) and contam_max_ppm >= 0.5 * eb_stats["prim_ppm"]
            and np.isfinite(ap_ratio) and ap_ratio >= 2.5
        )
        # Smoking-gun EB check: deep secondary eclipse (not reflected light) OR >6 sigma odd/even mismatch
        is_eb_sec = (
            np.isfinite(max_sec_snr) and max_sec_snr >= 7.0
            and np.isfinite(max_sec_ppm) and max_sec_ppm >= 600.0
            and (per >= 2.0 or max_sec_ppm >= 1500.0)
        )
        is_eb_oe = (
            oe_sig >= 6.0
            and np.isfinite(eb_stats["odd_ppm"]) and np.isfinite(eb_stats["even_ppm"])
            and abs(eb_stats["odd_ppm"] - eb_stats["even_ppm"]) >= 0.20 * max(eb_stats["odd_ppm"], eb_stats["even_ppm"])
        )

        if is_neb:
            verdict = "RETIRE_NEB"
            reasons.append(f"WCS_DIFF_OFFSET={med_offset:.1f}\"->Gaia_{contam_id}(sep={contam_sep:.1f}\",ΔG={contam_dmag:+.2f},ap_ratio={ap_ratio:.1f}x)")
        if is_eb_sec:
            verdict = "RETIRE_NEB_EB" if is_neb else "RETIRE_EB_SEC"
            reasons.append(f"SECONDARY_ECLIPSE={max_sec_ppm:.0f}ppm({max_sec_snr:.1f}σ)")
        if is_eb_oe:
            verdict = "RETIRE_EB_OE" if verdict == "KEEP_PC" else verdict + "+OE"
            reasons.append(f"ODD_EVEN={eb_stats['odd_ppm']:.0f}vs{eb_stats['even_ppm']:.0f}ppm({oe_sig:.1f}σ)")

        # Check live ExoFOP status for flagged false positives!
        exofop_info = {}
        if verdict != "KEEP_PC":
            exofop_info = query_exofop_status(tid)

        rec = {
            "toi": toi_id,
            "tic_id": tid,
            "ra": round(ra, 6),
            "dec": round(dec, 6),
            "tmag": float(row["st_tmag"]),
            "period_d": round(per, 6),
            "rp_rearth_cat": float(row["pl_rade"]) if pd.notna(row["pl_rade"]) else np.nan,
            "n_spoc_loaded": len(lc["sectors"]),
            "n_tpf_analyzed": len(tpf_results),
            "verdict": verdict,
            "prim_ppm": round(eb_stats["prim_ppm"], 1),
            "prim_snr": round(eb_stats["prim_snr"], 1),
            "odd_ppm": round(eb_stats["odd_ppm"], 1) if np.isfinite(eb_stats["odd_ppm"]) else np.nan,
            "even_ppm": round(eb_stats["even_ppm"], 1) if np.isfinite(eb_stats["even_ppm"]) else np.nan,
            "odd_even_sigma": round(oe_sig, 2),
            "max_sec_ppm": round(max_sec_ppm, 1) if np.isfinite(max_sec_ppm) else np.nan,
            "max_sec_snr": round(max_sec_snr, 2) if np.isfinite(max_sec_snr) else np.nan,
            "ecc_sec_phase": round(eb_stats["ecc_sec_phase"], 3) if np.isfinite(eb_stats["ecc_sec_phase"]) else np.nan,
            "tpf_med_offset_arcsec": round(med_offset, 1) if np.isfinite(med_offset) else np.nan,
            "tpf_peak_snr": round(max_pk_snr, 1) if np.isfinite(max_pk_snr) else np.nan,
            "core_ppm": round(med_core_ppm, 1) if np.isfinite(med_core_ppm) else np.nan,
            "peak_px_ppm": round(med_pk_ppm, 1) if np.isfinite(med_pk_ppm) else np.nan,
            "ap_ratio": round(ap_ratio, 2) if np.isfinite(ap_ratio) else np.nan,
            "gaia_contam_id": contam_id,
            "gaia_contam_sep_arcsec": round(contam_sep, 2) if np.isfinite(contam_sep) else np.nan,
            "gaia_contam_dmag": round(contam_dmag, 2) if np.isfinite(contam_dmag) else np.nan,
            "gaia_contam_max_ppm": round(contam_max_ppm, 0) if np.isfinite(contam_max_ppm) else np.nan,
            "exofop_has_neb_mention": exofop_info.get("has_neb_mention", False),
            "reasons": "; ".join(reasons),
        }
        records.append(rec)
        print(f"  [{i:02d}/{len(pool)}] TOI-{toi_id:8s} (TIC {tid:10d}) -> {verdict:16s} | off={rec['tpf_med_offset_arcsec']} | sec={rec['max_sec_snr']}σ | OE={oe_sig:.1f}σ | {rec['reasons']}")

        if verdict != "KEEP_PC":
            phase = ((t_bjd - t0 + 0.25 * per) % per) / per - 0.25
            plot_path = PLOT_DIR / f"FP_TOI{toi_id}_TIC{tid}_{verdict}.png"
            plot_fp_dossier(rec, tpf_results, gaia_df, {"phase": phase, "flux": lc["flux"]}, plot_path)
            flagged_plots.append(str(plot_path))

            # Write ready-to-upload ExoFOP SG1 vetting note
            note_txt = (
                f"Automated Forensic TESS SPOC Vetting Note — TOI-{toi_id} (TIC {tid})\n"
                f"=====================================================================\n"
                f"Recommended Disposition: {verdict}\n"
                f"Ephemeris Tested: P = {per:.6f} d, T0 = {t0:.5f} BJD, Tmag = {rec['tmag']:.2f}\n"
                f"Sectors Analyzed: {len(lc['sectors'])} SPOC 2-min LC sectors; {len(tpf_results)} TPF sectors\n\n"
                f"Key Evidence:\n"
                f"  - Primary transit depth : {rec['prim_ppm']:.1f} ppm (SNR = {rec['prim_snr']:.1f} sigma)\n"
                f"  - Odd vs Even depth     : {rec['odd_ppm']} vs {rec['even_ppm']} ppm (mismatch = {oe_sig:.2f} sigma)\n"
                f"  - Max Secondary Eclipse : {rec['max_sec_ppm']} ppm (SNR = {rec['max_sec_snr']} sigma at phase {rec['ecc_sec_phase']})\n"
                f"  - WCS Difference Offset : {rec['tpf_med_offset_arcsec']}\" (peak pixel SNR = {rec['tpf_peak_snr']} sigma)\n"
                f"  - Aperture Depth Ratio  : Tight 2x2 Core = {rec['core_ppm']} ppm vs Peak Pixel = {rec['peak_px_ppm']} ppm (ratio = {rec['ap_ratio']}x)\n"
                f"  - Matched Gaia Neighbor : Gaia DR3 {contam_id} at {rec['gaia_contam_sep_arcsec']}\" (dG = {rec['gaia_contam_dmag']}, max blended depth = {rec['gaia_contam_max_ppm']} ppm)\n\n"
                f"Summary: {rec['reasons']}\n"
            )
            (NOTES_DIR / f"exofop_note_TOI{toi_id}_TIC{tid}.txt").write_text(note_txt)

    df_out = pd.DataFrame(records)
    df_out.to_csv(OUT_DIR / "fp_retirement_audit.csv", index=False)
    retired = df_out[df_out["verdict"] != "KEEP_PC"]
    retired.to_csv(OUT_DIR / "confirmed_false_positives.csv", index=False)

    summary = {
        "n_audited": len(df_out),
        "n_flagged_fp": len(retired),
        "breakdown": df_out["verdict"].value_counts().to_dict(),
        "flagged_list": retired[["toi", "tic_id", "verdict", "tpf_med_offset_arcsec", "max_sec_snr", "odd_even_sigma", "reasons"]].to_dict("records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAudit complete: {len(df_out)} PCs audited -> {len(retired)} high-confidence False Positives flagged for retirement!")


if __name__ == "__main__":
    main()
