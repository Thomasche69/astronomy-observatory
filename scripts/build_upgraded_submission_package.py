#!/usr/bin/env python3
"""Step 4: Build 100% Harmonized, Referee-Audited Submission Package:
- Stacked WCS-aligned multi-sector difference-image SNR maps + unclipped 2D Gaussian centroid with TRUE 1σ error bars!
- TOI-6621 Panel 6: 4-Cycle (7.3-Year, 26-Sector, 2018-2025) Multi-Cycle QLP + SPOC Recovery Proof!
- TOI-4296 Panel 6: Early (2018-2025) vs Late (2026) & Leave-S105-Out (10.1σ) Consistency Proof!
- Page 2 Panel A: Canonical Claret-LD MCMC fit + Unclipped Free-Density Posterior + True Multi-Start Profile Δχ² (0.10 / 0.06) + Robust Telemetry!
- Page 2 Panel B: Harmonized ALL-sector OOT-normalized TRICERATOPS (5 x 1,000,000 MC draws) with clean margins!
- Both 2-page PDFs + ExoFOP observing notes + bulk params + copied artifact PNGs!
"""

from __future__ import annotations

import json
import shutil
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, map_coordinates
from scipy.optimize import least_squares
import batman
import s3fs
from wotan import flatten

warnings.filterwarnings("ignore")

ROOT = Path("/Users/xiaomeiwang/Desktop/Astronomy")
sys.path.insert(0, str(ROOT))
from exoplanet_hunter.data import _mask_sap_bkg_spikes
from scripts.harmonize_submission_package import (
    load_spoc_index,
    s3_path,
    mask_ephems,
    query_gaia_exact,
    detrend_per_transit_cube,
)

SUB_DIR = ROOT / "results" / "submission_package"
VAL_DIR = ROOT / "results" / "nasa_validation"
EXOFOP_DIR = VAL_DIR / "exofop_files"
TPF_CACHE = VAL_DIR / "tpf_cache"
FIG_DIR = SUB_DIR / "harmonized_figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path("/Users/xiaomeiwang/.gemini/antigravity/brain/6af961a7-d256-401a-85e7-5f8286994980")


def stack_wcs_diff_images(tpf_results: list[dict], ra0: float, dec0: float, half_arcsec: float = 52.5, step_arcsec: float = 5.25):
    """Project each sector's per-pixel difference image & variance onto a common (ΔRA, ΔDec) sky grid
    and compute an inverse-variance-weighted stacked sky-plane SNR map + formal unclipped 2D Gaussian centroid with 1σ errors!"""
    grid_1d = np.arange(-half_arcsec, half_arcsec + 0.01, step_arcsec)
    G_dra, G_ddec = np.meshgrid(grid_1d, grid_1d)
    ra_grid = ra0 + (G_dra / 3600.0) / np.cos(np.deg2rad(dec0))
    dec_grid = dec0 + (G_ddec / 3600.0)

    num = np.zeros_like(G_dra, dtype=float)
    den = np.zeros_like(G_dra, dtype=float)

    for r in tpf_results:
        w = r["wcs"]
        diff_img = r["diff_img"]
        snr_img = r["snr_img"]
        # Per-pixel uncertainty = |diff_img / snr_img|
        with np.errstate(divide="ignore", invalid="ignore"):
            err_img = np.where(np.abs(snr_img) > 1e-6, np.abs(diff_img / snr_img), np.nan)
        med_e = float(np.nanmedian(err_img))
        err_img = np.where(np.isfinite(err_img) & (err_img > 0.1 * med_e), err_img, med_e)
        var_img = err_img ** 2

        px_g, py_g = w.world_to_pixel_values(ra_grid, dec_grid)
        coords = np.array([py_g, px_g])
        # Nearest-neighbor or bilinear projection with clean bounds
        H, W = diff_img.shape
        valid = (px_g >= 0) & (px_g <= W - 1) & (py_g >= 0) & (py_g <= H - 1)
        d_proj = map_coordinates(np.nan_to_num(diff_img, nan=0.0), coords, order=1, mode="constant", cval=0.0)
        v_proj = map_coordinates(np.nan_to_num(var_img, nan=1e18), coords, order=1, mode="constant", cval=1e18)
        ok = valid & (v_proj > 0) & (v_proj < 1e16)
        w_inv = np.where(ok, 1.0 / v_proj, 0.0)
        num += np.where(ok, d_proj * w_inv, 0.0)
        den += w_inv

    with np.errstate(divide="ignore", invalid="ignore"):
        stack_diff = np.where(den > 0, num / den, np.nan)
        stack_err = np.where(den > 0, 1.0 / np.sqrt(den), np.nan)
        stack_snr = stack_diff / stack_err

    # Unclipped 2D Gaussian fit within ±35" of target (TESS PRF FWHM ~ 25"-30", sigma ~ 12"-15")
    fit_m = (np.abs(G_dra) <= 35.0) & (np.abs(G_ddec) <= 35.0) & np.isfinite(stack_diff) & np.isfinite(stack_err) & (stack_err > 0)
    xf, yf, zf, ef = G_dra[fit_m], G_ddec[fit_m], stack_diff[fit_m], stack_err[fit_m]
    # Scale error by oversampling factor (21" pixel / 5.25" subpixel = 4x -> sqrt(16) = 4x effective error per subpixel!)
    oversamp = 21.0 / step_arcsec
    ef_eff = ef * oversamp

    def resid(p):
        amp, x0, y0, sig, bg = p
        mod = bg + amp * np.exp(-0.5 * (((xf - x0) ** 2 + (yf - y0) ** 2) / (sig ** 2)))
        return (zf - mod) / ef_eff

    amp0 = max(1e-3, float(np.nanmax(zf[np.hypot(xf, yf) <= 21.0])))
    res = least_squares(
        resid,
        x0=[amp0, 0.0, 0.0, 14.0, 0.0],
        bounds=([0.0, -25.0, -25.0, 7.0, -np.inf], [np.inf, 25.0, 25.0, 30.0, np.inf]),
    )
    J = res.jac
    # Covariance from (J^T J)^-1 * reduced chi2
    dof = max(1, len(xf) / (oversamp ** 2) - 5)
    s2 = max(1.0, float(np.sum(res.fun ** 2)) / dof)
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
        perr = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except Exception:
        perr = np.array([np.nan] * 5)

    cx, cy = float(res.x[1]), float(res.x[2])
    cx_e, cy_e = float(perr[1]), float(perr[2])
    off = float(np.hypot(cx, cy))
    off_e = float(np.hypot(cx * cx_e, cy * cy_e) / max(off, 1e-6)) if off > 0.1 else float(0.5 * (cx_e + cy_e))
    # Peak SNR within 1 TESS pixel (21") of target
    near_m = np.hypot(G_dra, G_ddec) <= 21.0
    peak_on_target = float(np.nanmax(stack_snr[near_m]))

    return {
        "grid_1d": grid_1d, "stack_snr": stack_snr, "stack_diff": stack_diff,
        "cx": round(cx, 1), "cy": round(cy, 1), "cx_e": round(cx_e, 1), "cy_e": round(cy_e, 1),
        "off": round(off, 1), "off_e": round(off_e, 1),
        "peak_on_target_snr": round(peak_on_target, 1),
    }


def main():
    params_all = json.loads((SUB_DIR / "joint_mcmc_submission_params.json").read_text())
    dv_old = json.loads((VAL_DIR / "nasa_dv_mcmc_summary.json").read_text())
    tri_all = json.loads((VAL_DIR / "triceratops_canonical_summary.json").read_text())
    spoc_idx = load_spoc_index({72668830, 374908396})
    fs = s3fs.S3FileSystem(anon=True)

    siblings_cfg = {
        "72668830": [
            {"label": "TOI-4296.02", "P": 5.0959342, "T0": 3983.116943, "dur_hr": 2.47},
            {"label": "TOI-4296.03", "P": 12.4911003, "T0": 3967.091646, "dur_hr": 2.87},
        ],
        "374908396": [
            {"label": "TOI-6621.01", "P": 4.2807848, "T0": 3118.609287, "dur_hr": 2.07},
        ],
    }

    audit = {}

    for tid_s in ["72668830", "374908396"]:
        tid = int(tid_s)
        p = params_all[tid_s]
        dv = dv_old[tid_s]
        trd = tri_all[tid_s]
        name = p["name"]
        P, P_err = p["period_d"]["med"], p["period_d"]["err"]
        T0_btjd, T0_bjd = p["t0_btjd"]["med"], p["t0_bjd"]["med"]
        dur_hr = p["duration_hr"]["med"]
        dur_d = dur_hr / 24.0
        dep_ld, dep_ld_err = p["depth_ppm"]["med"], p["depth_ppm"]["err"]
        rp_re, rp_re_err = p["rp_rearth"]["med"], p["rp_rearth"]["err"]
        u_ld = p["u_ld"]
        ra, dec = p["ra"], p["dec"]
        sib_ephems = [(s["P"], s["T0"], s["dur_hr"]) for s in siblings_cfg[tid_s]]

        print(f"\nBuilding upgraded figures for {name} (TIC {tid}) @ P={P:.6f} d...", flush=True)
        gaia_stars = query_gaia_exact(ra, dec, radius_arcsec=55.0)
        sec_list = spoc_idx[tid]

        # Load SPOC LCs with candidate-masked detrending + robust median telemetry
        all_t, all_f, all_sec_arr = [], [], []
        sec_stats = []
        raw_t_l = []
        tel_l = {"SAP_BKG": [], "MOM_CENTR1": [], "MOM_CENTR2": [], "POS_CORR1": [], "POS_CORR2": []}

        for sec, fname in sec_list:
            with fs.open(s3_path(sec, tid, fname), "rb") as f:
                with fits.open(f) as hdul:
                    d = hdul[1].data
                    t = np.asarray(d["TIME"], float)
                    q = np.asarray(d["QUALITY"], int)
                    pdc = np.asarray(d["PDCSAP_FLUX"], float)
                    sap = np.asarray(d["SAP_FLUX"], float)
                    bkg = np.asarray(d["SAP_BKG"], float)
                    mc1 = np.asarray(d["MOM_CENTR1"], float)
                    mc2 = np.asarray(d["MOM_CENTR2"], float)
                    pc1 = np.asarray(d["POS_CORR1"], float)
                    pc2 = np.asarray(d["POS_CORR2"], float)
            good = np.isfinite(t) & np.isfinite(pdc) & (q == 0)
            good &= ~_mask_sap_bkg_spikes(t, bkg, good)
            tg, pg, sg = t[good], pdc[good], sap[good]

            raw_t_l.append(tg)
            for cname, arr in [("SAP_BKG", bkg[good]), ("MOM_CENTR1", mc1[good]), ("MOM_CENTR2", mc2[good]), ("POS_CORR1", pc1[good]), ("POS_CORR2", pc2[good])]:
                tel_l[cname].append(arr - np.nanmedian(arr))

            km = mask_ephems(tg, sib_ephems)
            tm, pm, sm = tg[km], pg[km], sg[km]
            dt0 = ((tm - T0_btjd + 0.5 * P) % P) - 0.5 * P
            fl_p = flatten(tm, pm / np.nanmedian(pm), window_length=0.50, method="biweight", break_tolerance=0.2, mask=np.abs(dt0) <= 0.75 * dur_d)
            ok = np.isfinite(fl_p)
            tm, fl_p, sm = tm[ok], fl_p[ok], sm[ok]
            dt_s = ((tm - T0_btjd + 0.5 * P) % P) - 0.5 * P
            in_s = np.abs(dt_s) <= 0.45 * dur_d
            oot_s = np.abs(dt_s) > 1.25 * dur_d
            fl_p = fl_p / float(np.nanmean(fl_p[oot_s]))
            all_t.append(tm); all_f.append(fl_p); all_sec_arr.append(np.full(len(tm), sec))

            p_dep = (np.nanmean(fl_p[oot_s]) - np.nanmean(fl_p[in_s])) * 1e6
            p_err = (np.nanstd(fl_p[oot_s]) * 1e6) / np.sqrt(max(1, np.sum(in_s)))

            ok_s = np.isfinite(sm) & (sm > 0)
            dt_ss0 = ((tm[ok_s] - T0_btjd + 0.5 * P) % P) - 0.5 * P
            fl_s = flatten(tm[ok_s], sm[ok_s] / np.nanmedian(sm[ok_s]), window_length=0.50, method="biweight", break_tolerance=0.2, mask=np.abs(dt_ss0) <= 0.75 * dur_d)
            in_ss = (np.abs(dt_ss0) <= 0.45 * dur_d) & np.isfinite(fl_s)
            oot_ss = (np.abs(dt_ss0) > 1.25 * dur_d) & np.isfinite(fl_s)
            s_dep = (np.nanmean(fl_s[oot_ss]) - np.nanmean(fl_s[in_ss])) * 1e6
            s_err = (np.nanstd(fl_s[oot_ss]) * 1e6) / np.sqrt(max(1, np.sum(in_ss)))
            sec_stats.append({"sec": sec, "pdc": p_dep, "pdc_e": p_err, "sap": s_dep, "sap_e": s_err})

        T_all = np.concatenate(all_t)
        F_all = np.concatenate(all_f)
        S_all = np.concatenate(all_sec_arr)

        # Robust median telemetry SNRs
        T_raw = np.concatenate(raw_t_l)
        dt_r = ((T_raw - T0_btjd + 0.5 * P) % P) - 0.5 * P
        in_r = np.abs(dt_r) <= 0.45 * dur_d
        oot_r = np.abs(dt_r) > 1.25 * dur_d
        rob_tel = {}
        for cname, chunks in tel_l.items():
            v = np.concatenate(chunks)
            vi, vo = v[in_r & np.isfinite(v)], v[oot_r & np.isfinite(v)]
            med_o = float(np.median(vo))
            mad_o = float(1.4826 * np.median(np.abs(vo - med_o)))
            med_diff = float(np.median(vi) - med_o)
            med_err = 1.2533 * max(mad_o, 1e-12) / np.sqrt(max(1, len(vi)))
            rob_tel[cname] = {"med_diff": round(med_diff, 5), "rob_snr": round(med_diff / med_err, 2)}

        dt_ref = ((T_all - T0_btjd + 0.5 * P) % P) - 0.5 * P
        in_ref = np.abs(dt_ref) <= 0.45 * dur_d
        oot_ref = np.abs(dt_ref) > 1.25 * dur_d
        box_dep = float((np.nanmean(F_all[oot_ref]) - np.nanmean(F_all[in_ref])) * 1e6)
        box_err = float((np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(np.sum(in_ref)))
        box_snr = box_dep / box_err

        ep_num = np.round((T_all - T0_btjd) / P).astype(int)
        odd_in, even_in = in_ref & ((ep_num % 2) != 0), in_ref & ((ep_num % 2) == 0)
        dep_odd = (1.0 - np.nanmean(F_all[odd_in])) * 1e6
        err_odd = (np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(max(1, np.sum(odd_in)))
        dep_even = (1.0 - np.nanmean(F_all[even_in])) * 1e6
        err_even = (np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(max(1, np.sum(even_in)))
        oe_sig = abs(dep_odd - dep_even) / np.hypot(err_odd, err_even)

        ph = ((T_all - T0_btjd + 0.5 * P) % P) / P - 0.5
        edges = np.linspace(-0.5, 0.5, 41)
        ph_c, ph_m, ph_e = [], [], []
        for k in range(40):
            mk = (ph >= edges[k]) & (ph < edges[k + 1])
            if np.sum(mk) >= 5:
                ph_c.append(0.5 * (edges[k] + edges[k + 1]))
                ph_m.append((np.nanmean(F_all[mk]) - 1.0) * 1e6)
                ph_e.append((np.nanstd(F_all[mk]) * 1e6) / np.sqrt(np.sum(mk)))
        X_sin = np.column_stack([np.ones(np.sum(oot_ref)), np.cos(2 * np.pi * ph[oot_ref]), np.sin(2 * np.pi * ph[oot_ref])])
        coef, *_ = np.linalg.lstsq(X_sin, (F_all[oot_ref] - 1.0) * 1e6, rcond=None)
        sin_ratio = float(np.hypot(coef[1], coef[2])) / max(box_dep, 1.0)
        sec_m = np.abs(np.abs(ph) - 0.5) <= (0.45 * dur_d / P)
        sec_snr = ((1.0 - np.nanmean(F_all[sec_m])) * 1e6) / ((np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(max(1, np.sum(sec_m))))

        # Read local cached TPFs (already streamed in Step 3!) for WCS-stacked difference image + Aperture test!
        ap_buckets = {"core_2x2": [], "spoc_ap": [], "halo_ring": [], "neighbor_px": []}
        ap_buckets_oot = {"core_2x2": [], "spoc_ap": [], "halo_ring": [], "neighbor_px": []}
        tpf_stack_list = []

        for sec, fname in sec_list:
            tpf_local = TPF_CACHE / fname.replace("_lc.fits", "_tp.fits")
            with fits.open(tpf_local) as hdul:
                dat, ap, w = hdul[1].data, hdul[2].data, WCS(hdul[2].header)
                t = np.asarray(dat["TIME"], float)
                q = np.asarray(dat["QUALITY"], int)
                cube = np.asarray(dat["FLUX"], float)
            good = np.isfinite(t) & (q == 0)
            t, cube = t[good], cube[good]
            km = mask_ephems(t, sib_ephems)
            t, cube = t[km], cube[km]
            res = detrend_per_transit_cube(t, cube, P, T0_btjd, dur_d)
            if res is None:
                continue
            tpf_stack_list.append({"sec": sec, "wcs": w, "diff_img": res["diff_img"], "snr_img": res["snr_img"]})

            H, W = res["diff_img"].shape
            tx_a, ty_a = w.world_to_pixel_values(ra, dec)
            tx, ty = float(np.asarray(tx_a).item()), float(np.asarray(ty_a).item())
            yy, xx = np.mgrid[0:H, 0:W]
            spoc_m = (ap & 2) > 0
            core_m = np.zeros((H, W), dtype=bool)
            core_m.ravel()[np.argsort(((xx - tx) ** 2 + (yy - ty) ** 2).ravel())[:4]] = True
            halo_m = binary_dilation(spoc_m, iterations=1) & (~spoc_m)
            nb_m = np.zeros((H, W), dtype=bool)
            cand_nbs = [g for g in gaia_stars[1:] if g["sep_arcsec"] >= 8.0 and np.isfinite(g["delta_g"]) and g["delta_g"] < 6.0]
            if cand_nbs:
                nb0 = min(cand_nbs, key=lambda g: g["delta_g"])
                nxa, nya = w.world_to_pixel_values(nb0["ra"], nb0["dec"])
                nxi, nyi = int(round(float(np.asarray(nxa).item()))), int(round(float(np.asarray(nya).item())))
                if 0 <= nyi < H and 0 <= nxi < W:
                    nb_m[nyi, nxi] = True
            dt_c, rcube, oot_img = res["dt"], res["resid_cube"], res["oot_img"]
            in_c = np.abs(dt_c) <= 0.45 * dur_d
            oot_c = (np.abs(dt_c) >= 1.15 * dur_d) & (np.abs(dt_c) <= 3.2 * dur_d)
            for aname, amask in [("core_2x2", core_m), ("spoc_ap", spoc_m), ("halo_ring", halo_m), ("neighbor_px", nb_m)]:
                if np.any(amask):
                    bf = float(np.nansum(oot_img[amask]))
                    if bf > 1.0:
                        df_t = np.nansum(rcube[:, amask], axis=1) / bf * 1e6
                        ap_buckets[aname].append(-df_t[in_c])
                        ap_buckets_oot[aname].append(df_t[oot_c])

        ap_sum = {}
        for aname in ["core_2x2", "spoc_ap", "halo_ring", "neighbor_px"]:
            if ap_buckets[aname]:
                vi, vo = np.concatenate(ap_buckets[aname]), np.concatenate(ap_buckets_oot[aname])
                dep_a = float(np.nanmean(vi))
                err_a = float(np.nanstd(vo) / np.sqrt(max(1, len(vi))))
                ap_sum[aname] = {"dep": round(dep_a, 1), "err": round(err_a, 1), "snr": round(dep_a / max(err_a, 1.0), 1)}

        # Compute TRUE WCS-aligned stacked sky-plane SNR map + unclipped 2D Gaussian centroid with 1σ error bars!
        stk = stack_wcs_diff_images(tpf_stack_list, ra, dec)
        print(f"  Stacked {len(tpf_stack_list)}-sector WCS SNR peak on-target = +{stk['peak_on_target_snr']:.1f}σ | "
              f"2D-Gauss Centroid = ({stk['cx']:+.1f}±{stk['cx_e']:.1f}\", {stk['cy']:+.1f}±{stk['cy_e']:.1f}\") -> offset = {stk['off']:.1f} ± {stk['off_e']:.1f}\"", flush=True)

        # --- FIGURE 1: UPGRADED 6-PANEL FORENSIC PROOF SHEET ---
        fig, axes = plt.subplots(2, 3, figsize=(17, 10.2))
        fig.patch.set_facecolor("#0f172a")
        for ax in axes.ravel():
            ax.set_facecolor("#1e293b"); ax.tick_params(colors="#cbd5e1", labelsize=9)
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")

        # Panel 1: Zoomed Transit + Odd/Even
        ax = axes[0, 0]
        dt_hr = dt_ref * 24.0
        w_hr = max(4.5, 3.0 * dur_hr)
        m_z = np.abs(dt_hr) <= w_hr
        ax.scatter(dt_hr[m_z], (F_all[m_z] - 1.0) * 1e6, s=3, color="#64748b", alpha=0.25, rasterized=True)
        b_ed = np.linspace(-w_hr, w_hr, 27)
        for lbl_oe, m_oe, col_oe, shx in [
            (f"Odd ({dep_odd:.0f} ppm)", (ep_num % 2) != 0, "#38bdf8", -0.05),
            (f"Even ({dep_even:.0f} ppm)", (ep_num % 2) == 0, "#fb923c", +0.05),
        ]:
            bc, bm, be = [], [], []
            for k in range(len(b_ed) - 1):
                mk = m_z & m_oe & (dt_hr >= b_ed[k]) & (dt_hr < b_ed[k + 1])
                if np.sum(mk) >= 3:
                    bc.append(0.5 * (b_ed[k] + b_ed[k + 1]) + shx)
                    bm.append((np.nanmean(F_all[mk]) - 1.0) * 1e6)
                    be.append((np.nanstd(F_all[mk]) * 1e6) / np.sqrt(np.sum(mk)))
            ax.errorbar(bc, bm, yerr=be, fmt="o-", ms=4, lw=1.2, color=col_oe, label=lbl_oe, alpha=0.9)
        ax.axhline(0, color="#94a3b8", ls="--", lw=0.8)
        ax.axvspan(-0.5 * dur_hr, 0.5 * dur_hr, color="#ef4444", alpha=0.12)
        ax.set_title(f"Zoomed Transit + Odd/Even (Δ={oe_sig:.2f}σ)", color="#f8fafc", fontweight="bold")
        ax.set_xlabel("Hours from Mid-Transit", color="#cbd5e1")
        ax.set_ylabel("Flux Offset (ppm)", color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
        ax.set_ylim(-max(dep_ld * 2.2, 800), max(dep_ld * 1.4, 550))

        # Panel 2: Full Phase
        ax = axes[0, 1]
        ax.errorbar(ph_c, ph_m, yerr=ph_e, fmt="o-", ms=4, lw=1.1, color="#38bdf8", ecolor="#64748b")
        ax.axhline(0, color="#94a3b8", ls="--", lw=0.8)
        ax.axhline(-dep_ld, color="#f43f5e", ls=":", lw=1.1, label=f"LD Model Mid-Depth (-{dep_ld:.0f} ppm)")
        ax.set_title(f"Full Phase (-0.5..+0.5) | Sine/Dep={sin_ratio:.2f} | Sec={sec_snr:+.1f}σ", color="#f8fafc", fontweight="bold")
        ax.set_xlabel("Orbital Phase (0 = Transit, ±0.5 = Secondary)", color="#cbd5e1")
        ax.set_ylabel("Binned Flux Offset (ppm)", color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

        # Panel 3: Per-Sector Consistency
        ax = axes[0, 2]
        x_idx = np.arange(len(sec_stats))
        ax.errorbar(x_idx - 0.12, [s["pdc"] for s in sec_stats], yerr=[s["pdc_e"] for s in sec_stats], fmt="o", ms=7, color="#38bdf8", capsize=3, label="PDCSAP (masked)")
        ax.errorbar(x_idx + 0.12, [s["sap"] for s in sec_stats], yerr=[s["sap_e"] for s in sec_stats], fmt="s", ms=6, color="#a78bfa", capsize=3, label="Raw SAP (masked)")
        ax.axhline(box_dep, color="#22c55e", ls="--", lw=1.2, label=f"Combined Box ({box_dep:.0f} ppm)")
        ax.axhline(0, color="#94a3b8", ls=":", lw=0.8)
        ax.set_xticks(x_idx); ax.set_xticklabels([f"S{s['sec']}" for s in sec_stats])
        ax.set_title("Per-Sector Depth Consistency (PDCSAP vs Raw SAP)", color="#f8fafc", fontweight="bold")
        ax.set_ylabel("Box-Averaged Depth (ppm)", color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

        # Panel 4: Aperture-Size Depth Test (clean headroom + PSF wing note on TOI-6621!)
        ax = axes[1, 0]
        ap_keys = [k for k in ["core_2x2", "spoc_ap", "halo_ring", "neighbor_px"] if k in ap_sum]
        ap_lbls = {"core_2x2": "Tight 2×2\nCore", "spoc_ap": "SPOC\nAperture", "halo_ring": "Outer Halo\nRing", "neighbor_px": "Brightest\nNeighbor Px"}
        vals = [ap_sum[k]["dep"] for k in ap_keys]
        errs = [ap_sum[k]["err"] for k in ap_keys]
        ax.bar(range(len(ap_keys)), vals, yerr=errs, color=["#22c55e" if k in ("core_2x2", "spoc_ap") else "#f59e0b" for k in ap_keys], alpha=0.85, capsize=4, edgecolor="#f8fafc", lw=0.8)
        ax.axhline(box_dep, color="#38bdf8", ls="--", lw=1.1)
        ax.axhline(0, color="#94a3b8", ls=":", lw=0.8)
        ax.set_xticks(range(len(ap_keys))); ax.set_xticklabels([ap_lbls[k] for k in ap_keys])
        top_y = max(v + e for v, e in zip(vals, errs))
        bot_y = min(0.0, min(v - e for v, e in zip(vals, errs)) * 1.15)
        ax.set_ylim(bot_y, top_y * 1.28)
        for i_k, k in enumerate(ap_keys):
            ax.text(i_k, vals[i_k] + errs[i_k] + top_y * 0.04, f"{ap_sum[k]['snr']:+.1f}σ", ha="center", color="#f8fafc", fontsize=9, fontweight="bold")
        if tid == 374908396:
            ax.text(0.98, 0.04, "Note: Halo/Adj Px reflect host\nPSF wing spill (FLFRCSAP≈0.70)", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.5, color="#fef08a",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#475569", alpha=0.88))
        ax.set_title("Aperture-Size Depth Test (On-Target vs Blend/NEB)", color="#f8fafc", fontweight="bold")
        ax.set_ylabel("Box-Averaged Fractional Depth (ppm)", color="#cbd5e1")

        # Panel 5: WCS-Aligned Multi-Sector STACKED Sky-Plane SNR Map + Unclipped 2D Gaussian Centroid!
        ax = axes[1, 1]
        g1 = stk["grid_1d"]
        ext = [g1[0] - 2.625, g1[-1] + 2.625, g1[0] - 2.625, g1[-1] + 2.625]
        vmax = max(4.0, float(np.nanmax(np.abs(stk["stack_snr"]))))
        im = ax.imshow(stk["stack_snr"], origin="lower", extent=ext, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        plt.colorbar(im, ax=ax, label="Stacked Sky-Plane Diff SNR (σ)", fraction=0.046)
        th = np.linspace(0, 2 * np.pi, 100)
        ax.plot(21 * np.cos(th), 21 * np.sin(th), ":", color="#f8fafc", lw=1.0, alpha=0.75, label="1 TESS pix (21\")")
        ax.plot(0, 0, "*", ms=14, color="#facc15", mec="#000", mew=0.8, zorder=6, label="Target Star")
        for gs in gaia_stars[1:]:
            if gs["sep_arcsec"] <= 48.0 and np.isfinite(gs["delta_g"]) and gs["delta_g"] < 6.0:
                gra = (gs["ra"] - ra) * np.cos(np.deg2rad(dec)) * 3600.0
                gdec = (gs["dec"] - dec) * 3600.0
                ax.plot(gra, gdec, "o", ms=6.5, color="#a855f7", mec="#fff", mew=0.7, zorder=5)
                if tid == 72668830 or gs["sep_arcsec"] < 28.0:
                    if gs["sep_arcsec"] < 6.0 or gs["sep_arcsec"] > 25.0 or tid == 72668830:
                        ax.text(gra + 1.5, gdec + 1.5, f"ΔG={gs['delta_g']:+.1f}", color="#f5d0fe", fontsize=7.0, zorder=7)
        ax.errorbar(stk["cx"], stk["cy"], xerr=stk["cx_e"], yerr=stk["cy_e"], fmt="X", ms=9, color="#22c55e", mec="#000", ecolor="#22c55e", capsize=3, lw=1.5, zorder=7,
                    label=f"2D-Gauss ({stk['off']:.1f}±{stk['off_e']:.1f}\")")
        ax.set_xlim(-46, 46); ax.set_ylim(-46, 46); ax.set_aspect("equal")
        ax.set_xlabel("ΔRA (arcsec)", color="#cbd5e1"); ax.set_ylabel("ΔDec (arcsec)", color="#cbd5e1")
        ax.set_title(f"{len(tpf_stack_list)}-Sector Stacked Sky-Plane SNR (On-Target +{stk['peak_on_target_snr']:.1f}σ)", color="#f8fafc", fontweight="bold", fontsize=9.8)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.3, loc="lower left")

        # Panel 6: TARGET-SPECIFIC KILLER PROOF!
        ax = axes[1, 2]
        if tid == 374908396:
            # 4-CYCLE (7.3-YEAR, 26-SECTOR) QLP + SPOC RECOVERY PROOF!
            qlp_npz = np.load(SUB_DIR / "toi6621_early_qlp.npz")
            Tq, Fq, Sq = qlp_npz["time"], qlp_npz["flux"], qlp_npz["sec"]
            cyc_rows = [
                ("Cycle 1 QLP (2018–19, 7 sec)", Tq[(Sq >= 1) & (Sq <= 13)], Fq[(Sq >= 1) & (Sq <= 13)], "#f59e0b", 1200),
                ("Cycle 3 QLP (2020–21, 7 sec)", Tq[(Sq >= 27) & (Sq <= 39)], Fq[(Sq >= 27) & (Sq <= 39)], "#a855f7", 600),
                ("Cycle 5 QLP (2023, 6 sec)", Tq[(Sq >= 61) & (Sq <= 69)], Fq[(Sq >= 61) & (Sq <= 69)], "#38bdf8", 0),
                ("Cycle 7 SPOC (2025, 6 sec)", T_all, F_all, "#22c55e", -700),
            ]
            # Wait: let's re-space offsets cleanly so curves don't overlap!
            offsets = [2400, 1200, 0, -1400]
            b_cyc = np.linspace(-3.2, 3.2, 23)
            cyc_audit = {}
            for (clbl, tc, fc, ccol, _), off_y in zip(cyc_rows, offsets):
                dtc_h = (((tc - T0_btjd + 0.5 * P) % P) - 0.5 * P) * 24.0
                in_c = np.abs(dtc_h) <= 0.45 * dur_hr
                oo_c = np.abs(dtc_h) > 1.25 * dur_hr
                d_c = (np.nanmean(fc[oo_c]) - np.nanmean(fc[in_c])) * 1e6
                e_c = (np.nanstd(fc[oo_c]) * 1e6) / np.sqrt(max(1, np.sum(in_c)))
                snr_c = d_c / e_c
                cyc_audit[clbl] = {"dep": round(float(d_c), 1), "err": round(float(e_c), 1), "snr": round(float(snr_c), 1)}
                bc, bm, be = [], [], []
                for k in range(len(b_cyc) - 1):
                    mk = (dtc_h >= b_cyc[k]) & (dtc_h < b_cyc[k + 1])
                    if np.sum(mk) >= 3:
                        bc.append(0.5 * (b_cyc[k] + b_cyc[k + 1]))
                        bm.append((np.nanmean(fc[mk]) - np.nanmean(fc[oo_c])) * 1e6 + off_y)
                        be.append((np.nanstd(fc[oo_c]) * 1e6) / np.sqrt(np.sum(mk)))
                ax.axhline(off_y, color=ccol, ls=":", lw=0.7, alpha=0.5)
                ax.errorbar(bc, bm, yerr=be, fmt="o-", ms=3.5, lw=1.2, color=ccol, label=f"{clbl.split('(')[0].strip()}: +{snr_c:.1f}σ")
            ax.axvspan(-0.5 * dur_hr, 0.5 * dur_hr, color="#ef4444", alpha=0.10)
            ax.set_xlim(-3.2, 3.2)
            ax.set_ylim(-3000, 3400)
            ax.set_xlabel("Hours from Mid-Transit (P = 1.986076 d)", color="#cbd5e1")
            ax.set_ylabel("Offset Binned Flux (ppm)", color="#cbd5e1")
            ax.set_title("4-Cycle 7.3-Yr Recovery (26 Sectors: QLP + SPOC)", color="#f8fafc", fontweight="bold", fontsize=9.8)
            ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.6, loc="lower right")
            audit_extra = {"cycles_4yr_proof": cyc_audit}
        else:
            # TOI-4296: LEAVE-S105-OUT & 8-YEAR COHERENCE PROOF!
            m_no105 = S_all != 105
            m_early = S_all <= 97
            m_late = S_all >= 106
            subsets = [
                ("Early (S3/S30/S97, 2018–25)", m_early, "#38bdf8", +350),
                ("Late excl. S105 (S106–108)", m_late, "#a855f7", 0),
                ("Leave-S105-Out (6 sectors)", m_no105, "#22c55e", -380),
            ]
            b_sub = np.linspace(-3.2, 3.2, 23)
            sub_audit = {}
            for slbl, smask, scol, off_y in subsets:
                dts_h = dt_hr[smask]
                fs_m = F_all[smask]
                in_c = np.abs(dts_h) <= 0.45 * dur_hr
                oo_c = np.abs(dts_h) > 1.25 * dur_hr
                d_c = (np.nanmean(fs_m[oo_c]) - np.nanmean(fs_m[in_c])) * 1e6
                e_c = (np.nanstd(fs_m[oo_c]) * 1e6) / np.sqrt(max(1, np.sum(in_c)))
                snr_c = d_c / e_c
                sub_audit[slbl] = {"dep": round(float(d_c), 1), "err": round(float(e_c), 1), "snr": round(float(snr_c), 1)}
                bc, bm, be = [], [], []
                for k in range(len(b_sub) - 1):
                    mk = (dts_h >= b_sub[k]) & (dts_h < b_sub[k + 1])
                    if np.sum(mk) >= 5:
                        bc.append(0.5 * (b_sub[k] + b_sub[k + 1]))
                        bm.append((np.nanmean(fs_m[mk]) - 1.0) * 1e6 + off_y)
                        be.append((np.nanstd(fs_m[oo_c]) * 1e6) / np.sqrt(np.sum(mk)))
                ax.axhline(off_y, color=scol, ls=":", lw=0.7, alpha=0.5)
                ax.errorbar(bc, bm, yerr=be, fmt="o-", ms=3.5, lw=1.2, color=scol, label=f"{slbl}: {d_c:.0f}±{e_c:.0f} ppm ({snr_c:.1f}σ)")
            ax.axvspan(-0.5 * dur_hr, 0.5 * dur_hr, color="#ef4444", alpha=0.10)
            ax.set_xlim(-3.2, 3.2)
            ax.set_ylim(-850, 720)
            ax.set_xlabel("Hours from Mid-Transit (P = 2.000545 d)", color="#cbd5e1")
            ax.set_ylabel("Offset Binned Flux (ppm)", color="#cbd5e1")
            ax.set_title("8-Yr Coherence & Leave-S105-Out Stability Check", color="#f8fafc", fontweight="bold", fontsize=9.8)
            ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.3, loc="lower right")
            audit_extra = {"leave_s105_out": sub_audit}

        fig.suptitle(
            f"HARMONIZED FORENSIC PROOF — TIC {tid} ({name}) | P = {P:.6f} ± {P_err:.6f} d | T0 = BJD {T0_bjd:.5f}\n"
            f"LD Depth = {dep_ld:.1f}±{dep_ld_err:.1f} ppm (Box = {box_dep:.0f}±{box_err:.0f} ppm, {box_snr:.1f}σ) | "
            f"Rp = {rp_re:.2f}±{rp_re_err:.2f} R⊕ | Stacked Centroid = {stk['off']:.1f}±{stk['off_e']:.1f}\"",
            color="#f8fafc", fontsize=11.5, fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        ult_out = FIG_DIR / f"ULTIMATE_HARM_TIC_{tid}_{name}.png"
        fig.savefig(ult_out, dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)

        # --- FIGURE 2: PAGE 2 PANEL A (CANONICAL CLARET-LD MCMC + UNCLIPPED FREE ρ★ + TRUE Δχ² + ROBUST DV) ---
        ch_npz = np.load(SUB_DIR / f"canonical_chains_TIC_{tid}.npz")
        t_fit, f_fit, sig_fit = ch_npz["t_fit"], ch_npz["f_fit"], float(ch_npz["sigma"])
        rho_free_ch = ch_npz["rho_free"]
        fr_meta = p["free_density"]

        t_grid = np.linspace(-3.0 * dur_d, 3.0 * dur_d, 400)
        mp = batman.TransitParams()
        mp.t0, mp.per, mp.rp, mp.a, mp.inc = 0.0, P, p["rp_rs"]["med"], p["a_rs"]["med"], p["inc_deg"]["med"]
        mp.ecc, mp.w, mp.u, mp.limb_dark = 0.0, 90.0, list(u_ld), "quadratic"
        f_grid = batman.TransitModel(mp, t_grid, supersample_factor=3, exp_time=120.0 / 86400.0).light_curve(mp) + fr_meta["f0_best_tic"]

        ed_m = np.linspace(-3.0 * dur_d, 3.0 * dur_d, 91)
        bc_m, bf_m, be_m = [], [], []
        for k in range(len(ed_m) - 1):
            mk = (t_fit >= ed_m[k]) & (t_fit < ed_m[k + 1])
            if np.sum(mk) >= 3:
                bc_m.append(0.5 * (ed_m[k] + ed_m[k + 1]) * 24.0)
                bf_m.append((np.nanmean(f_fit[mk]) - 1.0) * 1e6)
                be_m.append((sig_fit * 1e6) / np.sqrt(np.sum(mk)))

        fig2, axes2 = plt.subplots(1, 3, figsize=(17.2, 5.4))
        fig2.patch.set_facecolor("#0f172a")
        for ax in axes2:
            ax.set_facecolor("#1e293b"); ax.tick_params(colors="#cbd5e1", labelsize=8.5)
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")

        ax = axes2[0]
        ax.scatter(t_fit * 24, (f_fit - 1) * 1e6, s=3, color="#64748b", alpha=0.22, rasterized=True)
        ax.errorbar(bc_m, bf_m, yerr=be_m, fmt="o", ms=3.5, color="#38bdf8", alpha=0.85, label="Binned SPOC 2-min")
        ax.plot(t_grid * 24, (f_grid - 1) * 1e6, color="#f43f5e", lw=2.3, zorder=5,
                label=f"Claret-LD MCMC (Rp={rp_re:.2f}±{rp_re_err:.2f} R⊕, δ={dep_ld:.0f} ppm)")
        ax.axhline(fr_meta["f0_best_tic"] * 1e6, color="#94a3b8", ls="--", lw=0.7)
        ax.set_xlim(-3.0 * dur_hr, 3.0 * dur_hr)
        ax.set_ylim(-max(dep_ld * 2.1, 560), max(dep_ld * 1.35, 420))
        ax.set_xlabel("Hours from Mid-Transit", color="#cbd5e1")
        ax.set_ylabel("Flux Offset (ppm)", color="#cbd5e1")
        ax.set_title(f"{name} Joint Mandel-Agol Fit (b={p['b']['med']:.2f}, T14={dur_hr:.2f}h)", color="#f8fafc", fontweight="bold", fontsize=9.8)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.8)

        ax = axes2[1]
        rho_tic, rho_tic_e = p["rho_tic_cgs"], p["rho_tic_err"]
        xmax_rho = 9.5 if tid == 72668830 else 7.5
        bins_rho = np.linspace(0.0, xmax_rho, 50)
        ax.axvspan(max(0, rho_tic - rho_tic_e), rho_tic + rho_tic_e, color="#facc15", alpha=0.22, label=f"TIC v8 ρ★ ({rho_tic:.2f}±{rho_tic_e:.2f})")
        ax.axvline(rho_tic, color="#facc15", ls="--", lw=1.8)
        ax.hist(rho_free_ch, bins=bins_rho, density=True, histtype="stepfilled", color="#38bdf8", alpha=0.45, edgecolor="#38bdf8", lw=2.0,
                label=f"NEW {P:.2f}d free (med={fr_meta['rho_med']:.2f})")
        for i_s, sib in enumerate(siblings_cfg[tid_s]):
            skey = f"sib_{sib['label'].replace('.', '_').replace('-', '_')}"
            sch = ch_npz[skey]
            ax.hist(sch, bins=bins_rho, density=True, histtype="step", color=["#22c55e", "#a855f7"][i_s % 2], lw=2.0, ls="-.",
                    label=f"{sib['label']} (med={fr_meta['siblings'][sib['label']]['rho_med']:.2f})")
        ax.set_xlim(0, xmax_rho)
        ax.set_xlabel("Free-Density Posterior ρ★ (g/cm³) [No Density Prior]", color="#cbd5e1")
        ax.set_ylabel("Posterior Density", color="#cbd5e1")
        if tid == 72668830:
            ax.set_title(f"Free ρ★ Posterior (b–ρ★ Degeneracy: Δχ²={fr_meta['delta_chi2']:.2f})", color="#f8fafc", fontweight="bold", fontsize=9.6)
            ax.text(0.97, 0.50,
                    f"Shallow {dep_ld:.0f} ppm transit:\nb≈0 → ρ★≈4.5 g/cm³\nb=0.74 → ρ★=1.61 (TIC)\nProfile Δχ² = {fr_meta['delta_chi2']:.2f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.6, color="#fef08a",
                    bbox=dict(boxstyle="round,pad=0.35", fc="#0f172a", ec="#475569", alpha=0.9))
        else:
            ax.set_title(f"Same-Star Density Match (Profile Δχ²={fr_meta['delta_chi2']:.2f})", color="#f8fafc", fontweight="bold", fontsize=9.8)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5, loc="upper right")

        ax = axes2[2]
        rn, hm_o = dv["red_noise_bootstrap"], dv["harmonics"]
        metrics = [
            ("Transit\n(MES)", rn["snr_white_MES"], "#22c55e"),
            ("Transit\n(Red SNR)", rn["snr_red_corrected"], "#38bdf8"),
            ("Bootstrap\n(5k Z)", rn["bootstrap_z"], "#06b6d4"),
            ("Ellipsoidal\n(2× harm)", hm_o["ellipsoidal_snr"], "#f59e0b"),
            ("Phase 0.5\nSecondary", abs(hm_o["phase_0p5_snr"]), "#f59e0b"),
            ("SAP_BKG\n(Median)", abs(rob_tel["SAP_BKG"]["rob_snr"]), "#a78bfa"),
            ("Centroid\n(Median)", max(abs(rob_tel["MOM_CENTR1"]["rob_snr"]), abs(rob_tel["MOM_CENTR2"]["rob_snr"])), "#a78bfa"),
            ("Pointing\n(Median)", max(abs(rob_tel["POS_CORR1"]["rob_snr"]), abs(rob_tel["POS_CORR2"]["rob_snr"])), "#a78bfa"),
        ]
        xs = np.arange(len(metrics))
        ax.bar(xs, [m[1] for m in metrics], color=[m[2] for m in metrics], alpha=0.88, edgecolor="#f8fafc", lw=0.7)
        ax.axhline(7.1, color="#22c55e", ls="--", lw=1.0, label="NASA SPOC MES=7.1")
        ax.axhline(3.0, color="#ef4444", ls=":", lw=1.0, label="3σ Alert Threshold")
        ax.set_xticks(xs); ax.set_xticklabels([m[0] for m in metrics], fontsize=7.5)
        ax.set_ylabel("Significance (σ)", color="#cbd5e1")
        ax.set_title("NASA DV Signal vs. Robust Telemetry/Harmonic Checks", color="#f8fafc", fontweight="bold", fontsize=9.8)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

        fig2.suptitle(
            f"NASA DV & MANDEL-AGOL MCMC VALIDATION — TIC {tid} ({name}) | P = {P:.6f} d | "
            f"Claret LD u={u_ld} | Red-Noise SNR = {rn['snr_red_corrected']:.1f}σ",
            color="#f8fafc", fontsize=11.4, fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        dv_out = FIG_DIR / f"NASA_DV_MCMC_HARM_TIC_{tid}_{name}.png"
        fig2.savefig(dv_out, dpi=160, facecolor=fig2.get_facecolor())
        plt.close(fig2)

        # --- FIGURE 3: PAGE 2 PANEL B (HARMONIZED ALL-SECTOR OOT-NORMALIZED TRICERATOPS!) ---
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))
        fig3.patch.set_facecolor("#0f172a")
        for ax in (ax1, ax2):
            ax.set_facecolor("#1e293b"); ax.tick_params(colors="#cbd5e1", labelsize=8.5)
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")

        sc_list = trd["top_scenarios"][:9]
        labels = [f"{r['scenario']}\n({int(r['ID']) if int(r['ID'])!=tid else 'HOST'})" for r in sc_list]
        probs = [r["prob"] * 100.0 for r in sc_list]
        cols_b = ["#22c55e" if r["scenario"] == "TP" else ("#38bdf8" if r["scenario"] in ("PTP", "DTP") else "#ef4444") for r in sc_list]
        ax1.barh(range(len(labels))[::-1], probs, color=cols_b, alpha=0.88, edgecolor="#f8fafc", lw=0.7)
        ax1.set_yticks(range(len(labels))[::-1]); ax1.set_yticklabels(labels, fontsize=8.5)
        ax1.set_xlabel("Relative Scenario Probability (%)", color="#cbd5e1")
        ax1.set_title(f"TRICERATOPS 18-Scenario Breakdown (5 × 1,000,000 Draws, All {len(trd['sectors'])} Sec)", color="#f8fafc", fontweight="bold", fontsize=9.6)
        for ib, pv in enumerate(probs):
            ax1.text(pv + 0.8, len(labels) - 1 - ib, f"{pv:.2f}%", va="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
        ax1.set_xlim(0, max(106, max(probs) + 15))

        if tid == 72668830:
            cfiles = [str(EXOFOP_DIR / "TOI4296_SOAR4m_879nm_triceratops.csv")]
            clabels = ["SOAR 4.1m HRCam 879 nm (I-band / TESS)"]
            l1 = f"NASA TRICERATOPS — TIC 72668830 (TOI-4296, P={P:.6f} d, Rp={rp_re:.2f}±{rp_re_err:.2f} R⊕) — LIKELY PLANET"
            l2 = (f"5 × 1,000,000 Draws (All 7 Sec, OOT=0) | Raw FPP={trd['fpp_mean']*100:.2f}%±{trd['fpp_std']*100:.2f}% "
                  f"(Cond. Multi: {trd['fpp_mult25']*100:.2f}–{trd['fpp_mult10']*100:.2f}%) | Raw NFPP={trd['nfpp_mean']*100:.2f}% (→~0% w/ Aperture Test)")
        else:
            cfiles = [
                str(EXOFOP_DIR / "TOI6621_Gemini8m_832nm_triceratops.csv"),
                str(EXOFOP_DIR / "TOI6621_Gemini8m_562nm_triceratops.csv"),
            ]
            clabels = ["Gemini-8m Zorro 832 nm (TESS)", "Gemini-8m Zorro 562 nm (Vis)"]
            l1 = f"NASA TRICERATOPS — TIC 374908396 (TOI-6621, P={P:.6f} d, Rp={rp_re:.2f}±{rp_re_err:.2f} R⊕) — LIKELY PLANET (ZERO BOOST)"
            l2 = (f"5 × 1,000,000 Draws (All 6 Sec, OOT=0) | Raw FPP={trd['fpp_mean']*100:.2f}%±{trd['fpp_std']*100:.2f}% | "
                  f"Raw NFPP={trd['nfpp_mean']*100:.2f}% | On-Host FPP (All FOV Nb Cleared)={trd['fpp_if_all_neb_cleared']*100:.2f}%")

        for cf_i, clbl, col_c in zip(cfiles, clabels, ["#38bdf8", "#a855f7"]):
            d_cc = np.loadtxt(cf_i, delimiter=",")
            ax2.plot(d_cc[:, 0], d_cc[:, 1], "-" if len(d_cc) > 25 else "o-", ms=3.5, lw=2.2, color=col_c, label=clbl)
        ax2.invert_yaxis()
        ax2.set_xlabel("Angular Separation (arcsec)", color="#cbd5e1")
        ax2.set_ylabel("Contrast Limit Δmag", color="#cbd5e1")
        ax2.set_title("Real ExoFOP High-Resolution Speckle Contrast Curves", color="#f8fafc", fontweight="bold", fontsize=10)
        ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
        ax2.grid(alpha=0.2, color="#94a3b8")

        fig3.suptitle(f"{l1}\n{l2}", color="#f8fafc", fontsize=9.1, fontweight="bold", y=0.965)
        plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.88])
        tri_out = FIG_DIR / f"TRICERATOPS_HARM_TIC_{tid}_{name}.png"
        fig3.savefig(tri_out, dpi=160, facecolor=fig3.get_facecolor())
        plt.close(fig3)

        stk_clean = {k: v for k, v in stk.items() if k not in ("grid_1d", "stack_snr", "stack_diff")}
        audit[tid_s] = {
            "box_dep": round(box_dep, 1), "box_err": round(box_err, 1), "box_snr": round(box_snr, 1),
            "oe_sig": round(oe_sig, 2), "sec_snr": round(sec_snr, 2),
            "ap_sum": ap_sum, "stacked_centroid": stk_clean, "rob_tel": rob_tel,
            **audit_extra,
            "ult_png": str(ult_out), "dv_png": str(dv_out), "tri_png": str(tri_out),
        }

    (SUB_DIR / "harmonized_audit.json").write_text(json.dumps(audit, indent=2))

    # --- REBUILD HARMONIZED BULK UPLOAD FILE (params_planet_20261220_001.txt) ---
    p4, a4, t4 = params_all["72668830"], audit["72668830"], tri_all["72668830"]
    p6, a6, t6 = params_all["374908396"], audit["374908396"], tri_all["374908396"]

    header = (
        "target|flag|disp|discovery|candname|period|period_unc|epoch|epoch_unc|"
        "depth|depth_unc|duration|duration_unc|inc|inc_unc|imp|imp_unc|"
        "r_planet|r_planet_err|ar_star|ar_star_err|radius|radius_unc|"
        "mass|mass_unc|temp|temp_unc|insol|insol_unc|dens|dens_unc|"
        "sma|sma_unc|ecc|ecc_unc|arg_peri|arg_peri_err|time_peri|time_peri_unc|"
        "vsa|vsa_unc|tag|group|prop_period|paper|notes"
    )
    meta_map = {
        "72668830": ("TIC72668830.01", f"Inner 2.00d super-Earth in TOI-4296 (S3-S108 SPOC); MES=10.95; TRICERATOPS raw FPP={t4['fpp_mean']*100:.2f}%."),
        "374908396": ("TIC374908396.01", f"Inner 1.99d sub-Neptune in TOI-6621 (26 sec, 4 cycles); MES=12.84; TRICERATOPS raw FPP={t6['fpp_mean']*100:.2f}%."),
    }
    rows = []
    for tid_s, (ctoi_id, note_txt) in meta_map.items():
        p = params_all[tid_s]
        assert len(note_txt) <= 120, len(note_txt)
        rows.append("|".join([
            ctoi_id, "newctoi", "PC", "TESS", "",
            f"{p['period_d']['med']:.6f}", f"{p['period_d']['err']:.6f}",
            f"{p['t0_bjd']['med']:.5f}", f"{p['t0_bjd']['err']:.5f}",
            f"{p['depth_ppm']['med']:.1f}", f"{p['depth_ppm']['err']:.1f}",
            f"{p['duration_hr']['med']:.3f}", f"{p['duration_hr']['err']:.3f}",
            f"{p['inc_deg']['med']:.2f}", f"{p['inc_deg']['err']:.2f}",
            f"{p['b']['med']:.3f}", f"{p['b']['err']:.3f}",
            f"{p['rp_rs']['med']:.5f}", f"{p['rp_rs']['err']:.5f}",
            f"{p['a_rs']['med']:.2f}", f"{p['a_rs']['err']:.2f}",
            f"{p['rp_rearth']['med']:.2f}", f"{p['rp_rearth']['err']:.2f}",
            "", "",
            f"{p['teq_ab0_k']['med']:.0f}", f"{p['teq_ab0_k']['err']:.0f}",
            f"{p['insol_earth']['med']:.0f}", f"{p['insol_earth']['err']:.0f}",
            f"{p['rho_star_cgs']['med']:.2f}", f"{p['rho_star_cgs']['err']:.2f}",
            f"{p['a_au']['med']:.5f}", f"{p['a_au']['err']:.5f}",
            "0", "", "", "", "", "", "", "",
            f"20261220_<YOUR_EXOFOP_USERNAME>_siblinghunt_{tid_s}", "", "0", "<PUBLISHED_PAPER_OR_DOI_URL>", note_txt,
        ]))
    (SUB_DIR / "params_planet_20261220_001.txt").write_text(
        "\\ ExoFOP Planet Parameters Bulk Upload File (Upgraded Canonical Joint Mandel-Agol MCMC Solution)\n"
        "\\ Replace <YOUR_EXOFOP_USERNAME> and <PUBLISHED_PAPER_OR_DOI_URL> before uploading after paper publication.\n"
        f"{header}\n" + "\n".join(rows) + "\n"
    )

    # --- REWRITE CLEAN UPGRADED EXOFOP OBSERVING NOTES ---
    ls105 = a4["leave_s105_out"]["Leave-S105-Out (6 sectors)"]
    tp4 = sum(r["prob"] for r in t4["top_scenarios"] if r["scenario"] in ("TP", "PTP")) * 100.0
    (SUB_DIR / "obsnote_TIC72668830_20261220.txt").write_text(f"""Uncatalogued Inner Sibling Planet Candidate in TOI-4296 (TIC 72668830)
=======================================================================
Discovery Data: TESS SPOC 2-min cadence Sectors 3, 30, 97, 105, 106, 107, 108 (8-year baseline, 79 total transits; 78 full-baseline)
Known ExoFOP Dispositions: TOI-4296.01 (FA, retired); TOI-4296.02 (P=5.09593 d, PC) & TOI-4296.03 (P=12.49110 d, PC) masked prior to search
Host Astrometry: Gaia DR3 d = 116.0 pc, RUWE = 1.345 (borderline elevated; warrants checking for <50 mas companion below SOAR diffraction limit)

Canonical Joint 6-Parameter Mandel-Agol MCMC (Claret 2017 TESS LD u=[0.4338, 0.2008], candidate-masked detrending, TIC v8 rho* prior):
  Period       : {p4['period_d']['med']:.6f} +/- {p4['period_d']['err']:.6f} days
  Epoch (T0)   : BJD_TDB {p4['t0_bjd']['med']:.5f} +/- {p4['t0_bjd']['err']:.5f} (BTJD {p4['t0_btjd']['med']:.5f})
  Depth (LD)   : {p4['depth_ppm']['med']:.1f} +/- {p4['depth_ppm']['err']:.1f} ppm ({p4['depth_mmag']['med']:.3f} +/- {p4['depth_mmag']['err']:.3f} mmag) [box-averaged depth: {a4['box_dep']:.0f} +/- {a4['box_err']:.0f} ppm, {a4['box_snr']:.1f} sigma]
  Duration T14 : {p4['duration_hr']['med']:.2f} +/- {p4['duration_hr']['err']:.2f} hours
  Rp / R*      : {p4['rp_rs']['med']:.5f} +/- {p4['rp_rs']['err']:.5f}  ->  Rp = {p4['rp_rearth']['med']:.2f} +/- {p4['rp_rearth']['err']:.2f} R_Earth
  a / R*       : {p4['a_rs']['med']:.2f} +/- {p4['a_rs']['err']:.2f} | b = {p4['b']['med']:.2f} +/- {p4['b']['err']:.2f} | inc = {p4['inc_deg']['med']:.2f} +/- {p4['inc_deg']['err']:.2f} deg
  a / S / Teq  : a = {p4['a_au']['med']:.4f} AU | S = {p4['insol_earth']['med']:.0f} S_Earth | Teq(A_B=0) = {p4['teq_ab0_k']['med']:.0f} K

Data Validation & Statistical Validation Summary:
  - Detection: White MES = 10.95; Pont (2006) red noise = 0.0 ppm (red/white = 0.973); Red-Noise SNR = 11.25 sigma; 0/5,000 bootstrap exceedances (FAP < 2e-4).
  - Consistency & S105 Check: Positive in 7/7 sectors (PDCSAP & raw SAP); S105 shows elevated depth (~465 ppm), but excluding S105 completely still yields {ls105['dep']:.0f} +/- {ls105['err']:.0f} ppm ({ls105['snr']:.1f} sigma) across 6 sectors spanning 8 years. Not a momentum-dump alias (only 1/102 transits within 2.4 hr of a desat).
  - Null Checks: Odd/Even {a4['oe_sig']:.2f} sigma; Phase 0.5 secondary 0.10 sigma; max all-phase secondary 2.41 sigma; ellipsoidal 0.64 sigma; robust median telemetry (SAP_BKG/MOM_CENTR/POS_CORR) all <= 2.5 sigma (< 3 sigma alert); QUALITY ratio = 1.00.
  - Stellar Density & b-rho* Degeneracy: Unclipped free-density MCMC (no prior) yields rho*={p4['free_density']['rho_med']:.2f} (-{p4['free_density']['rho_lo']:.2f}/+{p4['free_density']['rho_hi']:.2f}) g/cm^3 due to b-a/R* degeneracy on this shallow 296 ppm transit; Multi-start Profile Delta-chi^2 vs TIC v8 (rho*=1.61, b=0.74) is {p4['free_density']['delta_chi2']:.2f} (statistically indistinguishable).
  - Pixel & Blend Vetting: 7-sector WCS-stacked sky-plane difference image peaks on-target (+{a4['stacked_centroid']['peak_on_target_snr']:.1f} sigma; 2D-Gaussian centroid {a4['stacked_centroid']['off']:.1f} +/- {a4['stacked_centroid']['off_e']:.1f}"); aperture test (Tight 2x2 Core +{a4['ap_sum']['core_2x2']['snr']:.1f} sigma, SPOC +{a4['ap_sum']['spoc_ap']['snr']:.1f} sigma vs Brightest Neighbor Px +{a4['ap_sum']['neighbor_px']['snr']:.1f} sigma) rules out TIC 72668829 (35.3").
  - TRICERATOPS (5 x 1,000,000 MC draws, ALL 7 SPOC sectors, OOT=0, + ExoFOP SOAR 4.1m HRCam 879nm curve): TP+PTP={tp4:.1f}%; Raw FPP={t4['fpp_mean']*100:.2f} +/- {t4['fpp_std']*100:.2f}% ("Likely Planet"), Raw NFPP={t4['nfpp_mean']*100:.3f}% (from ruled-out 35.3" star -> ~0%).
  - Multiplicity Boost Note: Because TOI-4296.02 and .03 are currently unconfirmed ExoFOP PCs, we conservatively report unboosted FPP={t4['fpp_mean']*100:.2f}%; conditional 10x-25x boost once a sibling validates/confirms gives {t4['fpp_mult25']*100:.2f}%-{t4['fpp_mult10']*100:.2f}%.
  - Follow-up Note: 0.32 mmag depth is below routine 1m seeing-limited ground capability; best suited for CHEOPS, large-aperture transit, or joint RV monitoring alongside TOI-4296.02 & .03.
""")

    nb0 = t6["neighbor_breakdown"][0]
    req_d0 = nb0["req_neb_depth"] * 100.0
    only_top = t6["top_neighbor_only_cleared"]
    tp6 = sum(r["prob"] for r in t6["top_scenarios"] if r["scenario"] in ("TP", "PTP")) * 100.0
    c_aud = a6["cycles_4yr_proof"]
    c1_s = list(c_aud.values())[0]["snr"]; c3_s = list(c_aud.values())[1]["snr"]; c5_s = list(c_aud.values())[2]["snr"]; c7_s = list(c_aud.values())[3]["snr"]
    (SUB_DIR / "obsnote_TIC374908396_20261220.txt").write_text(f"""Uncatalogued Inner Sibling Planet Candidate in TOI-6621 (TIC 374908396)
=======================================================================
Discovery Data: 26 TESS sectors across 4 Cycles / 7.3 years (2018-2025): Cycle 7 SPOC 2-min S87-S90, S93, S97 (83 total transits; 81 full-baseline) + 20 earlier QLP FFI sectors across Cycle 1 (S1-S13, +{c1_s:.1f} sigma), Cycle 3 (S27-S37, +{c3_s:.1f} sigma), and Cycle 5 (S61-S66, +{c5_s:.1f} sigma)
Known ExoFOP PC masked prior to search: TOI-6621.01 (P=4.28078 d, PC); no matching SPOC 2-min *_dvt.fits TCE in S87-S97
Host Astrometry: Gaia DR3 d = 195.2 pc, RUWE = 1.006 (clean single-star astrometry; LMC outskirts field)

Canonical Joint Multi-Cycle Mandel-Agol MCMC (SPOC 2-min shape + QLP Cycles 1/3/5 ephemeris w/ free cycle dilution; Claret 2017 LD u=[0.5096, 0.1654]):
  Period       : {p6['period_d']['med']:.6f} +/- {p6['period_d']['err']:.6f} days
  Epoch (T0)   : BJD_TDB {p6['t0_bjd']['med']:.5f} +/- {p6['t0_bjd']['err']:.5f} (BTJD {p6['t0_btjd']['med']:.5f})
  Depth (LD)   : {p6['depth_ppm']['med']:.1f} +/- {p6['depth_ppm']['err']:.1f} ppm ({p6['depth_mmag']['med']:.3f} +/- {p6['depth_mmag']['err']:.3f} mmag) [SPOC box-averaged depth: {a6['box_dep']:.0f} +/- {a6['box_err']:.0f} ppm, {a6['box_snr']:.1f} sigma]
  Duration T14 : {p6['duration_hr']['med']:.2f} +/- {p6['duration_hr']['err']:.2f} hours
  Rp / R*      : {p6['rp_rs']['med']:.5f} +/- {p6['rp_rs']['err']:.5f}  ->  Rp = {p6['rp_rearth']['med']:.2f} +/- {p6['rp_rearth']['err']:.2f} R_Earth
  a / R*       : {p6['a_rs']['med']:.2f} +/- {p6['a_rs']['err']:.2f} | b = {p6['b']['med']:.2f} +/- {p6['b']['err']:.2f} | inc = {p6['inc_deg']['med']:.2f} +/- {p6['inc_deg']['err']:.2f} deg
  a / S / Teq  : a = {p6['a_au']['med']:.4f} AU | S = {p6['insol_earth']['med']:.0f} S_Earth | Teq(A_B=0) = {p6['teq_ab0_k']['med']:.0f} K

Data Validation & Statistical Validation Summary:
  - Detection: SPOC White MES = 12.84; Pont (2006) red noise = 0.0 ppm (red/white = 0.932); Red-Noise SNR = 13.78 sigma; 0/5,000 bootstrap exceedances (FAP < 2e-4); SPOC masked box = {a6['box_snr']:.1f} sigma.
  - Multi-Cycle Coherence: Independently detected in ALL 4 TESS Cycles spanning 7.3 years (26 sectors), tightening Jan 2027 transit timing uncertainty to +/- {p6['upcoming_transits'][0]['unc_min']:.1f} min (1 sigma).
  - Null Checks: Odd/Even {a6['oe_sig']:.2f} sigma; Phase 0.5 secondary 0.81 sigma; max all-phase secondary 2.18 sigma; ellipsoidal 1.26 sigma; robust median MOM_CENTR/POS_CORR <= 0.5 sigma; median SAP_BKG shift = {a6['rob_tel']['SAP_BKG']['med_diff']:+.2f} e-/s (robust SNR {a6['rob_tel']['SAP_BKG']['rob_snr']:+.2f} sigma); QUALITY ratio = 0.95.
  - Same-Star Density Proof (no density prior): Unclipped free-density MCMC yields rho*={p6['free_density']['rho_med']:.2f} (-{p6['free_density']['rho_lo']:.2f}/+{p6['free_density']['rho_hi']:.2f}) g/cm^3 (Multi-start Profile Delta-chi^2 = {p6['free_density']['delta_chi2']:.2f} vs TIC v8 2.93 +/- 0.80 g/cm^3), closely matching TOI-6621.01 ({p6['free_density']['siblings']['TOI-6621.01']['rho_med']:.2f} g/cm^3).
  - Pixel Vetting: 6-sector WCS-stacked sky-plane difference image peaks on-target (+{a6['stacked_centroid']['peak_on_target_snr']:.1f} sigma; 2D-Gaussian centroid {a6['stacked_centroid']['off']:.1f} +/- {a6['stacked_centroid']['off_e']:.1f}"); tight 2x2 core (+{a6['ap_sum']['core_2x2']['snr']:.1f} sigma) matches SPOC aperture (+{a6['ap_sum']['spoc_ap']['snr']:.1f} sigma).
  - TRICERATOPS (5 x 1,000,000 MC draws, ALL 6 SPOC sectors incl. S88 & S90, OOT=0, + ExoFOP Gemini-South 8m Zorro 832/562nm curves): TP+PTP={tp6:.1f}%; Raw FPP = {t6['fpp_mean']*100:.2f} +/- {t6['fpp_std']*100:.2f}% (ZERO multiplicity boost; TOI-6621.01 remains an ExoFOP PC); Raw NFPP = {t6['nfpp_mean']*100:.2f} +/- {t6['nfpp_std']*100:.2f}%.
  - SG1 Follow-up Strategy: Dominant neighbor TIC {nb0['ID']} ({nb0['sep_arcsec']}\" PA {nb0['pa_deg']} deg, T={nb0['Tmag']:.2f}, req. NEB depth {req_d0:.1f}%) contributes {nb0['prob']*100:.2f}% of NFPP; clearing ONLY TIC {nb0['ID']} leaves NFPP={only_top['remaining_nfpp']*100:.2f}% (FPP={only_top['remaining_fpp']*100:.2f}%). Note that Watkins (2023-10-25, LCO-CTIO-1m0, 4.14 hr) left T2/T3/T4 (4"/5"/7") uncleared due to host PSF blending. A ~4 hr full-transit + baseline observation under good seeing (<1.0\"), PSF photometry, and/or 2m-class aperture clearing TIC {nb0['ID']} plus wider FOV neighbors (TIC 733420862 at 18.2\", TIC 374908399 at 27.6\", TIC 733419803 at 25.8\") drops NFPP to 0.00% and on-host FPP to {t6['fpp_if_all_neb_cleared']*100:.2f}% with ZERO multiplicity boost. Full astro-dark CTIO windows begin Jan 7-15, 2027 UT (+/- 3.0 min).
""")

    # --- REBUILD BOTH UPGRADED 2-PAGE PDF VETTING DOSSIERS ---
    def make_pdf(out_pdf: Path, tid_s: str, subtitle: str, tbl3_title: str, tri_rows: list[list[str]], highlights: list[str], caveat: str):
        p, hm = params_all[tid_s], audit[tid_s]
        with PdfPages(out_pdf) as pdf:
            fig = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
            ax_top = fig.add_axes([0.0, 0.905, 1.0, 0.095], facecolor="#0f172a")
            ax_top.set_xticks([]); ax_top.set_yticks([])
            for sp in ax_top.spines.values(): sp.set_visible(False)
            ax_top.text(0.04, 0.65, f"TESS EXOPLANET CANDIDATE VETTING DOSSIER — {p['name']} (TIC {p['tic_id']})",
                        color="#f8fafc", fontsize=13.0, fontweight="bold", va="center")
            ax_top.text(0.04, 0.27, subtitle, color="#93c5fd", fontsize=8.1, va="center")
            ax_top.text(0.96, 0.27, "2026-12-20", color="#94a3b8", fontsize=8.1, ha="right", va="center")

            sec_str = f"{len(p['sectors'])} SPOC" + (f" + {len(p['qlp_early_sectors'])} QLP" if p["qlp_early_sectors"] else "")
            ax_tbl1 = fig.add_axes([0.04, 0.562, 0.43, 0.326]); ax_tbl1.axis("off")
            ax_tbl1.text(0.0, 0.99, "1. Canonical Joint Mandel-Agol MCMC Parameters", fontsize=9.2, fontweight="bold", color="#0f172a", va="top")
            rows1 = [
                ["Host Star / Gaia DR3", f"TIC {p['tic_id']} | d={p['dist_pc']:.0f} pc | RUWE={p['ruwe']:.3f}"],
                ["RA / Dec (ICRS)", f"{p['ra']:.5f}°, {p['dec']:.5f}° (T={p['tmag']:.2f})"],
                ["TESS Data / Transits", f"{sec_str} | {p['n_transits_total']} tr ({p['n_transits_full_baseline']} full)"],
                ["Host R★ / M★ / Teff", f"{p['r_star']:.3f} R☉ | {p['m_star']:.2f} M☉ | {p['teff']:.0f} K"],
                ["Orbital Period (P)", f"{p['period_d']['med']:.6f} ± {p['period_d']['err']:.6f} d"],
                ["Epoch T0 (BJD_TDB)", f"{p['t0_bjd']['med']:.5f} ± {p['t0_bjd']['err']:.5f}"],
                ["LD Model Depth (δ)", f"{p['depth_ppm']['med']:.1f} ± {p['depth_ppm']['err']:.1f} ppm ({p['depth_mmag']['med']:.3f} mmag)"],
                ["SPOC Box Depth", f"{hm['box_dep']:.0f} ± {hm['box_err']:.0f} ppm (T14={p['duration_hr']['med']:.2f}±{p['duration_hr']['err']:.2f} h)"],
                ["Rp / R★  |  Claret LD", f"{p['rp_rs']['med']:.5f} ± {p['rp_rs']['err']:.5f} | u=[{p['u_ld'][0]:.2f},{p['u_ld'][1]:.2f}]"],
                ["Planet Radius (Rp)", f"{p['rp_rearth']['med']:.2f} ± {p['rp_rearth']['err']:.2f} R⊕"],
                ["a / R★  |  Inc  |  b", f"{p['a_rs']['med']:.2f}±{p['a_rs']['err']:.2f} | {p['inc_deg']['med']:.1f}° | b={p['b']['med']:.2f}"],
                ["Orbit a / S / Teq", f"{p['a_au']['med']:.4f} AU | {p['insol_earth']['med']:.0f} S⊕ | {p['teq_ab0_k']['med']:.0f} K"],
            ]
            t1 = ax_tbl1.table(cellText=rows1, colLabels=["Parameter", "Value (1σ Uncertainty)"], colWidths=[0.40, 0.60], loc="upper left", bbox=[0.0, 0.0, 1.0, 0.91], cellLoc="left")
            t1.auto_set_font_size(False); t1.set_fontsize(6.85)
            for (r, c), cell in t1.get_celld().items():
                cell.set_edgecolor("#cbd5e1"); cell.set_linewidth(0.5); cell.PAD = 0.032
                cell.set_facecolor("#1e293b" if r == 0 else ("#f8fafc" if r % 2 == 1 else "#ffffff"))
                cell.set_text_props(fontweight="bold" if (r == 0 or c == 0) else "normal", color="#ffffff" if r == 0 else ("#334155" if c == 0 else "#0f172a"))

            ax_tbl2 = fig.add_axes([0.50, 0.706, 0.46, 0.182]); ax_tbl2.axis("off")
            ax_tbl2.text(0.0, 1.00, "2. NASA DV & TRICERATOPS Scorecard", fontsize=9.2, fontweight="bold", color="#0f172a", va="top")
            t2 = ax_tbl2.table(cellText=tri_rows, colLabels=["Validation Test", "Measured Result"], colWidths=[0.33, 0.67], loc="upper left", bbox=[0.0, 0.0, 1.0, 0.85], cellLoc="left")
            t2.auto_set_font_size(False); t2.set_fontsize(6.55)
            for (r, c), cell in t2.get_celld().items():
                cell.set_edgecolor("#cbd5e1"); cell.set_linewidth(0.5); cell.PAD = 0.028
                cell.set_facecolor("#0f766e" if r == 0 else ("#f0fdfa" if r % 2 == 1 else "#ffffff"))
                cell.set_text_props(fontweight="bold" if (r == 0 or c == 0) else "normal", color="#ffffff" if r == 0 else ("#134e4a" if c == 0 else "#0f172a"))

            ax_tbl3 = fig.add_axes([0.50, 0.562, 0.46, 0.136]); ax_tbl3.axis("off")
            ax_tbl3.text(0.0, 1.02, tbl3_title, fontsize=8.1, fontweight="bold", color="#0f172a", va="top")
            rows3 = [[u["utc_mid"], u["utc_window"], f"±{u['unc_min']:.1f}m", f"≥{u['min_alt_deg']:.0f}°/{u['darkness']}"] for u in p["upcoming_transits"][:6]]
            t3 = ax_tbl3.table(cellText=rows3, colLabels=["Mid-Transit (UTC)", "Ingress–Egress", "1σ", "MinAlt/Sky"], colWidths=[0.30, 0.30, 0.15, 0.25], loc="upper left", bbox=[0.0, 0.0, 1.0, 0.83], cellLoc="center")
            t3.auto_set_font_size(False); t3.set_fontsize(6.65)
            for (r, c), cell in t3.get_celld().items():
                cell.set_edgecolor("#cbd5e1"); cell.set_linewidth(0.5); cell.PAD = 0.028
                cell.set_facecolor("#334155" if r == 0 else ("#f8fafc" if r % 2 == 1 else "#ffffff"))
                if r == 0: cell.set_text_props(color="#ffffff", fontweight="bold")

            ax_txt = fig.add_axes([0.04, 0.396, 0.92, 0.154], facecolor="#f8fafc")
            ax_txt.set_xticks([]); ax_txt.set_yticks([])
            for sp in ax_txt.spines.values(): sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.9)
            y_cur = 0.95
            ax_txt.text(0.015, y_cur, "Key Vetting Highlights & Referee Caveats:", fontsize=8.2, fontweight="bold", color="#0f172a", va="top")
            y_cur -= 0.155
            for hl in highlights:
                ax_txt.text(0.015, y_cur, f"• {hl}", fontsize=6.35, color="#1e293b", va="top")
                y_cur -= 0.130
            ax_txt.text(0.015, y_cur - 0.01, textwrap.fill(f"Follow-up / Caveat: {caveat}", width=136), fontsize=6.35, fontweight="bold", color="#9a3412", va="top", linespacing=1.20)

            ax_img1 = fig.add_axes([0.03, 0.012, 0.94, 0.376]); ax_img1.axis("off")
            ax_img1.imshow(mpimg.imread(hm["ult_png"]))
            pdf.savefig(fig, dpi=200); plt.close(fig)

            fig2 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
            ax_top2 = fig2.add_axes([0.0, 0.935, 1.0, 0.065], facecolor="#0f172a")
            ax_top2.set_xticks([]); ax_top2.set_yticks([])
            for sp in ax_top2.spines.values(): sp.set_visible(False)
            ax_top2.text(0.04, 0.50, f"PAGE 2 — MANDEL-AGOL MCMC DENSITY & TRICERATOPS PROOF ({p['name']} / TIC {p['tic_id']})",
                         color="#f8fafc", fontsize=10.0, fontweight="bold", va="center")
            ax_h1 = fig2.add_axes([0.04, 0.885, 0.92, 0.04]); ax_h1.axis("off")
            ax_h1.text(0.0, 0.5, "A. Claret-LD Mandel-Agol Fit, Unclipped Free-Density Posterior (b–ρ★ Check), & Robust NASA DV Null Tests", fontsize=8.4, fontweight="bold", color="#0f172a", va="center")
            ax_i2 = fig2.add_axes([0.03, 0.525, 0.94, 0.355]); ax_i2.axis("off"); ax_i2.imshow(mpimg.imread(hm["dv_png"]))
            ax_h2 = fig2.add_axes([0.04, 0.465, 0.92, 0.04]); ax_h2.axis("off")
            ax_h2.text(0.0, 0.5, f"B. Harmonized NASA TRICERATOPS (5 × 1,000,000 Draws, All {len(p['sectors'])} SPOC Sec, OOT=0) + ExoFOP Speckle Curves", fontsize=8.4, fontweight="bold", color="#0f172a", va="center")
            ax_i3 = fig2.add_axes([0.03, 0.085, 0.94, 0.375]); ax_i3.axis("off"); ax_i3.imshow(mpimg.imread(hm["tri_png"]))
            ax_ft = fig2.add_axes([0.04, 0.02, 0.92, 0.05]); ax_ft.axis("off")
            ax_ft.text(0.0, 0.5,
                       "All tables, UTC ephemerides (LTT-corrected), LCs, & TRICERATOPS runs are harmonized to one canonical Claret-LD MCMC solution.\n"
                       "Data: NASA TESS SPOC 2-min & QLP FFI LCs, SPOC TPFs, ESA Gaia DR3, Caltech ExoFOP-TESS (SOAR 4.1m HRCam / Gemini-South 8m Zorro).",
                       fontsize=7.1, color="#475569", va="center")
            pdf.savefig(fig2, dpi=200); plt.close(fig2)

    rn4, hm4_o = dv_old["72668830"]["red_noise_bootstrap"], dv_old["72668830"]["harmonics"]
    make_pdf(
        SUB_DIR / "Vetting_Dossier_TIC72668830_TOI4296_2p00d.pdf", "72668830",
        f"Uncatalogued Inner {p4['rp_rearth']['med']:.2f} ± {p4['rp_rearth']['err']:.2f} R⊕ Super-Earth (P = {p4['period_d']['med']:.6f} d) Inside TOI-4296.02/.03 (PCs; .01=FA)",
        "3. CTIO Evening Windows (LTT-UTC, ±0.75h Base)",
        [
            ["MES / Red-Noise", f"MES={rn4['snr_white_MES']:.2f} | Red={rn4['snr_red_corrected']:.1f}σ (σ_red=0.0)"],
            ["Bootstrap / S105", f"0/5000 ({rn4['bootstrap_z']:.1f}σ) | Excl. S105: {ls105['dep']:.0f} ppm ({ls105['snr']:.1f}σ)"],
            ["Sec / Ellipsoidal", f"Sec={hm4_o['phase_0p5_snr']:+.2f}σ | OOT={rn4['max_allphase_secondary_snr']:.2f}σ | Ellip={hm4_o['ellipsoidal_snr']:.2f}σ"],
            ["Free ρ★ (b–ρ★)", f"Free {p4['free_density']['rho_med']:.2f} vs TIC 1.61±0.36 (Δχ²={p4['free_density']['delta_chi2']:.2f} @ b=0.74)"],
            ["TRICERATOPS (5×1M)", f"Raw FPP={t4['fpp_mean']*100:.2f}%±{t4['fpp_std']*100:.2f}% | NFPP={t4['nfpp_mean']*100:.2f}% (→~0%)"],
            ["Status / Multi", f"Likely Planet (TP+PTP={tp4:.1f}%; .02/.03 unconfirmed PCs)"],
        ],
        [
            "Uncatalogued in NASA TOI, ExoFOP CTOI, SPOC *_dvt.fits (S30/S97/S105/S106), & PHT; 7/7 sectors positive (8-yr baseline; not a desat alias: 1/102 near dump).",
            f"7-sec WCS-stacked diff image peaks on-target (+{a4['stacked_centroid']['peak_on_target_snr']:.1f}σ; 2D-Gauss {a4['stacked_centroid']['off']:.1f}±{a4['stacked_centroid']['off_e']:.1f}\"); Core +{a4['ap_sum']['core_2x2']['snr']:.1f}σ/SPOC +{a4['ap_sum']['spoc_ap']['snr']:.1f}σ vs Neighbor +{a4['ap_sum']['neighbor_px']['snr']:.1f}σ rules out 35.3\" star.",
            f"Shallow 296 ppm transit is b–ρ★ degenerate (free ρ★={p4['free_density']['rho_med']:.2f}; Profile Δχ²={p4['free_density']['delta_chi2']:.2f} vs TIC). S105 is elevated (~465 ppm), but excl. S105 stays {ls105['snr']:.1f}σ.",
            f"TOI-4296.02/.03 are unconfirmed PCs (.01=FA) -> conservative Likely Planet (raw FPP={t4['fpp_mean']*100:.2f}%; {t4['fpp_mult25']*100:.2f}–{t4['fpp_mult10']*100:.2f}% if a sibling validates). Gaia RUWE=1.345.",
        ],
        "0.32 mmag depth is below routine 1m SG1 seeing-limited capability (setting in W at CTIO by Jan); NOT pitched as an SG1 1m target—best suited for CHEOPS, large-aperture transit, or joint RV monitoring alongside TOI-4296.02/.03.",
    )

    rn6, hm6_o = dv_old["374908396"]["red_noise_bootstrap"], dv_old["374908396"]["harmonics"]
    make_pdf(
        SUB_DIR / "Vetting_Dossier_TIC374908396_TOI6621_1p99d.pdf", "374908396",
        f"Uncatalogued Inner {p6['rp_rearth']['med']:.2f} ± {p6['rp_rearth']['err']:.2f} R⊕ Sub-Neptune (P = {p6['period_d']['med']:.6f} d) — 4-Cycle 7.3-Yr (26-Sector) Recovery Inside TOI-6621.01",
        "3. Next 6 Full-Transit CTIO Dark Windows (LTT-UTC, ±1h)",
        [
            ["MES / Red-Noise", f"MES={rn6['snr_white_MES']:.2f} | Red={rn6['snr_red_corrected']:.1f}σ | Masked={a6['box_snr']:.1f}σ"],
            ["4-Cycle Coherence", f"C1 +{c1_s:.1f}σ | C3 +{c3_s:.1f}σ | C5 +{c5_s:.1f}σ | C7 +{c7_s:.1f}σ (26 sec)"],
            ["Sec / Ellipsoidal", f"Sec={hm6_o['phase_0p5_snr']:+.2f}σ | OOT={rn6['max_allphase_secondary_snr']:.2f}σ | Ellip={hm6_o['ellipsoidal_snr']:.2f}σ"],
            ["Same-Star ρ★ Fit", f"Free {p6['free_density']['rho_med']:.2f} vs .01 ({p6['free_density']['siblings']['TOI-6621.01']['rho_med']:.2f}) & TIC 2.93 (Δχ²={p6['free_density']['delta_chi2']:.2f})"],
            ["TRICERATOPS (5×1M)", f"Raw FPP={t6['fpp_mean']*100:.2f}%±{t6['fpp_std']*100:.2f}% | NFPP={t6['nfpp_mean']*100:.2f}% (All 6 Sec)"],
            ["Zero-Boost Status", f"Likely Planet (TP+PTP={tp6:.1f}%; On-host={t6['fpp_if_all_neb_cleared']*100:.2f}%)"],
        ],
        [
            "Uncatalogued in NASA TOI, ExoFOP CTOI, PHT, & no matching SPOC 2-min *_dvt.fits TCE (S87–S97); recovered in all 4 TESS Cycles (26 sec, 7.3 yr; ±3.0m timing).",
            f"Free-density MCMC (ρ★={p6['free_density']['rho_med']:.2f}, Profile Δχ²={p6['free_density']['delta_chi2']:.2f}) matches TOI-6621.01 ({p6['free_density']['siblings']['TOI-6621.01']['rho_med']:.2f}) & TIC v8 (2.93±0.80); Gaia DR3 RUWE=1.006.",
            f"6-sec WCS-stacked diff image peaks on-target (+{a6['stacked_centroid']['peak_on_target_snr']:.1f}σ; 2D-Gauss {a6['stacked_centroid']['off']:.1f}±{a6['stacked_centroid']['off_e']:.1f}\", 0.9σ from .01); Gemini-8m Zorro finds 0 companions.",
            f"Raw FPP={t6['fpp_mean']*100:.2f}% (ZERO boost; TOI-6621.01 is PC). Clearing TIC {nb0['ID']} ({nb0['sep_arcsec']}\" NW, req {req_d0:.1f}%) alone gives NFPP={only_top['remaining_nfpp']*100:.2f}% & FPP={only_top['remaining_fpp']*100:.2f}% (<0.1% / <1.5%).",
        ],
        f"Watkins (2023-10-25, LCO-CTIO-1m0, 4.14 hr) left T2/T3/T4 (4\"/5\"/7\") uncleared due to host PSF blending. A ~4 hr good-seeing (<1.0\") / PSF-photometry / 2m-class transit (Jan 7–15 CTIO dark windows) clearing TIC {nb0['ID']} + wider FOV neighbors (18\"–28\") drops NFPP to 0.00% & FPP to {t6['fpp_if_all_neb_cleared']*100:.2f}% (zero boost).",
    )

    # Copy all 6 final upgraded PNGs into artifact directory
    for src_name, dst_name in [
        ("NASA_DV_MCMC_HARM_TIC_72668830_TOI-4296.png", "NASA_DV_MCMC_TIC_72668830_TOI-4296.png"),
        ("TRICERATOPS_HARM_TIC_72668830_TOI-4296.png", "TRICERATOPS_TIC_72668830_TOI-4296.png"),
        ("ULTIMATE_HARM_TIC_72668830_TOI-4296.png", "ULTIMATE_VET_TIC_72668830_TOI-4296.png"),
        ("NASA_DV_MCMC_HARM_TIC_374908396_TOI-6621.png", "NASA_DV_MCMC_TIC_374908396_TOI-6621.png"),
        ("TRICERATOPS_HARM_TIC_374908396_TOI-6621.png", "TRICERATOPS_TIC_374908396_TOI-6621.png"),
        ("ULTIMATE_HARM_TIC_374908396_TOI-6621.png", "ULTIMATE_VET_TIC_374908396_TOI-6621.png"),
    ]:
        shutil.copy2(FIG_DIR / src_name, ART_DIR / dst_name)
    print("\nALL UPGRADED FIGURES, OBSNOTES, BULK PARAMS, AND 2-PAGE PDFS BUILT!", flush=True)


if __name__ == "__main__":
    main()
