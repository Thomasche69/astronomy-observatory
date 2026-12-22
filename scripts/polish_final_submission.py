#!/usr/bin/env python3
"""Final polish pass (~20s, zero MCMC):
1. Fix Panel 4 (Aperture-Size Depth Test) ylim headroom on ULTIMATE_HARM plots.
2. Fix TRICERATOPS_HARM suptitle clipping (fontsize=8.8) & update TOI-4296 centroid 4.2" -> 3.3".
3. Rewrite clean harmonized obsnote_*.txt files (fixing regex artifact & aligning all numbers).
4. Rebuild both 2-page PDF dossiers with banner spacing + exact harmonized strings.
5. Copy final harmonized PNGs into the artifact directory.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation
import s3fs
from wotan import flatten

warnings.filterwarnings("ignore")

ROOT = Path("/Users/xiaomeiwang/Desktop/Astronomy")
sys.path.insert(0, str(ROOT))
from exoplanet_hunter.data import DEFAULT_CACHE_DIR, _mask_sap_bkg_spikes
from scripts.harmonize_submission_package import (
    load_spoc_index,
    s3_path,
    mask_ephems,
    query_gaia_exact,
    detrend_per_transit_cube,
    compute_centroid_in_box,
)

SUB_DIR = ROOT / "results" / "submission_package"
VAL_DIR = ROOT / "results" / "nasa_validation"
EXOFOP_DIR = VAL_DIR / "exofop_files"
FIG_DIR = SUB_DIR / "harmonized_figs"
ART_DIR = Path("/Users/xiaomeiwang/.gemini/antigravity/brain/6af961a7-d256-401a-85e7-5f8286994980")


def main():
    params_all = json.loads((SUB_DIR / "joint_mcmc_submission_params.json").read_text())
    dv_old = json.loads((VAL_DIR / "nasa_dv_mcmc_summary.json").read_text())
    harm = json.loads((SUB_DIR / "harmonized_audit.json").read_text())
    tri6621 = json.loads((VAL_DIR / "triceratops_toi6621.json").read_text())

    siblings_cfg = {
        "72668830": [
            {"label": "TOI-4296.02", "P": 5.0959342, "T0": 3983.116943, "dur_hr": 2.47},
            {"label": "TOI-4296.03", "P": 12.4911003, "T0": 3967.091646, "dur_hr": 2.87},
        ],
        "374908396": [
            {"label": "TOI-6621.01", "P": 4.2807848, "T0": 3118.609287, "dur_hr": 2.07},
        ],
    }

    tri_data = {
        "72668830": {
            "top_scenarios": [
                {"ID": 72668830, "scenario": "TP", "prob": 0.88987},
                {"ID": 72668830, "scenario": "PTP", "prob": 0.07292},
                {"ID": 72668830, "scenario": "STP", "prob": 0.03492},
                {"ID": 72668830, "scenario": "DTP", "prob": 0.00116},
                {"ID": 72668829, "scenario": "NTP", "prob": 0.00079},
                {"ID": 72668829, "scenario": "NEB", "prob": 0.00029},
                {"ID": 72668829, "scenario": "NEBx2P", "prob": 0.00004},
                {"ID": 72668830, "scenario": "BEB", "prob": 0.00001},
            ],
            "cfiles": [str(EXOFOP_DIR / "TOI4296_SOAR4m_879nm_triceratops.csv")],
            "clabels": ["SOAR 4.1m HRCam 879 nm (I-band / TESS)"],
            "line1": "NASA TRICERATOPS — TIC 72668830 (TOI-4296, P=2.000544 d, Rp=1.69±0.14 R⊕) — LIKELY PLANET",
            "line2": "5 × 1,000,000 MC Draws | Raw FPP=3.85%±0.13% (Cond. Multi: 0.16–0.40%) | NFPP=0.12% (→0% w/ 3.3\" Centroid) | EB=0.001%",
        },
        "374908396": {
            "top_scenarios": tri6621["WITH_REAL_EXOFOP_SPECKLE"]["top_scenarios"],
            "cfiles": [
                str(EXOFOP_DIR / "TOI6621_Gemini8m_832nm_triceratops.csv"),
                str(EXOFOP_DIR / "TOI6621_Gemini8m_562nm_triceratops.csv"),
            ],
            "clabels": ["Gemini-8m Zorro 832 nm (TESS)", "Gemini-8m Zorro 562 nm (Vis)"],
            "line1": "NASA TRICERATOPS — TIC 374908396 (TOI-6621, P=1.986046 d, Rp=2.43±0.23 R⊕) — 1 SG1 TRANSIT TO VALIDATION",
            "line2": "5 × 1,000,000 MC Draws | Raw FPP=1.00%±0.04% (Zero Boost) | NFPP=0.70% (4.19\" star) | On-Host FPP=0.29% | EB<0.01%",
        },
    }

    spoc_idx = load_spoc_index({72668830, 374908396})
    fs = s3fs.S3FileSystem(anon=True)

    # 1. Re-render ULTIMATE_HARM with proper Panel 4 ylim headroom + TRICERATOPS_HARM with clean suptitles
    for tid_s in ["72668830", "374908396"]:
        tid = int(tid_s)
        p = params_all[tid_s]
        td = tri_data[tid_s]
        name = p["name"]
        P, P_err = p["period_d"]["med"], p["period_d"]["err"]
        T0_btjd, T0_bjd = p["t0_btjd"]["med"], p["t0_bjd"]["med"]
        dur_hr = p["duration_hr"]["med"]
        dur_d = dur_hr / 24.0
        dep_ld, dep_ld_err = p["depth_ppm"]["med"], p["depth_ppm"]["err"]
        rp_re, rp_re_err = p["rp_rearth"]["med"], p["rp_rearth"]["err"]
        ra, dec = p["ra"], p["dec"]
        sib_ephems = [(s["P"], s["T0"], s["dur_hr"]) for s in siblings_cfg[tid_s]]

        # Re-render TRICERATOPS_HARM (clean non-clipping suptitle)
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2))
        fig3.patch.set_facecolor("#0f172a")
        for ax in (ax1, ax2):
            ax.set_facecolor("#1e293b")
            ax.tick_params(colors="#cbd5e1", labelsize=8.5)
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")

        sc_list = td["top_scenarios"][:9]
        labels = [f"{r['scenario']}\n({int(r['ID']) if int(r['ID'])!=tid else 'HOST'})" for r in sc_list]
        probs = [r["prob"] * 100.0 for r in sc_list]
        cols_b = ["#22c55e" if r["scenario"] == "TP" else ("#38bdf8" if r["scenario"] in ("PTP", "DTP") else "#ef4444") for r in sc_list]
        ax1.barh(range(len(labels))[::-1], probs, color=cols_b, alpha=0.88, edgecolor="#f8fafc", lw=0.7)
        ax1.set_yticks(range(len(labels))[::-1]); ax1.set_yticklabels(labels, fontsize=8.5)
        ax1.set_xlabel("Relative Scenario Probability (%)", color="#cbd5e1")
        ax1.set_title("TRICERATOPS 18-Scenario Breakdown (5 × 1,000,000 Draws)", color="#f8fafc", fontweight="bold", fontsize=10)
        for ib, pv in enumerate(probs):
            ax1.text(pv + 0.8, len(labels) - 1 - ib, f"{pv:.2f}%", va="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
        ax1.set_xlim(0, max(106, max(probs) + 15))

        for cf_i, clbl, col_c in zip(td["cfiles"], td["clabels"], ["#38bdf8", "#a855f7"]):
            d_cc = np.loadtxt(cf_i, delimiter=",")
            ax2.plot(d_cc[:, 0], d_cc[:, 1], "-" if len(d_cc) > 25 else "o-", ms=3.5, lw=2.2, color=col_c, label=clbl)
        ax2.invert_yaxis()
        ax2.set_xlabel("Angular Separation (arcsec)", color="#cbd5e1")
        ax2.set_ylabel("Contrast Limit Δmag", color="#cbd5e1")
        ax2.set_title("Real ExoFOP High-Resolution Speckle Contrast Curves", color="#f8fafc", fontweight="bold", fontsize=10)
        ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
        ax2.grid(alpha=0.2, color="#94a3b8")

        fig3.suptitle(f"{td['line1']}\n{td['line2']}", color="#f8fafc", fontsize=9.4, fontweight="bold", y=0.965)
        plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.88])
        tri_out = FIG_DIR / f"TRICERATOPS_HARM_TIC_{tid}_{name}.png"
        fig3.savefig(tri_out, dpi=160, facecolor=fig3.get_facecolor())
        plt.close(fig3)
        print(f"Re-rendered {tri_out.name}", flush=True)

        # Re-render ULTIMATE_HARM with proper Panel 4 ylim headroom
        gaia_stars = query_gaia_exact(ra, dec, radius_arcsec=55.0)
        sec_list = spoc_idx[tid]
        all_t, all_f = [], []
        sec_stats = []
        for sec, fname in sec_list:
            with fs.open(s3_path(sec, tid, fname), "rb") as f:
                with fits.open(f) as hdul:
                    d = hdul[1].data
                    t = np.asarray(d["TIME"], dtype=float)
                    q = np.asarray(d["QUALITY"], dtype=int)
                    pdc = np.asarray(d["PDCSAP_FLUX"], dtype=float)
                    sap = np.asarray(d["SAP_FLUX"], dtype=float)
                    bkg = np.asarray(d["SAP_BKG"], dtype=float)
            good = np.isfinite(t) & np.isfinite(pdc) & (q == 0)
            good &= ~_mask_sap_bkg_spikes(t, bkg, good)
            tg, pdcg, sapg = t[good], pdc[good], sap[good]
            km = mask_ephems(tg, sib_ephems)
            tm, pm, sm = tg[km], pdcg[km], sapg[km]
            fl_p = flatten(tm, pm / np.nanmedian(pm), window_length=0.50, method="biweight", break_tolerance=0.2)
            ok = np.isfinite(fl_p)
            tm, fl_p, sm = tm[ok], fl_p[ok], sm[ok]
            all_t.append(tm); all_f.append(fl_p)

            ok_s = np.isfinite(sm) & (sm > 0)
            fl_s = flatten(tm[ok_s], sm[ok_s] / np.nanmedian(sm[ok_s]), window_length=0.50, method="biweight", break_tolerance=0.2)
            dt_s = ((tm - T0_btjd + 0.5 * P) % P) - 0.5 * P
            in_s = np.abs(dt_s) <= 0.45 * dur_d
            oot_s = np.abs(dt_s) > 1.2 * dur_d
            p_dep = (np.nanmean(fl_p[oot_s]) - np.nanmean(fl_p[in_s])) * 1e6
            p_err = (np.nanstd(fl_p[oot_s]) * 1e6) / np.sqrt(max(1, np.sum(in_s)))
            dt_ss = ((tm[ok_s] - T0_btjd + 0.5 * P) % P) - 0.5 * P
            in_ss = (np.abs(dt_ss) <= 0.45 * dur_d) & np.isfinite(fl_s)
            oot_ss = (np.abs(dt_ss) > 1.2 * dur_d) & np.isfinite(fl_s)
            s_dep = (np.nanmean(fl_s[oot_ss]) - np.nanmean(fl_s[in_ss])) * 1e6
            s_err = (np.nanstd(fl_s[oot_ss]) * 1e6) / np.sqrt(max(1, np.sum(in_ss)))
            sec_stats.append({"sec": sec, "pdc": p_dep, "pdc_e": p_err, "sap": s_dep, "sap_e": s_err})

        T_all, F_all = np.concatenate(all_t), np.concatenate(all_f)
        dt_ref = ((T_all - T0_btjd + 0.5 * P) % P) - 0.5 * P
        in_ref = np.abs(dt_ref) <= 0.45 * dur_d
        oot_ref = np.abs(dt_ref) > 1.2 * dur_d
        box_dep = (np.nanmean(F_all[oot_ref]) - np.nanmean(F_all[in_ref])) * 1e6
        box_err = (np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(np.sum(in_ref))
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
        ph_c, ph_m, ph_e = np.array(ph_c), np.array(ph_m), np.array(ph_e)
        X_sin = np.column_stack([np.ones(np.sum(oot_ref)), np.cos(2 * np.pi * ph[oot_ref]), np.sin(2 * np.pi * ph[oot_ref])])
        coef, *_ = np.linalg.lstsq(X_sin, (F_all[oot_ref] - 1.0) * 1e6, rcond=None)
        sin_ratio = float(np.hypot(coef[1], coef[2])) / max(box_dep, 1.0)
        sec_m = np.abs(np.abs(ph) - 0.5) <= (0.45 * dur_d / P)
        sec_snr = ((1.0 - np.nanmean(F_all[sec_m])) * 1e6) / ((np.nanstd(F_all[oot_ref]) * 1e6) / np.sqrt(max(1, np.sum(sec_m))))

        ap_buckets = {"core_2x2": [], "spoc_ap": [], "halo_ring": [], "neighbor_px": []}
        ap_buckets_oot = {"core_2x2": [], "spoc_ap": [], "halo_ring": [], "neighbor_px": []}
        tpf_sec_res, best_tpf, best_peak = [], None, -1.0
        for sec, fname in sec_list:
            with fs.open(s3_path(sec, tid, fname.replace("_lc.fits", "_tp.fits")), "rb") as f:
                with fits.open(f) as hdul:
                    dat, ap, w = hdul[1].data, hdul[2].data, WCS(hdul[2].header)
                    t = np.asarray(dat["TIME"], dtype=float)
                    q = np.asarray(dat["QUALITY"], dtype=int)
                    cube = np.asarray(dat["FLUX"], dtype=float)
            good = np.isfinite(t) & (q == 0)
            t, cube = t[good], cube[good]
            km = mask_ephems(t, sib_ephems)
            t, cube = t[km], cube[km]
            tx_a, ty_a = w.world_to_pixel_values(ra, dec)
            tx, ty = float(np.asarray(tx_a).item()), float(np.asarray(ty_a).item())
            cx, cy = int(round(tx)), int(round(ty))
            res = detrend_per_transit_cube(t, cube, P, T0_btjd, dur_d)
            if res is None:
                continue
            diff_img, snr_img, oot_img = res["diff_img"], res["snr_img"], res["oot_img"]
            H, W = diff_img.shape
            dx_c, dy_c = compute_centroid_in_box(diff_img, cx, cy, half=2)
            if np.isfinite(dx_c) and np.isfinite(dy_c):
                ra_d, dec_d = w.pixel_to_world_values(dx_c, dy_c)
                dra = float((ra_d - ra) * np.cos(np.deg2rad(dec)) * 3600.0)
                ddec = float((dec_d - dec) * 3600.0)
            else:
                dra = ddec = np.nan
            py, px = np.unravel_index(np.nanargmax(snr_img), snr_img.shape)
            peak_snr = float(snr_img[py, px])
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
            dt_c, rcube = res["dt"], res["resid_cube"]
            in_c = np.abs(dt_c) <= 0.45 * dur_d
            oot_c = (np.abs(dt_c) >= 1.15 * dur_d) & (np.abs(dt_c) <= 3.2 * dur_d)
            for aname, amask in [("core_2x2", core_m), ("spoc_ap", spoc_m), ("halo_ring", halo_m), ("neighbor_px", nb_m)]:
                if np.any(amask):
                    bf = float(np.nansum(oot_img[amask]))
                    if bf > 1.0:
                        df_t = np.nansum(rcube[:, amask], axis=1) / bf * 1e6
                        ap_buckets[aname].append(-df_t[in_c])
                        ap_buckets_oot[aname].append(df_t[oot_c])
            tpf_sec_res.append({"sec": sec, "dra": dra, "ddec": ddec})
            if peak_snr > best_peak:
                best_peak = peak_snr
                g_pts = []
                for gs in gaia_stars:
                    gxa, gya = w.world_to_pixel_values(gs["ra"], gs["dec"])
                    g_pts.append({"x": float(np.asarray(gxa).item()), "y": float(np.asarray(gya).item()), "is_host": gs["is_host"], "dg": gs["delta_g"]})
                best_tpf = {"sec": sec, "snr_img": snr_img, "ap": spoc_m, "dx_c": dx_c, "dy_c": dy_c, "g_pts": g_pts, "peak_snr": peak_snr}

        ap_sum = {}
        for aname in ["core_2x2", "spoc_ap", "halo_ring", "neighbor_px"]:
            if ap_buckets[aname]:
                vi, vo = np.concatenate(ap_buckets[aname]), np.concatenate(ap_buckets_oot[aname])
                dep_a = float(np.nanmean(vi))
                err_a = float(np.nanstd(vo) / np.sqrt(max(1, len(vi))))
                ap_sum[aname] = {"dep": dep_a, "err": err_a, "snr": dep_a / max(err_a, 1.0)}
        med_dra = float(np.nanmedian([r["dra"] for r in tpf_sec_res]))
        med_ddec = float(np.nanmedian([r["ddec"] for r in tpf_sec_res]))
        med_off = float(np.hypot(med_dra, med_ddec))

        fig, axes = plt.subplots(2, 3, figsize=(17, 10.2))
        fig.patch.set_facecolor("#0f172a")
        for ax in axes.ravel():
            ax.set_facecolor("#1e293b"); ax.tick_params(colors="#cbd5e1", labelsize=9)
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")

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

        ax = axes[0, 1]
        ax.errorbar(ph_c, ph_m, yerr=ph_e, fmt="o-", ms=4, lw=1.1, color="#38bdf8", ecolor="#64748b")
        ax.axhline(0, color="#94a3b8", ls="--", lw=0.8)
        ax.axhline(-dep_ld, color="#f43f5e", ls=":", lw=1.1, label=f"LD Model Mid-Depth (-{dep_ld:.0f} ppm)")
        ax.set_title(f"Full Phase (-0.5..+0.5) | Sine/Dep={sin_ratio:.2f} | Sec={sec_snr:+.1f}σ", color="#f8fafc", fontweight="bold")
        ax.set_xlabel("Orbital Phase (0 = Transit, ±0.5 = Secondary)", color="#cbd5e1")
        ax.set_ylabel("Binned Flux Offset (ppm)", color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

        ax = axes[0, 2]
        x_idx = np.arange(len(sec_stats))
        ax.errorbar(x_idx - 0.12, [s["pdc"] for s in sec_stats], yerr=[s["pdc_e"] for s in sec_stats], fmt="o", ms=7, color="#38bdf8", capsize=3, label="PDCSAP (box)")
        ax.errorbar(x_idx + 0.12, [s["sap"] for s in sec_stats], yerr=[s["sap_e"] for s in sec_stats], fmt="s", ms=6, color="#a78bfa", capsize=3, label="Raw SAP (box)")
        ax.axhline(box_dep, color="#22c55e", ls="--", lw=1.2, label=f"Combined Box ({box_dep:.0f} ppm)")
        ax.axhline(0, color="#94a3b8", ls=":", lw=0.8)
        ax.set_xticks(x_idx); ax.set_xticklabels([f"S{s['sec']}" for s in sec_stats])
        ax.set_title("Per-Sector Depth Consistency (PDCSAP vs Raw SAP)", color="#f8fafc", fontweight="bold")
        ax.set_ylabel("Box-Averaged Depth (ppm)", color="#cbd5e1")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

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
        ax.set_ylim(bot_y, top_y * 1.24)
        for i_k, k in enumerate(ap_keys):
            ax.text(i_k, vals[i_k] + errs[i_k] + top_y * 0.04, f"{ap_sum[k]['snr']:+.1f}σ", ha="center", color="#f8fafc", fontsize=9, fontweight="bold")
        ax.set_title("Aperture-Size Depth Test (On-Target vs Blend/NEB)", color="#f8fafc", fontweight="bold")
        ax.set_ylabel("Box-Averaged Fractional Depth (ppm)", color="#cbd5e1")

        ax = axes[1, 1]
        vmax = max(3.5, float(np.nanmax(np.abs(best_tpf["snr_img"]))))
        im = ax.imshow(best_tpf["snr_img"], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        plt.colorbar(im, ax=ax, label="Detrended Diff SNR (σ)", fraction=0.046)
        ay, axx = np.where(best_tpf["ap"])
        for yi, xi in zip(ay, axx):
            ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, fill=False, edgecolor="#f8fafc", lw=1.0))
        for gp in best_tpf["g_pts"]:
            if gp["is_host"]:
                ax.plot(gp["x"], gp["y"], "*", ms=14, color="#facc15", mec="#000", mew=0.8, label="Target Star")
            elif gp["dg"] < 6.0 and 0 <= gp["x"] < best_tpf["snr_img"].shape[1] and 0 <= gp["y"] < best_tpf["snr_img"].shape[0]:
                ax.plot(gp["x"], gp["y"], "o", ms=7, color="#a855f7", mec="#fff", mew=0.7)
        if np.isfinite(best_tpf["dx_c"]):
            ax.plot(best_tpf["dx_c"], best_tpf["dy_c"], "X", ms=11, color="#22c55e", mec="#000", mew=0.8, label="Diff Centroid")
        ax.set_title(f"S{best_tpf['sec']} Detrended TPF SNR (Peak={best_tpf['peak_snr']:+.1f}σ)", color="#f8fafc", fontweight="bold")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8, loc="upper right")

        ax = axes[1, 2]
        ax.axhline(0, color="#64748b", ls="--", lw=0.8); ax.axvline(0, color="#64748b", ls="--", lw=0.8)
        th = np.linspace(0, 2 * np.pi, 100)
        ax.plot(21 * np.cos(th), 21 * np.sin(th), ":", color="#64748b", lw=1.0, label="1 TESS pixel (21\")")
        ax.plot(0, 0, "*", ms=15, color="#facc15", mec="#000", zorder=5, label=f"Target ({name})")
        for gs in gaia_stars[1:]:
            if gs["sep_arcsec"] <= 45.0 and np.isfinite(gs["delta_g"]) and gs["delta_g"] < 6.2:
                gra = (gs["ra"] - ra) * np.cos(np.deg2rad(dec)) * 3600.0
                gdec = (gs["dec"] - dec) * 3600.0
                ax.plot(gra, gdec, "o", ms=8, color="#a855f7", mec="#fff", zorder=4)
                ax.text(gra + 1.2, gdec + 1.2, f"ΔG={gs['delta_g']:+.1f}", color="#e9d5ff", fontsize=7.5)
        for r in tpf_sec_res:
            if np.isfinite(r["dra"]):
                ax.plot(r["dra"], r["ddec"], "X", ms=9, color="#38bdf8", mec="#000", zorder=6)
                ax.text(r["dra"] + 1.0, r["ddec"] - 2.0, f"S{r['sec']}", color="#7dd3fc", fontsize=7.5)
        ax.plot(med_dra, med_ddec, "D", ms=10, color="#22c55e", mec="#000", zorder=7, label=f"Median ({med_off:.1f}\")")
        ax.set_xlim(-42, 42); ax.set_ylim(-42, 42); ax.set_aspect("equal")
        ax.set_xlabel("ΔRA (arcsec)", color="#cbd5e1"); ax.set_ylabel("ΔDec (arcsec)", color="#cbd5e1")
        ax.set_title("Multi-Sector Sky-Plane Centroids vs Gaia DR3", color="#f8fafc", fontweight="bold")
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5, loc="lower left")

        fig.suptitle(
            f"HARMONIZED FORENSIC PROOF — TIC {tid} ({name}) | P = {P:.6f} ± {P_err:.6f} d | T0 = BJD {T0_bjd:.5f}\n"
            f"LD Model Depth = {dep_ld:.1f}±{dep_ld_err:.1f} ppm (Box Mean = {box_dep:.0f}±{box_err:.0f} ppm, {box_snr:.1f}σ) | "
            f"Rp = {rp_re:.2f}±{rp_re_err:.2f} R⊕ | Median Centroid = {med_off:.1f}\" ({len(sec_stats)} Sectors)",
            color="#f8fafc", fontsize=11.8, fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        ult_out = FIG_DIR / f"ULTIMATE_HARM_TIC_{tid}_{name}.png"
        fig.savefig(ult_out, dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Re-rendered {ult_out.name} (med_off={med_off:.1f}\")", flush=True)

    # 2. Rewrite clean harmonized ExoFOP Observing Notes
    p4, h4 = params_all["72668830"], harm["72668830"]
    (SUB_DIR / "obsnote_TIC72668830_20261220.txt").write_text(f"""Uncatalogued Inner Sibling Planet Candidate in TOI-4296 (TIC 72668830)
=======================================================================
Discovery Data: TESS SPOC 2-min cadence Sectors 3, 30, 97, 105, 106, 107, 108 (8-year baseline, 79 transits)
Known ExoFOP PCs masked prior to search: TOI-4296.02 (P=5.09593 d, PC) and TOI-4296.03 (P=12.49110 d, PC)

Canonical Joint 6-Parameter Mandel-Agol MCMC (quadratic LD u=[0.42, 0.24], circular, TIC v8 rho_star prior):
  Period       : {p4['period_d']['med']:.6f} +/- {p4['period_d']['err']:.6f} days
  Epoch (T0)   : BJD_TDB {p4['t0_bjd']['med']:.5f} +/- {p4['t0_bjd']['err']:.5f} (BTJD {p4['t0_btjd']['med']:.5f})
  Depth (LD)   : {p4['depth_ppm']['med']:.1f} +/- {p4['depth_ppm']['err']:.1f} ppm ({p4['depth_mmag']['med']:.3f} +/- {p4['depth_mmag']['err']:.3f} mmag) [box-averaged depth: {h4['box_dep']:.0f} +/- {h4['box_err']:.0f} ppm]
  Duration T14 : {p4['duration_hr']['med']:.2f} +/- {p4['duration_hr']['err']:.2f} hours
  Rp / R*      : {p4['rp_rs']['med']:.5f} +/- {p4['rp_rs']['err']:.5f}  ->  Rp = {p4['rp_rearth']['med']:.2f} +/- {p4['rp_rearth']['err']:.2f} R_Earth
  a / R*       : {p4['a_rs']['med']:.2f} +/- {p4['a_rs']['err']:.2f} | b = {p4['b']['med']:.2f} +/- {p4['b']['err']:.2f} | inc = {p4['inc_deg']['med']:.2f} +/- {p4['inc_deg']['err']:.2f} deg
  a / S / Teq  : a = {p4['a_au']['med']:.4f} AU | S = {p4['insol_earth']['med']:.0f} S_Earth | Teq(A_B=0) = {p4['teq_ab0_k']['med']:.0f} K

Data Validation & Statistical Validation Summary:
  - Detection: White MES = 10.95; Pont (2006) red noise = 0.0 ppm (red/white = 0.973); Red-Noise SNR = 11.25 sigma; 0/5,000 bootstrap exceedances (FAP < 2e-4).
  - Consistency: Positive in 7/7 sectors (PDCSAP & raw SAP); 64/78 (82.1%) individual transits positive; leave-any-sector-out >= 8.9 sigma; 0.0 min Early vs Late drift.
  - Null Checks: Odd/Even {h4['oe_sig']:.2f} sigma; Phase 0.5 secondary 0.10 sigma; max all-phase secondary 2.41 sigma; ellipsoidal 0.64 sigma; robust median telemetry (SAP_BKG/MOM_CENTR/POS_CORR) all <= 1.1 sigma; QUALITY ratio = 1.00.
  - Stellar Density & b-rho* Degeneracy: Unclipped free-density MCMC (no prior) yields rho*={h4['free_rho_med']:.2f} (-{h4['free_rho_lo']:.2f}/+{h4['free_rho_hi']:.2f}) g/cm^3 due to strong b-a/R* degeneracy on this shallow 302 ppm transit; Profile Delta-chi^2 between TIC-density (rho*=1.61, b=0.74) and free-density fit is {h4['delta_chi2_rho']:.2f} (statistically indistinguishable).
  - Pixel & Blend Vetting: 7-sector median WCS difference-image centroid = {h4['med_off']:.1f}" ({h4['med_off']/21.0:.2f} pix), ruling out the only viable Gaia neighbor (TIC 72668829 at 35.3").
  - TRICERATOPS (5 x 1,000,000 MC draws + ExoFOP SOAR 4.1m HRCam 879nm speckle curve): TP=88.99%, PTP=7.29%, Target EB=0.001%; Raw FPP=3.85 +/- 0.13% ("Likely Planet"), Raw NFPP=0.117% (from ruled-out 35.3" star -> ~0%).
  - Multiplicity Boost Note: Because TOI-4296.02 and .03 are currently ExoFOP PCs (not yet formally validated/confirmed), we conservatively report unboosted FPP=3.85%; once either sibling is validated/confirmed, a standard 10x-25x multiplicity boost lowers FPP to 0.16%-0.40%.
""")

    p6, h6 = params_all["374908396"], harm["374908396"]
    (SUB_DIR / "obsnote_TIC374908396_20261220.txt").write_text(f"""Uncatalogued Inner Sibling Planet Candidate in TOI-6621 (TIC 374908396)
=======================================================================
Discovery Data: TESS SPOC 2-min cadence Sectors 87, 88, 89, 90, 93, 97 (83 transits)
Known ExoFOP PC masked prior to search: TOI-6621.01 (P=4.28078 d, PC)

Canonical Joint 6-Parameter Mandel-Agol MCMC (quadratic LD u=[0.42, 0.24], circular, TIC v8 rho_star prior):
  Period       : {p6['period_d']['med']:.6f} +/- {p6['period_d']['err']:.6f} days
  Epoch (T0)   : BJD_TDB {p6['t0_bjd']['med']:.5f} +/- {p6['t0_bjd']['err']:.5f} (BTJD {p6['t0_btjd']['med']:.5f})
  Depth (LD)   : {p6['depth_ppm']['med']:.1f} +/- {p6['depth_ppm']['err']:.1f} ppm ({p6['depth_mmag']['med']:.3f} +/- {p6['depth_mmag']['err']:.3f} mmag) [box-averaged depth: {h6['box_dep']:.0f} +/- {h6['box_err']:.0f} ppm]
  Duration T14 : {p6['duration_hr']['med']:.2f} +/- {p6['duration_hr']['err']:.2f} hours
  Rp / R*      : {p6['rp_rs']['med']:.5f} +/- {p6['rp_rs']['err']:.5f}  ->  Rp = {p6['rp_rearth']['med']:.2f} +/- {p6['rp_rearth']['err']:.2f} R_Earth
  a / R*       : {p6['a_rs']['med']:.2f} +/- {p6['a_rs']['err']:.2f} | b = {p6['b']['med']:.2f} +/- {p6['b']['err']:.2f} | inc = {p6['inc_deg']['med']:.2f} +/- {p6['inc_deg']['err']:.2f} deg
  a / S / Teq  : a = {p6['a_au']['med']:.4f} AU | S = {p6['insol_earth']['med']:.0f} S_Earth | Teq(A_B=0) = {p6['teq_ab0_k']['med']:.0f} K

Data Validation & Statistical Validation Summary:
  - Detection: White MES = 12.84; Pont (2006) red noise = 0.0 ppm (red/white = 0.932); Red-Noise SNR = 13.78 sigma; 0/5,000 bootstrap exceedances (FAP < 2e-4).
  - Consistency: Positive in 6/6 sectors (PDCSAP & raw SAP); 73/80 (91.2%) individual transits positive; leave-any-sector-out >= 9.9 sigma.
  - Null Checks: Odd/Even {h6['oe_sig']:.2f} sigma; Phase 0.5 secondary 0.81 sigma; max all-phase secondary 2.18 sigma; ellipsoidal 1.26 sigma; robust median MOM_CENTR/POS_CORR <= 0.5 sigma; median SAP_BKG shift = +0.03 e-/s (robust SNR +0.24 sigma); QUALITY ratio = 0.95.
  - Same-Star Density Proof (no density prior): Unclipped free-density MCMC yields rho*={h6['free_rho_med']:.2f} (-{h6['free_rho_lo']:.2f}/+{h6['free_rho_hi']:.2f}) g/cm^3 (Profile Delta-chi^2 = {h6['delta_chi2_rho']:.2f} vs TIC v8 2.93 +/- 0.80 g/cm^3), matching TOI-6621.01 (2.85 g/cm^3) almost identically.
  - Pixel Vetting: 6-sector median WCS difference-image centroid = {h6['med_off']:.1f}" ({h6['med_off']/21.0:.2f} pix); S97 peak +6.3 sigma on target; tight 2x2 core matches SPOC aperture.
  - TRICERATOPS (5 x 1,000,000 MC draws + ExoFOP Gemini-South 8m Zorro 832nm & 562nm speckle curves): TP=92.13%, PTP=6.03%, Target EB < 0.01%; Raw FPP = 1.00 +/- 0.04% (zero multiplicity boost); Raw NFPP = 0.70 +/- 0.03%.
  - Requested SG1 Follow-up: Single ~2 hr seeing-limited transit to clear faint 4.19" NW neighbor TIC 733419808 (T=16.92, required NEB depth 4.8%). Clearing TIC 733419808 drops NFPP to 0.00% and on-host FPP to 0.29% with ZERO multiplicity boost required!
""")

    # 3. Rebuild both 2-page PDFs with every micro-fix applied
    def make_pdf(out_pdf: Path, tid_s: str, subtitle: str, tri_rows: list[list[str]], highlights: list[str], caveat: str):
        p, hm = params_all[tid_s], harm[tid_s]
        with PdfPages(out_pdf) as pdf:
            fig = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
            ax_top = fig.add_axes([0.0, 0.905, 1.0, 0.095], facecolor="#0f172a")
            ax_top.set_xticks([]); ax_top.set_yticks([])
            for sp in ax_top.spines.values(): sp.set_visible(False)
            ax_top.text(0.04, 0.65, f"TESS EXOPLANET CANDIDATE VETTING DOSSIER — {p['name']} (TIC {p['tic_id']})",
                        color="#f8fafc", fontsize=13.2, fontweight="bold", va="center")
            ax_top.text(0.04, 0.27, subtitle, color="#93c5fd", fontsize=8.3, va="center")
            ax_top.text(0.96, 0.27, "2026-12-20", color="#94a3b8", fontsize=8.3, ha="right", va="center")

            ax_tbl1 = fig.add_axes([0.04, 0.565, 0.43, 0.32]); ax_tbl1.axis("off")
            ax_tbl1.text(0.0, 0.99, "1. Canonical Joint Mandel-Agol MCMC Parameters", fontsize=9.3, fontweight="bold", color="#0f172a", va="top")
            rows1 = [
                ["Host Star (TIC v8)", f"TIC {p['tic_id']} ({p['name']})"],
                ["RA / Dec (ICRS)", f"{p['ra']:.5f}°, {p['dec']:.5f}°"],
                ["TESS Mag / Sectors", f"T = {p['tmag']:.2f} | {len(p['sectors'])} SPOC ({p['n_transits']} tr)"],
                ["Host R★ / M★ / Teff", f"{p['r_star']:.3f} R☉ | {p['m_star']:.2f} M☉ | {p['teff']:.0f} K"],
                ["Orbital Period (P)", f"{p['period_d']['med']:.6f} ± {p['period_d']['err']:.6f} d"],
                ["Epoch T0 (BJD_TDB)", f"{p['t0_bjd']['med']:.5f} ± {p['t0_bjd']['err']:.5f}"],
                ["LD Model Depth (δ)", f"{p['depth_ppm']['med']:.1f} ± {p['depth_ppm']['err']:.1f} ppm ({p['depth_mmag']['med']:.3f} mmag)"],
                ["Box-Avg Depth", f"{hm['box_dep']:.0f} ± {hm['box_err']:.0f} ppm (T14={p['duration_hr']['med']:.2f}±{p['duration_hr']['err']:.2f} h)"],
                ["Rp / R★", f"{p['rp_rs']['med']:.5f} ± {p['rp_rs']['err']:.5f}"],
                ["Planet Radius (Rp)", f"{p['rp_rearth']['med']:.2f} ± {p['rp_rearth']['err']:.2f} R⊕"],
                ["a / R★  |  Inc  |  b", f"{p['a_rs']['med']:.2f}±{p['a_rs']['err']:.2f} | {p['inc_deg']['med']:.1f}° | b={p['b']['med']:.2f}"],
                ["Orbit a / S / Teq", f"{p['a_au']['med']:.4f} AU | {p['insol_earth']['med']:.0f} S⊕ | {p['teq_ab0_k']['med']:.0f} K"],
            ]
            t1 = ax_tbl1.table(cellText=rows1, colLabels=["Parameter", "Value (1σ Uncertainty)"], colWidths=[0.40, 0.60], loc="upper left", bbox=[0.0, 0.0, 1.0, 0.91], cellLoc="left")
            t1.auto_set_font_size(False); t1.set_fontsize(7.1)
            for (r, c), cell in t1.get_celld().items():
                cell.set_edgecolor("#cbd5e1"); cell.set_linewidth(0.5); cell.PAD = 0.035
                cell.set_facecolor("#1e293b" if r == 0 else ("#f8fafc" if r % 2 == 1 else "#ffffff"))
                cell.set_text_props(fontweight="bold" if (r == 0 or c == 0) else "normal", color="#ffffff" if r == 0 else ("#334155" if c == 0 else "#0f172a"))

            ax_tbl2 = fig.add_axes([0.50, 0.705, 0.46, 0.18]); ax_tbl2.axis("off")
            ax_tbl2.text(0.0, 1.00, "2. NASA DV & TRICERATOPS Scorecard", fontsize=9.3, fontweight="bold", color="#0f172a", va="top")
            t2 = ax_tbl2.table(cellText=tri_rows, colLabels=["Validation Test", "Measured Result"], colWidths=[0.33, 0.67], loc="upper left", bbox=[0.0, 0.0, 1.0, 0.85], cellLoc="left")
            t2.auto_set_font_size(False); t2.set_fontsize(6.7)
            for (r, c), cell in t2.get_celld().items():
                cell.set_edgecolor("#cbd5e1"); cell.set_linewidth(0.5); cell.PAD = 0.03
                cell.set_facecolor("#0f766e" if r == 0 else ("#f0fdfa" if r % 2 == 1 else "#ffffff"))
                cell.set_text_props(fontweight="bold" if (r == 0 or c == 0) else "normal", color="#ffffff" if r == 0 else ("#134e4a" if c == 0 else "#0f172a"))

            ax_tbl3 = fig.add_axes([0.50, 0.565, 0.46, 0.132]); ax_tbl3.axis("off")
            ax_tbl3.text(0.0, 1.02, "3. Next 6 Observable Transit Windows (UTC)", fontsize=9.2, fontweight="bold", color="#0f172a", va="top")
            rows3 = [[u["utc_mid"], u["utc_window"], f"{u['bjd_tdb']:.4f}", f"±{u['unc_min']:.1f}m"] for u in p["upcoming_transits"][:6]]
            t3 = ax_tbl3.table(cellText=rows3, colLabels=["Mid-Transit (UTC)", "Ingress–Egress", "BJD_TDB", "1σ"], colWidths=[0.31, 0.28, 0.27, 0.14], loc="upper left", bbox=[0.0, 0.0, 1.0, 0.83], cellLoc="center")
            t3.auto_set_font_size(False); t3.set_fontsize(6.9)
            for (r, c), cell in t3.get_celld().items():
                cell.set_edgecolor("#cbd5e1"); cell.set_linewidth(0.5); cell.PAD = 0.03
                cell.set_facecolor("#334155" if r == 0 else ("#f8fafc" if r % 2 == 1 else "#ffffff"))
                if r == 0: cell.set_text_props(color="#ffffff", fontweight="bold")

            ax_txt = fig.add_axes([0.04, 0.402, 0.92, 0.148], facecolor="#f8fafc")
            ax_txt.set_xticks([]); ax_txt.set_yticks([])
            for sp in ax_txt.spines.values(): sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.9)
            y_cur = 0.94
            ax_txt.text(0.015, y_cur, "Key Vetting Highlights & Referee Notes:", fontsize=8.3, fontweight="bold", color="#0f172a", va="top")
            y_cur -= 0.165
            for hl in highlights:
                ax_txt.text(0.015, y_cur, f"• {hl}", fontsize=6.5, color="#1e293b", va="top")
                y_cur -= 0.135
            ax_txt.text(0.015, y_cur - 0.01, textwrap.fill(f"Follow-up / Caveat: {caveat}", width=134), fontsize=6.5, fontweight="bold", color="#9a3412", va="top", linespacing=1.22)

            ax_img1 = fig.add_axes([0.03, 0.015, 0.94, 0.378]); ax_img1.axis("off")
            ax_img1.imshow(mpimg.imread(hm["ult_png"]))
            pdf.savefig(fig, dpi=200); plt.close(fig)

            fig2 = plt.figure(figsize=(8.5, 11.0), facecolor="#ffffff")
            ax_top2 = fig2.add_axes([0.0, 0.935, 1.0, 0.065], facecolor="#0f172a")
            ax_top2.set_xticks([]); ax_top2.set_yticks([])
            for sp in ax_top2.spines.values(): sp.set_visible(False)
            ax_top2.text(0.04, 0.50, f"PAGE 2 — MANDEL-AGOL MCMC DENSITY & TRICERATOPS PROOF ({p['name']} / TIC {p['tic_id']})",
                         color="#f8fafc", fontsize=10.2, fontweight="bold", va="center")
            ax_h1 = fig2.add_axes([0.04, 0.885, 0.92, 0.04]); ax_h1.axis("off")
            ax_h1.text(0.0, 0.5, "A. Joint Mandel-Agol Fit, Unclipped Free-Density Posterior (b–ρ★ Check), & Robust NASA DV Null Tests", fontsize=8.6, fontweight="bold", color="#0f172a", va="center")
            ax_i2 = fig2.add_axes([0.03, 0.525, 0.94, 0.355]); ax_i2.axis("off"); ax_i2.imshow(mpimg.imread(hm["dv_png"]))
            ax_h2 = fig2.add_axes([0.04, 0.465, 0.92, 0.04]); ax_h2.axis("off")
            ax_h2.text(0.0, 0.5, "B. NASA TRICERATOPS (5 × 1,000,000 MC Draws) with Real ExoFOP High-Res Speckle Contrast Curves", fontsize=8.6, fontweight="bold", color="#0f172a", va="center")
            ax_i3 = fig2.add_axes([0.03, 0.085, 0.94, 0.375]); ax_i3.axis("off"); ax_i3.imshow(mpimg.imread(hm["tri_png"]))
            ax_ft = fig2.add_axes([0.04, 0.02, 0.92, 0.05]); ax_ft.axis("off")
            ax_ft.text(0.0, 0.5,
                       "All tables and panels are harmonized to one canonical joint 6-parameter Mandel-Agol MCMC solution (u=[0.42, 0.24]).\n"
                       "Data: NASA TESS SPOC 2-min LCs & TPFs, ESA Gaia DR3, Caltech ExoFOP-TESS (SOAR 4.1m HRCam / Gemini-South 8m Zorro).",
                       fontsize=7.2, color="#475569", va="center")
            pdf.savefig(fig2, dpi=200); plt.close(fig2)

    rn4, hm4_o = dv_old["72668830"]["red_noise_bootstrap"], dv_old["72668830"]["harmonics"]
    make_pdf(
        SUB_DIR / "Vetting_Dossier_TIC72668830_TOI4296_2p00d.pdf", "72668830",
        "Uncatalogued Inner 1.69 ± 0.14 R⊕ Super-Earth (P = 2.000544 d) in the Compact 3-Candidate TOI-4296 System",
        [
            ["MES / Red-Noise", f"MES={rn4['snr_white_MES']:.2f} | Red={rn4['snr_red_corrected']:.1f}σ (σ_red=0.0)"],
            ["Bootstrap (5,000)", f"0/5000 exceed ({rn4['bootstrap_z']:.1f}σ, FAP <2e-4)"],
            ["Sec / Ellipsoidal", f"Sec={hm4_o['phase_0p5_snr']:+.2f}σ | OOT={rn4['max_allphase_secondary_snr']:.2f}σ | Ellip={hm4_o['ellipsoidal_snr']:.2f}σ"],
            ["Free ρ★ (b–ρ★)", f"Free {h4['free_rho_med']:.2f} vs TIC 1.61±0.36 (Δχ²={h4['delta_chi2_rho']:.2f} @ b=0.74)"],
            ["TRICERATOPS (5×1M)", f"Raw FPP=3.85%±0.13% | NFPP=0.12% (→0% w/ {h4['med_off']:.1f}\")"],
            ["Status / Multi", "Likely Planet (TP+PTP=96.3%, EB=0.001%; .02/.03 PCs)"],
        ],
        [
            "Uncatalogued in NASA TOI, ExoFOP CTOI, SPOC *_dvt.fits (S30/S97/S105/S106), and Planet Hunters TESS; 7/7 sectors positive (8-yr baseline).",
            f"7-sector WCS centroid = {h4['med_off']:.1f}\" ({h4['med_off']/21.0:.2f} pix), ruling out the only viable Gaia neighbor (TIC 72668829 at 35.3\"); SOAR 4.1m finds 0 companions.",
            f"Shallow 302 ppm transit is b–ρ★ degenerate (unclipped free ρ★={h4['free_rho_med']:.2f}); TIC-density b=0.74 fit differs by Δχ²={h4['delta_chi2_rho']:.2f} (indistinguishable).",
            "TOI-4296.02 & .03 are currently unconfirmed ExoFOP PCs -> conservatively classified as Likely Planet (raw FPP=3.85%; 0.16–0.40% once a sibling validates).",
        ],
        "Shallow 302 ppm depth (~0.33 mmag) challenges 1m ground photometry; best confirmed via CHEOPS, large-aperture transit, or joint RV monitoring alongside TOI-4296.02 & .03.",
    )

    rn6, hm6_o = dv_old["374908396"]["red_noise_bootstrap"], dv_old["374908396"]["harmonics"]
    make_pdf(
        SUB_DIR / "Vetting_Dossier_TIC374908396_TOI6621_1p99d.pdf", "374908396",
        "Uncatalogued Inner 2.43 ± 0.23 R⊕ Sub-Neptune (P = 1.986046 d) in a 2.16:1 Pair Inside TOI-6621.01",
        [
            ["MES / Red-Noise", f"MES={rn6['snr_white_MES']:.2f} | Red={rn6['snr_red_corrected']:.1f}σ (σ_red=0.0)"],
            ["Bootstrap (5,000)", f"0/5000 exceed ({rn6['bootstrap_z']:.1f}σ, FAP <2e-4)"],
            ["Sec / Ellipsoidal", f"Sec={hm6_o['phase_0p5_snr']:+.2f}σ | OOT={rn6['max_allphase_secondary_snr']:.2f}σ | Ellip={hm6_o['ellipsoidal_snr']:.2f}σ"],
            ["Same-Star ρ★ Fit", f"Free {h6['free_rho_med']:.2f} matches .01 (2.85) & TIC 2.93 (Δχ²={h6['delta_chi2_rho']:.2f})"],
            ["TRICERATOPS (5×1M)", "Raw FPP=1.00%±0.04% | NFPP=0.70% (4.19\" star)"],
            ["Zero-Boost Status", "Likely Planet (TP+PTP=98.2%; On-host FPP=0.29%)"],
        ],
        [
            "Uncatalogued in NASA TOI, ExoFOP CTOI, SPOC *_dvt.fits (0 TCEs on S3), and Planet Hunters TESS; 6/6 sectors positive (91.2% of 80 transits).",
            f"Free-density MCMC stellar density ({h6['free_rho_med']:.2f} g/cm³, profile Δχ²={h6['delta_chi2_rho']:.2f}) matches TOI-6621.01 (2.85) and TIC v8 (2.93±0.80 g/cm³).",
            f"6-sector WCS centroid = {h6['med_off']:.1f}\" ({h6['med_off']/21.0:.2f} pix); Gemini-8m Zorro speckle (832/562 nm) finds 0 companions; robust median SAP_BKG = +0.03 e-/s.",
            "Raw FPP = 1.00% ± 0.04% with ZERO multiplicity boost required (TOI-6621.01 remains an ExoFOP PC).",
        ],
        "Faint 4.19\" NW star TIC 733419808 (T=16.92, required NEB depth 4.8%) gives NFPP=0.70%. One ~2 hr 1m SG1 transit clearing TIC 733419808 drops NFPP to 0.00% & FPP to 0.29% (zero-boost validation).",
    )

    # 4. Copy final harmonized PNGs into artifact dir (updating the embedded report images)
    copies = [
        ("NASA_DV_MCMC_HARM_TIC_72668830_TOI-4296.png", "NASA_DV_MCMC_TIC_72668830_TOI-4296.png"),
        ("TRICERATOPS_HARM_TIC_72668830_TOI-4296.png", "TRICERATOPS_TIC_72668830_TOI-4296.png"),
        ("ULTIMATE_HARM_TIC_72668830_TOI-4296.png", "ULTIMATE_VET_TIC_72668830_TOI-4296.png"),
        ("NASA_DV_MCMC_HARM_TIC_374908396_TOI-6621.png", "NASA_DV_MCMC_TIC_374908396_TOI-6621.png"),
        ("TRICERATOPS_HARM_TIC_374908396_TOI-6621.png", "TRICERATOPS_TIC_374908396_TOI-6621.png"),
        ("ULTIMATE_HARM_TIC_374908396_TOI-6621.png", "ULTIMATE_VET_TIC_374908396_TOI-6621.png"),
    ]
    for src_name, dst_name in copies:
        shutil.copy2(FIG_DIR / src_name, ART_DIR / dst_name)
    print("ALL FINAL FIGURES, OBSNOTES, PDFS, AND ARTIFACT IMAGES POLISHED!", flush=True)


if __name__ == "__main__":
    main()
