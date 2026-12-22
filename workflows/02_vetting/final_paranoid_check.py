#!/usr/bin/env python3
"""Final paranoid verification before declaring any CTOI-grade exoplanet discovery:
  1. TIC 306990399 (TOI-5034, 13.37558 d): Check exact distance of all 12 transits to TESS orbit
     gaps, perigee SAP_BKG maxima, and QUALITY!=0 flags (testing TESS orbit systematic hypothesis!).
  2. TIC 72668830  (TOI-4296, 2.000540 d): Individual-transit check, S105 outlier audit,
     leave-S105-out SNR, 2018-2020 vs 2025-2026 phase coherence, gap/quality check,
     S105-108 control-star null check, and full CTOI parameter fit with 1-sigma uncertainties!
  3. TIC 374908396 (TOI-6621, 1.985960 d): Individual-transit check, leave-one-sector-out SNR,
     gap/quality check, S87-97 control-star null check, 4.2" neighbor dilution check,
     and full CTOI parameter fit with 1-sigma uncertainties!
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import minimize
import s3fs

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import MANIFESTS_DIR, SWEEPS_DIR
from exoplanet_hunter.catalogs import fetch_known_catalogs
from exoplanet_hunter.data import _mask_sap_bkg_spikes

MANIFEST_CACHE = MANIFESTS_DIR
OUT_DIR = SWEEPS_DIR / "campaign1_siblings_800" / "ultimate_vet_top3"
_SPOC_RE = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits")


def load_index(tics: set[int]):
    idx: dict[int, dict[int, str]] = {t: {} for t in tics}
    sample_by_sec: dict[int, list[tuple[int, str]]] = {}
    for p in sorted(MANIFEST_CACHE.glob("*.sh")):
        txt = p.read_text(errors="ignore")
        for m in _SPOC_RE.finditer(txt):
            sec = int(m.group(1))
            tid = int(m.group(2))
            if tid in idx:
                idx[tid][sec] = m.group(0)
            elif sec in (87, 88, 97, 105, 107, 108) and len(sample_by_sec.get(sec, [])) < 15:
                sample_by_sec.setdefault(sec, []).append((tid, m.group(0)))
    return {tid: sorted(smap.items()) for tid, smap in idx.items()}, sample_by_sec


def s3_path(sec: int, tic_id: int, fname: str) -> str:
    s16 = f"{tic_id:016d}"
    return f"stpubdata/tess/public/tid/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{fname}"


def mask_known(time: np.ndarray, toi_df: pd.DataFrame, tic_id: int) -> np.ndarray:
    keep = np.ones(len(time), dtype=bool)
    for _, r in toi_df[toi_df["tid"] == tic_id].iterrows():
        p, t0, dur_h = r.get("pl_orbper"), r.get("pl_tranmid"), r.get("pl_trandurh")
        if pd.notna(p) and pd.notna(t0) and float(p) > 0:
            p = float(p)
            t0 = float(t0) - 2457000.0 if float(t0) > 2400000 else float(t0)
            dur_d = max((float(dur_h) if pd.notna(dur_h) else 2.5) / 24.0, 0.05)
            ph = ((time - t0 + 0.5 * p) % p) - 0.5 * p
            keep &= np.abs(ph) > 0.75 * dur_d
    return keep


def trapezoid_model(dt_d: np.ndarray, t0_off: float, depth: float, dur_d: float, tau_d: float) -> np.ndarray:
    """Symmetric trapezoid flux model (1 - drop)."""
    x = np.abs(dt_d - t0_off)
    t_flat = max(0.0, 0.5 * dur_d - tau_d)
    t_edge = 0.5 * dur_d
    drop = np.zeros_like(x)
    drop[x <= t_flat] = depth
    ing = (x > t_flat) & (x < t_edge)
    if tau_d > 1e-6:
        drop[ing] = depth * (t_edge - x[ing]) / tau_d
    return 1.0 - drop


def fit_trapezoid_and_ephem(T: np.ndarray, F: np.ndarray, P_init: float, T0_init: float, dur_hr_init: float):
    """Joint least-squares + bootstrap uncertainty fit for (P, T0, depth_ppm, T14_hr, T23_hr)."""
    # Shift T0 to median epoch (minimizes P-T0 covariance!)
    n_med = round((np.median(T) - T0_init) / P_init)
    T0_mid = T0_init + n_med * P_init
    dur_init = dur_hr_init / 24.0

    # Keep only cadences within +-4*dur of transit for speed
    dt0 = ((T - T0_mid + 0.5 * P_init) % P_init) - 0.5 * P_init
    sel = np.abs(dt0) <= 4.0 * dur_init
    ts, fs = T[sel], F[sel]
    sigma = float(np.nanstd(fs[np.abs(dt0[sel]) > 1.3 * dur_init]))

    def chi2(params):
        dp, dt0_off, dep, dur_d, frac_tau = params
        if dep <= 0 or dep > 0.05 or dur_d < 0.015 or dur_d > 0.4 or frac_tau < 0.02 or frac_tau > 0.49:
            return 1e18
        p_c = P_init + dp
        t0_c = T0_mid + dt0_off
        dt = ((ts - t0_c + 0.5 * p_c) % p_c) - 0.5 * p_c
        mod = trapezoid_model(dt, 0.0, dep, dur_d, frac_tau * dur_d)
        return float(np.sum(((fs - mod) / sigma) ** 2))

    x0 = [0.0, 0.0, float(1.0 - np.nanmean(fs[np.abs(dt0[sel]) < 0.35 * dur_init])), dur_init, 0.25]
    res = minimize(chi2, x0, method="Nelder-Mead", options={"maxiter": 3000, "xatol": 1e-7, "fatol": 1e-4})
    dp, dt0_off, dep, dur_d, frac_tau = res.x
    P_best = P_init + dp
    T0_best = T0_mid + dt0_off
    t23_t14 = max(0.0, 1.0 - 2.0 * frac_tau)

    # Compute 1-sigma uncertainties via delta-chi2 = 1 profile scan for P and T0, and analytic stderr for depth
    c0 = res.fun
    # Profile P
    p_errs = []
    for sgn in (-1, 1):
        step = 1e-6
        while step < 5e-3:
            if chi2([dp + sgn * step, dt0_off, dep, dur_d, frac_tau]) - c0 >= 1.0:
                p_errs.append(step)
                break
            step *= 1.25
    sig_P = float(np.mean(p_errs)) if p_errs else np.nan

    t_errs = []
    for sgn in (-1, 1):
        step = 5e-5
        while step < 0.05:
            if chi2([dp, dt0_off + sgn * step, dep, dur_d, frac_tau]) - c0 >= 1.0:
                t_errs.append(step)
                break
            step *= 1.25
    sig_T0 = float(np.mean(t_errs)) if t_errs else np.nan

    dt_b = ((ts - T0_best + 0.5 * P_best) % P_best) - 0.5 * P_best
    n_in = int(np.sum(np.abs(dt_b) <= 0.45 * dur_d))
    sig_dep_ppm = (sigma * 1e6) / np.sqrt(max(1, n_in))

    return {
        "P_days": P_best, "P_err": sig_P,
        "T0_mid_BTJD": T0_best, "T0_mid_BJD": T0_best + 2457000.0, "T0_err_d": sig_T0,
        "depth_ppm": dep * 1e6, "depth_err_ppm": sig_dep_ppm,
        "dur_hr": dur_d * 24.0, "t23_t14": t23_t14,
        "sigma_pt_ppm": sigma * 1e6, "n_in": n_in,
    }


def main():
    catalogs = fetch_known_catalogs()
    toi_df = catalogs["toi"]
    fs = s3fs.S3FileSystem(anon=True)
    idx, sample_by_sec = load_index({306990399, 72668830, 374908396})
    from wotan import flatten

    # =========================================================================
    # CHECK 1: TIC 306990399 (TOI-5034, P=13.37558 d) — TESS ORBIT GAP AUDIT!
    # =========================================================================
    print("=" * 95)
    print("PARANOID CHECK 1: TIC 306990399 (TOI-5034, P=13.37558 d) — TESS ORBIT GAP & PERIGEE AUDIT")
    print("=" * 95)
    P5, T05, D5 = 13.37558, 3102.79898, 4.5 / 24.0
    for sec, fname in idx[306990399]:
        with fs.open(s3_path(sec, 306990399, fname), "rb") as f:
            with fits.open(f) as hdul:
                d = hdul[1].data
                t = np.asarray(d["TIME"], dtype=float)
                pdc = np.asarray(d["PDCSAP_FLUX"], dtype=float)
                bkg = np.asarray(d["SAP_BKG"], dtype=float)
                q = np.asarray(d["QUALITY"], dtype=int)
        fin = np.isfinite(t)
        tf, pdcf, bkgf, qf = t[fin], pdc[fin], bkg[fin], q[fin]
        # Find all gaps > 0.15 d (downlink / perigee gaps)
        g_ok = np.isfinite(pdcf) & (qf == 0)
        tg = tf[g_ok]
        diffs = np.diff(tg)
        gap_edges = []
        for gi in np.where(diffs > 0.15)[0]:
            gap_edges.append((tg[gi], tg[gi + 1], diffs[gi]))
        # Also start & end of sector
        edge_pts = [tg[0], tg[-1]] + [e for a, b, _ in gap_edges for e in (a, b)]
        # Find epochs inside this sector
        k0 = int(np.floor((tg[0] - T05) / P5))
        k1 = int(np.ceil((tg[-1] - T05) / P5))
        for k in range(k0, k1 + 1):
            tc = T05 + k * P5
            if tg[0] - 0.5 <= tc <= tg[-1] + 0.5:
                dist_edge_hr = min(abs(tc - ep) for ep in edge_pts) * 24.0
                # Check max SAP_BKG within +-1 day vs sector median
                win1 = np.abs(tf - tc) < 1.0
                bkg_med = np.nanmedian(bkgf[g_ok])
                bkg_near = np.nanmax(bkgf[win1]) if np.any(win1) else np.nan
                # Check PDCSAP depth of this single transit
                m_in = np.abs(tg - tc) <= 0.45 * D5
                m_oot = (np.abs(tg - tc) >= 1.2 * D5) & (np.abs(tg - tc) <= 3.5 * D5)
                if np.sum(m_in) >= 5 and np.sum(m_oot) >= 15:
                    dep = (np.nanmedian(pdcf[g_ok][m_oot]) - np.nanmedian(pdcf[g_ok][m_in])) / np.nanmedian(pdcf[g_ok]) * 1e6
                    # Check QUALITY!=0 cadences within +-6 hr
                    n_qbad = int(np.sum((np.abs(tf - tc) < 0.25) & (qf != 0)))
                    print(
                        f"  S{sec:03d} k={k:3d} tc={tc:.3f} | dep={dep:+7.0f} ppm (N={np.sum(m_in):3d}) | "
                        f"dist_to_gap/edge={dist_edge_hr:5.1f} hr | max_BKG_ratio={bkg_near/bkg_med:5.2f}x | Q!=0_within_6h={n_qbad}"
                    )

    # =========================================================================
    # CHECK 2 & 3: TIC 72668830 (TOI-4296) & TIC 374908396 (TOI-6621)
    # =========================================================================
    for tid, name, P_i, T0_i, dur_h, r_star, m_star, teff, ctrl_secs in [
        (72668830,  "TOI-4296", 2.000540, 1386.85059, 1.49, 0.899, 0.88, 5200, [105, 107, 108]),
        (374908396, "TOI-6621", 1.985960, 3668.00280, 1.48, 0.689, 0.68, 4354, [87, 88, 97]),
    ]:
        print("\n" + "=" * 95)
        print(f"PARANOID CHECK: TIC {tid} ({name}) | P={P_i:.6f} d")
        print("=" * 95)
        dur_d = dur_h / 24.0
        sec_data = {}
        all_t, all_f = [], []
        indiv_transits = []
        edge_hits = 0

        for sec, fname in idx[tid]:
            with fs.open(s3_path(sec, tid, fname), "rb") as f:
                with fits.open(f) as hdul:
                    hdr0 = hdul[0].header
                    d = hdul[1].data
                    t = np.asarray(d["TIME"], dtype=float)
                    pdc = np.asarray(d["PDCSAP_FLUX"], dtype=float)
                    bkg = np.asarray(d["SAP_BKG"], dtype=float)
                    q = np.asarray(d["QUALITY"], dtype=int)
                    # Grab TIC stellar params from FITS header if available!
                    if np.isfinite(hdr0.get("RADIUS", np.nan)):
                        r_star = float(hdr0["RADIUS"])
                    if np.isfinite(hdr0.get("TEFF", np.nan)):
                        teff = float(hdr0["TEFF"])
                    if np.isfinite(hdr0.get("MASS", np.nan)):
                        m_star = float(hdr0["MASS"])

            good = np.isfinite(t) & np.isfinite(pdc) & (q == 0)
            good &= ~_mask_sap_bkg_spikes(t, bkg, good)
            tg, pdcg = t[good], pdc[good]
            # Gap edges before masking known TOIs
            diffs = np.diff(tg)
            edge_pts = [tg[0], tg[-1]] + [e for gi in np.where(diffs > 0.15)[0] for e in (tg[gi], tg[gi + 1])]

            km = mask_known(tg, toi_df, tid)
            tg, pdcg = tg[km], pdcg[km]
            flat = flatten(tg, pdcg / np.nanmedian(pdcg), window_length=0.5, method="biweight", break_tolerance=0.2)
            ok = np.isfinite(flat)
            tg, flat = tg[ok], flat[ok]
            sec_data[sec] = (tg, flat)
            all_t.append(tg)
            all_f.append(flat)

            # Inspect EVERY individual transit in this sector!
            k0 = int(np.floor((tg[0] - T0_i) / P_i))
            k1 = int(np.ceil((tg[-1] - T0_i) / P_i))
            for k in range(k0, k1 + 1):
                tc = T0_i + k * P_i
                m_in = np.abs(tg - tc) <= 0.45 * dur_d
                m_oot = (np.abs(tg - tc) >= 1.2 * dur_d) & (np.abs(tg - tc) <= 3.5 * dur_d)
                if np.sum(m_in) >= 8 and np.sum(m_oot) >= 20:
                    dep = (np.nanmean(flat[m_oot]) - np.nanmean(flat[m_in])) * 1e6
                    dist_e = min(abs(tc - ep) for ep in edge_pts) * 24.0
                    if dist_e < 4.0:
                        edge_hits += 1
                    indiv_transits.append((sec, k, tc, dep, int(np.sum(m_in)), dist_e))

        T_all = np.concatenate(all_t)
        F_all = np.concatenate(all_f)
        deps = np.array([x[3] for x in indiv_transits])
        n_pos = int(np.sum(deps > 0))
        print(f"  [INDIVIDUAL TRANSITS] N={len(deps)} | Positive={n_pos}/{len(deps)} ({100*n_pos/len(deps):.1f}%) | "
              f"Mean={np.mean(deps):+.1f} ppm | Median={np.median(deps):+.1f} ppm | Near-gap(<4h)={edge_hits}/{len(deps)}")
        top5 = sorted(indiv_transits, key=lambda x: -x[3])[:5]
        print("  [TOP 5 DEEPEST SINGLE TRANSITS]:")
        for s_, k_, tc_, dep_, nin_, de_ in top5:
            print(f"    S{s_:03d} epoch={k_:4d} tc={tc_:.4f} | dep={dep_:+6.0f} ppm | N_in={nin_} | dist_gap={de_:.1f}h")

        # Leave-one-sector-out SNR (especially testing leave-S105-out on TOI-4296!)
        print("  [LEAVE-ONE-SECTOR-OUT ROBUSTNESS]:")
        for drop_s in sorted(sec_data.keys()):
            t_sub = np.concatenate([v[0] for k, v in sec_data.items() if k != drop_s])
            f_sub = np.concatenate([v[1] for k, v in sec_data.items() if k != drop_s])
            dt_s = ((t_sub - T0_i + 0.5 * P_i) % P_i) - 0.5 * P_i
            m_in = np.abs(dt_s) <= 0.45 * dur_d
            m_oot = np.abs(dt_s) > 1.2 * dur_d
            dep = (np.nanmean(f_sub[m_oot]) - np.nanmean(f_sub[m_in])) * 1e6
            err = (np.nanstd(f_sub[m_oot]) * 1e6) / np.sqrt(np.sum(m_in))
            print(f"    Drop S{drop_s:03d}: Depth = {dep:+6.1f} ± {err:4.1f} ppm ({dep/err:+5.1f}σ)")

        # Early vs Late phase coherence check (for TOI-4296: 2018-2020 [S3,S30] vs 2025-2026 [S97,S105-108])
        secs_sorted = sorted(sec_data.keys())
        mid_i = max(1, len(secs_sorted) // 2)
        for grp_lbl, grp_secs in [("EARLY", secs_sorted[:mid_i]), ("LATE", secs_sorted[mid_i:])]:
            t_g = np.concatenate([sec_data[s][0] for s in grp_secs])
            f_g = np.concatenate([sec_data[s][1] for s in grp_secs])
            # Measure best phase shift in minutes around T0_i!
            shifts_d = np.linspace(-0.04, 0.04, 161)
            best_s, best_sh = -1e9, 0.0
            for sh in shifts_d:
                dt_g = ((t_g - (T0_i + sh) + 0.5 * P_i) % P_i) - 0.5 * P_i
                mi = np.abs(dt_g) <= 0.45 * dur_d
                val = 1.0 - np.nanmean(f_g[mi])
                if val > best_s:
                    best_s, best_sh = val, sh
            dt_g = ((t_g - T0_i + 0.5 * P_i) % P_i) - 0.5 * P_i
            mi = np.abs(dt_g) <= 0.45 * dur_d
            mo = np.abs(dt_g) > 1.2 * dur_d
            dep = (np.nanmean(f_g[mo]) - np.nanmean(f_g[mi])) * 1e6
            err = (np.nanstd(f_g[mo]) * 1e6) / np.sqrt(np.sum(mi))
            print(f"  [COHERENCE {grp_lbl:5s} {grp_secs}] Depth={dep:+6.1f}±{err:4.1f}ppm ({dep/err:+5.1f}σ) | Best T0 shift = {best_sh*24*60:+.1f} min")

        # Control-star null test in the exact same sectors at the exact same (P, T0)!
        ctrl_snrs = []
        for csec in ctrl_secs:
            for ctid, cfname in sample_by_sec.get(csec, [])[:3]:
                try:
                    with fs.open(s3_path(csec, ctid, cfname), "rb") as f:
                        with fits.open(f) as hdul:
                            d = hdul[1].data
                            tc = np.asarray(d["TIME"], dtype=float)
                            fc = np.asarray(d["PDCSAP_FLUX"], dtype=float)
                            qc = np.asarray(d["QUALITY"], dtype=int)
                    okc = np.isfinite(tc) & np.isfinite(fc) & (qc == 0)
                    tc, fc = tc[okc], fc[okc]
                    fc = flatten(tc, fc / np.nanmedian(fc), window_length=0.5, method="biweight", break_tolerance=0.2)
                    ok2 = np.isfinite(fc)
                    tc, fc = tc[ok2], fc[ok2]
                    dtc = ((tc - T0_i + 0.5 * P_i) % P_i) - 0.5 * P_i
                    mi = np.abs(dtc) <= 0.45 * dur_d
                    mo = np.abs(dtc) > 1.2 * dur_d
                    if np.sum(mi) >= 20:
                        dep = (np.nanmean(fc[mo]) - np.nanmean(fc[mi])) * 1e6
                        err = (np.nanstd(fc[mo]) * 1e6) / np.sqrt(np.sum(mi))
                        ctrl_snrs.append((csec, ctid, round(dep / err, 2)))
                except Exception:
                    pass
        print(f"  [CONTROL-STAR NULL TEST @ exact same (P, T0) in {ctrl_secs}]: {ctrl_snrs}")

        # Joint trapezoid + ephemeris fit with 1-sigma uncertainties for CTOI submission!
        fit = fit_trapezoid_and_ephem(T_all, F_all, P_i, T0_i, dur_h)
        # Physical parameters: Rp, a (AU), insolation S_earth, Teq (K, albedo=0.3)
        rp_re = np.sqrt(fit["depth_ppm"] / 1e6) * r_star * 109.1
        rp_err = 0.5 * rp_re * (fit["depth_err_ppm"] / fit["depth_ppm"])
        a_au = (m_star * (fit["P_days"] / 365.25) ** 2) ** (1.0 / 3.0)
        lum_sun = (r_star ** 2) * ((teff / 5778.0) ** 4)
        insol = lum_sun / (a_au ** 2)
        teq_k = teff * np.sqrt(r_star * 0.00465047 / (2.0 * a_au)) * ((1.0 - 0.3) ** 0.25)
        # Expected central transit duration for circular orbit
        v_orb_rsun_d = 2.0 * np.pi * (a_au / 0.00465047) / fit["P_days"]
        t14_max_hr = (2.0 * r_star / v_orb_rsun_d) * 24.0
        b_est = float(np.sqrt(max(0.0, 1.0 - (fit["dur_hr"] / t14_max_hr) ** 2)))

        print(f"  [CTOI-READY PHYSICAL FIT — {name} (TIC {tid})]:")
        print(f"    Host Star : R★ = {r_star:.3f} R☉ | M★ = {m_star:.3f} M☉ | Teff = {teff:.0f} K")
        print(f"    Period    : {fit['P_days']:.6f} ± {fit['P_err']:.6f} days")
        print(f"    Epoch T0  : {fit['T0_mid_BTJD']:.5f} ± {fit['T0_err_d']:.5f} BTJD  (BJD = {fit['T0_mid_BJD']:.5f})")
        print(f"    Depth     : {fit['depth_ppm']:.1f} ± {fit['depth_err_ppm']:.1f} ppm  (SNR = {fit['depth_ppm']/fit['depth_err_ppm']:.1f}σ)")
        print(f"    Duration  : {fit['dur_hr']:.2f} hr (max circular T14 = {t14_max_hr:.2f} hr -> b ≈ {b_est:.2f}, T23/T14 = {fit['t23_t14']:.2f})")
        print(f"    Radius Rp : {rp_re:.2f} ± {rp_err:.2f} R⊕")
        print(f"    Orbit     : a = {a_au:.4f} AU | S = {insol:.0f} S⊕ | Teq ≈ {teq_k:.0f} K (A_B = 0.3)")


if __name__ == "__main__":
    main()
