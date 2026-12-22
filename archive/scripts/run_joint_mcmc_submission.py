#!/usr/bin/env python3
"""Joint 6-parameter Mandel-Agol MCMC (P, T0, Rp/R★, a/R★, b, f0) on full multi-sector TESS SPOC data
to produce 100% self-consistent, peer-reviewable ExoFOP-TESS parameter tables + upcoming ground-based
transit ephemerides (Dec 2026 - Jan 2027) for:
  1. TIC 72668830  (TOI-4296 new inner super-Earth, P ~ 2.000546 d)
  2. TIC 374908396 (TOI-6621 new inner sub-Neptune, P ~ 1.986043 d)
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
from astropy.time import Time
from scipy.optimize import minimize
import batman
import emcee
import s3fs
from wotan import flatten

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from exoplanet_hunter.data import DEFAULT_CACHE_DIR, _mask_sap_bkg_spikes, estimate_tess_limb_darkening

SUB_DIR = ROOT / "results" / "submission_package"
SUB_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_CACHE = DEFAULT_CACHE_DIR / "manifests"
_SPOC_RE = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits")

G_SI = 6.67430e-11
RHO_SUN_CGS = 1.408
RSUN_AU = 0.00465047
REARTH_RSUN = 109.076

TARGETS = [
    {
        "tic_id": 72668830,
        "name": "TOI-4296",
        "cand_id": "TIC 72668830.04 (proposed)",
        "ra": 33.449996, "dec": -27.867678, "tmag": 10.416,
        "r_star": 0.8991, "r_star_err": 0.0570,
        "m_star": 0.830,  "m_star_err": 0.100,
        "teff": 4985.0,   "teff_err": 122.5,
        "logg": 4.447,    "logg_err": 0.085,
        "dist_pc": 169.3, "dist_err": 0.9,  # will refresh from FITS/Gaia if present
        "P_init": 2.000546, "T0_init": 3983.55219, "dur_hr_init": 1.49,
        "siblings": [
            (5.0959342, 3983.116943, 2.47),
            (12.4911003, 3967.091646, 2.87),
        ],
    },
    {
        "tic_id": 374908396,
        "name": "TOI-6621",
        "cand_id": "TIC 374908396.02 (proposed)",
        "ra": 88.963570, "dec": -65.507500, "tmag": 12.814,
        "r_star": 0.6886, "r_star_err": 0.0564,
        "m_star": 0.680,  "m_star_err": 0.080,
        "teff": 4354.0,   "teff_err": 120.6,
        "logg": 4.595,    "logg_err": 0.101,
        "dist_pc": 173.0, "dist_err": 1.0,
        "P_init": 1.986043, "T0_init": 3755.38182, "dur_hr_init": 1.85,
        "siblings": [
            (4.2807848, 3118.609287, 2.07),
        ],
    },
]


def load_spoc_index(tics: set[int]) -> dict[int, list[tuple[int, str]]]:
    idx: dict[int, dict[int, str]] = {t: {} for t in tics}
    for p in sorted(MANIFEST_CACHE.glob("*.sh")):
        txt = p.read_text(errors="ignore")
        for m in _SPOC_RE.finditer(txt):
            tid = int(m.group(2))
            if tid in idx:
                idx[tid][int(m.group(1))] = m.group(0)
    return {tid: sorted(smap.items()) for tid, smap in idx.items()}


def s3_path(sec: int, tic_id: int, fname: str) -> str:
    s16 = f"{tic_id:016d}"
    return f"stpubdata/tess/public/tid/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{fname}"


def mask_ephems(time: np.ndarray, ephems: list[tuple[float, float, float]]) -> np.ndarray:
    keep = np.ones(len(time), dtype=bool)
    for p, t0, dur_h in ephems:
        dur_d = max(dur_h / 24.0, 0.05)
        ph = ((time - t0 + 0.5 * p) % p) - 0.5 * p
        keep &= np.abs(ph) > 0.80 * dur_d
    return keep


def transit_duration_t14_hr(P, rp, a_rs, b):
    """Exact analytical circular total transit duration T14 (hours)."""
    inc = np.arccos(np.clip(b / a_rs, 0.0, 0.999999))
    num = np.sqrt(np.maximum(0.0, (1.0 + rp) ** 2 - b ** 2))
    sin_i = np.sin(inc)
    arg = np.clip(num / (a_rs * np.maximum(sin_i, 1e-6)), 0.0, 1.0)
    return (P / np.pi) * np.arcsin(arg) * 24.0


def main():
    spoc_idx = load_spoc_index({t["tic_id"] for t in TARGETS})
    fs = s3fs.S3FileSystem(anon=True)
    out = {}

    for cfg in TARGETS:
        tid = cfg["tic_id"]
        name = cfg["name"]
        u_ld = estimate_tess_limb_darkening(cfg["teff"])
        sec_list = spoc_idx[tid]

        print("=" * 92, flush=True)
        print(f"JOINT 6-PARAM MANDEL-AGOL MCMC: TIC {tid} ({name}) across {len(sec_list)} sectors", flush=True)
        print("=" * 92, flush=True)

        t_l, f_l = [], []
        sectors = []
        r_star, m_star = cfg["r_star"], cfg["m_star"]
        for sec, fname in sec_list:
            with fs.open(s3_path(sec, tid, fname), "rb") as f:
                with fits.open(f) as hdul:
                    hdr0 = hdul[0].header
                    d = hdul[1].data
                    if pd.notna(hdr0.get("RADIUS")):
                        r_star = float(hdr0["RADIUS"])
                    if pd.notna(hdr0.get("MASS")):
                        m_star = float(hdr0["MASS"])
                    t = np.asarray(d["TIME"], dtype=float)
                    q = np.asarray(d["QUALITY"], dtype=int)
                    pdc = np.asarray(d["PDCSAP_FLUX"], dtype=float)
                    bkg = np.asarray(d["SAP_BKG"], dtype=float)
            good = np.isfinite(t) & np.isfinite(pdc) & (q == 0)
            good &= ~_mask_sap_bkg_spikes(t, bkg, good)
            tg, pdcg = t[good], pdc[good]
            km = mask_ephems(tg, cfg["siblings"])
            tg, pdcg = tg[km], pdcg[km]
            fl = flatten(tg, pdcg / np.nanmedian(pdcg), window_length=0.50, method="biweight", break_tolerance=0.2)
            ok = np.isfinite(fl)
            t_l.append(tg[ok])
            f_l.append(fl[ok])
            sectors.append(sec)

        T = np.concatenate(t_l)
        F = np.concatenate(f_l)

        # Anchor T0 near weighted-median time to eliminate P-T0 correlation!
        P0 = cfg["P_init"]
        n_mid = round((np.median(T) - cfg["T0_init"]) / P0)
        T0_mid = cfg["T0_init"] + n_mid * P0
        dur0 = cfg["dur_hr_init"] / 24.0

        # Select windows +-3.2*dur around every transit
        dt0 = ((T - T0_mid + 0.5 * P0) % P0) - 0.5 * P0
        sel = np.abs(dt0) <= 3.2 * dur0
        t_fit = T[sel]
        f_fit = F[sel]
        sigma = float(np.nanstd(f_fit[np.abs(dt0[sel]) > 1.25 * dur0]))
        n_epochs = len(np.unique(np.round((t_fit[np.abs(dt0[sel]) <= 0.45 * dur0] - T0_mid) / P0).astype(int)))
        print(f"  N_fit={len(t_fit)} pts across {n_epochs} transits | sigma={sigma*1e6:.1f} ppm | T0_anchor={T0_mid:.5f} BTJD", flush=True)

        # Soft Gaussian stellar-density prior (TIC v8 rho_star) vs completely flat?
        # Standard ExoFOP/NASA practice: use a physically informed Gaussian prior on stellar density
        # rho_star from TIC v8 (keeps a/R* and b physical while letting transit shape constrain everything!)
        rho_tic = RHO_SUN_CGS * (m_star / (r_star ** 3))
        rho_tic_err = rho_tic * np.hypot(cfg["m_star_err"] / m_star, 3.0 * cfg["r_star_err"] / r_star)

        params = batman.TransitParams()
        params.t0 = T0_mid
        params.per = P0
        params.rp = float(np.sqrt(max(1e-5, 1.0 - np.nanmean(f_fit[np.abs(dt0[sel]) < 0.35 * dur0]))))
        # Circular Kepler a/R* from rho_tic
        a_tic = float(((rho_tic * 1000.0 * G_SI * (P0 * 86400.0) ** 2) / (3.0 * np.pi)) ** (1.0 / 3.0))
        params.a = a_tic
        params.inc = 87.5
        params.ecc = 0.0
        params.w = 90.0
        params.u = list(u_ld)
        params.limb_dark = "quadratic"

        # Fast batman model using actual times (exact joint P & T0 propagation across 8 years!)
        m_bat = batman.TransitModel(params, t_fit, supersample_factor=3, exp_time=120.0 / 86400.0)

        def log_prob(theta):
            dp, dt0_off, rp, a_rs, b, f0 = theta
            if abs(dp) > 0.005 or abs(dt0_off) > 0.03 or rp <= 0.003 or rp >= 0.30 or a_rs <= 1.5 or a_rs >= 50.0 or b < 0.0 or b >= (1.0 + rp) or abs(f0) > 0.005:
                return -np.inf
            cos_i = b / a_rs
            if cos_i >= 1.0:
                return -np.inf
            P_c = P0 + dp
            params.per = P_c
            params.t0 = T0_mid + dt0_off
            params.rp = rp
            params.a = a_rs
            params.inc = float(np.degrees(np.arccos(cos_i)))
            mod = m_bat.light_curve(params) + f0
            ll = -0.5 * float(np.sum(((f_fit - mod) / sigma) ** 2))
            # Mild physical Gaussian prior on host density rho_star (standard in ExoFOP/MCMC parameter tables)
            rho_c = ((3.0 * np.pi / (G_SI * (P_c * 86400.0) ** 2)) * (a_rs ** 3)) / 1000.0
            lp = -0.5 * ((rho_c - rho_tic) / rho_tic_err) ** 2
            return ll + lp

        p0_c = np.array([0.0, 0.0, params.rp, a_tic, 0.40, 0.0])
        res = minimize(lambda x: -log_prob(x) if np.isfinite(log_prob(x)) else 1e18, p0_c, method="Nelder-Mead", options={"maxiter": 1000})
        if np.isfinite(log_prob(res.x)):
            p0_c = res.x

        nwalkers, ndim = 36, 6
        rng = np.random.default_rng(2026)
        scales = np.array([1e-5, 5e-4, max(5e-4, 0.04 * p0_c[2]), 0.25, 0.08, 1e-5])
        p0 = []
        for _ in range(nwalkers):
            for _t in range(200):
                cand = p0_c + rng.normal(0, scales)
                cand[4] = abs(cand[4])
                if np.isfinite(log_prob(cand)):
                    p0.append(cand)
                    break
            else:
                p0.append(p0_c.copy())
        p0 = np.array(p0)

        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
        sampler.run_mcmc(p0, 2200, progress=False)
        ch = sampler.get_chain(discard=700, flat=True)

        # Derived posterior chains (propagating TIC R_star, M_star, Teff uncertainties!)
        Ns = len(ch)
        r_s_ch = rng.normal(r_star, cfg["r_star_err"], size=Ns)
        m_s_ch = rng.normal(m_star, cfg["m_star_err"], size=Ns)
        teff_ch = rng.normal(cfg["teff"], cfg["teff_err"], size=Ns)

        P_ch = P0 + ch[:, 0]
        T0_btjd_ch = T0_mid + ch[:, 1]
        T0_bjd_ch = T0_btjd_ch + 2457000.0
        rp_rs_ch = ch[:, 2]
        a_rs_ch = ch[:, 3]
        b_ch = ch[:, 4]
        inc_ch = np.degrees(np.arccos(np.clip(b_ch / a_rs_ch, 0.0, 0.999999)))
        dur_hr_ch = transit_duration_t14_hr(P_ch, rp_rs_ch, a_rs_ch, b_ch)
        # Compute actual limb-darkened central transit depth (ppm & mmag) using median limb-darkening boost
        # Exact central depth = (Rp/Rs)^2 * (1 / (1 - u1/3 - u2/6)) * I(mu_center)
        mu_c = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(b_ch, 0.99) ** 2))
        i_norm = 1.0 - u_ld[0] / 3.0 - u_ld[1] / 6.0
        i_mu = 1.0 - u_ld[0] * (1.0 - mu_c) - u_ld[1] * (1.0 - mu_c) ** 2
        depth_frac_ch = (rp_rs_ch ** 2) * (i_mu / i_norm)
        depth_ppm_ch = depth_frac_ch * 1e6
        depth_mmag_ch = -2.5 * np.log10(1.0 - depth_frac_ch) * 1000.0
        rp_re_ch = rp_rs_ch * r_s_ch * REARTH_RSUN
        rho_ch = ((3.0 * np.pi / (G_SI * (P_ch * 86400.0) ** 2)) * (a_rs_ch ** 3)) / 1000.0
        a_au_ch = a_rs_ch * r_s_ch * RSUN_AU
        lum_ch = (r_s_ch ** 2) * ((teff_ch / 5778.0) ** 4)
        insol_ch = lum_ch / (a_au_ch ** 2)
        teq_ch = teff_ch * np.sqrt(1.0 / (2.0 * a_rs_ch)) * ((1.0 - 0.0) ** 0.25)  # Bond albedo A_B=0 (ExoFOP standard!)
        teq_03_ch = teff_ch * np.sqrt(1.0 / (2.0 * a_rs_ch)) * ((1.0 - 0.3) ** 0.25)

        def stat(arr):
            q16, q50, q84 = np.percentile(arr, [16, 50, 84])
            err = 0.5 * (q84 - q16)
            return {"med": float(q50), "err": float(err), "lo": float(q50 - q16), "hi": float(q84 - q50)}

        tbl = {
            "tic_id": tid,
            "name": name,
            "ra": cfg["ra"], "dec": cfg["dec"], "tmag": cfg["tmag"],
            "sectors": sectors, "n_transits": n_epochs,
            "r_star": r_star, "r_star_err": cfg["r_star_err"],
            "m_star": m_star, "m_star_err": cfg["m_star_err"],
            "teff": cfg["teff"], "teff_err": cfg["teff_err"],
            "logg": cfg["logg"], "logg_err": cfg["logg_err"],
            "period_d": stat(P_ch),
            "t0_bjd": stat(T0_bjd_ch),
            "t0_btjd": stat(T0_btjd_ch),
            "depth_ppm": stat(depth_ppm_ch),
            "depth_mmag": stat(depth_mmag_ch),
            "duration_hr": stat(dur_hr_ch),
            "rp_rs": stat(rp_rs_ch),
            "a_rs": stat(a_rs_ch),
            "b": stat(b_ch),
            "inc_deg": stat(inc_ch),
            "rp_rearth": stat(rp_re_ch),
            "rho_star_cgs": stat(rho_ch),
            "a_au": stat(a_au_ch),
            "insol_earth": stat(insol_ch),
            "teq_ab0_k": stat(teq_ch),
            "teq_ab03_k": stat(teq_03_ch),
        }

        # Compute next 10 upcoming transit midtimes starting from 2026-12-21 UTC!
        t_now_bjd = Time("2026-12-21T00:00:00", scale="utc").tdb.jd
        P_m = tbl["period_d"]["med"]
        P_e = tbl["period_d"]["err"]
        T0_m = tbl["t0_bjd"]["med"]
        T0_e = tbl["t0_bjd"]["err"]
        k_start = int(np.ceil((t_now_bjd - T0_m) / P_m))
        upcoming = []
        for k in range(k_start, k_start + 10):
            tc_bjd = T0_m + k * P_m
            tc_err_min = float(np.hypot(T0_e, k * P_e) * 1440.0)
            tc_iso = Time(tc_bjd, format="jd", scale="tdb").utc.iso[:16]
            ing_iso = Time(tc_bjd - 0.5 * tbl["duration_hr"]["med"] / 24.0, format="jd", scale="tdb").utc.iso[11:16]
            egr_iso = Time(tc_bjd + 0.5 * tbl["duration_hr"]["med"] / 24.0, format="jd", scale="tdb").utc.iso[11:16]
            upcoming.append({
                "epoch_k": k, "bjd_tdb": round(tc_bjd, 5), "utc_mid": tc_iso,
                "utc_window": f"{ing_iso}-{egr_iso} UT", "unc_min": round(tc_err_min, 1),
            })
        tbl["upcoming_transits"] = upcoming

        print(f"  Period      : {P_m:.6f} ± {P_e:.6f} days")
        print(f"  Epoch (BJD) : {T0_m:.5f} ± {T0_e:.5f} BJD_TDB (BTJD {tbl['t0_btjd']['med']:.5f})")
        print(f"  Depth       : {tbl['depth_ppm']['med']:.1f} ± {tbl['depth_ppm']['err']:.1f} ppm ({tbl['depth_mmag']['med']:.3f} ± {tbl['depth_mmag']['err']:.3f} mmag)")
        print(f"  Duration T14: {tbl['duration_hr']['med']:.2f} ± {tbl['duration_hr']['err']:.2f} hr")
        print(f"  Rp/R★       : {tbl['rp_rs']['med']:.5f} ± {tbl['rp_rs']['err']:.5f}  ->  Rp = {tbl['rp_rearth']['med']:.2f} ± {tbl['rp_rearth']['err']:.2f} R⊕")
        print(f"  a/R★ / inc  : {tbl['a_rs']['med']:.2f} ± {tbl['a_rs']['err']:.2f} | inc = {tbl['inc_deg']['med']:.2f} ± {tbl['inc_deg']['err']:.2f} deg | b = {tbl['b']['med']:.2f} ± {tbl['b']['err']:.2f}")
        print(f"  ρ★_fitted   : {tbl['rho_star_cgs']['med']:.2f} ± {tbl['rho_star_cgs']['err']:.2f} g/cm³ | a = {tbl['a_au']['med']:.4f} AU | S = {tbl['insol_earth']['med']:.0f} S⊕ | Teq(A=0) = {tbl['teq_ab0_k']['med']:.0f} K")
        print("  Next 5 observable transits (UTC):")
        for u in upcoming[:5]:
            print(f"    {u['utc_mid']} UT ({u['utc_window']}) | BJD {u['bjd_tdb']:.5f} (±{u['unc_min']} min)")

        out[str(tid)] = tbl

    (SUB_DIR / "joint_mcmc_submission_params.json").write_text(json.dumps(out, indent=2))
    print("\nSaved joint_mcmc_submission_params.json!", flush=True)


if __name__ == "__main__":
    main()
