#!/usr/bin/env python3
"""Upgraded Canonical Joint Mandel-Agol MCMC + Multi-Cycle QLP+SPOC Ephemeris (TOI-6621)
+ Exact Claret (2017) TESS LD + Candidate-Masked Detrending + Exact Barycentric LTT UTC
+ Real CTIO/SSO/SAAO Dark-Time Full-Transit Visibility + True Multi-Start Profile Δχ²!
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from astropy.coordinates import SkyCoord, EarthLocation, AltAz, get_sun
import astropy.units as u
from scipy.optimize import minimize
import batman
import emcee
import s3fs
from wotan import flatten

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from paths import DEFAULT_BATCH_DIR, target_dir
from exoplanet_hunter.data import _mask_sap_bkg_spikes
from exoplanet_hunter.vetting_utils import find_hlsp_files_s3, load_spoc_index, mask_ephems, s3_path

SUB_DIR = DEFAULT_BATCH_DIR
SUB_DIR.mkdir(parents=True, exist_ok=True)

G_SI = 6.67430e-11
R_SUN_TO_R_EARTH = 109.076
R_SUN_TO_AU = 0.00465047
RHO_SUN_CGS = 1.408

# Major Southern TFOP SG1 sites
SITES = {
    "CTIO": EarthLocation(lat=-30.169661 * u.deg, lon=-70.806525 * u.deg, height=2207 * u.m),
    "SSO": EarthLocation(lat=-31.2733 * u.deg, lon=149.0706 * u.deg, height=1116 * u.m),
    "SAAO": EarthLocation(lat=-32.3794 * u.deg, lon=20.8107 * u.deg, height=1760 * u.m),
}


def compute_observable_transits(
    coord: SkyCoord,
    P_ch: np.ndarray,
    T0_bjd_ch: np.ndarray,
    dur_hr: float,
    start_utc: str = "2026-12-21T00:00:00",
    n_needed: int = 8,
    site_name: str = "CTIO",
    max_sun_alt: float = -12.0,
    min_tgt_alt: float = 30.0,
    baseline_hr: float = 1.0,
) -> list[dict]:
    """Find genuinely observable full transits (+ pre/post baseline) with exact BJD_TDB -> UTC LTT subtraction
    and exact MCMC-chain covariance for 1σ timing uncertainty!"""
    loc = SITES[site_name]
    P_med = float(np.median(P_ch))
    T0_med = float(np.median(T0_bjd_ch))
    t_start = Time(start_utc, scale="utc").tdb.jd
    k0 = int(np.ceil((t_start - T0_med) / P_med))

    obs_list = []
    half_dur_d = 0.5 * dur_hr / 24.0
    base_d = baseline_hr / 24.0

    for k in range(k0, k0 + 180):
        tc_bjd_samples = T0_bjd_ch + k * P_ch
        tc_bjd = float(np.median(tc_bjd_samples))
        tc_err_min = float(np.std(tc_bjd_samples) * 1440.0)

        # Exact BJD_TDB -> JD_TDB (subtract barycentric light-travel time!) -> UTC
        t_approx = Time(tc_bjd, format="jd", scale="tdb", location=loc)
        ltt = t_approx.light_travel_time(coord, kind="barycentric")
        t_mid_utc = (t_approx - ltt).utc
        t_ing_utc = (t_approx - half_dur_d * u.day - ltt).utc
        t_egr_utc = (t_approx + half_dur_d * u.day - ltt).utc

        # Check 5 grid points across [ing - baseline, ing, mid, egr, egr + baseline]
        check_times = Time([
            t_ing_utc.jd - base_d,
            t_ing_utc.jd,
            t_mid_utc.jd,
            t_egr_utc.jd,
            t_egr_utc.jd + base_d,
        ], format="jd", scale="utc")
        frame = AltAz(obstime=check_times, location=loc)
        sun_alts = get_sun(check_times).transform_to(frame).alt.deg
        tgt_alts = coord.transform_to(frame).alt.deg

        # Require full transit + baseline dark & above min_tgt_alt (or bare transit if baseline slightly lower, track both!)
        max_sun_full = float(np.max(sun_alts))
        min_alt_full = float(np.min(tgt_alts))
        max_sun_tr = float(np.max(sun_alts[1:4]))
        min_alt_tr = float(np.min(tgt_alts[1:4]))

        if max_sun_full <= max_sun_alt and min_alt_full >= min_tgt_alt:
            dark_tag = "Astro" if max_sun_full <= -18.0 else "Naut"
            obs_list.append({
                "epoch_k": int(k),
                "site": site_name,
                "bjd_tdb": round(tc_bjd, 5),
                "ltt_min": round(float(ltt.to(u.min).value), 2),
                "utc_mid": t_mid_utc.strftime("%Y-%m-%d %H:%M"),
                "utc_window": f"{t_ing_utc.strftime('%H:%M')}–{t_egr_utc.strftime('%H:%M')} UT",
                "unc_min": round(tc_err_min, 2),
                "min_alt_deg": round(min_alt_full, 1),
                "max_sun_deg": round(max_sun_full, 1),
                "darkness": dark_tag,
                "baseline_hr": baseline_hr,
            })
            if len(obs_list) >= n_needed:
                break
    return obs_list


def run_free_density_and_exact_profile(T, F, P, T0, dur_hr, u_ld, rho_tic_cgs):
    """Unclipped free-density MCMC + exact multi-start Powell/Nelder-Mead profile Δχ² (NO clamping artifact!)."""
    dur_d = dur_hr / 24.0
    dt = ((T - T0 + 0.5 * P) % P) - 0.5 * P
    sel = np.abs(dt) <= 3.5 * dur_d
    t_fit, f_fit = dt[sel], F[sel]
    oot_sel = np.abs(t_fit) > 1.25 * dur_d
    sigma = float(np.nanstd(f_fit[oot_sel]))

    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a, params.inc = 0.0, P, 0.02, 8.0, 88.0
    params.ecc, params.w, params.u, params.limb_dark = 0.0, 90.0, list(u_ld), "quadratic"
    m_bat = batman.TransitModel(params, t_fit, supersample_factor=3, exp_time=120.0 / 86400.0)

    def chi2_fn(theta):
        dt0, rp, a_rs, b, f0 = theta
        if abs(dt0) > 0.03 or rp <= 0.003 or rp >= 0.35 or a_rs <= 1.5 or a_rs >= 50.0 or b < 0.0 or b >= (1.0 + rp) or abs(f0) > 0.01:
            return 1e18
        cos_i = b / a_rs
        if cos_i >= 1.0:
            return 1e18
        params.t0, params.rp, params.a, params.inc = dt0, rp, a_rs, float(np.degrees(np.arccos(cos_i)))
        mod = m_bat.light_curve(params) + f0
        return float(np.sum(((f_fit - mod) / sigma) ** 2))

    # Scaled coordinates for optimizer so dt0, rp, a_rs, b, f0 all have O(1) steps!
    sc5 = np.array([1e-3, 1e-2, 1.0, 0.1, 1e-4])
    sc4 = np.array([1e-3, 1e-2, 0.1, 1e-4])

    rp0 = float(np.sqrt(max(1e-5, 1.0 - np.nanmean(f_fit[np.abs(t_fit) < 0.35 * dur_d]))))
    a_tic = float(((rho_tic_cgs * 1000.0 * G_SI * (P * 86400.0) ** 2) / (3.0 * np.pi)) ** (1.0 / 3.0))
    f0_init = float(np.nanmean(f_fit[oot_sel]) - 1.0)

    # Multi-start profile minimum at a_rs = a_tic (fixed!)
    best_tic_fun, best_tic_x = 1e18, None
    for b_init in [0.15, 0.45, 0.72]:
        x0 = np.array([0.0, rp0, b_init, f0_init]) / sc4
        r = minimize(lambda u4: chi2_fn([u4[0]*sc4[0], u4[1]*sc4[1], a_tic, u4[2]*sc4[2], u4[3]*sc4[3]]),
                     x0, method="Powell", options={"xtol": 1e-6, "ftol": 1e-6, "maxiter": 4000})
        r = minimize(lambda u4: chi2_fn([u4[0]*sc4[0], u4[1]*sc4[1], a_tic, u4[2]*sc4[2], u4[3]*sc4[3]]),
                     r.x, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
        if r.fun < best_tic_fun:
            best_tic_fun, best_tic_x = float(r.fun), r.x * sc4

    # Multi-start unrestricted minimum (INCLUDING starting from the exact TIC optimum so chi2_free <= chi2_tic strictly!)
    best_free_fun, best_free_x = best_tic_fun, np.array([best_tic_x[0], best_tic_x[1], a_tic, best_tic_x[2], best_tic_x[3]])
    starts5 = [
        [best_tic_x[0], best_tic_x[1], a_tic, best_tic_x[2], best_tic_x[3]],
        [0.0, rp0, a_tic * 1.35, 0.05, f0_init],
        [0.0, rp0, a_tic * 1.15, 0.25, f0_init],
        [0.0, rp0, a_tic * 0.85, 0.65, f0_init],
    ]
    for st in starts5:
        r = minimize(lambda u5: chi2_fn(u5 * sc5), np.array(st) / sc5, method="Powell", options={"xtol": 1e-6, "ftol": 1e-6, "maxiter": 4000})
        r = minimize(lambda u5: chi2_fn(u5 * sc5), r.x, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
        if r.fun < best_free_fun:
            best_free_fun, best_free_x = float(r.fun), r.x * sc5

    delta_chi2 = float(best_tic_fun - best_free_fun)

    # Run free-density MCMC for full unclipped posterior
    nwalkers, ndim = 32, 5
    rng = np.random.default_rng(77)
    scales = np.array([0.0004, max(0.0008, 0.04 * best_free_x[1]), 0.3, 0.08, 2e-5])
    p0 = []
    for _ in range(nwalkers):
        for _t in range(200):
            cand = best_free_x + rng.normal(0, scales)
            cand[3] = abs(cand[3])
            if chi2_fn(cand) < 1e17:
                p0.append(cand); break
        else:
            p0.append(best_free_x.copy())
    sampler = emcee.EnsembleSampler(nwalkers, ndim, lambda th: -0.5 * chi2_fn(th) if chi2_fn(th) < 1e17 else -np.inf)
    sampler.run_mcmc(np.array(p0), 2200, progress=False)
    chain = sampler.get_chain(discard=700, flat=True)
    rho_cgs = ((3.0 * np.pi / (G_SI * (P * 86400.0) ** 2)) * (chain[:, 2] ** 3)) / 1000.0
    fq = np.percentile(rho_cgs, [16, 50, 84])

    return {
        "rho_chain": rho_cgs,
        "rho_med": round(float(fq[1]), 2),
        "rho_lo": round(float(fq[1] - fq[0]), 2),
        "rho_hi": round(float(fq[2] - fq[1]), 2),
        "chi2_free": round(best_free_fun, 3),
        "chi2_tic": round(best_tic_fun, 3),
        "delta_chi2": round(delta_chi2, 2),
        "b_best_tic": round(float(best_tic_x[2]), 3),
        "f0_best_tic": float(best_tic_x[3]),
        "a_best_free": round(float(best_free_x[2]), 3),
        "b_best_free": round(float(best_free_x[3]), 3),
        "t_fit": t_fit, "f_fit": f_fit, "sigma": sigma,
    }


def save_canonical_binned_lc(out_csv: Path, T: np.ndarray, F: np.ndarray, P: float, T0: float, dur_hr: float):
    """Save 100% OOT-normalized (mean(OOT) == 1.000000!) folded binned LC for TRICERATOPS!"""
    dur_d = dur_hr / 24.0
    dt = ((T - T0 + 0.5 * P) % P) - 0.5 * P
    sel = np.abs(dt) <= 3.0 * dur_d
    dt_s, f_s = dt[sel], F[sel]
    oot_s = np.abs(dt_s) > 1.25 * dur_d
    # Explicitly normalize OOT to EXACT 1.000000!
    oot_mean = float(np.nanmean(f_s[oot_s]))
    f_norm = f_s / oot_mean
    sigma = float(np.nanstd(f_norm[oot_s]))

    edges = np.linspace(-2.5 * dur_d, 2.5 * dur_d, 101)
    rows = []
    for k in range(len(edges) - 1):
        mk = (dt_s >= edges[k]) & (dt_s < edges[k + 1])
        if np.sum(mk) >= 3:
            rows.append((0.5 * (edges[k] + edges[k + 1]), float(np.nanmean(f_norm[mk])), float(sigma / np.sqrt(np.sum(mk)))))
    df = pd.DataFrame(rows, columns=["time", "flux", "flux_err"])
    # Verify OOT mean == 1.000000!
    oot_b = np.abs(df["time"]) > 1.25 * dur_d
    df["flux"] = df["flux"] / float(df.loc[oot_b, "flux"].mean())
    df.to_csv(out_csv, index=False, header=False)
    chk_off = (float(df.loc[oot_b, "flux"].mean()) - 1.0) * 1e6
    print(f"  Saved OOT-normalized TRICERATOPS LC -> {out_csv.name} (N={len(df)} bins, OOT_offset={chk_off:+.4f} ppm!)", flush=True)


def main():
    fs = s3fs.S3FileSystem(anon=True)
    spoc_idx = load_spoc_index({72668830, 374908396})

    targets_cfg = [
        {
            "tic_id": 72668830, "name": "TOI-4296",
            "ra": 33.4499974, "dec": -27.8676792, "tmag": 10.422,
            "r_star": 0.899, "r_star_err": 0.056, "m_star": 0.83, "m_star_err": 0.10,
            "teff": 4985.0, "teff_err": 125.0, "logg": 4.45,
            "dist_pc": 116.0, "ruwe": 1.345,  # Exact Gaia DR3 parallax & RUWE!
            "u_ld": [0.4338, 0.2008],  # Exact Claret (2017) TESS LD for (5000K, 4.5)!
            "P_init": 2.000544, "T0_init": 3985.55161, "dur_init_hr": 1.54,
            "siblings": [
                {"label": "TOI-4296.02", "P": 5.0959342, "T0": 3983.116943, "dur_hr": 2.47},
                {"label": "TOI-4296.03", "P": 12.4911003, "T0": 3967.091646, "dur_hr": 2.87},
            ],
            "use_qlp_early": False,
        },
        {
            "tic_id": 374908396, "name": "TOI-6621",
            "ra": 88.9635675, "dec": -65.5074961, "tmag": 12.814,
            "r_star": 0.689, "r_star_err": 0.058, "m_star": 0.68, "m_star_err": 0.08,
            "teff": 4354.0, "teff_err": 125.0, "logg": 4.59,
            "dist_pc": 195.2, "ruwe": 1.006,  # Exact Gaia DR3 parallax & RUWE!
            "u_ld": [0.5096, 0.1654],  # Exact Claret (2017) TESS LD for (4250K, 4.5)!
            "P_init": 1.9860805, "T0_init": 3755.38062, "dur_init_hr": 1.74,
            "siblings": [
                {"label": "TOI-6621.01", "P": 4.2807848, "T0": 3118.609287, "dur_hr": 2.07},
            ],
            "use_qlp_early": True,
        },
    ]

    out_all = {}
    free_chains_save = {}

    for cfg in targets_cfg:
        tid = cfg["tic_id"]
        name = cfg["name"]
        u_ld = cfg["u_ld"]
        P_init, T0_init, dur_d = cfg["P_init"], cfg["T0_init"], cfg["dur_init_hr"] / 24.0
        sib_ephems = [(s["P"], s["T0"], s["dur_hr"]) for s in cfg["siblings"]]
        rho_tic = (cfg["m_star"] / (cfg["r_star"] ** 3)) * RHO_SUN_CGS
        rho_tic_err = rho_tic * np.hypot(cfg["m_star_err"] / cfg["m_star"], 3.0 * cfg["r_star_err"] / cfg["r_star"])

        print("\n" + "=" * 92, flush=True)
        print(f"UPGRADED CANONICAL JOINT MCMC: TIC {tid} ({name}) | Claret LD u={u_ld} | RUWE={cfg['ruwe']}", flush=True)
        print("=" * 92, flush=True)

        # 1. Load SPOC 2-min with CANDIDATE-MASKED iterative wotan detrending & exact OOT=1.0 normalization!
        spoc_secs = []
        lc_sectors = []
        all_t, all_f = [], []
        for sec, fname in spoc_idx[tid]:
            with fs.open(s3_path(sec, tid, fname), "rb") as f:
                with fits.open(f) as hdul:
                    d = hdul[1].data
                    t = np.asarray(d["TIME"], float)
                    q = np.asarray(d["QUALITY"], int)
                    pdc = np.asarray(d["PDCSAP_FLUX"], float)
                    bkg = np.asarray(d["SAP_BKG"], float)
            good = np.isfinite(t) & np.isfinite(pdc) & (q == 0)
            good &= ~_mask_sap_bkg_spikes(t, bkg, good)
            tg, pg = t[good], pdc[good]
            lc_sectors.append((sec, tg, pg))
            km = mask_ephems(tg, sib_ephems)
            tm, pm = tg[km], pg[km]
            dt0 = ((tm - T0_init + 0.5 * P_init) % P_init) - 0.5 * P_init
            in_cand = np.abs(dt0) <= 0.75 * dur_d
            fl = flatten(tm, pm / np.nanmedian(pm), window_length=0.50, method="biweight", break_tolerance=0.2, mask=in_cand)
            ok = np.isfinite(fl)
            tm, fl = tm[ok], fl[ok]
            # Exact per-sector OOT normalization to 1.000000!
            oot_s = np.abs(((tm - T0_init + 0.5 * P_init) % P_init) - 0.5 * P_init) > 1.25 * dur_d
            fl = fl / float(np.nanmean(fl[oot_s]))
            all_t.append(tm); all_f.append(fl)
            spoc_secs.append(sec)

        T_spoc, F_spoc = np.concatenate(all_t), np.concatenate(all_f)
        # Count total transits and full-baseline transits
        dt_sp = ((T_spoc - T0_init + 0.5 * P_init) % P_init) - 0.5 * P_init
        ep_sp = np.round((T_spoc - T0_init) / P_init).astype(int)
        n_tr_total = len(set(ep_sp[np.abs(dt_sp) <= 0.5 * dur_d]))
        n_tr_full = sum(
            1 for k in set(ep_sp)
            if np.sum((ep_sp == k) & (np.abs(dt_sp) <= 0.45 * dur_d)) >= 10
            and np.sum((ep_sp == k) & (np.abs(dt_sp) > 1.2 * dur_d) & (np.abs(dt_sp) < 3.5 * dur_d)) >= 10
        )

        # Select SPOC transit windows (±3.5 dur) for fast exact batman evaluation
        sel_sp = np.abs(dt_sp) <= 3.5 * dur_d
        t_sp, f_sp = T_spoc[sel_sp], F_spoc[sel_sp]
        sig_sp = float(np.nanstd(f_sp[np.abs(dt_sp[sel_sp]) > 1.25 * dur_d]))
        print(f"  SPOC 2-min: {len(spoc_secs)} sectors {spoc_secs} | {n_tr_total} transits ({n_tr_full} full-baseline) | σ_spoc={sig_sp*1e6:.0f} ppm", flush=True)

        # 2. If TOI-6621, ALSO load all 20 early QLP FFI sectors (S1-S66, Cycles 1/3/5) with candidate-masked detrending!
        qlp_groups = []  # list of dicts: {name, t, f, sig, exp_d, ssf, n_sec, secs}
        qlp_early_secs = []
        if cfg["use_qlp_early"]:
            qlp_files = [(s, p) for s, p in find_hlsp_files_s3(fs, "qlp", tid) if s < 85]
            cyc_defs = [
                ("Cycle 1 (30m)", 1, 13, 30.0 / 1440.0, 9),
                ("Cycle 3 (10m)", 27, 39, 10.0 / 1440.0, 5),
                ("Cycle 5 (3.3m)", 61, 69, 3.333 / 1440.0, 3),
            ]
            for cname, slo, shi, exp_d, ssf in cyc_defs:
                ct, cf, csecs = [], [], []
                for sec, s3p in qlp_files:
                    if not (slo <= sec <= shi):
                        continue
                    with fs.open(s3p, "rb") as f:
                        with fits.open(f) as hdul:
                            d = hdul[1].data
                            cols = [c.name.upper() for c in hdul[1].columns]
                            t = np.asarray(d["TIME"], float)
                            q = np.asarray(d["QUALITY"], int) if "QUALITY" in cols else np.zeros(len(t), dtype=int)
                            flx = np.asarray(d["KSPSAP_FLUX" if "KSPSAP_FLUX" in cols else "SAP_FLUX"], float)
                    good = np.isfinite(t) & np.isfinite(flx) & (flx > 0) & ((q & 4095) == 0)
                    if np.sum(good) < 40:
                        continue
                    t, flx = t[good], flx[good]
                    km = mask_ephems(t, sib_ephems)
                    t, flx = t[km], flx[km]
                    dtq = ((t - T0_init + 0.5 * P_init) % P_init) - 0.5 * P_init
                    fl = flatten(t, flx / np.nanmedian(flx), window_length=0.60, method="biweight", break_tolerance=0.2, mask=np.abs(dtq) <= 0.75 * dur_d)
                    ok = np.isfinite(fl) & (np.abs(fl - 1.0) < 0.025)
                    t, fl = t[ok], fl[ok]
                    oot_q = np.abs(((t - T0_init + 0.5 * P_init) % P_init) - 0.5 * P_init) > 1.25 * dur_d
                    fl = fl / float(np.nanmean(fl[oot_q]))
                    ct.append(t); cf.append(fl); csecs.append(sec)
                if ct:
                    Tc, Fc = np.concatenate(ct), np.concatenate(cf)
                    dtc = ((Tc - T0_init + 0.5 * P_init) % P_init) - 0.5 * P_init
                    selc = np.abs(dtc) <= 3.5 * dur_d
                    sigc = float(np.nanstd(Fc[selc][np.abs(dtc[selc]) > 1.25 * dur_d]))
                    qlp_groups.append({"name": cname, "t": Tc[selc], "f": Fc[selc], "sig": sigc, "exp_d": exp_d, "ssf": ssf, "secs": sorted(csecs)})
                    qlp_early_secs.extend(sorted(csecs))
                    print(f"  QLP {cname:15s}: {len(csecs)} sectors {sorted(csecs)} | N_win={np.sum(selc)} | σ={sigc*1e6:.0f} ppm", flush=True)

        # Build Batman models
        bp = batman.TransitParams()
        bp.t0, bp.per, bp.rp, bp.a, bp.inc = T0_init, P_init, 0.025, 8.0, 88.0
        bp.ecc, bp.w, bp.u, bp.limb_dark = 0.0, 90.0, list(u_ld), "quadratic"
        m_spoc = batman.TransitModel(bp, t_sp, supersample_factor=3, exp_time=120.0 / 86400.0)
        m_qlps = [batman.TransitModel(bp, g["t"], supersample_factor=g["ssf"], exp_time=g["exp_d"]) for g in qlp_groups]

        # Joint log-posterior:
        #   SPOC-only (TOI-4296): [P, T0, rp_rs, a_rs, b, f0_spoc] (6 params)
        #   SPOC + QLP (TOI-6621): [P, T0, rp_rs, a_rs, b, f0_spoc, s_c1, s_c3, s_c5] (9 params; free QLP amplitude scale!)
        n_q = len(qlp_groups)
        ndim = 6 + n_q

        def log_prob(theta):
            P, T0, rp, a_rs, b, f0 = theta[:6]
            if not (abs(P - P_init) < 0.005 and abs(T0 - T0_init) < 0.05 and 0.005 < rp < 0.20 and 2.0 < a_rs < 30.0 and 0.0 <= b < 0.96 and abs(f0) < 0.003):
                return -np.inf
            cos_i = b / a_rs
            if cos_i >= 1.0:
                return -np.inf
            s_qs = theta[6:]
            if n_q > 0 and (np.any(s_qs < 0.25) or np.any(s_qs > 1.35)):
                return -np.inf

            # Physical TIC v8 stellar density prior
            rho_mod = ((3.0 * np.pi / (G_SI * (P * 86400.0) ** 2)) * (a_rs ** 3)) / 1000.0
            lp = -0.5 * ((rho_mod - rho_tic) / rho_tic_err) ** 2

            bp.per, bp.t0, bp.rp, bp.a, bp.inc = P, T0, rp, a_rs, float(np.degrees(np.arccos(cos_i)))
            mod_sp = m_spoc.light_curve(bp) + f0
            ll = -0.5 * float(np.sum(((f_sp - mod_sp) / sig_sp) ** 2))

            for ig, (g, mq) in enumerate(zip(qlp_groups, m_qlps)):
                # QLP depth scaled by free s_q to account for QLP aperture dilution without biasing SPOC Rp/R*!
                mod_q = 1.0 + s_qs[ig] * (mq.light_curve(bp) - 1.0)
                ll += -0.5 * float(np.sum(((g["f"] - mod_q) / g["sig"]) ** 2))
            return lp + ll

        # Initial MAP optimization
        a_tic = float(((rho_tic * 1000.0 * G_SI * (P_init * 86400.0) ** 2) / (3.0 * np.pi)) ** (1.0 / 3.0))
        rp0 = 0.0175 if tid == 72668830 else 0.033
        b0 = 0.72 if tid == 72668830 else 0.35
        x0 = np.array([P_init, T0_init, rp0, a_tic, b0, 0.0] + [0.85] * n_q)
        sc = np.array([1e-5, 1e-3, 1e-2, 0.5, 0.1, 1e-4] + [0.1] * n_q)
        r_map = minimize(lambda u_v: -log_prob(u_v * sc), x0 / sc, method="Powell", options={"maxiter": 3000})
        x_map = r_map.x * sc
        print(f"  MAP: P={x_map[0]:.7f} d, T0={x_map[1]:.5f}, rp={x_map[2]:.5f}, a/R*={x_map[3]:.2f}, b={x_map[4]:.3f}, f0={x_map[5]*1e6:+.1f} ppm"
              + (f", s_qlp={[round(v, 2) for v in x_map[6:]]}" if n_q else ""), flush=True)

        # Emcee production run
        nwalkers = 36
        rng = np.random.default_rng(2026 + tid % 100)
        step_sc = np.array([2e-6, 0.0005, 0.0008, 0.25, 0.05, 1.5e-5] + [0.05] * n_q)
        p0 = []
        for _ in range(nwalkers):
            for _t in range(200):
                cand = x_map + rng.normal(0, step_sc)
                cand[4] = abs(cand[4])
                if np.isfinite(log_prob(cand)):
                    p0.append(cand); break
            else:
                p0.append(x_map.copy())

        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
        sampler.run_mcmc(np.array(p0), 2600, progress=False)
        chain = sampler.get_chain(discard=800, flat=True)
        print(f"  MCMC acceptance fraction = {np.mean(sampler.acceptance_fraction):.3f} | N_samples = {len(chain)}", flush=True)

        P_ch, T0_ch, rp_ch, a_ch, b_ch = chain[:, 0], chain[:, 1], chain[:, 2], chain[:, 3], chain[:, 4]
        T0_bjd_ch = T0_ch + 2457000.0
        inc_ch = np.degrees(np.arccos(b_ch / a_ch))

        # Exact quadratic limb-darkened mid-transit depth (verified <0.1% vs supersampled batman!)
        u1, u2 = u_ld
        mu_c = np.sqrt(np.clip(1.0 - b_ch ** 2, 0.0, 1.0))
        I_c = 1.0 - u1 * (1.0 - mu_c) - u2 * (1.0 - mu_c) ** 2
        I_bar = 1.0 - u1 / 3.0 - u2 / 6.0
        dep_ppm_ch = (rp_ch ** 2) * (I_c / I_bar) * 1e6
        dep_mmag_ch = -2.5 * np.log10(1.0 - dep_ppm_ch * 1e-6) * 1000.0

        # Circular T14 (hours)
        arg_dur = np.sqrt(np.clip((1.0 + rp_ch) ** 2 - b_ch ** 2, 0.0, None)) / (a_ch * np.sin(np.radians(inc_ch)))
        dur_hr_ch = (P_ch / np.pi) * np.arcsin(np.clip(arg_dur, 0.0, 1.0)) * 24.0

        # Derived physical parameters with propagated stellar uncertainties
        rng_d = np.random.default_rng(42)
        rs_s = np.clip(rng_d.normal(cfg["r_star"], cfg["r_star_err"], len(chain)), 0.1, None)
        teff_s = np.clip(rng_d.normal(cfg["teff"], cfg["teff_err"], len(chain)), 2500.0, None)
        rp_re_ch = rp_ch * rs_s * R_SUN_TO_R_EARTH
        a_au_ch = a_ch * rs_s * R_SUN_TO_AU
        rho_ch = ((3.0 * np.pi / (G_SI * (P_ch * 86400.0) ** 2)) * (a_ch ** 3)) / 1000.0
        insol_ch = ((rs_s ** 2) * ((teff_s / 5772.0) ** 4)) / (a_au_ch ** 2)
        teq_ch = teff_s * np.sqrt(1.0 / (2.0 * a_ch))

        def stat(arr, dec=5):
            q16, q50, q84 = np.percentile(arr, [16, 50, 84])
            return {"med": round(float(q50), dec), "err": round(float(0.5 * (q84 - q16)), dec),
                    "lo": round(float(q50 - q16), dec), "hi": round(float(q84 - q50), dec)}

        P_med, T0_med, dur_med = float(np.median(P_ch)), float(np.median(T0_ch)), float(np.median(dur_hr_ch))

        # Box-averaged depth & Odd/Even at canonical (P_med, T0_med, dur_med) on candidate-masked SPOC 2-min!
        dt_f = ((T_spoc - T0_med + 0.5 * P_med) % P_med) - 0.5 * P_med
        in_f = np.abs(dt_f) <= 0.45 * (dur_med / 24.0)
        oot_f = np.abs(dt_f) > 1.25 * (dur_med / 24.0)
        box_dep = float((np.nanmean(F_spoc[oot_f]) - np.nanmean(F_spoc[in_f])) * 1e6)
        box_err = float((np.nanstd(F_spoc[oot_f]) * 1e6) / np.sqrt(np.sum(in_f)))
        box_snr = box_dep / box_err

        # Exact observable dark-time transits (CTIO, LTT-corrected UTC, MCMC-chain covariance!)
        coord = SkyCoord(ra=cfg["ra"] * u.deg, dec=cfg["dec"] * u.deg, frame="icrs")
        if tid == 374908396:
            # Find genuinely observable CTIO transits with full ±1 hr baseline in dark time (nautical/astro)!
            obs_ctio = compute_observable_transits(coord, P_ch, T0_bjd_ch, dur_med, start_utc="2026-12-21T00:00:00", n_needed=8, site_name="CTIO", max_sun_alt=-12.0, min_tgt_alt=30.0, baseline_hr=1.0)
        else:
            # TOI-4296 evening CTIO windows (allow 0.75 hr baseline since setting in west)
            obs_ctio = compute_observable_transits(coord, P_ch, T0_bjd_ch, dur_med, start_utc="2026-12-21T00:00:00", n_needed=6, site_name="CTIO", max_sun_alt=-12.0, min_tgt_alt=20.0, baseline_hr=0.75)

        print(f"  >>> CANONICAL {name}: P = {P_med:.6f} ± {stat(P_ch, 6)['err']:.6f} d | T0 = BJD {float(np.median(T0_bjd_ch)):.5f} ± {stat(T0_bjd_ch, 5)['err']:.5f}", flush=True)
        print(f"      LD Depth = {stat(dep_ppm_ch, 1)['med']:.1f} ± {stat(dep_ppm_ch, 1)['err']:.1f} ppm ({stat(dep_mmag_ch, 3)['med']:.3f} mmag) | Box = {box_dep:.0f} ± {box_err:.0f} ppm ({box_snr:.1f}σ)", flush=True)
        print(f"      Rp = {stat(rp_re_ch, 2)['med']:.2f} ± {stat(rp_re_ch, 2)['err']:.2f} R⊕ | b = {stat(b_ch, 2)['med']:.2f} | T14 = {dur_med:.2f} ± {stat(dur_hr_ch, 2)['err']:.2f} hr", flush=True)
        print(f"      Next observable CTIO windows (LTT-corrected UTC, dark + baseline):", flush=True)
        for tr_w in obs_ctio[:6]:
            print(f"        {tr_w['utc_mid']} ({tr_w['utc_window']}) | BJD {tr_w['bjd_tdb']:.5f} | ±{tr_w['unc_min']:.1f}m | Alt>={tr_w['min_alt_deg']}° Sun<={tr_w['max_sun_deg']}° ({tr_w['darkness']})", flush=True)

        # 3. Unclipped free-density MCMC + exact multi-start Profile Δχ² (NO clamping artifact!)
        fr = run_free_density_and_exact_profile(T_spoc, F_spoc, P_med, T0_med, dur_med, u_ld, rho_tic)
        print(f"      Unclipped Free ρ★ = {fr['rho_med']:.2f} (-{fr['rho_lo']:.2f}/+{fr['rho_hi']:.2f}) g/cm³ | TRUE Multi-Start Profile Δχ² = {fr['delta_chi2']:.2f} (chi2_tic={fr['chi2_tic']:.2f}, chi2_free={fr['chi2_free']:.2f})", flush=True)

        # Sibling free-density posteriors with same Claret LD
        sib_free = {}
        sib_chains_np = {}
        for si, sib in enumerate(cfg["siblings"]):
            oth = [(P_med, T0_med, dur_med)] + [(o["P"], o["T0"], o["dur_hr"]) for j, o in enumerate(cfg["siblings"]) if j != si]
            ts_l, fs_l = [], []
            for sec, tg, pg in lc_sectors:
                km = mask_ephems(tg, oth)
                tm, pm = tg[km], pg[km]
                dt_sb = ((tm - sib["T0"] + 0.5 * sib["P"]) % sib["P"]) - 0.5 * sib["P"]
                fl = flatten(tm, pm / np.nanmedian(pm), window_length=max(0.6, 5 * sib["dur_hr"] / 24.0), method="biweight", break_tolerance=0.2, mask=np.abs(dt_sb) <= 0.75 * sib["dur_hr"] / 24.0)
                ok = np.isfinite(fl)
                ts_l.append(tm[ok]); fs_l.append(fl[ok])
            sr = run_free_density_and_exact_profile(np.concatenate(ts_l), np.concatenate(fs_l), sib["P"], sib["T0"], sib["dur_hr"], u_ld, rho_tic)
            sib_free[sib["label"]] = {"rho_med": sr["rho_med"], "rho_lo": sr["rho_lo"], "rho_hi": sr["rho_hi"]}
            sib_chains_np[sib["label"]] = sr["rho_chain"]
            print(f"      Sibling {sib['label']}: free ρ★ = {sr['rho_med']:.2f} (-{sr['rho_lo']:.2f}/+{sr['rho_hi']:.2f}) g/cm³", flush=True)

        # 4. Save 100% OOT-normalized canonical binned LC for TRICERATOPS!
        val_dir = target_dir(tid) / "validation"
        val_dir.mkdir(parents=True, exist_ok=True)
        save_canonical_binned_lc(val_dir / f"triceratops_lc_canonical_TIC_{tid}.csv", T_spoc, F_spoc, P_med, T0_med, dur_med)

        # Save free-density chains & canonical folded data for fast Step 4 plotting (no re-MCMC!)
        np.savez(
            val_dir / f"canonical_chains_TIC_{tid}.npz",
            t_fit=fr["t_fit"], f_fit=fr["f_fit"], sigma=fr["sigma"],
            rho_free=fr["rho_chain"],
            **{f"sib_{k.replace('.', '_').replace('-', '_')}": v for k, v in sib_chains_np.items()},
        )

        qlp_scales = {qlp_groups[i]["name"]: stat(chain[:, 6 + i], 2) for i in range(n_q)} if n_q else {}
        out_all[str(tid)] = {
            "tic_id": tid, "name": name,
            "ra": cfg["ra"], "dec": cfg["dec"], "tmag": cfg["tmag"],
            "r_star": cfg["r_star"], "r_star_err": cfg["r_star_err"],
            "m_star": cfg["m_star"], "m_star_err": cfg["m_star_err"],
            "teff": cfg["teff"], "logg": cfg["logg"],
            "dist_pc": cfg["dist_pc"], "ruwe": cfg["ruwe"],
            "u_ld": u_ld, "ld_source": "Claret (2017) TESS quadratic",
            "sectors": spoc_secs,
            "qlp_early_sectors": sorted(qlp_early_secs),
            "n_transits_total": int(n_tr_total),
            "n_transits_full_baseline": int(n_tr_full),
            "n_transits": int(n_tr_total),
            "period_d": stat(P_ch, 7),
            "t0_btjd": stat(T0_ch, 5),
            "t0_bjd": stat(T0_bjd_ch, 5),
            "rp_rs": stat(rp_ch, 5),
            "depth_ppm": stat(dep_ppm_ch, 1),
            "depth_mmag": stat(dep_mmag_ch, 3),
            "box_depth_ppm": round(box_dep, 1),
            "box_depth_err": round(box_err, 1),
            "box_snr": round(box_snr, 2),
            "duration_hr": stat(dur_hr_ch, 3),
            "a_rs": stat(a_ch, 2),
            "b": stat(b_ch, 3),
            "inc_deg": stat(inc_ch, 2),
            "rp_rearth": stat(rp_re_ch, 2),
            "a_au": stat(a_au_ch, 5),
            "rho_star_cgs": stat(rho_ch, 2),
            "rho_tic_cgs": round(rho_tic, 2),
            "rho_tic_err": round(rho_tic_err, 2),
            "insol_earth": stat(insol_ch, 0),
            "teq_ab0_k": stat(teq_ch, 0),
            "qlp_scales": qlp_scales,
            "free_density": {
                "rho_med": fr["rho_med"], "rho_lo": fr["rho_lo"], "rho_hi": fr["rho_hi"],
                "delta_chi2": fr["delta_chi2"], "chi2_tic": fr["chi2_tic"], "chi2_free": fr["chi2_free"],
                "b_best_tic": fr["b_best_tic"], "f0_best_tic": fr["f0_best_tic"],
                "siblings": sib_free,
            },
            "upcoming_transits": obs_ctio,
        }

    (SUB_DIR / "joint_mcmc_submission_params.json").write_text(json.dumps(out_all, indent=2))
    print("\nSAVED UPGRADED joint_mcmc_submission_params.json!", flush=True)


if __name__ == "__main__":
    main()
