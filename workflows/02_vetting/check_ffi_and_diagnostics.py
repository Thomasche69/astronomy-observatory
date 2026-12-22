#!/usr/bin/env python3
"""Step 1 diagnostics (100% AWS S3 — zero MAST Portal timeouts!):
1. Discover ALL QLP & TESS-SPOC FFI sectors on AWS S3 for TOI-6621 (TIC 374908396) across Cycles 1/3/5/7
   and test recovery of the 1.986046 d transit across a ~7-year baseline (2018-2025)!
2. Inspect TOI-4296 (TIC 72668830) S105 depth spike + masked-detrending leave-S105-out stats + any FFI sectors.
3. Save recovered FFI light curves for joint multi-cycle ephemeris refinement!
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
import s3fs
from wotan import flatten

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from paths import DEFAULT_BATCH_DIR, target_dir
from exoplanet_hunter.data import _mask_sap_bkg_spikes
from exoplanet_hunter.vetting_utils import load_spoc_index, s3_path, mask_ephems

SUB_DIR = DEFAULT_BATCH_DIR


def find_hlsp_files_s3(fs, pipe: str, tic_id: int, max_sec: int = 108) -> list[tuple[int, str]]:
    s16 = f"{tic_id:016d}"
    base = f"stpubdata/mast/hlsp/{pipe}"
    # List existing sector dirs first (fast!)
    sec_dirs = [p.split("/")[-1] for p in fs.ls(base)]
    secs = sorted(int(sd[1:]) for sd in sec_dirs if sd.startswith("s") and sd[1:].isdigit() and int(sd[1:]) <= max_sec)

    def check_sec(sec):
        d = f"{base}/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}"
        try:
            if fs.exists(d):
                files = [p for p in fs.ls(d) if p.endswith("_lc.fits") or p.endswith("_llc.fits")]
                if files:
                    return (sec, files[0])
        except Exception:
            pass
        return None

    found = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for r in ex.map(check_sec, secs):
            if r is not None:
                found.append(r)
    return sorted(found)


def check_toi6621_ffi(fs):
    print("=" * 90, flush=True)
    print("1. AWS S3 FFI ARCHIVE (TESS-SPOC & QLP) FOR TOI-6621 (TIC 374908396)", flush=True)
    print("=" * 90, flush=True)

    p_all = json.loads((SUB_DIR / "joint_mcmc_submission_params.json").read_text())
    p6 = p_all["374908396"]
    P0 = p6["period_d"]["med"]
    P_err = p6["period_d"]["err"]
    T0 = p6["t0_btjd"]["med"]
    dur_d = p6["duration_hr"]["med"] / 24.0
    sib = [(4.2807848, 3118.609287, 2.07)]

    # Also load SPOC 2-min (S87-S97) with masked detrending to verify combined 7-yr signal!
    spoc_idx = load_spoc_index({374908396})
    spoc_t, spoc_f = [], []
    for sec, fname in spoc_idx[374908396]:
        with fs.open(s3_path(sec, 374908396, fname), "rb") as f:
            with fits.open(f) as hdul:
                d = hdul[1].data
                t, q, pdc, bkg = np.asarray(d["TIME"], float), np.asarray(d["QUALITY"], int), np.asarray(d["PDCSAP_FLUX"], float), np.asarray(d["SAP_BKG"], float)
        good = np.isfinite(t) & np.isfinite(pdc) & (q == 0)
        good &= ~_mask_sap_bkg_spikes(t, bkg, good)
        tg, pg = t[good], pdc[good]
        km = mask_ephems(tg, sib)
        tm, pm = tg[km], pg[km]
        dt0 = ((tm - T0 + 0.5 * P0) % P0) - 0.5 * P0
        fl = flatten(tm, pm / np.nanmedian(pm), window_length=0.50, method="biweight", break_tolerance=0.2, mask=np.abs(dt0) <= 0.70 * dur_d)
        ok = np.isfinite(fl)
        spoc_t.append(tm[ok]); spoc_f.append(fl[ok])
    T_spoc, F_spoc = np.concatenate(spoc_t), np.concatenate(spoc_f)

    results_out = {}
    for pipe in ["tess-spoc", "qlp"]:
        files = find_hlsp_files_s3(fs, pipe, 374908396)
        secs = [s for s, _ in files]
        print(f"\n[{pipe.upper()}] Found {len(files)} total sectors: {secs}", flush=True)
        early = [(s, p) for s, p in files if s < 85]
        print(f"  Early cycles (S < 85): {len(early)} sectors -> {[s for s, _ in early]}", flush=True)
        if not early:
            continue

        all_t, all_f, all_s, all_cad = [], [], [], []
        for sec, s3p in early:
            try:
                with fs.open(s3p, "rb") as f:
                    with fits.open(f) as hdul:
                        d = hdul[1].data
                        cols = [c.name.upper() for c in hdul[1].columns]
                        t = np.asarray(d["TIME"], float)
                        q = np.asarray(d["QUALITY"], int) if "QUALITY" in cols else np.zeros(len(t), dtype=int)
                        if pipe == "qlp":
                            # Prefer KSPSAP_FLUX or SAP_FLUX
                            flux_col = "KSPSAP_FLUX" if "KSPSAP_FLUX" in cols else "SAP_FLUX"
                            flx = np.asarray(d[flux_col], float)
                            good = np.isfinite(t) & np.isfinite(flx) & (flx > 0) & ((q & 4095) == 0)
                        else:
                            flx = np.asarray(d["PDCSAP_FLUX"], float)
                            good = np.isfinite(t) & np.isfinite(flx) & (flx > 0) & (q == 0)
                        if np.sum(good) < 40:
                            continue
                        t, flx = t[good], flx[good]
                        cad_min = float(np.nanmedian(np.diff(t)) * 1440.0)
                        km = mask_ephems(t, sib)
                        t, flx = t[km], flx[km]
                        fl = flatten(t, flx / np.nanmedian(flx), window_length=0.60, method="biweight", break_tolerance=0.2)
                        ok = np.isfinite(fl) & (np.abs(fl - 1.0) < 0.03)
                        if np.sum(ok) < 30:
                            continue
                        all_t.append(t[ok]); all_f.append(fl[ok])
                        all_s.append(np.full(np.sum(ok), sec))
                        all_cad.append(np.full(np.sum(ok), cad_min))
            except Exception as e:
                print(f"  S{sec} error: {e}", flush=True)

        if not all_t:
            continue
        T_e = np.concatenate(all_t)
        F_e = np.concatenate(all_f)
        S_e = np.concatenate(all_s)
        C_e = np.concatenate(all_cad)
        u_secs = sorted(set(S_e))
        print(f"  Loaded {len(u_secs)} early sectors ({min(u_secs)}..{max(u_secs)}), N={len(T_e)} pts, BTJD {T_e.min():.1f}..{T_e.max():.1f}", flush=True)

        # Fine period scan within ±12 sigma of SPOC P0 (step 1e-6 d to resolve 7-yr baseline!)
        p_grid = np.arange(P0 - 12 * P_err, P0 + 12 * P_err, 1.5e-6)
        # Vectorized fast scan using chunked bin or loop
        snrs = np.empty(len(p_grid))
        deps = np.empty(len(p_grid))
        errs = np.empty(len(p_grid))
        for i, p_try in enumerate(p_grid):
            dt = ((T_e - T0 + 0.5 * p_try) % p_try) - 0.5 * p_try
            in_m = np.abs(dt) <= 0.45 * dur_d
            oot_m = np.abs(dt) > 1.2 * dur_d
            n_in = np.sum(in_m)
            if n_in < 20:
                snrs[i] = -99.0; deps[i] = 0.0; errs[i] = 1e6
                continue
            dep = (np.nanmean(F_e[oot_m]) - np.nanmean(F_e[in_m])) * 1e6
            err = (np.nanstd(F_e[oot_m]) * 1e6) / np.sqrt(n_in)
            deps[i] = dep; errs[i] = err; snrs[i] = dep / err

        ib = int(np.argmax(snrs))
        best_p, best_snr, best_dep, best_err = float(p_grid[ib]), float(snrs[ib]), float(deps[ib]), float(errs[ib])
        print(f"  >>> [{pipe.upper()} EARLY SCAN] Best P = {best_p:.7f} d (ΔP = {(best_p-P0)/P_err:+.2f}σ from SPOC) | Depth = {best_dep:.0f} ± {best_err:.0f} ppm | SNR = {best_snr:.2f}σ!", flush=True)

        # Check Cycle-by-Cycle recovery at best_p (INCLUDING SPOC Cycle 7!)
        cyc_summary = {}
        for cyc_name, s_lo, s_hi in [("Cycle 1 (S1-13)", 1, 13), ("Cycle 3 (S27-39)", 27, 39), ("Cycle 5 (S61-69)", 61, 69)]:
            m_c = (S_e >= s_lo) & (S_e <= s_hi)
            if np.sum(m_c) < 30:
                continue
            dt = ((T_e[m_c] - T0 + 0.5 * best_p) % best_p) - 0.5 * best_p
            in_m = np.abs(dt) <= 0.45 * dur_d
            oot_m = np.abs(dt) > 1.2 * dur_d
            dep = (np.nanmean(F_e[m_c][oot_m]) - np.nanmean(F_e[m_c][in_m])) * 1e6
            err = (np.nanstd(F_e[m_c][oot_m]) * 1e6) / np.sqrt(max(1, np.sum(in_m)))
            print(f"      {cyc_name:18s} ({len(set(S_e[m_c])):2d} sec, med cad={np.median(C_e[m_c]):4.1f}m): Depth = {dep:+7.0f} ± {err:4.0f} ppm ({dep/err:+5.2f}σ)", flush=True)
            cyc_summary[cyc_name] = {"n_sec": len(set(S_e[m_c])), "dep": round(dep, 1), "err": round(err, 1), "snr": round(dep / err, 2)}

        # Also check SPOC Cycle 7 at best_p!
        dt_sp = ((T_spoc - T0 + 0.5 * best_p) % best_p) - 0.5 * best_p
        in_sp = np.abs(dt_sp) <= 0.45 * dur_d
        oo_sp = np.abs(dt_sp) > 1.2 * dur_d
        dep_sp = (np.nanmean(F_spoc[oo_sp]) - np.nanmean(F_spoc[in_sp])) * 1e6
        err_sp = (np.nanstd(F_spoc[oo_sp]) * 1e6) / np.sqrt(np.sum(in_sp))
        print(f"      {'Cycle 7 SPOC 2m':18s} ( 6 sec, cad= 2.0m): Depth = {dep_sp:+7.0f} ± {err_sp:4.0f} ppm ({dep_sp/err_sp:+5.2f}σ)", flush=True)

        # Save early FFI arrays if cleanly detected (>5 sigma!)
        results_out[pipe] = {
            "all_secs": secs, "early_secs": u_secs, "best_p": best_p, "best_snr": round(best_snr, 2),
            "best_dep": round(best_dep, 1), "best_err": round(best_err, 1), "cycles": cyc_summary,
        }
        if best_snr >= 5.0:
            val_dir = target_dir(374908396) / "validation"
            val_dir.mkdir(parents=True, exist_ok=True)
            np.savez(val_dir / f"toi6621_early_{pipe}.npz", time=T_e, flux=F_e, sec=S_e, cad_min=C_e)
            print(f"      Saved {val_dir / f'toi6621_early_{pipe}.npz'}!", flush=True)

    return results_out


def check_toi4296_s105(fs):
    print("\n" + "=" * 90, flush=True)
    print("2. TOI-4296 (TIC 72668830) — S105 SPIKE, LEAVE-S105-OUT, & FFI CHECK", flush=True)
    print("=" * 90, flush=True)
    for pipe in ["tess-spoc", "qlp"]:
        files = find_hlsp_files_s3(fs, pipe, 72668830)
        print(f"  TOI-4296 [{pipe.upper()}]: {len(files)} sectors -> {[s for s, _ in files]}", flush=True)

    p_all = json.loads((SUB_DIR / "joint_mcmc_submission_params.json").read_text())
    p4 = p_all["72668830"]
    P, T0, dur_d = p4["period_d"]["med"], p4["t0_btjd"]["med"], p4["duration_hr"]["med"] / 24.0
    sib = [(5.0959342, 3983.116943, 2.47), (12.4911003, 3967.091646, 2.87)]
    spoc_idx = load_spoc_index({72668830})

    sec_data = {}
    for sec, fname in spoc_idx[72668830]:
        with fs.open(s3_path(sec, 72668830, fname), "rb") as f:
            with fits.open(f) as hdul:
                d = hdul[1].data
                hdr = hdul[1].header
                t, q, pdc, bkg = np.asarray(d["TIME"], float), np.asarray(d["QUALITY"], int), np.asarray(d["PDCSAP_FLUX"], float), np.asarray(d["SAP_BKG"], float)
                crowdsap, flfrcsap = hdr.get("CROWDSAP", np.nan), hdr.get("FLFRCSAP", np.nan)
        good = np.isfinite(t) & np.isfinite(pdc) & (q == 0)
        good &= ~_mask_sap_bkg_spikes(t, bkg, good)
        tg, pg = t[good], pdc[good]
        km = mask_ephems(tg, sib)
        tm, pm = tg[km], pg[km]
        dt0 = ((tm - T0 + 0.5 * P) % P) - 0.5 * P
        in_cand = np.abs(dt0) <= 0.70 * dur_d
        fl = flatten(tm, pm / np.nanmedian(pm), window_length=0.50, method="biweight", break_tolerance=0.2, mask=in_cand)
        ok = np.isfinite(fl)
        tm, fl = tm[ok], fl[ok]
        dt = ((tm - T0 + 0.5 * P) % P) - 0.5 * P
        in_m = np.abs(dt) <= 0.45 * dur_d
        oot_m = np.abs(dt) > 1.2 * dur_d
        dep = (np.nanmean(fl[oot_m]) - np.nanmean(fl[in_m])) * 1e6
        err = (np.nanstd(fl[oot_m]) * 1e6) / np.sqrt(np.sum(in_m))
        oot_off = (np.nanmean(fl[oot_m]) - 1.0) * 1e6
        sec_data[sec] = (tm, fl, in_m, oot_m)
        print(f"  S{sec:3d} (CROWDSAP={crowdsap:.3f}, FLFRCSAP={flfrcsap:.3f}): masked-detrend box = {dep:+6.1f} ± {err:4.1f} ppm ({dep/err:+5.2f}σ) | OOT_off = {oot_off:+.1f} ppm", flush=True)

        if sec == 105:
            ep = np.round((tm - T0) / P).astype(int)
            print("    Individual S105 transits:", flush=True)
            for k in sorted(set(ep)):
                mk = (ep == k) & in_m
                mo = (ep == k) & (np.abs(dt) > 1.2 * dur_d) & (np.abs(dt) < 3.5 * dur_d)
                if np.sum(mk) >= 10 and np.sum(mo) >= 10:
                    dk = (np.nanmean(fl[mo]) - np.nanmean(fl[mk])) * 1e6
                    tc_k = T0 + k * P
                    d_sib = min(abs(((tc_k - s[1] + 0.5 * s[0]) % s[0]) - 0.5 * s[0]) * 24.0 for s in sib)
                    print(f"      k={k:4d} (BTJD {tc_k:.3f}, N_in={np.sum(mk):2d}): depth = {dk:+7.0f} ppm | nearest .02/.03 = {d_sib:5.1f} hr", flush=True)

    s105_res = {}
    for label, excl in [("ALL_7_SECTORS", set()), ("LEAVE_S105_OUT_6_SECTORS", {105})]:
        fl_all = np.concatenate([sec_data[s][1] for s in sec_data if s not in excl])
        in_all = np.concatenate([sec_data[s][2] for s in sec_data if s not in excl])
        oo_all = np.concatenate([sec_data[s][3] for s in sec_data if s not in excl])
        dep = (np.nanmean(fl_all[oo_all]) - np.nanmean(fl_all[in_all])) * 1e6
        err = (np.nanstd(fl_all[oo_all]) * 1e6) / np.sqrt(np.sum(in_all))
        oot_off = (np.nanmean(fl_all[oo_all]) - 1.0) * 1e6
        print(f"  >>> {label:26s}: box = {dep:.1f} ± {err:.1f} ppm ({dep/err:.2f}σ) | OOT_off = {oot_off:+.1f} ppm", flush=True)
        s105_res[label] = {"dep": round(dep, 1), "err": round(err, 1), "snr": round(dep / err, 2), "oot_off": round(oot_off, 1)}
    return s105_res


if __name__ == "__main__":
    fs = s3fs.S3FileSystem(anon=True)
    r6 = check_toi6621_ffi(fs)
    r4 = check_toi4296_s105(fs)
    (SUB_DIR / "ffi_and_s105_diagnostics.json").write_text(json.dumps({"toi6621_ffi": r6, "toi4296_s105": r4}, indent=2))
    print("\nSAVED ffi_and_s105_diagnostics.json!", flush=True)
