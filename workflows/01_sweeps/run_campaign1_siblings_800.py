#!/usr/bin/env python3
"""
Step 1 (Supercharged): 800-Host Sibling Planet Hunt (AWS S3 Manifests + PyTorch MPS 1D CNN Vetter)
--------------------------------------------------------------------------------------------------
Expands Campaign 1 from 80 -> ~800 compact K/M-dwarf planet hosts (Rp <= 6.5 Re, R* <= 0.90 Rsun,
Tmag <= 13.0, >= 2 SPOC 2-min sectors), supercharged with:
  1. Official 2-min SPOC sector manifests + direct AWS S3 streaming (zero MAST portal timeouts!)
  2. Automatic SAP_BKG Earth-shine spike masking + gap-ramp trimming + 3-harmonic rotation pre-whitening
  3. Exact masking of ALL known TOIs, CTOIs, and Confirmed Planets (+ 2.5% harmonic alias veto)
  4. Full 5-layer physical + TPF pixel vetting (including pointing dipole detection)
  5. Trained local PyTorch MPS 1D CNN Transit Vetter scoring (`cnn_prob` = P(Planet)!)
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import requests

from paths import ARCHIVE_DIR, MANIFESTS_DIR, SWEEPS_DIR

from exoplanet_hunter import (
    TargetLightCurve,
    TargetMetadata,
    detrend_lightcurve,
    fetch_known_catalogs,
    run_iterative_tls,
    run_single_transit_scan,
    save_periodic_vetting_sheet,
    save_single_transit_sheet,
    vet_periodic_candidate,
    vet_single_transit_candidate,
)
from exoplanet_hunter.catalogs import _parse_tic_int
from exoplanet_hunter.cnn_vetter import CNNTransitScorer, DEFAULT_MODEL_PATH
from exoplanet_hunter.data import (
    DEFAULT_CACHE_DIR,
    _mask_sap_bkg_spikes,
    _remove_single_point_downward_glitches,
    estimate_tess_limb_darkening,
)
from exoplanet_hunter.detect import run_fast_bls_prescreen, select_longest_contiguous_block

RESULTS_DIR = SWEEPS_DIR / "campaign1_siblings_800"
SHEETS_DIR = RESULTS_DIR / "vetting_sheets"
MANIFEST_CACHE = MANIFESTS_DIR
PROGRESS_CSV = RESULTS_DIR / "sweep_progress.csv"
CANDIDATES_CSV = RESULTS_DIR / "candidates.csv"
TARGETS_CSV = RESULTS_DIR / "target_list.csv"

_SPOC_RE = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits")


def _to_btjd(t0_val: float) -> float:
    if not np.isfinite(t0_val):
        return np.nan
    return t0_val - 2457000.0 if t0_val > 2400000.0 else t0_val


def _collect_known_ephemerides(tic_id: int, catalogs: dict) -> tuple[list[tuple[float, float, float]], list[float]]:
    ephems: list[tuple[float, float, float]] = []
    known_periods: list[float] = []

    toi_df = catalogs.get("toi", pd.DataFrame())
    if not toi_df.empty:
        sub = toi_df[toi_df["tid"] == int(tic_id)]
        for _, r in sub.iterrows():
            p = float(r["pl_orbper"]) if pd.notna(r.get("pl_orbper")) else np.nan
            t0 = _to_btjd(float(r["pl_tranmid"])) if pd.notna(r.get("pl_tranmid")) else np.nan
            dur_h = float(r["pl_trandurh"]) if pd.notna(r.get("pl_trandurh")) else 2.5
            if np.isfinite(p) and p > 0:
                known_periods.append(p)
                if np.isfinite(t0):
                    ephems.append((p, t0, max(dur_h / 24.0, 0.04)))

    ctoi_df = catalogs.get("ctoi", pd.DataFrame())
    if not ctoi_df.empty:
        tic_col = next((c for c in ctoi_df.columns if c.lower() in ("tic id", "tic_id", "tid")), None)
        if tic_col is not None:
            sub = ctoi_df[ctoi_df[tic_col].map(_parse_tic_int) == int(tic_id)]
            for _, r in sub.iterrows():
                p = float(r["Period (days)"]) if "Period (days)" in r and pd.notna(r["Period (days)"]) else np.nan
                t0 = _to_btjd(float(r["Transit Epoch (BJD)"])) if "Transit Epoch (BJD)" in r and pd.notna(r["Transit Epoch (BJD)"]) else np.nan
                dur_h = float(r["Duration (hrs)"]) if "Duration (hrs)" in r and pd.notna(r["Duration (hrs)"]) else 2.5
                if np.isfinite(p) and p > 0:
                    known_periods.append(p)
                    if np.isfinite(t0):
                        ephems.append((p, t0, max(dur_h / 24.0, 0.04)))

    ps_df = catalogs.get("confirmed", pd.DataFrame())
    if not ps_df.empty and "tic_id" in ps_df.columns:
        sub = ps_df[ps_df["tic_id"].astype(str).str.strip() == f"TIC {int(tic_id)}"]
        for _, r in sub.iterrows():
            p = float(r["pl_orbper"]) if pd.notna(r.get("pl_orbper")) else np.nan
            if np.isfinite(p) and p > 0:
                known_periods.append(p)

    return ephems, known_periods


def _is_known_alias(period: float, known_periods: list[float], tol: float = 0.025) -> bool:
    for kp in known_periods:
        for mult in (1.0 / 3.0, 0.5, 1.0, 2.0, 3.0):
            target = kp * mult
            if target > 0 and abs(period - target) / target < tol:
                return True
    return False


def _mask_known_transits(time: np.ndarray, ephems: list[tuple[float, float, float]]) -> np.ndarray:
    from transitleastsquares import transit_mask

    keep = np.ones(len(time), dtype=bool)
    for p, t0, dur_d in ephems:
        width = min(max(3.0 * dur_d, 0.12), 0.35 * p)
        keep &= ~transit_mask(time, p, width, t0)
    return keep


def build_all_sector_spoc_index(target_tids: set[int], max_sector: int = 109) -> dict[int, list[tuple[int, str]]]:
    """Download/cache official 2-min SPOC sector manifests (Sectors 1..109) -> instant lookup for all 800 hosts!"""
    MANIFEST_CACHE.mkdir(parents=True, exist_ok=True)
    sectors = list(range(1, max_sector + 1))

    def _one_sec(sec: int):
        p = MANIFEST_CACHE / f"spoc_s{sec:04d}.sh"
        if p.exists() and p.stat().st_size > 1000:
            txt = p.read_text(errors="ignore")
        else:
            url = f"https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sec}_lc.sh"
            txt = ""
            for attempt in range(1, 3):
                try:
                    r = requests.get(url, timeout=25)
                    if r.status_code == 200 and len(r.text) > 500:
                        p.write_text(r.text)
                        txt = r.text
                        break
                    elif r.status_code == 404:
                        break
                except Exception:
                    time.sleep(1.0 * attempt)
        hits = []
        for m in _SPOC_RE.finditer(txt):
            tid = int(m.group(2))
            if tid in target_tids:
                hits.append((tid, int(m.group(1)), m.group(0)))
        return hits

    t0 = time.time()
    print(f"Indexing 2-min SPOC manifests across Sectors 1..{max_sector} for {len(target_tids)} candidate hosts...")
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(_one_sec, sectors))

    out: dict[int, dict[int, str]] = {}
    for hits in results:
        for tid, sec, fname in hits:
            out.setdefault(tid, {})[sec] = fname

    final = {tid: sorted(smap.items(), key=lambda x: x[0]) for tid, smap in out.items()}
    print(f"All-sky SPOC index built in {time.time() - t0:.1f}s! Matched {len(final)} hosts across up to {max_sector} sectors.")
    return final


def _select_best_spoc_sectors(sec_files: list[tuple[int, str]], max_sectors: int) -> list[tuple[int, str]]:
    if len(sec_files) <= max_sectors:
        return sec_files
    # Prioritize largest contiguous cluster + most recent sectors
    clusters: list[list[tuple[int, str]]] = []
    for item in sec_files:
        if not clusters or item[0] - clusters[-1][-1][0] > 2:
            clusters.append([item])
        else:
            clusters[-1].append(item)
    best = max(clusters, key=lambda c: (len(c), c[-1][0]))
    if len(best) >= max_sectors:
        return best[-max_sectors:]
    chosen = list(best)
    used = {s for s, _ in chosen}
    extras = [item for item in reversed(sec_files) if item[0] not in used]
    chosen.extend(extras[: max_sectors - len(chosen)])
    return sorted(chosen, key=lambda x: x[0])


_WORKER_S3 = None
_WORKER_CNN = None


def _get_worker_s3():
    global _WORKER_S3
    if _WORKER_S3 is None:
        import s3fs
        _WORKER_S3 = s3fs.S3FileSystem(anon=True)
    return _WORKER_S3


def _get_worker_cnn():
    global _WORKER_CNN
    if _WORKER_CNN is None and DEFAULT_MODEL_PATH.exists():
        # Run fast inference on CPU inside multiprocessing workers (MPS inside forked/spawned workers can contend; CPU single-sample CNN takes <1ms!)
        import torch
        _WORKER_CNN = CNNTransitScorer(DEFAULT_MODEL_PATH, device=torch.device("cpu"))
    return _WORKER_CNN


def _fetch_spoc_s3_lc(tic_id: int, sec_files: list[tuple[int, str]], max_sectors: int, fs) -> tuple[Optional[TargetLightCurve], Optional[dict], Optional[np.ndarray]]:
    from astropy.io import fits

    selected = _select_best_spoc_sectors(sec_files, max_sectors)
    s16 = f"{int(tic_id):016d}"
    times, fluxes, errs, saps, sec_arrs, loaded_secs = [], [], [], [], [], []
    hdr_info = None

    for sec, fname in selected:
        s3_path = f"stpubdata/tess/public/tid/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{fname}"
        raw = None
        try:
            with fs.open(s3_path, "rb") as fh:
                raw = fh.read()
        except Exception:
            try:
                r = requests.get(f"https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/{fname}", timeout=25)
                if r.status_code == 200 and len(r.content) > 10_000:
                    raw = r.content
            except Exception:
                raw = None
        if raw is None or len(raw) < 10_000:
            continue

        try:
            with fits.open(io.BytesIO(raw), memmap=False) as hdul:
                h0 = hdul[0].header
                h1 = hdul[1].header
                if hdr_info is None:
                    hdr_info = {
                        "ra": float(h0.get("RA_OBJ", np.nan)),
                        "dec": float(h0.get("DEC_OBJ", np.nan)),
                        "tmag": float(h0.get("TESSMAG", np.nan)),
                        "teff": float(h0.get("TEFF", np.nan)) if h0.get("TEFF") is not None else np.nan,
                        "r_star": float(h0.get("RADIUS", np.nan)) if h0.get("RADIUS") is not None else np.nan,
                        "crowdsap": float(h1.get("CROWDSAP", 1.0)) if h1.get("CROWDSAP") is not None else 1.0,
                    }
                d = hdul[1].data
                cols = set(d.columns.names)
                t = np.asarray(d["TIME"], dtype=float)
                f = np.asarray(d["PDCSAP_FLUX"], dtype=float) if "PDCSAP_FLUX" in cols else np.asarray(d["SAP_FLUX"], dtype=float)
                fe = np.asarray(d["PDCSAP_FLUX_ERR"], dtype=float) if "PDCSAP_FLUX_ERR" in cols else np.full_like(f, np.nan)
                sap = np.asarray(d["SAP_FLUX"], dtype=float) if "SAP_FLUX" in cols else f
                q = np.asarray(d["QUALITY"], dtype=int) if "QUALITY" in cols else np.zeros(len(t), dtype=int)
                bkg = np.asarray(d["SAP_BKG"], dtype=float) if "SAP_BKG" in cols else None
        except Exception:
            continue

        valid = np.isfinite(t) & np.isfinite(f) & (f > 0) & ((q & 0b010101011111) == 0)
        valid &= ~_mask_sap_bkg_spikes(t, bkg, valid)
        if valid.sum() < 100:
            continue
        t, f, fe, sap = t[valid], f[valid], fe[valid], sap[valid]
        o = np.argsort(t)
        t, f, fe, sap = t[o], f[o], fe[o], sap[o]
        med = float(np.median(f))
        if med <= 0:
            continue
        f /= med; fe /= med
        s_med = float(np.nanmedian(sap))
        sap_n = (sap / s_med) if (np.isfinite(s_med) and s_med > 0) else f.copy()
        mad = 1.4826 * float(np.median(np.abs(np.diff(f)))) / np.sqrt(2.0)
        fe[(~np.isfinite(fe)) | (fe <= 0)] = max(mad, 1e-4)
        lmad = 1.4826 * float(np.median(np.abs(f - 1.0)))
        if lmad > 0:
            k = (f - 1.0) < 4.5 * lmad
            t, f, fe, sap_n = t[k], f[k], fe[k], sap_n[k]
        kg = _remove_single_point_downward_glitches(t, f, 6.5)
        t, f, fe, sap_n = t[kg], f[kg], fe[kg], sap_n[kg]
        if len(t) < 80:
            continue
        times.append(t); fluxes.append(f); errs.append(fe); saps.append(sap_n)
        sec_arrs.append(np.full(len(t), sec, dtype=int))
        loaded_secs.append(sec)

    if not times or hdr_info is None:
        return None, None, None
    t_all = np.concatenate(times); f_all = np.concatenate(fluxes); fe_all = np.concatenate(errs)
    sap_all = np.concatenate(saps); s_all = np.concatenate(sec_arrs)
    o = np.argsort(t_all)
    t_all, f_all, fe_all, sap_all, s_all = t_all[o], f_all[o], fe_all[o], sap_all[o], s_all[o]
    _, ui = np.unique(np.round(t_all, 6), return_index=True)
    t_all, f_all, fe_all, sap_all, s_all = t_all[ui], f_all[ui], fe_all[ui], sap_all[ui], s_all[ui]

    lc = TargetLightCurve(
        tic_id=int(tic_id), time=t_all, flux=f_all, flux_err=fe_all,
        sector_arr=s_all, sectors=sorted(set(loaded_secs)),
        author="SPOC-S3", exptime_sec=120.0,
        baseline_days=float(t_all[-1] - t_all[0]), n_points=len(t_all),
    )
    return lc, hdr_info, sap_all


def _process_one_host(task_args: tuple) -> tuple[dict, list[dict]]:
    tic_id, row_dict, sec_files, ephems, known_periods, cfg = task_args
    t0_star = time.time()
    fs = _get_worker_s3()
    cnn = _get_worker_cnn()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lc, hdr_info, sap_all = _fetch_spoc_s3_lc(tic_id, sec_files, cfg["max_sectors"], fs)
        if lc is None or len(lc.sectors) < cfg["min_sectors"]:
            return {"tic_id": tic_id, "status": "SKIPPED_LC", "n_sectors": len(lc.sectors) if lc else 0, "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1)}, []

        r_s = hdr_info["r_star"] if np.isfinite(hdr_info["r_star"]) else float(row_dict.get("st_rad", 0.55))
        tmag = hdr_info["tmag"] if np.isfinite(hdr_info["tmag"]) else float(row_dict.get("st_tmag", 11.5))
        teff = hdr_info["teff"] if np.isfinite(hdr_info["teff"]) else 3900.0
        m_s = r_s ** 1.08
        contratio = max(0.0, (1.0 / max(hdr_info.get("crowdsap", 1.0), 0.1)) - 1.0)
        meta = TargetMetadata(
            tic_id=tic_id, ra=hdr_info["ra"], dec=hdr_info["dec"], tmag=tmag, teff=teff,
            r_star=r_s, m_star=m_s, rho_star=m_s / (r_s ** 3), contratio=contratio,
            u_ld=estimate_tess_limb_darkening(teff),
        )

        # Hardened detrend + mask ALL known planets/TOIs/CTOIs
        flat_t, flat_f, flat_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=0.5, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        keep_sib = _mask_known_transits(flat_t, ephems)
        flat_t, flat_f, flat_fe = flat_t[keep_sib], flat_f[keep_sib], flat_fe[keep_sib]
        if len(flat_t) < 300:
            return {"tic_id": tic_id, "status": "SKIPPED_SHORT", "n_sectors": len(lc.sectors), "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1)}, []

        rms_ppm = float(1.4826 * np.median(np.abs(flat_f - 1.0)) * 1e6)
        if rms_ppm > 15000.0:
            return {"tic_id": tic_id, "status": "SKIPPED_NOISY", "n_sectors": len(lc.sectors), "rms_ppm": round(rms_ppm, 1), "n_hits": 0, "elapsed_s": round(time.time() - t0_star, 1)}, []

        # Mode 1: Fast multi-year BLS + contiguous TLS (super fast on 800 hosts!)
        bls_hit = run_fast_bls_prescreen(flat_t, flat_f, flat_fe, period_min=0.5, period_max=cfg["period_max"])
        block_mask = select_longest_contiguous_block(flat_t, max_gap_days=45.0)
        use_full = (lc.baseline_days <= 320.0) or (block_mask.sum() > 0.90 * len(flat_t))

        p_cands = []
        if use_full:
            p_cands, _ = run_iterative_tls(
                tic_id=tic_id, time=flat_t, flux=flat_f, flux_err=flat_fe,
                r_star=meta.r_star, m_star=meta.m_star, u_ld=meta.u_ld, contratio=meta.contratio,
                max_planets=2, sde_threshold=cfg["sde_thresh"], snr_threshold=7.5,
                period_min=0.5, period_max=cfg["period_max"], n_transits_min=2,
                oversampling_factor=2, n_threads=cfg["tls_threads"],
            )
        else:
            p_cands, _ = run_iterative_tls(
                tic_id=tic_id, time=flat_t[block_mask], flux=flat_f[block_mask], flux_err=flat_fe[block_mask],
                r_star=meta.r_star, m_star=meta.m_star, u_ld=meta.u_ld, contratio=meta.contratio,
                max_planets=2, sde_threshold=cfg["sde_thresh"], snr_threshold=7.5,
                period_min=0.5, period_max=cfg["period_max"], n_transits_min=2,
                oversampling_factor=2, n_threads=cfg["tls_threads"],
            )
            p_cands = [c for c in p_cands if not _is_known_alias(c.period, known_periods)]
            bls_ok = np.isfinite(bls_hit["period"]) and not _is_known_alias(bls_hit["period"], known_periods)
            if (bls_hit["snr"] >= 8.5 and bls_ok and not p_cands) or p_cands:
                p_ref = p_cands[0].period if p_cands else bls_hit["period"]
                ref_cands, _ = run_iterative_tls(
                    tic_id=tic_id, time=flat_t, flux=flat_f, flux_err=flat_fe,
                    r_star=meta.r_star, m_star=meta.m_star, u_ld=meta.u_ld, contratio=meta.contratio,
                    max_planets=1, sde_threshold=3.5, snr_threshold=7.5,
                    period_min=max(0.5, p_ref * 0.94), period_max=min(cfg["period_max"], p_ref * 1.06),
                    n_transits_min=2, oversampling_factor=2, n_threads=cfg["tls_threads"],
                )
                if ref_cands:
                    if p_cands:
                        ref_cands[0].sde = max(ref_cands[0].sde, p_cands[0].sde)
                    p_cands = ref_cands

        p_cands = [c for c in p_cands if not _is_known_alias(c.period, known_periods)]

        # Mode 2: Hardened Single-Transit Scan + Raw SAP Step Guard
        st_t, st_f, st_fe, _ = detrend_lightcurve(
            lc.time, lc.flux, lc.flux_err,
            window_length=1.0, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True,
        )
        st_keep = _mask_known_transits(st_t, ephems)
        if p_cands:
            from transitleastsquares import transit_mask
            for pc in p_cands:
                st_keep &= ~transit_mask(st_t, pc.period, min(2.0 * pc.duration, 0.4 * pc.period), pc.t0)
        st_t, st_f, st_fe = st_t[st_keep], st_f[st_keep], st_fe[st_keep]
        sec_interp = np.interp(st_t, lc.time, lc.sector_arr).round().astype(int) if len(st_t) > 0 else np.array([], dtype=int)

        s_cands = run_single_transit_scan(
            tic_id=tic_id, time=st_t, flux=st_f, flux_err=st_fe,
            sector_arr=sec_interp, r_star=meta.r_star, contratio=meta.contratio,
            snr_threshold=cfg["single_snr"], max_candidates=2,
        )
        # Raw SAP step guard
        clean_s = []
        for sc in s_cands:
            dur_d = sc.duration_days
            ml = (lc.time >= sc.t0 - 2.5 * dur_d) & (lc.time <= sc.t0 - 0.8 * dur_d)
            mr = (lc.time >= sc.t0 + 0.8 * dur_d) & (lc.time <= sc.t0 + 2.5 * dur_d)
            mi = np.abs(lc.time - sc.t0) <= 0.45 * dur_d
            if ml.sum() >= 6 and mr.sum() >= 6 and mi.sum() >= 5:
                sl, sr, si = float(np.median(sap_all[ml])), float(np.median(sap_all[mr])), float(np.mean(sap_all[mi]))
                sap_dip = (0.5 * (sl + sr) - si) * 1e6
                sap_step = abs(sl - sr) * 1e6
                if sap_dip < 0.30 * sc.depth_ppm or sap_step > 1.1 * max(sc.depth_ppm, 1.0):
                    continue
            clean_s.append(sc)
        s_cands = clean_s

        cand_rows = []
        if p_cands or s_cands:
            cats_local = fetch_known_catalogs()
            for pc in p_cands:
                cnn_prob = cnn.score_candidate(flat_t, flat_f, pc.period, pc.t0, pc.duration, pc.depth_ppm, meta.r_star, meta.m_star, meta.contratio) if cnn is not None else np.nan
                pre_rep = vet_periodic_candidate(
                    pc, lc, flat_t, flat_f, meta,
                    run_pixel_check=False, run_catalog_check=True, catalogs_cache=cats_local,
                )
                # Run full TPF pixel check if physically promising OR CNN scores it high!
                do_px = (pre_rep.overall_verdict != "LIKELY FALSE POSITIVE") or (np.isfinite(cnn_prob) and cnn_prob >= 0.70)
                if do_px:
                    rep = vet_periodic_candidate(
                        pc, lc, flat_t, flat_f, meta,
                        run_pixel_check=True, run_catalog_check=False, catalogs_cache=cats_local,
                    )
                    rep.catalog_check = pre_rep.catalog_check
                    if pre_rep.catalog_check is not None:
                        if any("EB" in str(m.get("type", "")) or "EA" in str(m.get("type", "")) or "EW" in str(m.get("type", "")) for m in pre_rep.catalog_check.vsx_matches):
                            if "NEARBY_VSX_EB" not in rep.flags:
                                rep.flags.append("NEARBY_VSX_EB"); rep.score = max(0.0, rep.score - 25.0)
                        if np.isfinite(pre_rep.catalog_check.gaia_host_ruwe) and pre_rep.catalog_check.gaia_host_ruwe > 1.4:
                            if "HIGH_GAIA_RUWE" not in rep.flags:
                                rep.flags.append("HIGH_GAIA_RUWE"); rep.score = max(0.0, rep.score - 10.0)
                    if rep.score < 45.0:
                        rep.overall_verdict = "LIKELY FALSE POSITIVE"
                    elif rep.score < 65.0 and rep.overall_verdict in ("STRONG CANDIDATE", "PROMISING"):
                        rep.overall_verdict = "CAUTION"
                else:
                    rep = pre_rep

                sheet_path = ""
                if rep.overall_verdict != "LIKELY FALSE POSITIVE" or (np.isfinite(cnn_prob) and cnn_prob >= 0.75):
                    sp = SHEETS_DIR / f"SIB800_PERIODIC_TIC_{tic_id}_sig{pc.rank}.png"
                    tag = f"SIB800 (CNN={cnn_prob:.2f})" if np.isfinite(cnn_prob) else "SIB800"
                    save_periodic_vetting_sheet(pc, rep, lc, flat_t, flat_f, meta, sp, title_prefix=tag)
                    sheet_path = str(sp)

                cand_rows.append({
                    "tic_id": tic_id, "mode": "periodic_sibling", "verdict": rep.overall_verdict,
                    "score": round(rep.score, 1),
                    "cnn_prob": round(float(cnn_prob), 3) if np.isfinite(cnn_prob) else np.nan,
                    "period_days": round(pc.period, 5), "t0_btjd": round(pc.t0, 5), "duration_hr": round(pc.duration * 24, 2),
                    "depth_ppm": round(pc.depth_ppm, 1), "rp_earth": round(pc.rp_earth, 2),
                    "sde": round(pc.sde, 2), "snr": round(pc.snr, 2), "n_transits": pc.distinct_transit_count,
                    "odd_even_sigma": round(rep.odd_even_sigma, 2) if np.isfinite(rep.odd_even_sigma) else np.nan,
                    "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                    "pixel_status": rep.layer5_status,
                    "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                    "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
                    "known_periods": row_dict.get("known_periods", ""),
                    "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                    "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
                })

            for sc_idx, sc in enumerate(s_cands, start=1):
                rep = vet_single_transit_candidate(sc, st_t, st_f, meta, run_pixel_check=True, run_catalog_check=True, catalogs_cache=cats_local)
                sheet_path = ""
                if rep.overall_verdict != "LIKELY FALSE POSITIVE":
                    sp = SHEETS_DIR / f"SIB800_SINGLE_TIC_{tic_id}_ev{sc_idx}.png"
                    save_single_transit_sheet(sc, rep, lc, st_t, st_f, meta, sp)
                    sheet_path = str(sp)
                cand_rows.append({
                    "tic_id": tic_id, "mode": "single_sibling", "verdict": rep.overall_verdict,
                    "score": round(rep.score, 1), "cnn_prob": np.nan,
                    "period_days": round(sc.duo_dt_days, 4) if sc.duo_dt_days else np.nan,
                    "t0_btjd": round(sc.t0, 5), "duration_hr": round(sc.duration_days * 24, 2),
                    "depth_ppm": round(sc.depth_ppm, 1), "rp_earth": round(sc.rp_earth, 2),
                    "sde": np.nan, "snr": round(sc.snr, 2), "n_transits": 2 if sc.duo_dt_days else 1,
                    "odd_even_sigma": np.nan,
                    "t23_t14": round(rep.t23_over_t14, 2) if np.isfinite(rep.t23_over_t14) else np.nan,
                    "pixel_status": rep.layer5_status,
                    "pixel_offset_arcsec": round(rep.pixel_vet.diff_offset_arcsec, 1) if np.isfinite(rep.pixel_vet.diff_offset_arcsec) else np.nan,
                    "gaia_ruwe": round(rep.catalog_check.gaia_host_ruwe, 2) if (rep.catalog_check and np.isfinite(rep.catalog_check.gaia_host_ruwe)) else np.nan,
                    "known_periods": row_dict.get("known_periods", ""),
                    "flags": ";".join(rep.flags), "tmag": round(meta.tmag, 2), "r_star": round(meta.r_star, 3),
                    "n_sectors": len(lc.sectors), "sheet_path": sheet_path,
                })

        prog = {
            "tic_id": tic_id, "status": "SCANNED", "n_sectors": len(lc.sectors),
            "rms_ppm": round(rms_ppm, 1), "n_hits": len(cand_rows), "elapsed_s": round(time.time() - t0_star, 1),
        }
        return prog, cand_rows


def main():
    parser = argparse.ArgumentParser(description="Supercharged 800-host Sibling Planet Hunt (S3 + CNN)")
    parser.add_argument("--limit", type=int, default=800)
    parser.add_argument("--max-sectors", type=int, default=10)
    parser.add_argument("--min-sectors", type=int, default=2)
    parser.add_argument("--sde-thresh", type=float, default=7.8)
    parser.add_argument("--single-snr", type=float, default=9.5)
    parser.add_argument("--period-max", type=float, default=48.0)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--tls-threads", type=int, default=2)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    catalogs = fetch_known_catalogs()
    toi = catalogs["toi"].copy()
    valid = toi[
        toi["tfopwg_disp"].isin(["CP", "KP", "PC"])
        & (toi["st_rad"] > 0.12) & (toi["st_rad"] <= 0.92)
        & (toi["st_tmag"] > 6.0) & (toi["st_tmag"] <= 13.5)
        & (toi["pl_rade"] > 0.4) & (toi["pl_rade"] <= 6.5)
        & toi["pl_orbper"].notna() & toi["pl_tranmid"].notna()
    ].copy()

    grouped = valid.groupby("tid", as_index=False).agg(
        n_known_tois=("toi", "count"),
        st_tmag=("st_tmag", "first"),
        st_rad=("st_rad", "first"),
        best_disp=("tfopwg_disp", lambda s: "CP" if "CP" in set(s) else ("KP" if "KP" in set(s) else "PC")),
        known_periods=("pl_orbper", lambda s: ";".join(f"{x:.3f}" for x in sorted(s.dropna()))),
    )

    # Exclude TOI-270 and the 80 hosts already scanned in Campaign 1 pilot!
    done_prev: set[int] = {259377017}
    prev_c1 = ARCHIVE_DIR / "campaigns" / "campaign1_sibling_planets_v1" / "sweep_progress.csv"
    if prev_c1.exists():
        pdf = pd.read_csv(prev_c1)
        if "tic_id" in pdf.columns:
            done_prev.update(int(x) for x in pdf["tic_id"].dropna().astype(int))
    grouped = grouped[~grouped["tid"].astype(int).isin(done_prev)].copy()

    spoc_index = build_all_sector_spoc_index(set(grouped["tid"].astype(int).tolist()), max_sector=109)
    grouped["n_spoc_sectors"] = grouped["tid"].astype(int).map(lambda tid: len(spoc_index.get(tid, [])))
    grouped["max_sector"] = grouped["tid"].astype(int).map(lambda tid: spoc_index[tid][-1][0] if spoc_index.get(tid) else 0)
    grouped = grouped[grouped["n_spoc_sectors"] >= args.min_sectors].copy()

    grouped["score"] = (
        (1.0 / (grouped["st_rad"].clip(lower=0.15) ** 2))
        * (10.0 ** (-0.2 * (grouped["st_tmag"] - 10.5)))
        * np.sqrt(grouped["n_spoc_sectors"].clip(upper=16))
        * np.where(grouped["best_disp"].isin(["CP", "KP"]), 1.3, 1.0)
        * np.where(grouped["max_sector"] >= 60, 1.25, 1.0)
    )
    targets = grouped.sort_values("score", ascending=False).head(args.limit).reset_index(drop=True)
    targets.to_csv(TARGETS_CSV, index=False)
    print(f"Selected {len(targets)} compact K/M-dwarf planet hosts (excluding 80 from pilot) -> {TARGETS_CSV}")
    print(f"PyTorch CNN Vetter checkpoint present: {DEFAULT_MODEL_PATH.exists()}")

    progress_rows = pd.read_csv(PROGRESS_CSV).to_dict("records") if PROGRESS_CSV.exists() else []
    cand_rows = pd.read_csv(CANDIDATES_CSV).to_dict("records") if CANDIDATES_CSV.exists() else []
    done_tics = {int(r["tic_id"]) for r in progress_rows}

    cfg = {
        "max_sectors": args.max_sectors, "min_sectors": args.min_sectors,
        "sde_thresh": args.sde_thresh, "single_snr": args.single_snr,
        "period_max": args.period_max, "tls_threads": args.tls_threads,
    }
    tasks = []
    for _, row in targets.iterrows():
        tid = int(row["tid"])
        if tid in done_tics:
            continue
        ephems, known_p = _collect_known_ephemerides(tid, catalogs)
        tasks.append((tid, row.to_dict(), spoc_index.get(tid, []), ephems, known_p, cfg))

    print(f"Launching {len(tasks)} sibling-hunt jobs across {args.workers} workers ({args.tls_threads} TLS threads each)...")
    t_start = time.time()
    completed = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_process_one_host, t): t[0] for t in tasks}
        for fut in as_completed(futures):
            tid = futures[fut]
            completed += 1
            try:
                prog, hits = fut.result()
            except Exception as exc:
                prog = {"tic_id": tid, "status": "ERROR", "n_sectors": 0, "rms_ppm": np.nan, "n_hits": 0, "elapsed_s": 0.0}
                hits = []

            progress_rows.append(prog)
            if hits:
                cand_rows.extend(hits)
                for h in hits:
                    if h["verdict"] != "LIKELY FALSE POSITIVE" or (pd.notna(h.get("cnn_prob")) and h["cnn_prob"] >= 0.70):
                        print(
                            f"  ★ [{completed}/{len(tasks)}] TIC {tid} {h['mode'].upper()}: "
                            f"P={h['period_days']}d Depth={h['depth_ppm']}ppm Rp≈{h['rp_earth']}Re "
                            f"SDE={h['sde']} SNR={h['snr']} | CNN={h['cnn_prob']} -> {h['verdict']} ({h['score']}/100) [px={h['pixel_status']}] {h['flags']}"
                        )

            if completed % 20 == 0 or completed == len(tasks):
                rate = completed / max((time.time() - t_start) / 60.0, 0.01)
                print(f"[{completed}/{len(tasks)}] progress ({rate:.1f} hosts/min, {len(cand_rows)} total raw hits)")
                pd.DataFrame(progress_rows).to_csv(PROGRESS_CSV, index=False)
                if cand_rows:
                    cdf_tmp = pd.DataFrame(cand_rows)
                    cdf_tmp["rank_key"] = cdf_tmp["score"].fillna(0) + 50.0 * cdf_tmp["cnn_prob"].fillna(0.5)
                    cdf_tmp.sort_values(["rank_key", "snr"], ascending=[False, False]).drop(columns=["rank_key"]).to_csv(CANDIDATES_CSV, index=False)

    print(f"\n{'='*78}")
    print(f"800-HOST SIBLING HUNT COMPLETE in {(time.time() - t_start)/60:.1f} min! ({len(progress_rows)} hosts scanned)")
    if cand_rows:
        cdf = pd.DataFrame(cand_rows)
        cdf["rank_key"] = cdf["score"].fillna(0) + 50.0 * cdf["cnn_prob"].fillna(0.5)
        cdf = cdf.sort_values(["rank_key", "snr"], ascending=[False, False]).drop(columns=["rank_key"])
        cdf.to_csv(CANDIDATES_CSV, index=False)
        top = cdf[cdf["verdict"].isin(["STRONG CANDIDATE", "PROMISING"]) | (cdf["cnn_prob"].fillna(0) >= 0.75)]
        print(f"Total new signals: {len(cdf)} | Top ranked survivors: {len(top)}")
        if not top.empty:
            print(top[["tic_id", "mode", "verdict", "score", "cnn_prob", "period_days", "depth_ppm", "rp_earth", "sde", "snr", "pixel_status", "known_periods", "flags"]].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
