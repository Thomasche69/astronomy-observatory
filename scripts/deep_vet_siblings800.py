#!/usr/bin/env python3
"""Forensic deep-vetting of top Step 1 (800-host sibling hunt) candidates.

Checks for every candidate:
  1. Complete local NASA TOI, NASA Confirmed, and ExoFOP CTOI catalog dump + ephemeris offset check.
  2. Live Caltech ExoFOP-TESS JSON API (all TOIs, CTOIs, SPOC TCEs, observing notes).
  3. Gaia DR3 neighbors + host RUWE + AAVSO VSX + SIMBAD via check_target_catalogs().
  4. All-sector S3 2-min SPOC photometry:
       - Per-sector transit depth & SNR consistency (PDCSAP and raw SAP_FLUX!)
       - SAP_BKG sky background ratio during transit vs out-of-transit
       - MOM_CENTR1/2 centroid shift during transit
       - TESS momentum-dump / desat flag (QUALITY bit 32) proximity
  5. Multi-sector 5x5 TPF pixel-by-pixel transit depth & dipole / neighbor-star test!
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS
import s3fs

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from exoplanet_hunter.catalogs import (
    fetch_known_catalogs,
    check_target_catalogs,
    _parse_tic_int,
)
from exoplanet_hunter.data import DEFAULT_CACHE_DIR

OUT_DIR = ROOT / "results" / "campaign1_siblings_800" / "deep_vet"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_CACHE = DEFAULT_CACHE_DIR / "manifests"
_SPOC_RE = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits")

CANDIDATES = [
    # (tic_id, mode, period_days, t0_btjd, dur_hr, label)
    (72668830,  "periodic", 2.00054,   1386.85259, 1.49, "TOI-4296 (P=2.00054d, 1.58 Re)"),
    (306990399, "periodic", 13.37553,  3102.79798, 4.50, "TOI-5034 (P=13.3755d, 3.05 Re)"),
    (374908396, "periodic", 1.98596,   3667.99980, 1.48, "TOI-6621 (P=1.98596d, 2.50 Re)"),
    (192415680, "single",   None,      3619.47871, 2.50, "TOI-6041 (S85 single, 4.30 Re)"),
    (254113311, "duo",      1823.2359, 2037.94398, 1.50, "TOI-1130 (S27+S94 duo, 4.15 Re)"),
    (381714186, "periodic", 7.08811,   2558.05315, 2.79, "TOI-1839 (P=7.0881d, 2.75 Re)"),
    (339961200, "periodic", 14.48455,  1390.10727, 4.20, "TOI-724 (P=14.4846d, 1.41 Re)"),
    (261746870, "single",   None,      2081.02079, 6.00, "TIC 261746870 (S28 single, 4.28 Re)"),
    (105840719, "periodic", 6.26680,   1984.63948, 2.18, "TOI-2123 (P=6.2668d, 2.78 Re)"),
    (347332255, "periodic", 23.25569,  1948.97984, 5.52, "HD 110067 (P=23.2557d, 2.53 Re)"),
]


def load_spoc_index_for_tics(target_tics: set[int]) -> dict[int, list[tuple[int, str]]]:
    idx: dict[int, dict[int, str]] = {t: {} for t in target_tics}
    for p in sorted(MANIFEST_CACHE.glob("*.sh")):
        txt = p.read_text(errors="ignore")
        for m in _SPOC_RE.finditer(txt):
            tid = int(m.group(2))
            if tid in idx:
                idx[tid][int(m.group(1))] = m.group(0)
    return {tid: sorted(smap.items(), key=lambda x: x[0]) for tid, smap in idx.items()}


def fetch_exofop_json(tic_id: int) -> dict | None:
    url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic_id}&json"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8", errors="replace"))
    except Exception as e:
        print(f"  [ExoFOP fetch error: {e}]")
        return None


def s3_lc_path(sec: int, tic_id: int, fname: str) -> str:
    s16 = f"{tic_id:016d}"
    return f"stpubdata/tess/public/tid/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{fname}"


def s3_tpf_path(sec: int, tic_id: int, lc_fname: str) -> str:
    return s3_lc_path(sec, tic_id, lc_fname.replace("_lc.fits", "_tp.fits"))


def fold_residuals(time, period, t0, dur_d):
    if period is None:
        dt = time - t0
    else:
        dt = ((time - t0 + 0.5 * period) % period) - 0.5 * period
    in_tr = np.abs(dt) <= 0.45 * dur_d
    oot = (np.abs(dt) >= 1.1 * dur_d) & (np.abs(dt) <= 3.5 * dur_d)
    return dt, in_tr, oot


def inspect_tpf_grid(fs, sec, tic_id, lc_fname, period, t0, dur_d, out_png: Path, title: str):
    path = s3_tpf_path(sec, tic_id, lc_fname)
    try:
        with fs.open(path, "rb") as f:
            with fits.open(f) as hdul:
                dat = hdul[1].data
                hdr = hdul[0].header
                ap = hdul[2].data
                t = np.asarray(dat["TIME"], dtype=float)
                q = np.asarray(dat["QUALITY"], dtype=int)
                flux = np.asarray(dat["FLUX"], dtype=float)
                try:
                    w = WCS(hdul[2].header)
                    tx_a, ty_a = w.world_to_pixel_values(hdr["RA_OBJ"], hdr["DEC_OBJ"])
                    tx, ty = float(np.asarray(tx_a).item()), float(np.asarray(ty_a).item())
                except Exception:
                    ty, tx = float(flux.shape[1]) / 2.0, float(flux.shape[2]) / 2.0
    except Exception as e:
        print(f"    [TPF S{sec} load failed: {e}]")
        return None

    good = np.isfinite(t) & (q == 0)
    t = t[good]
    flux = flux[good]
    dt, in_tr, oot = fold_residuals(t, period, t0, dur_d)
    if np.sum(in_tr) < 3 or np.sum(oot) < 10:
        print(f"    [TPF S{sec}: insufficient in-transit ({np.sum(in_tr)}) or oot ({np.sum(oot)})]")
        return None

    oot_med = np.nanmedian(flux[oot], axis=0)
    it_med = np.nanmedian(flux[in_tr], axis=0)
    diff = oot_med - it_med
    oot_std = np.nanstd(flux[oot], axis=0) / np.sqrt(max(1, np.sum(in_tr)))
    snr_img = np.where(oot_std > 0, diff / oot_std, 0.0)

    cy, cx = int(round(ty)), int(round(tx))
    y0, y1 = max(0, cy - 2), min(diff.shape[0], cy + 3)
    x0, x1 = max(0, cx - 2), min(diff.shape[1], cx + 3)
    box = diff[y0:y1, x0:x1]
    box_snr = snr_img[y0:y1, x0:x1]
    max_pos = float(np.nanmax(box))
    min_neg = float(np.nanmin(box))
    dipole_ratio = abs(min_neg) / max(max_pos, 1e-9)
    max_snr_pos = float(np.nanmax(box_snr))
    min_snr_neg = float(np.nanmin(box_snr))

    # Peak pixel in the ENTIRE 11x11 TPF (catches off-target background EBs too!)
    py, px = np.unravel_index(np.nanargmax(snr_img), snr_img.shape)
    peak_offset_arcsec = float(np.hypot(px - tx, py - ty) * 21.0)
    full_max_snr = float(snr_img[py, px])

    # Peak pixel within 5x5 around target
    by, bx = np.unravel_index(np.nanargmax(box_snr), box_snr.shape)
    b_offset_arcsec = float(np.hypot((x0 + bx) - tx, (y0 + by) - ty) * 21.0)

    ny, nx = y1 - y0, x1 - x0
    fig, axes = plt.subplots(ny, nx, figsize=(11.5, 10), sharex=True)
    fig.patch.set_facecolor("#0f172a")
    for iy in range(ny):
        for ix in range(nx):
            r = y1 - 1 - iy
            c = x0 + ix
            ax = axes[iy, ix]
            ax.set_facecolor("#1e293b")
            pf = flux[:, r, c]
            med = np.nanmedian(pf[oot])
            if np.isfinite(med) and abs(med) > 0:
                rel = pf - med
                mask_w = np.abs(dt) <= 3.0 * dur_d
                edges = np.linspace(-3.0 * dur_d, 3.0 * dur_d, 16)
                bc, bm = [], []
                for k in range(len(edges) - 1):
                    m = mask_w & (dt >= edges[k]) & (dt < edges[k + 1]) & np.isfinite(rel)
                    if np.sum(m) >= 2:
                        bc.append(0.5 * (edges[k] + edges[k + 1]) * 24.0)
                        bm.append(np.nanmedian(rel[m]))
                ax.axhline(0, color="#64748b", lw=0.6, ls="--")
                ax.axvspan(-0.5 * dur_d * 24, 0.5 * dur_d * 24, color="#ef4444", alpha=0.18)
                if bc:
                    col = "#38bdf8" if snr_img[r, c] > 3 else ("#f87171" if snr_img[r, c] < -3 else "#94a3b8")
                    ax.plot(bc, bm, "o-", ms=3, lw=1.2, color=col)
            in_ap = bool(ap[r, c] & 2) if ap is not None else False
            is_tgt = (r == cy and c == cx)
            border_col = "#facc15" if is_tgt else ("#22c55e" if in_ap else "#334155")
            for sp in ax.spines.values():
                sp.set_edgecolor(border_col)
                sp.set_linewidth(2.0 if is_tgt else (1.2 if in_ap else 0.7))
            ax.set_title(
                f"({c},{r}) Δ={diff[r,c]:+.1f} ({snr_img[r,c]:+.1f}σ)",
                fontsize=7.5,
                color="#f8fafc" if abs(snr_img[r, c]) < 3 else ("#4ade80" if snr_img[r, c] > 0 else "#f87171"),
                pad=2,
            )
            ax.tick_params(colors="#94a3b8", labelsize=6.5)

    fig.suptitle(
        f"{title} — Sector {sec} 5x5 TPF Pixel Grid\n"
        f"5x5 Peak={max_snr_pos:+.1f}σ Δ={b_offset_arcsec:.1f}\" | Full-TPF Peak={full_max_snr:+.1f}σ at ({px},{py}) Δ={peak_offset_arcsec:.1f}\" | "
        f"MinNeg={min_snr_neg:+.1f}σ | Dipole |neg|/pos={dipole_ratio:.2f}",
        color="#f8fafc", fontsize=10.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    return {
        "sector": sec,
        "n_in": int(np.sum(in_tr)),
        "max_pos_flux": round(max_pos, 2),
        "min_neg_flux": round(min_neg, 2),
        "dipole_ratio": round(dipole_ratio, 3),
        "max_snr_pos_5x5": round(max_snr_pos, 2),
        "min_snr_neg_5x5": round(min_snr_neg, 2),
        "full_tpf_peak_snr": round(full_max_snr, 2),
        "full_tpf_peak_px": (int(px), int(py)),
        "full_tpf_peak_offset_arcsec": round(peak_offset_arcsec, 1),
        "target_px": (round(float(tx), 2), round(float(ty), 2)),
        "png": str(out_png),
    }


def main():
    catalogs = fetch_known_catalogs()
    toi_df = catalogs["toi"]
    conf_df = catalogs["confirmed"]
    ctoi_df = catalogs["ctoi"]
    tics = {c[0] for c in CANDIDATES}
    spoc_idx = load_spoc_index_for_tics(tics)
    fs = s3fs.S3FileSystem(anon=True)

    summary = {}
    for tic_id, mode, period, t0, dur_hr, label in CANDIDATES:
        print("=" * 95)
        print(f"DEEP VET: TIC {tic_id} — {label} [{mode}]")
        print("=" * 95)
        dur_d = dur_hr / 24.0
        rec = {"tic_id": tic_id, "label": label, "mode": mode, "period": period, "t0": t0, "dur_hr": dur_hr}

        # 1. Local catalogs
        t_rows = toi_df[toi_df["tid"] == tic_id]
        print(f"  [NASA TOI] ({len(t_rows)} rows):")
        for _, r in t_rows.iterrows():
            print(
                f"    TOI {r.get('toi')} | disp={r.get('tfopwg_disp')} | "
                f"P={r.get('pl_orbper')} | T0={r.get('pl_tranmid')} | "
                f"dur={r.get('pl_trandurh')}h | dep={r.get('pl_trandep')}ppm | Rp={r.get('pl_rade')}"
            )
            p_k = r.get("pl_orbper")
            t0_k = r.get("pl_tranmid")
            if pd.notna(p_k) and pd.notna(t0_k) and float(p_k) > 0:
                t0_btjd = float(t0_k) - 2457000.0 if float(t0_k) > 2400000 else float(t0_k)
                n_orb = (t0 - t0_btjd) / float(p_k)
                resid_d = (n_orb - round(n_orb)) * float(p_k)
                print(f"      -> vs our T0={t0:.4f}: N_orb={n_orb:.3f}, offset={resid_d:+.4f} d ({resid_d*24:+.2f} hr)")

        c_rows = conf_df[conf_df["tic_id"].astype(str).str.strip() == f"TIC {tic_id}"]
        if len(c_rows):
            print(f"  [NASA CONFIRMED] ({len(c_rows)} rows):")
            for _, r in c_rows.iterrows():
                print(f"    {r.get('pl_name')} | P={r.get('pl_orbper')} | Rp={r.get('pl_rade')} | fac={r.get('disc_facility')}")

        tic_col = next((c for c in ctoi_df.columns if c.lower() in ("tic id", "tic_id", "tid")), None)
        ct_rows = ctoi_df[ctoi_df[tic_col].map(_parse_tic_int) == tic_id] if tic_col else pd.DataFrame()
        if len(ct_rows):
            print(f"  [EXOFOP CTOI] ({len(ct_rows)} rows):")
            for _, r in ct_rows.iterrows():
                print(f"    CTOI {r.get('CTOI')} | P={r.get('Period (days)')} | T0={r.get('Transit Epoch (BJD)')} | dep={r.get('Depth (ppm)')} | notes={str(r.get('Notes'))[:120]}")

        # 2. Live ExoFOP JSON (gets coordinates, TOIs, CTOIs, SPOC TCEs, SG1 notes!)
        ef = fetch_exofop_json(tic_id)
        ra = np.nan
        dec = np.nan
        if ef:
            coords = ef.get("coordinates", {}) or {}
            try:
                ra = float(coords.get("ra", np.nan))
                dec = float(coords.get("dec", np.nan))
            except Exception:
                pass
            tois_ef = ef.get("tois", []) or []
            ctois_ef = ef.get("ctois", []) or []
            tces_ef = ef.get("tces", []) or []
            notes_ef = ef.get("notes", []) or []
            print(f"  [LIVE EXOFOP] RA={ra:.5f} DEC={dec:.5f} | TOIs={len(tois_ef)}, CTOIs={len(ctois_ef)}, TCEs={len(tces_ef)}, Notes={len(notes_ef)}")
            for x in tois_ef:
                print(f"    EF-TOI: {json.dumps(x)[:220]}")
            for x in ctois_ef:
                print(f"    EF-CTOI: {json.dumps(x)[:220]}")
            for x in tces_ef:
                print(f"    EF-TCE: {json.dumps(x)[:220]}")
            for x in notes_ef[:5]:
                txt = str(x.get("text", "")).replace("\n", " ")[:180]
                print(f"    EF-NOTE [{x.get('date')}] {x.get('user')}: {txt}")
            rec["exofop_tces"] = len(tces_ef)
            rec["exofop_ctois"] = len(ctois_ef)

        # 3. Gaia DR3 + VSX + SIMBAD
        if np.isfinite(ra) and np.isfinite(dec):
            cat_res = check_target_catalogs(tic_id, ra=ra, dec=dec, catalogs=catalogs, query_external=True)
            print(f"  [EXTERNAL] SIMBAD={cat_res.simbad_main_id} ({cat_res.simbad_otype}) | Gaia RUWE={cat_res.gaia_host_ruwe:.2f} | Gaia<42\"={len(cat_res.nearby_gaia_stars)} | VSX<42\"={len(cat_res.vsx_matches)}")
            for nb in cat_res.nearby_gaia_stars[:5]:
                print(f"    Gaia sep={nb.sep_arcsec:.1f}\" dG={nb.delta_mag:+.2f} G={nb.gmag:.2f} max_dep={nb.max_blended_depth_ppm:.0f}ppm RUWE={nb.ruwe}")
            for vm in cat_res.vsx_matches[:5]:
                print(f"    VSX {vm}")

        # 4. All S3 2-min SPOC sectors
        sec_list = spoc_idx.get(tic_id, [])
        print(f"  [ALL S3 2-MIN SECTORS] {len(sec_list)} sectors: {[s for s, _ in sec_list]}")
        per_sec_rows = []
        best_tpf_sec = None
        best_tpf_snr = -1.0
        for sec, fname in sec_list:
            p_s3 = s3_lc_path(sec, tic_id, fname)
            try:
                with fs.open(p_s3, "rb") as f:
                    with fits.open(f) as hdul:
                        d = hdul[1].data
                        t = np.asarray(d["TIME"], dtype=float)
                        pdc = np.asarray(d["PDCSAP_FLUX"], dtype=float)
                        sap = np.asarray(d["SAP_FLUX"], dtype=float)
                        bkg = np.asarray(d["SAP_BKG"], dtype=float)
                        q = np.asarray(d["QUALITY"], dtype=int)
                        c1 = np.asarray(d["MOM_CENTR1"], dtype=float)
                        c2 = np.asarray(d["MOM_CENTR2"], dtype=float)
            except Exception as e:
                print(f"    S{sec}: read error {e}")
                continue

            desat_t = t[np.isfinite(t) & ((q & 32) != 0)]
            good = np.isfinite(t) & np.isfinite(pdc) & (q == 0)
            if np.sum(good) < 50:
                continue
            tg, pdcg, sapg, bkgg, c1g, c2g = t[good], pdc[good], sap[good], bkg[good], c1[good], c2[good]
            pdc_med = np.nanmedian(pdcg)
            sap_med = np.nanmedian(sapg)

            dt, in_tr, oot = fold_residuals(tg, period, t0, dur_d)
            n_in = int(np.sum(in_tr))
            n_oot = int(np.sum(oot))
            if n_in < 3 or n_oot < 10:
                per_sec_rows.append({"sec": sec, "tmin": round(float(tg[0]), 2), "tmax": round(float(tg[-1]), 2), "n_in": n_in})
                continue

            pdc_oot = np.nanmedian(pdcg[oot])
            pdc_it = np.nanmedian(pdcg[in_tr])
            pdc_dep_ppm = (pdc_oot - pdc_it) / pdc_med * 1e6
            pdc_err_ppm = (np.nanstd(pdcg[oot]) / pdc_med * 1e6) / np.sqrt(n_in)
            pdc_snr = pdc_dep_ppm / max(pdc_err_ppm, 1.0)

            sap_oot = np.nanmedian(sapg[oot])
            sap_it = np.nanmedian(sapg[in_tr])
            sap_dep_ppm = (sap_oot - sap_it) / sap_med * 1e6

            bkg_oot = np.nanmedian(bkgg[oot])
            bkg_it = np.nanmedian(bkgg[in_tr])
            bkg_ratio = (bkg_it / bkg_oot) if (np.isfinite(bkg_oot) and bkg_oot != 0) else np.nan
            bkg_diff = bkg_it - bkg_oot

            dc1 = (np.nanmedian(c1g[in_tr]) - np.nanmedian(c1g[oot])) * 1000.0
            dc2 = (np.nanmedian(c2g[in_tr]) - np.nanmedian(c2g[oot])) * 1000.0

            min_desat_hr = np.nan
            if len(desat_t) > 0:
                in_times = tg[in_tr]
                dists = np.min(np.abs(in_times[:, None] - desat_t[None, :]), axis=1)
                min_desat_hr = float(np.median(dists) * 24.0)

            print(
                f"    S{sec:03d}: N_in={n_in:4d} | PDCSAP={pdc_dep_ppm:+7.0f}±{pdc_err_ppm:4.0f}ppm ({pdc_snr:+5.1f}σ) | "
                f"SAP={sap_dep_ppm:+7.0f}ppm | BKG_it/oot={bkg_ratio:.3f} (Δ={bkg_diff:+.1f}) | "
                f"ΔC=({dc1:+.2f},{dc2:+.2f})mpix | med_desat={min_desat_hr:.1f}h"
            )
            per_sec_rows.append({
                "sec": sec, "n_in": n_in, "pdc_ppm": round(pdc_dep_ppm, 1),
                "pdc_snr": round(pdc_snr, 2), "sap_ppm": round(sap_dep_ppm, 1),
                "bkg_ratio": round(float(bkg_ratio), 3) if np.isfinite(bkg_ratio) else None,
                "dc_mpix": (round(float(dc1), 2), round(float(dc2), 2)),
                "med_desat_hr": round(min_desat_hr, 2) if np.isfinite(min_desat_hr) else None,
            })
            if pdc_snr > best_tpf_snr:
                best_tpf_snr = pdc_snr
                best_tpf_sec = (sec, fname)

        rec["per_sector"] = per_sec_rows

        if best_tpf_sec is not None and tic_id in {72668830, 306990399, 374908396, 192415680, 254113311, 381714186, 261746870, 105840719}:
            sec, fname = best_tpf_sec
            out_png = OUT_DIR / f"TPF_GRID_TIC_{tic_id}_S{sec}.png"
            tpf_res = inspect_tpf_grid(fs, sec, tic_id, fname, period, t0, dur_d, out_png, f"TIC {tic_id} | {label}")
            print(f"  [5x5 TPF S{sec}] {tpf_res}")
            rec["tpf_grid"] = tpf_res

        summary[str(tic_id)] = rec

    (OUT_DIR / "deep_vet_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved deep_vet_summary.json")


if __name__ == "__main__":
    main()
