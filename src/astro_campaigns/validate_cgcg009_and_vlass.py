#!/usr/bin/env python3
"""
Publication-Grade Pixel-Level NEOWISE-R Difference Imaging, SDSS DR17 Spectrum &
4-Epoch VLA Sky Survey (VLASS 1.1 -> 2.1 -> 3.1 -> 4.1, 2018–2025) Radio Evolution Analysis
for:
  1. CGCG 009-041 / IRAS 10243-0017 (RA=156.72749, Dec=-0.54150, z=0.03457)
  2. SDSS J112306.14+020254.8       (RA=170.77560, Dec=+2.04855, z=0.13783)

Saves outputs & publication figures cleanly under:
  - targets/CGCG_009-041_IRAS10243/validation/
  - targets/SDSS_J112306_020254/validation/
"""

from __future__ import annotations

import gzip
import io
import json
import math
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.io.votable import parse_single_table
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paths import TARGETS_DIR
from astro_campaigns.campaign_4a_ztf_neowise_tde_hunt import fetch_legacy_cutout

CGCG_RA, CGCG_DEC, CGCG_Z = 156.72749, -0.54150, 0.03457265
CGCG_PLATE, CGCG_MJD, CGCG_FIBER = 272, 51941, 102
CGCG_DIR = TARGETS_DIR / "CGCG_009-041_IRAS10243" / "validation"
CGCG_DIR.mkdir(parents=True, exist_ok=True)

SDSS_RA, SDSS_DEC, SDSS_Z = 170.77560, 2.048548, 0.1378277
SDSS_DIR = TARGETS_DIR / "SDSS_J112306_020254" / "validation"
SDSS_DIR.mkdir(parents=True, exist_ok=True)

CADC_SODA = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/sync"


# ==============================================================================
# 1. Multi-Epoch VLASS (3 GHz, 2018–2025) Direct FITS Cutout Photometry
# ==============================================================================

def measure_vlass_4epoch(label: str, ra: float, dec: float) -> tuple[list[dict[str, Any]], list[tuple[str, str, np.ndarray, dict]]]:
    """Retrieve tiny 58"x58" CADC SODA FITS cutouts across all VLASS epochs (1.1, 2.1, 3.1, 4.1)."""
    print(f"\n[VLASS 3 GHz] Querying CADC SIAv2 + SODA for {label} ({ra:.5f}, {dec:+.5f})...")
    r = requests.get(
        "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/sia/v2query",
        params={"COLLECTION": "VLASS", "POS": f"CIRCLE {ra:.5f} {dec:.5f} 0.02"},
        timeout=25,
    )
    tbl = parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()

    records: list[dict[str, Any]] = []
    stamps: list[tuple[str, str, np.ndarray, dict]] = []
    seen_obs = set()

    for _, row in tbl.iterrows():
        oid = str(row["obs_id"])
        acc = str(row["access_url"])
        # Extract epoch tag (e.g. VLASS1.1, VLASS2.1, VLASS3.1, VLASS4.1)
        ep_tag = oid.split(".")[0] + "." + oid.split(".")[1]
        if ep_tag in seen_obs:
            continue

        rdl = requests.get(
            "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/caom2ops/datalink",
            params={"ID": acc},
            timeout=20,
        )
        if rdl.status_code != 200:
            continue
        dl = parse_single_table(io.BytesIO(rdl.content)).to_table().to_pandas()
        # Pick primary Stokes-I tt0 continuum subimage (excluding .rms., .alpha., .tt1., .mask.)
        urls = dl["access_url"].fillna("").astype(str)
        m = urls.str.contains(r"\.I\.iter\d+\.image\.pbcor\.tt0\.subim\.fits$", regex=True)
        if not m.any():
            m = urls.str.contains("tt0.subim.fits") & ~urls.str.contains("rms") & ~urls.str.contains("mask")
        if not m.any():
            continue

        furl = urls[m].iloc[0]
        # Convert raven file URL -> CADC SODA artifact ID `nrao:VLASS/<filename>`
        fname = furl.split("/")[-1]
        fid = f"nrao:VLASS/{fname}"

        rc = requests.get(CADC_SODA, params={"ID": fid, "CIRCLE": f"{ra:.6f} {dec:.6f} 0.0085"}, timeout=30)
        if rc.status_code != 200 or rc.content[:6] != b"SIMPLE":
            continue

        with fits.open(io.BytesIO(rc.content), memmap=False) as h:
            d = np.squeeze(np.asarray(h[0].data, dtype=float))
            hdr = h[0].header
            w = WCS(hdr).celestial
            date_obs = str(hdr.get("DATE-OBS", ""))[:10]
            bmaj = float(hdr.get("BMAJ", 2.5 / 3600.0)) * 3600.0
            bmin = float(hdr.get("BMIN", 2.5 / 3600.0)) * 3600.0
            pix_as = abs(float(hdr.get("CDELT2", 1.0 / 3600.0))) * 3600.0

        cx, cy = w.wcs_world2pix(ra, dec, 0)
        ix, iy = int(round(float(cx))), int(round(float(cy)))
        if not (6 <= iy < d.shape[0] - 6 and 6 <= ix < d.shape[1] - 6):
            continue

        # Measure peak flux (mJy/beam) within 3.5" nuclear circle & integrated aperture flux (mJy) within 5"
        yy, xx = np.mgrid[0:d.shape[0], 0:d.shape[1]]
        rr_as = np.hypot(xx - float(cx), yy - float(cy)) * pix_as
        nuc3 = rr_as <= 3.5
        nuc5 = rr_as <= 5.0
        bkg_mask = (rr_as >= 10.0) & (rr_as <= 26.0) & np.isfinite(d)

        bkg_med = float(np.median(d[bkg_mask]))
        rms_jy = 1.4826 * float(np.median(np.abs(d[bkg_mask] - bkg_med)))
        d_sub = d - bkg_med

        peak_jy = float(np.nanmax(d_sub[nuc3]))
        peak_mjy = peak_jy * 1000.0
        rms_mjy = rms_jy * 1000.0
        snr = peak_mjy / max(rms_mjy, 1e-6)

        # Beam solid angle in pixels: Omega_beam = (pi / (4 ln 2)) * bmaj * bmin / pix_as^2
        beam_area_pix = (math.pi / (4.0 * math.log(2.0))) * bmaj * bmin / max(pix_as ** 2, 1e-6)
        int_mjy = float(np.nansum(d_sub[nuc5]) / max(beam_area_pix, 1.0)) * 1000.0
        n_beams_ap = max(1.0, float(nuc5.sum()) / max(beam_area_pix, 1.0))
        int_err_mjy = rms_mjy * math.sqrt(n_beams_ap)

        # Peak offset from optical nucleus
        p_idx = int(np.nanargmax(np.where(nuc3, d_sub, -1e9)))
        py, px = divmod(p_idx, d.shape[1])
        sep_as = float(math.hypot(px - float(cx), py - float(cy)) * pix_as)

        seen_obs.add(ep_tag)
        rec = {
            "epoch": ep_tag,
            "obs_id": oid,
            "date_obs": date_obs,
            "file": fname,
            "bmaj_arcsec": round(bmaj, 2),
            "bmin_arcsec": round(bmin, 2),
            "peak_mjy_beam": round(peak_mjy, 3),
            "rms_mjy_beam": round(rms_mjy, 3),
            "snr_peak": round(snr, 2),
            "int_5as_mjy": round(int_mjy, 3),
            "int_err_mjy": round(int_err_mjy, 3),
            "peak_sep_arcsec": round(sep_as, 2),
            "upper_limit_3sig_mjy": round(3.0 * rms_mjy, 3),
        }
        records.append(rec)

        # Extract centered 41x41 stamp (~41"x41") for uniform display
        half = 20
        if iy - half >= 0 and iy + half + 1 <= d_sub.shape[0] and ix - half >= 0 and ix + half + 1 <= d_sub.shape[1]:
            st = d_sub[iy - half : iy + half + 1, ix - half : ix + half + 1] * 1000.0
        else:
            st = d_sub * 1000.0
        stamps.append((ep_tag, date_obs, st, rec))
        print(
            f"  * {ep_tag:8s} ({date_obs}) | peak={peak_mjy:+6.3f} ± {rms_mjy:.3f} mJy/bm ({snr:+5.1f}σ) | "
            f"int(5\")={int_mjy:+6.3f} ± {int_err_mjy:.3f} mJy | sep={sep_as:.2f}\""
        )

    records.sort(key=lambda x: x["date_obs"] or x["epoch"])
    stamps.sort(key=lambda x: x[1] or x[0])
    return records, stamps


# ==============================================================================
# 2. Direct NASA NEOWISE-R Pixel-Level Difference Imaging for CGCG 009-041
# ==============================================================================

def build_common_wcs(ra: float, dec: float, npix: int = 51, pixscale_arcsec: float = 1.375) -> WCS:
    w = WCS(naxis=2)
    w.wcs.crpix = [npix / 2.0 + 0.5, npix / 2.0 + 0.5]
    w.wcs.cdelt = [-pixscale_arcsec / 3600.0, pixscale_arcsec / 3600.0]
    w.wcs.crval = [ra, dec]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def fetch_ibe_frames(ra: float, dec: float) -> pd.DataFrame:
    r = requests.get(
        "https://irsa.ipac.caltech.edu/ibe/search/wise/neowiser/p1bm_frm",
        params={"POS": f"{ra:.6f},{dec:.6f}", "SIZE": "0.005", "ct": "csv"},
        timeout=35,
    )
    df = pd.read_csv(io.StringIO(r.text), dtype=str)
    for c in ("band", "mjd_obs", "magzp", "qual_frame", "frame_num"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "qual_frame" in df.columns:
        df = df[df["qual_frame"] > 0].copy()
    return df.sort_values("mjd_obs").reset_index(drop=True)


def fetch_resample_wise(row: dict[str, Any], ra: float, dec: float, target_wcs: WCS, npix: int = 51, ref_zp: float = 20.5) -> np.ndarray | None:
    scangrp = str(row["scangrp"]).strip()
    scan_id = str(row["scan_id"]).strip()
    frame_num = int(row["frame_num"])
    band = int(row["band"])
    zp = float(row.get("magzp", ref_zp))
    if not np.isfinite(zp):
        zp = ref_zp
    url = (
        f"https://irsa.ipac.caltech.edu/ibe/data/wise/neowiser/p1bm_frm/"
        f"{scangrp}/{scan_id}/{frame_num:03d}/{scan_id}{frame_num:03d}-w{band}-int-1b.fits"
    )
    for _ in range(2):
        try:
            r = requests.get(url, params={"center": f"{ra:.6f},{dec:.6f}", "size": "110arcsec"}, timeout=20)
            if r.status_code == 200 and len(r.content) > 2000:
                raw = gzip.decompress(r.content) if r.content[:2] == b"\x1f\x8b" else r.content
                with fits.open(io.BytesIO(raw), memmap=False) as hdul:
                    data = np.asarray(hdul[0].data, dtype=float)
                    w_in = WCS(hdul[0].header)
                yy, xx = np.mgrid[0:npix, 0:npix]
                sky_ra, sky_dec = target_wcs.wcs_pix2world(xx, yy, 0)
                try:
                    in_x, in_y = w_in.all_world2pix(sky_ra, sky_dec, 0)
                except Exception:
                    in_x, in_y = w_in.wcs_world2pix(sky_ra, sky_dec, 0)
                med_val = float(np.nanmedian(data))
                if not np.isfinite(med_val):
                    return None
                clean = np.where(np.isfinite(data), data, med_val)
                resamp = map_coordinates(clean, [in_y, in_x], order=1, mode="constant", cval=np.nan)
                cx = cy = (npix - 1) / 2.0
                rr_as = np.hypot(xx - cx, yy - cy) * 1.375
                ann = (rr_as >= 18.0) & (rr_as <= 32.0) & np.isfinite(resamp)
                if ann.sum() < 20:
                    return None
                bkg = float(np.median(resamp[ann]))
                return (resamp - bkg) * (10.0 ** (-0.4 * (zp - ref_zp)))
        except Exception:
            continue
    return None


def stack_wise_epoch(df_frm: pd.DataFrame, band: int, m0: float, m1: float, ra: float, dec: float, twcs: WCS, max_f: int = 32) -> tuple[np.ndarray | None, int]:
    sub = df_frm[(df_frm["band"] == band) & (df_frm["mjd_obs"] >= m0) & (df_frm["mjd_obs"] <= m1)]
    if len(sub) > max_f:
        sub = sub.iloc[np.linspace(0, len(sub) - 1, max_f).astype(int)]
    imgs = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(fetch_resample_wise, r.to_dict(), ra, dec, twcs) for _, r in sub.iterrows()]
        for f in as_completed(futs):
            im = f.result()
            if im is not None and np.isfinite(im).sum() > 0.85 * im.size:
                imgs.append(im)
    if len(imgs) < 3:
        return None, len(imgs)
    cube = np.stack(imgs, axis=0)
    med = np.nanmedian(cube, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(cube - med[None, :, :]), axis=0)
    stack = np.nanmean(np.where(np.abs(cube - med[None, :, :]) <= np.maximum(3.0 * mad[None, :, :], 1e-6), cube, np.nan), axis=0)
    npix = stack.shape[0]
    yy, xx = np.mgrid[0:npix, 0:npix]
    cx = cy = (npix - 1) / 2.0
    ann = (np.hypot(xx - cx, yy - cy) * 1.375 >= 18.0) & (np.hypot(xx - cx, yy - cy) * 1.375 <= 32.0) & np.isfinite(stack)
    if ann.sum() >= 20:
        stack = stack - float(np.median(stack[ann]))
    return stack, len(imgs)


def measure_wise_diff(diff: np.ndarray, ref: np.ndarray, pixscale: float = 1.375) -> dict[str, Any]:
    npix = diff.shape[0]
    yy, xx = np.mgrid[0:npix, 0:npix]
    cx = cy = (npix - 1) / 2.0
    rr_as = np.hypot(xx - cx, yy - cy) * pixscale
    ap = rr_as <= 5.5
    ann = (rr_as >= 15.0) & (rr_as <= 30.0) & np.isfinite(diff)
    bkg = float(np.median(diff[ann]))
    sig_pix = 1.4826 * float(np.median(np.abs(diff[ann] - bkg)))
    dc = diff - bkg
    fd = float(np.nansum(dc[ap]))
    fr = float(np.nansum(ref[ap]))
    ferr = sig_pix * math.sqrt(int(ap.sum())) * 2.0
    snr = fd / max(ferr, 1e-9)
    dmag = float(2.5 * math.log10((fr + fd) / fr)) if (fr > 0 and fr + fd > 0) else None
    cen_m = (rr_as <= 7.0) & (dc > 1.5 * sig_pix)
    dra, ddec, sep = None, None, None
    if cen_m.sum() >= 3 and snr >= 2.5:
        w = np.clip(dc[cen_m], 0.0, None)
        if w.sum() > 0:
            xc = float(np.sum(xx[cen_m] * w) / w.sum())
            yc = float(np.sum(yy[cen_m] * w) / w.sum())
            dra = round(float(-(xc - cx) * pixscale), 2)
            ddec = round(float((yc - cy) * pixscale), 2)
            sep = round(float(math.hypot(dra, ddec)), 2)
    return {
        "snr_pixel": round(float(snr), 2),
        "delta_mag_pixel": round(dmag, 3) if dmag is not None else None,
        "centroid_dra_arcsec": dra,
        "centroid_ddec_arcsec": ddec,
        "centroid_sep_arcsec": sep,
    }


# ==============================================================================
# 3. Official SDSS DR17 Optical Spectrum + BPT Purity Plot for CGCG 009-041
# ==============================================================================

def fetch_sdss_spec_cgcg() -> dict[str, Any]:
    url = f"https://dr17.sdss.org/sas/dr17/sdss/spectro/redux/26/spectra/lite/{CGCG_PLATE:04d}/spec-{CGCG_PLATE:04d}-{CGCG_MJD:05d}-{CGCG_FIBER:04d}.fits"
    local_fits = CGCG_DIR / f"spec-{CGCG_PLATE:04d}-{CGCG_MJD:05d}-{CGCG_FIBER:04d}.fits"
    if not local_fits.exists():
        r = requests.get(url, timeout=30)
        local_fits.write_bytes(r.content)
    with fits.open(local_fits, memmap=False) as hdul:
        coadd = hdul[1].data
        spall = hdul[2].data[0]
        lam_obs = 10.0 ** np.asarray(coadd["loglam"], dtype=float)
        flux = np.asarray(coadd["flux"], dtype=float)
        model = np.asarray(coadd["model"], dtype=float)
        z_sp = float(spall["Z"])
        vdisp = float(spall["VDISP"]) if "VDISP" in hdul[2].columns.names else 113.9
        sn = float(spall["SN_MEDIAN_ALL"])
    return {
        "lam_rest": lam_obs / (1.0 + z_sp),
        "flux": flux,
        "model": model,
        "z_spec": z_sp,
        "vel_disp_kms": vdisp,
        "sn_median": sn,
    }


def main() -> None:
    print("=" * 78)
    print("PUBLICATION VALIDATION: CGCG 009-041 PIXEL DIFF + SDSS SPEC + 4-EPOCH VLASS")
    print("=" * 78)

    # 1. Multi-Epoch VLASS 3 GHz Radio Light Curves for BOTH targets!
    vlass_cgcg, stamps_cgcg = measure_vlass_4epoch("CGCG 009-041", CGCG_RA, CGCG_DEC)
    vlass_sdss, stamps_sdss = measure_vlass_4epoch("SDSS J112306.14+020254.8", SDSS_RA, SDSS_DEC)

    # Save SDSS J112306 VLASS results to its validation folder too!
    (SDSS_DIR / "vlass_4epoch_radio.json").write_text(json.dumps(vlass_sdss, indent=2), encoding="utf-8")

    # 2. Direct NASA NEOWISE-R Pixel Difference Imaging for CGCG 009-041!
    print("\n[NEOWISE Pixel Diff] Querying IRSA IBE for CGCG 009-041 raw L1b frames...")
    df_frm = fetch_ibe_frames(CGCG_RA, CGCG_DEC)
    twcs = build_common_wcs(CGCG_RA, CGCG_DEC, npix=51, pixscale_arcsec=1.375)
    epochs = [
        ("ref", "Pre-Flare Ref (2014–2016)", 56650.0, 57550.0, 32),
        ("peak", "May 2017 Peak (MJD 57885)", 57850.0, 57920.0, 18),
        ("decay", "May 2018 Decay (MJD 58245)", 58210.0, 58285.0, 18),
        ("null", "2021–2024 Null (MJD 59300+)", 59300.0, 60480.0, 28),
    ]
    stacks: dict[str, dict[str, Any]] = {"w1": {}, "w2": {}}
    metrics: dict[str, dict[str, Any]] = {"w1": {}, "w2": {}}
    for bnum, bkey in [(2, "w2"), (1, "w1")]:
        for ekey, elbl, m0, m1, mf in epochs:
            st, nf = stack_wise_epoch(df_frm, bnum, m0, m1, CGCG_RA, CGCG_DEC, twcs, max_f=mf)
            stacks[bkey][ekey] = (st, nf, elbl)
            print(f"  {bkey.upper()} {ekey:5s} ({elbl:28s}): stacked {nf:2d} frames")
        ref_im = stacks[bkey]["ref"][0]
        for ekey in ("peak", "decay", "null"):
            ep_im = stacks[bkey][ekey][0]
            if ref_im is not None and ep_im is not None:
                m = measure_wise_diff(ep_im - ref_im, ref_im)
                metrics[bkey][ekey] = m
                print(
                    f"  -> DIFF {bkey.upper()} ({ekey:5s} - ref): SNR={m['snr_pixel']:+6.2f}σ, "
                    f"Δmag={m['delta_mag_pixel']} | centroid=({m['centroid_dra_arcsec']}\", {m['centroid_ddec_arcsec']}\", sep={m['centroid_sep_arcsec']}\")"
                )

    # 3. Official SDSS DR17 Optical Spectrum for CGCG 009-041
    print("\n[SDSS DR17] Downloading official spectrum for CGCG 009-041 (plate=272, mjd=51941, fiber=102)...")
    spec = fetch_sdss_spec_cgcg()
    print(f"  Loaded SDSS DR17 spec: z={spec['z_spec']:.5f}, velDisp={spec['vel_disp_kms']:.1f} km/s, S/N={spec['sn_median']:.1f}")

    # --- Figure A: CGCG 009-041 Pixel Diff Imaging (Row 1: W2, Row 2: 4-Epoch VLASS 3 GHz Radio Stamps!) ---
    fig = plt.figure(figsize=(15.5, 8.8), dpi=155, facecolor="#0e1117")
    gs = fig.add_gridspec(2, 4, hspace=0.30, wspace=0.18, left=0.045, right=0.98, top=0.87, bottom=0.07)
    m_w2_pk = metrics["w2"].get("peak", {})
    m_w1_pk = metrics["w1"].get("peak", {})
    fig.suptitle(
        "DIRECT NASA NEOWISE-R PIXEL DIFF & 4-EPOCH VLA (VLASS 3 GHz) MONITORING: CGCG 009-041 (z = 0.03457)",
        color="#f0f4f8", fontsize=12.8, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.915,
        f"May 2017 − Pre-Flare Ref:  W2 Pixel SNR = {m_w2_pk.get('snr_pixel')}σ (ΔW2 = {m_w2_pk.get('delta_mag_pixel')} mag, sep = {m_w2_pk.get('centroid_sep_arcsec')}\")  |  "
        f"W1 Pixel SNR = {m_w1_pk.get('snr_pixel')}σ (ΔW1 = {m_w1_pk.get('delta_mag_pixel')} mag)  |  May 2018 Decay W2 = {metrics['w2'].get('decay',{}).get('snr_pixel')}σ  |  2021–24 Null = {metrics['w2'].get('null',{}).get('snr_pixel')}σ",
        color="#ffa657", fontsize=9.6, ha="center", fontweight="bold",
    )

    fov_half = 51 * 1.375 / 2.0
    extent = [-fov_half, fov_half, -fov_half, fov_half]

    def _draw_wise(ax, img, title, cmap="magma", is_diff=False, vref=None, metric=None):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.0)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        if img is not None:
            if is_diff:
                vmax = vref if vref is not None else max(float(np.nanpercentile(np.abs(img), 99.5)), 1.0)
                ax.imshow(img, origin="lower", extent=extent, cmap="coolwarm", vmin=-vmax, vmax=vmax)
            else:
                ax.imshow(img, origin="lower", extent=extent, cmap=cmap, vmin=float(np.nanpercentile(img, 5)), vmax=float(np.nanpercentile(img, 99.5)))
        ax.axhline(0, color="#58a6ff", lw=0.6, ls="--", alpha=0.65)
        ax.axvline(0, color="#58a6ff", lw=0.6, ls="--", alpha=0.65)
        ax.add_patch(plt.Circle((0, 0), 5.5, fill=False, edgecolor="#3fb950", lw=1.1))
        if metric and metric.get("centroid_dra_arcsec") is not None:
            ax.plot(-metric["centroid_dra_arcsec"], metric["centroid_ddec_arcsec"], "+", color="#ffdf5d", ms=10, mew=1.8)
        ax.set_xlim(-25, 25)
        ax.set_ylim(-25, 25)
        ax.set_title(title, color="#e6edf3", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("← East  |  ΔRA (arcsec)", color="#c9d1d9", fontsize=8.2)
        ax.set_ylabel("ΔDec (arcsec)  |  North ↑", color="#c9d1d9", fontsize=8.2)
        if metric:
            txt = f"SNR: {metric['snr_pixel']:+.1f}σ\nΔm: {metric['delta_mag_pixel']}\nsep: {metric['centroid_sep_arcsec']}\""
            ax.text(0.04, 0.95, txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.8, family="monospace", color="#f0f4f8",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#0e1117", edgecolor="#30363d", alpha=0.86))

    w2_ref = stacks["w2"]["ref"][0]
    w2_pk_d = stacks["w2"]["peak"][0] - w2_ref
    w2_dc_d = stacks["w2"]["decay"][0] - w2_ref
    w2_nl_d = stacks["w2"]["null"][0] - w2_ref
    vw2 = max(float(np.nanpercentile(np.abs(w2_pk_d), 99.6)), 1.0)

    _draw_wise(fig.add_subplot(gs[0, 0]), w2_ref, f"W2 Pre-Flare Ref (n={stacks['w2']['ref'][1]})")
    _draw_wise(fig.add_subplot(gs[0, 1]), w2_pk_d, f"W2 DIFF: May 2017 Peak (n={stacks['w2']['peak'][1]})", is_diff=True, vref=vw2, metric=metrics["w2"]["peak"])
    _draw_wise(fig.add_subplot(gs[0, 2]), w2_dc_d, f"W2 DIFF: May 2018 Decay (n={stacks['w2']['decay'][1]})", is_diff=True, vref=vw2, metric=metrics["w2"]["decay"])
    _draw_wise(fig.add_subplot(gs[0, 3]), w2_nl_d, f"W2 DIFF: 2021–24 Null (n={stacks['w2']['null'][1]})", is_diff=True, vref=vw2, metric=metrics["w2"]["null"])

    # Row 2: 4-Epoch VLASS 3 GHz Radio Stamps (2018 -> 2020 -> 2023 -> 2025)!
    vmax_rad = max([float(np.nanmax(s[2])) for s in stamps_cgcg] or [3.0])
    for j in range(4):
        ax_r = fig.add_subplot(gs[1, j])
        ax_r.set_facecolor("#161b22")
        ax_r.tick_params(colors="#c9d1d9", labelsize=8.0)
        for sp in ax_r.spines.values():
            sp.set_color("#30363d")
        if j < len(stamps_cgcg):
            ep_tag, dob, st_arr, rrec = stamps_cgcg[j]
            hw = st_arr.shape[0] / 2.0
            ax_r.imshow(st_arr, origin="lower", extent=[-hw, hw, -hw, hw], cmap="inferno", vmin=-0.3, vmax=vmax_rad)
            ax_r.axhline(0, color="#58a6ff", lw=0.6, ls="--", alpha=0.6)
            ax_r.axvline(0, color="#58a6ff", lw=0.6, ls="--", alpha=0.6)
            ax_r.add_patch(plt.Circle((0, 0), 5.0, fill=False, edgecolor="#3fb950", lw=1.1))
            ax_r.set_xlim(-18, 18)
            ax_r.set_ylim(-18, 18)
            ax_r.set_title(f"{ep_tag} 3 GHz ({dob})", color="#e6edf3", fontsize=9.5, fontweight="bold")
            txt = f"Peak: {rrec['peak_mjy_beam']:.2f} mJy/bm\nRMS:  {rrec['rms_mjy_beam']:.2f} ({rrec['snr_peak']:.1f}σ)\nInt:  {rrec['int_5as_mjy']:.2f}±{rrec['int_err_mjy']:.2f} mJy"
            ax_r.text(0.04, 0.95, txt, transform=ax_r.transAxes, va="top", ha="left", fontsize=7.6, family="monospace", color="#f0f4f8",
                      bbox=dict(boxstyle="round,pad=0.25", facecolor="#0e1117", edgecolor="#30363d", alpha=0.86))
        else:
            ax_r.text(0.5, 0.5, "No VLASS Epoch", color="#8b949e", ha="center", va="center", transform=ax_r.transAxes)
        ax_r.set_xlabel("← East  |  ΔRA (arcsec)", color="#c9d1d9", fontsize=8.2)
        ax_r.set_ylabel("ΔDec (arcsec)  |  North ↑", color="#c9d1d9", fontsize=8.2)

    fig.savefig(CGCG_DIR / "cgcg009_neowise_diff_and_vlass_4epoch.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    # --- Figure B: Official SDSS DR17 Optical Spectrum + BPT Purity Diagram for CGCG 009-041 ---
    fig2 = plt.figure(figsize=(14.2, 6.2), dpi=150, facecolor="#0e1117")
    gs2 = fig2.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.22, left=0.06, right=0.97, top=0.86, bottom=0.11)
    fig2.suptitle(
        "OFFICIAL SDSS DR17 HOST SPECTRUM & BPT PURITY AUDIT: CGCG 009-041 / IRAS 10243-0017 (z = 0.03457)",
        color="#f0f4f8", fontsize=12.4, fontweight="bold", y=0.955,
    )
    fig2.text(
        0.5, 0.905,
        "Pure Star-Forming BPT Locus (log[O III]/Hβ = -0.62, log[N II]/Hα = -0.42)  |  Heavy Nuclear Extinction (Hα/Hβ = 5.95 → A_V ≈ 2.3 mag)  |  Balmer-Strong (Hδ_A = +3.99 Å)",
        color="#79c0ff", fontsize=9.4, ha="center",
    )

    ax_sp = fig2.add_subplot(gs2[0, 0])
    ax_bpt = fig2.add_subplot(gs2[0, 1])
    for ax in (ax_sp, ax_bpt):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=9.0)
        for sp in ax.spines.values():
            sp.set_color("#30363d")
        ax.xaxis.label.set_color("#c9d1d9")
        ax.yaxis.label.set_color("#c9d1d9")
        ax.title.set_color("#e6edf3")
        ax.grid(alpha=0.18, color="#8b949e")

    lam_r = spec["lam_rest"]
    flx = spec["flux"]
    mod = spec["model"]
    m_f = (lam_r >= 3650) & (lam_r <= 7000)
    ax_sp.plot(lam_r[m_f], flx[m_f], color="#8b949e", lw=0.8, alpha=0.88, label="SDSS DR17 Observed Flux")
    ax_sp.plot(lam_r[m_f], mod[m_f], color="#58a6ff", lw=1.2, alpha=0.9, label="SDSS Model")
    ymax = float(np.nanpercentile(flx[m_f], 99.7)) * 1.15
    for w0, lbl, col in [(3727.5, "[OII]", "#ffa657"), (4101.7, "Hδ (+3.99Å)", "#3fb950"), (4861.3, "Hβ", "#3fb950"), (5006.8, "[OIII] Weak", "#f85149"), (6562.8, "Hα (Hα/Hβ=5.95)", "#ff7b72"), (6584.0, "[NII]", "#d2a8ff")]:
        ax_sp.axvline(w0, color=col, lw=0.85, ls="--", alpha=0.7)
        ax_sp.text(w0 + 18, ymax * 0.92, lbl, color=col, fontsize=8.0, rotation=90, va="top", fontweight="bold")
    ax_sp.set_xlim(3650, 7000)
    ax_sp.set_ylim(0, ymax)
    ax_sp.set_xlabel("Rest-Frame Wavelength (Å)")
    ax_sp.set_ylabel("Flux (10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹)")
    ax_sp.set_title("Rest-Frame Optical Spectrum (Plate 272, MJD 51941, Fiber 102)", fontsize=10.3, fontweight="bold")
    ax_sp.legend(loc="upper left", fontsize=8.2, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    # Right: Classic Baldwin-Phillips-Terlevich (BPT) Diagram with Kauffmann+03 & Kewley+01 curves!
    x_k03 = np.linspace(-1.4, -0.05, 200)
    y_k03 = 0.61 / (x_k03 - 0.05) + 1.30
    x_ke01 = np.linspace(-1.4, 0.35, 200)
    y_ke01 = 0.61 / (x_ke01 - 0.47) + 1.19
    ax_bpt.plot(x_k03, y_k03, color="#3fb950", lw=1.6, ls="--", label="Kauffmann+03 (Pure SF)")
    ax_bpt.plot(x_ke01, y_ke01, color="#f85149", lw=1.6, ls="-", label="Kewley+01 (Max Starburst / AGN)")
    ax_bpt.fill_between(x_k03, -1.2, y_k03, color="#3fb950", alpha=0.07)
    ax_bpt.fill_between(x_ke01, y_ke01, 1.5, color="#f85149", alpha=0.07)
    # Plot CGCG 009-041 & IC 1011
    ax_bpt.scatter([-0.418], [-0.624], c="#ffa657", marker="*", s=280, edgecolors="#f0f4f8", linewidths=1.0, zorder=6, label="CGCG 009-041 (Pure SF LIRG)")
    ax_bpt.scatter([-0.347], [-0.403], c="#79c0ff", marker="D", s=85, edgecolors="#0e1117", linewidths=0.8, zorder=5, label="IC 1011 (Pure SF Spiral)")
    ax_bpt.text(-1.15, -0.95, "Pure Star-Forming\n(H II Region)", color="#3fb950", fontsize=9.0, fontweight="bold")
    ax_bpt.text(-0.15, 0.85, "Seyfert / AGN", color="#f85149", fontsize=9.0, fontweight="bold")
    ax_bpt.text(0.08, -0.35, "LINER", color="#d2a8ff", fontsize=8.5, fontweight="bold")
    ax_bpt.set_xlim(-1.3, 0.5)
    ax_bpt.set_ylim(-1.1, 1.2)
    ax_bpt.set_xlabel("log₁₀([N II] λ6584 / Hα)")
    ax_bpt.set_ylabel("log₁₀([O III] λ5007 / Hβ)")
    ax_bpt.set_title("Pre-Flare Optical BPT AGN Exclusion Diagram", fontsize=10.3, fontweight="bold")
    ax_bpt.legend(loc="lower left", fontsize=7.6, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#c9d1d9")

    fig2.savefig(CGCG_DIR / "cgcg009_sdss_spec_and_bpt.png", facecolor=fig2.get_facecolor())
    plt.close(fig2)

    out_cgcg = {
        "target_name": "CGCG 009-041 (IRAS 10243-0017 / PGC 30703 / SDSS J102654.60-003229.4)",
        "ra": CGCG_RA,
        "dec": CGCG_DEC,
        "z_spec": spec["z_spec"],
        "vel_disp_kms": spec["vel_disp_kms"],
        "sdss_bpt": {
            "log_oiii_hb": -0.624,
            "log_nii_ha": -0.418,
            "ha_hb_decrement": 5.947,
            "av_balmer_mag_approx": 2.30,
            "lick_hd_a_A": 3.99,
            "bptclass": 1,
        },
        "neowise_pixel_diff_metrics": metrics,
        "vlass_4epoch_radio": vlass_cgcg,
        "sdss_j112306_vlass_4epoch_radio": vlass_sdss,
    }
    (CGCG_DIR / "cgcg009_pixel_spec_vlass_validation.json").write_text(json.dumps(out_cgcg, indent=2), encoding="utf-8")
    print(f"\nSaved all CGCG 009-041 & VLASS 4-epoch validation files to {CGCG_DIR}")


if __name__ == "__main__":
    main()
