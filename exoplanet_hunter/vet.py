"""5-layer automated transit vetting suite including TESS TPF pixel difference & centroid checks."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from .catalogs import CatalogCheckResult, check_target_catalogs
from .data import DEFAULT_CACHE_DIR, TargetLightCurve, TargetMetadata, fetch_tpf
from .detect import PeriodicCandidate, SingleTransitCandidate

logger = logging.getLogger(__name__)

# Physical constants (SI)
G_SI = 6.67430e-11
M_SUN_KG = 1.98847e30
R_SUN_M = 6.957e8
DAY_SEC = 86400.0
TESS_PIXEL_SCALE_ARCSEC = 21.0


@dataclass
class PixelVetResult:
    sector: int = -1
    available: bool = False
    n_in_cadences: int = 0
    n_oot_cadences: int = 0
    target_col: float = np.nan
    target_row: float = np.nan
    diff_peak_col: float = np.nan
    diff_peak_row: float = np.nan
    diff_centroid_col: float = np.nan
    diff_centroid_row: float = np.nan
    diff_offset_pix: float = np.nan
    diff_offset_arcsec: float = np.nan
    flux_centroid_shift_pix: float = np.nan
    flux_centroid_shift_arcsec: float = np.nan
    flux_centroid_shift_sigma: float = np.nan
    in_aperture_depth_ppm: float = np.nan
    bg_aperture_depth_ppm: float = np.nan
    oot_image: Optional[np.ndarray] = None
    diff_image: Optional[np.ndarray] = None
    pipeline_mask: Optional[np.ndarray] = None
    status: str = "SKIPPED"
    note: str = ""


@dataclass
class VettingReport:
    tic_id: int
    mode: str                         # "periodic" or "single"
    overall_verdict: str              # "STRONG CANDIDATE", "PROMISING", "CAUTION", "LIKELY FALSE POSITIVE"
    score: float                      # 0 to 100
    # Layer 1: Signal & artifacts
    layer1_status: str = "PASS"
    layer1_note: str = ""
    max_single_transit_frac: float = np.nan
    near_tess_orbit_harmonic: bool = False
    # Layer 2: Odd / Even
    layer2_status: str = "PASS"
    layer2_note: str = ""
    odd_depth_ppm: float = np.nan
    even_depth_ppm: float = np.nan
    odd_even_sigma: float = np.nan
    # Layer 3: Secondary eclipse & phase modulation
    layer3_status: str = "PASS"
    layer3_note: str = ""
    secondary_depth_ppm: float = np.nan
    secondary_snr: float = np.nan
    max_oot_dip_phase: float = np.nan
    max_oot_dip_snr: float = np.nan
    # Layer 4: Physical radius, duration & trapezoid shape (U vs V)
    layer4_status: str = "PASS"
    layer4_note: str = ""
    rp_earth_corr: float = np.nan
    duration_ratio: float = np.nan    # observed T14 / max circular equatorial T14
    t23_over_t14: float = np.nan      # ~0.6-0.9 U-shaped, <0.15 V-shaped
    # Layer 5: TPF Pixel-level check
    layer5_status: str = "SKIPPED"
    layer5_note: str = ""
    pixel_vet: PixelVetResult = field(default_factory=PixelVetResult)
    # Catalogs
    catalog_check: Optional[CatalogCheckResult] = None
    flags: list[str] = field(default_factory=list)


def _compute_keplerian_max_duration(period_days: float, r_star_sun: float, m_star_sun: float, rp_rs: float) -> float:
    """Maximum equatorial circular transit duration T14 (days) from Kepler's 3rd law."""
    if not (np.isfinite(period_days) and period_days > 0 and np.isfinite(r_star_sun) and np.isfinite(m_star_sun)):
        return np.nan
    if r_star_sun <= 0 or m_star_sun <= 0:
        return np.nan
    p_sec = period_days * DAY_SEC
    a_m = ((G_SI * (m_star_sun * M_SUN_KG) * p_sec ** 2) / (4.0 * np.pi ** 2)) ** (1.0 / 3.0)
    r_s_m = r_star_sun * R_SUN_M
    arg = (r_s_m * (1.0 + max(0.0, rp_rs))) / a_m
    if arg >= 1.0:
        return period_days / 2.0
    return (period_days / np.pi) * float(np.arcsin(arg))


def _trapezoid_model(dt: np.ndarray, depth: float, t14: float, flat_frac: float) -> np.ndarray:
    """Symmetric transit trapezoid model centered at dt=0."""
    abs_dt = np.abs(dt)
    half_14 = max(0.5 * t14, 1e-5)
    half_23 = half_14 * np.clip(flat_frac, 0.0, 0.98)
    ingress = max(half_14 - half_23, 1e-6)

    y = np.ones_like(dt, dtype=float)
    in_flat = abs_dt <= half_23
    in_slope = (abs_dt > half_23) & (abs_dt < half_14)
    y[in_flat] = 1.0 - depth
    y[in_slope] = 1.0 - depth * (half_14 - abs_dt[in_slope]) / ingress
    return y


def fit_trapezoid_shape(
    dt_days: np.ndarray,
    flux: np.ndarray,
    init_depth: float,
    init_duration: float,
) -> tuple[float, float, float]:
    """Fit a symmetric trapezoid to measure U-shape vs V-shape (returns depth, t14, t23/t14)."""
    win = np.abs(dt_days) <= 1.8 * init_duration
    if np.sum(win) < 15:
        return init_depth, init_duration, np.nan

    x = dt_days[win]
    y = flux[win]

    def resid(params):
        d, t14, ffrac = params
        return _trapezoid_model(x, d, t14, ffrac) - y

    try:
        res = least_squares(
            resid,
            x0=[max(init_depth, 1e-5), max(init_duration, 0.01), 0.5],
            bounds=([1e-6, 0.25 * init_duration, 0.0], [0.5, 2.2 * init_duration, 0.98]),
            loss="soft_l1",
            max_nfev=300,
        )
        return float(res.x[0]), float(res.x[1]), float(res.x[2])
    except Exception:
        return init_depth, init_duration, np.nan


def compute_odd_even(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration: float,
) -> tuple[float, float, float]:
    """Compute odd vs even transit depths (ppm) and mismatch significance (sigma)."""
    epoch_float = (time - t0) / period
    epoch_num = np.round(epoch_float).astype(int)
    dt = (time - (t0 + epoch_num * period))

    in_m = np.abs(dt) <= 0.42 * duration
    oot_m = (np.abs(dt) >= 1.1 * duration) & (np.abs(dt) <= 3.0 * duration)

    odd_in = in_m & ((epoch_num % 2) != 0)
    even_in = in_m & ((epoch_num % 2) == 0)
    odd_oot = oot_m & ((epoch_num % 2) != 0)
    even_oot = oot_m & ((epoch_num % 2) == 0)

    if np.sum(odd_in) < 5 or np.sum(even_in) < 5 or np.sum(odd_oot) < 10 or np.sum(even_oot) < 10:
        return np.nan, np.nan, np.nan

    base_odd = float(np.median(flux[odd_oot]))
    base_even = float(np.median(flux[even_oot]))
    sig_odd = 1.4826 * float(np.median(np.abs(flux[odd_oot] - base_odd)))
    sig_even = 1.4826 * float(np.median(np.abs(flux[even_oot] - base_even)))

    d_odd = base_odd - float(np.mean(flux[odd_in]))
    d_even = base_even - float(np.mean(flux[even_in]))
    err_odd = max(sig_odd, 1e-6) / np.sqrt(np.sum(odd_in))
    err_even = max(sig_even, 1e-6) / np.sqrt(np.sum(even_in))

    sigma_diff = abs(d_odd - d_even) / np.hypot(err_odd, err_even)
    return float(d_odd * 1e6), float(d_even * 1e6), float(sigma_diff)


def compute_secondary_eclipse(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration: float,
) -> tuple[float, float, float, float]:
    """
    Check for secondary eclipse around phase 0.5 AND scan all out-of-transit phases
    for eccentric secondary eclipses.
    Returns (sec05_depth_ppm, sec05_snr, max_oot_phase, max_oot_snr).
    """
    phase = ((time - t0) / period) % 1.0
    dur_ph = duration / period

    # Phase 0.5 check
    in_sec = np.abs(phase - 0.5) <= 0.45 * dur_ph
    oot_sec = (np.abs(phase - 0.5) >= 1.1 * dur_ph) & (np.abs(phase - 0.5) <= 3.0 * dur_ph)
    # Exclude primary transit
    not_prim = (phase > 1.5 * dur_ph) & (phase < 1.0 - 1.5 * dur_ph)
    oot_sec &= not_prim

    sec_depth_ppm, sec_snr = np.nan, np.nan
    if np.sum(in_sec) >= 5 and np.sum(oot_sec) >= 15:
        base = float(np.median(flux[oot_sec]))
        sig = max(1.4826 * float(np.median(np.abs(flux[oot_sec] - base))), 1e-6)
        d = base - float(np.mean(flux[in_sec]))
        sec_depth_ppm = float(d * 1e6)
        sec_snr = float(d / (sig / np.sqrt(np.sum(in_sec))))

    # Scan out-of-transit phase [0.12, 0.88] for eccentric secondary eclipses
    oot_all = flux[not_prim]
    if len(oot_all) < 30:
        return sec_depth_ppm, sec_snr, np.nan, np.nan

    global_base = float(np.median(oot_all))
    global_sig = max(1.4826 * float(np.median(np.abs(oot_all - global_base))), 1e-6)

    best_ph, best_snr = np.nan, 0.0
    step = max(dur_ph * 0.5, 0.01)
    p_start = max(0.10, 2.0 * dur_ph)
    p_end = min(0.90, 1.0 - 2.0 * dur_ph)
    if p_end > p_start:
        for ph0 in np.arange(p_start, p_end, step):
            m = np.abs(phase - ph0) <= 0.45 * dur_ph
            cnt = int(np.sum(m))
            if cnt < 5:
                continue
            d = global_base - float(np.mean(flux[m]))
            snr = d / (global_sig / np.sqrt(cnt))
            if snr > best_snr:
                best_snr = float(snr)
                best_ph = float(ph0)

    return sec_depth_ppm, sec_snr, best_ph, best_snr


def run_tpf_pixel_vet(
    tic_id: int,
    ra: float,
    dec: float,
    transit_centers: np.ndarray,
    duration_days: float,
    preferred_sector: Optional[int] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> PixelVetResult:
    """
    Download a TESS Target Pixel File (TPF) and perform pixel-level vetting:
      1. In-Transit vs Out-of-Transit difference image (where light disappeared on the detector)
      2. Distance from target WCS position to difference-image center-of-light
      3. Direct in-aperture flux-weighted centroid shift during transit
      4. In-aperture vs background-pixel fractional dip ratio
    """
    res = PixelVetResult()
    tpf = fetch_tpf(tic_id, sector=preferred_sector, cache_dir=cache_dir)
    if tpf is None:
        res.status = "SKIPPED"
        res.note = "TPF unavailable on MAST for requested sector"
        return res

    res.sector = int(tpf.sector) if hasattr(tpf, "sector") and tpf.sector is not None else -1

    try:
        t = np.asarray(tpf.time.value, dtype=float)
        cube = np.asarray(tpf.flux.value, dtype=float)  # (N_time, N_row, N_col)
        ap_mask = np.asarray(tpf.pipeline_mask, dtype=bool)
        if ap_mask.sum() == 0:
            # Fallback to central 3x3 pixels
            nr, nc = cube.shape[1], cube.shape[2]
            ap_mask = np.zeros((nr, nc), dtype=bool)
            ap_mask[nr // 2 - 1 : nr // 2 + 2, nc // 2 - 1 : nc // 2 + 2] = True
    except Exception as exc:
        res.status = "SKIPPED"
        res.note = f"Could not parse TPF cube: {exc}"
        return res

    # Identify in-transit and local out-of-transit cadences within this TPF's time range
    in_mask = np.zeros(len(t), dtype=bool)
    oot_mask = np.zeros(len(t), dtype=bool)
    for tc in transit_centers:
        if tc < t[0] - duration_days or tc > t[-1] + duration_days:
            continue
        dt = np.abs(t - tc)
        in_mask |= dt <= 0.42 * duration_days
        oot_mask |= (dt >= 1.2 * duration_days) & (dt <= 4.0 * duration_days)
    oot_mask &= ~in_mask

    # Keep cadences with finite aperture sum
    ap_flux = np.nansum(cube[:, ap_mask], axis=1)
    good_cad = np.isfinite(ap_flux) & (ap_flux > 0)
    in_mask &= good_cad
    oot_mask &= good_cad

    res.n_in_cadences = int(np.sum(in_mask))
    res.n_oot_cadences = int(np.sum(oot_mask))
    if res.n_in_cadences < 5 or res.n_oot_cadences < 15:
        res.status = "SKIPPED"
        res.note = f"Insufficient in/oot cadences in Sector {res.sector} TPF (in={res.n_in_cadences}, oot={res.n_oot_cadences})"
        return res

    # Target pixel position via TPF WCS
    nr, nc = cube.shape[1], cube.shape[2]
    target_col, target_row = (nc - 1) / 2.0, (nr - 1) / 2.0
    if np.isfinite(ra) and np.isfinite(dec) and getattr(tpf, "wcs", None) is not None:
        try:
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            sc = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
            px, py = tpf.wcs.world_to_pixel(sc)
            if np.isfinite(px) and np.isfinite(py):
                target_col, target_row = float(px), float(py)
        except Exception:
            pass
    res.target_col = target_col
    res.target_row = target_row

    # 1. Difference image: OOT median - IT median (positive = light lost during transit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oot_img = np.nanmedian(cube[oot_mask], axis=0)
        it_img = np.nanmedian(cube[in_mask], axis=0)
    diff_img = oot_img - it_img

    res.oot_image = oot_img
    res.diff_image = diff_img
    res.pipeline_mask = ap_mask
    res.available = True

    # Find peak pixel of difference image (within finite pixels)
    diff_clean = np.where(np.isfinite(diff_img), diff_img, -np.inf)
    peak_row, peak_col = np.unravel_index(int(np.argmax(diff_clean)), diff_clean.shape)
    res.diff_peak_row = float(peak_row)
    res.diff_peak_col = float(peak_col)

    # Flux-weighted centroid of positive diff_img in a 5x5 box around peak
    r0, r1 = max(0, peak_row - 2), min(nr, peak_row + 3)
    c0, c1 = max(0, peak_col - 2), min(nc, peak_col + 3)
    sub = np.clip(np.nan_to_num(diff_img[r0:r1, c0:c1], nan=0.0), 0.0, None)
    sub_sum = float(np.sum(sub))
    if sub_sum > 0:
        rr, cc = np.mgrid[r0:r1, c0:c1]
        d_row = float(np.sum(sub * rr) / sub_sum)
        d_col = float(np.sum(sub * cc) / sub_sum)
    else:
        d_row, d_col = float(peak_row), float(peak_col)

    res.diff_centroid_row = d_row
    res.diff_centroid_col = d_col
    res.diff_offset_pix = float(np.hypot(d_col - target_col, d_row - target_row))
    res.diff_offset_arcsec = res.diff_offset_pix * TESS_PIXEL_SCALE_ARCSEC

    # 2. Direct in-aperture flux-weighted centroid shift (in-transit vs OOT)
    rows_grid, cols_grid = np.mgrid[0:nr, 0:nc]
    ap_rows = rows_grid[ap_mask]
    ap_cols = cols_grid[ap_mask]

    def _cadence_centroids(mask):
        sub_flux = np.nan_to_num(cube[mask][:, ap_mask], nan=0.0)
        tot = np.sum(sub_flux, axis=1)
        valid = tot > 0
        cx = np.sum(sub_flux[valid] * ap_cols[None, :], axis=1) / tot[valid]
        cy = np.sum(sub_flux[valid] * ap_rows[None, :], axis=1) / tot[valid]
        return cx, cy

    cx_in, cy_in = _cadence_centroids(in_mask)
    cx_oot, cy_oot = _cadence_centroids(oot_mask)
    if len(cx_in) >= 5 and len(cx_oot) >= 15:
        dx = float(np.mean(cx_in) - np.mean(cx_oot))
        dy = float(np.mean(cy_in) - np.mean(cy_oot))
        err_x = np.hypot(np.std(cx_in) / np.sqrt(len(cx_in)), np.std(cx_oot) / np.sqrt(len(cx_oot)))
        err_y = np.hypot(np.std(cy_in) / np.sqrt(len(cy_in)), np.std(cy_oot) / np.sqrt(len(cy_oot)))
        shift_pix = float(np.hypot(dx, dy))
        shift_err = float(np.hypot(err_x, err_y)) if (err_x > 0 or err_y > 0) else 1e-6
        res.flux_centroid_shift_pix = shift_pix
        res.flux_centroid_shift_arcsec = shift_pix * TESS_PIXEL_SCALE_ARCSEC
        res.flux_centroid_shift_sigma = shift_pix / max(shift_err, 1e-7)

    # 3. In-aperture vs outside-aperture (background) fractional dip check
    in_ap_oot = float(np.nansum(oot_img[ap_mask]))
    in_ap_diff = float(np.nansum(diff_img[ap_mask]))
    bg_mask = ~ap_mask
    bg_oot = float(np.nansum(oot_img[bg_mask]))
    bg_diff = float(np.nansum(diff_img[bg_mask]))

    if in_ap_oot > 0:
        res.in_aperture_depth_ppm = (in_ap_diff / in_ap_oot) * 1e6
    if bg_oot > 0:
        res.bg_aperture_depth_ppm = (bg_diff / bg_oot) * 1e6

    # Decision rules for Layer 5
    # NOTE: for shallow (<1500 ppm) dips, single-sector diff-image peak can be noisy;
    # use both diff-image offset and centroid shift significance thoughtfully.
    is_shallow = np.isfinite(res.in_aperture_depth_ppm) and res.in_aperture_depth_ppm < 1500.0
    bg_dominated = (
        np.isfinite(res.bg_aperture_depth_ppm)
        and np.isfinite(res.in_aperture_depth_ppm)
        and res.in_aperture_depth_ppm > 0
        and res.bg_aperture_depth_ppm > 1.5 * res.in_aperture_depth_ppm
        and res.bg_aperture_depth_ppm > 500.0
    )

    if bg_dominated:
        res.status = "FAIL"
        res.note = (
            f"Background pixels dip deeper ({res.bg_aperture_depth_ppm:.0f} ppm) than target aperture "
            f"({res.in_aperture_depth_ppm:.0f} ppm) — likely off-target BEB or scattered light"
        )
    elif res.diff_offset_pix > 1.5 and (not is_shallow or (np.isfinite(res.flux_centroid_shift_sigma) and res.flux_centroid_shift_sigma > 4.0)):
        res.status = "FAIL"
        res.note = (
            f"Difference image offset {res.diff_offset_pix:.2f} pix ({res.diff_offset_arcsec:.1f}\") "
            f"from target; centroid shift {res.flux_centroid_shift_sigma:.1f}σ — likely Background Eclipsing Binary"
        )
    elif np.isfinite(res.flux_centroid_shift_sigma) and res.flux_centroid_shift_sigma > 4.5 and res.flux_centroid_shift_arcsec > 3.0:
        res.status = "FAIL"
        res.note = (
            f"Significant centroid shift {res.flux_centroid_shift_arcsec:.1f}\" ({res.flux_centroid_shift_sigma:.1f}σ) "
            f"during transit — likely blended nearby eclipsing star"
        )
    elif res.diff_offset_pix > 1.0 or (np.isfinite(res.flux_centroid_shift_sigma) and res.flux_centroid_shift_sigma > 3.0):
        res.status = "CAUTION"
        res.note = (
            f"Mild pixel/centroid offset (diff={res.diff_offset_pix:.2f} pix / {res.diff_offset_arcsec:.1f}\", "
            f"centroid={res.flux_centroid_shift_sigma:.1f}σ); check nearby Gaia stars"
        )
    else:
        res.status = "PASS"
        res.note = (
            f"On-target in Sector {res.sector} TPF (diff offset {res.diff_offset_pix:.2f} pix / "
            f"{res.diff_offset_arcsec:.1f}\", centroid shift {res.flux_centroid_shift_sigma:.1f}σ)"
        )

    return res


def _choose_best_tpf_sector(lc: TargetLightCurve, transit_centers: np.ndarray) -> Optional[int]:
    """Select the sector containing the most observed transits for TPF pixel vetting."""
    if not lc.sectors or len(transit_centers) == 0:
        return lc.sectors[0] if lc.sectors else None
    best_sec, best_cnt = lc.sectors[0], -1
    for sec in lc.sectors:
        sec_t = lc.time[lc.sector_arr == sec]
        if len(sec_t) == 0:
            continue
        cnt = int(np.sum((transit_centers >= sec_t[0]) & (transit_centers <= sec_t[-1])))
        if cnt > best_cnt:
            best_cnt = cnt
            best_sec = sec
    return best_sec


def vet_periodic_candidate(
    cand: PeriodicCandidate,
    lc: TargetLightCurve,
    flat_time: np.ndarray,
    flat_flux: np.ndarray,
    meta: TargetMetadata,
    run_pixel_check: bool = True,
    run_catalog_check: bool = True,
    catalogs_cache: Optional[dict] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> VettingReport:
    """Run the complete 5-layer vetting gauntlet on a periodic TLS candidate."""
    rep = VettingReport(tic_id=cand.tic_id, mode="periodic", overall_verdict="PROMISING", score=100.0)
    score = 100.0

    # --- Layer 1: Signal Quality, Harmonics & Single-Event Dominance ---
    tess_orbit = 13.70
    near_harm = any(abs(cand.period - h) / h < 0.025 for h in (tess_orbit / 2.0, tess_orbit, 2.0 * tess_orbit))
    rep.near_tess_orbit_harmonic = near_harm

    valid_snrs = cand.snr_per_transit[np.isfinite(cand.snr_per_transit) & (cand.snr_per_transit > 0)]
    if len(valid_snrs) >= 3 and np.sum(valid_snrs ** 2) > 0:
        max_frac = float(np.max(valid_snrs) / np.sqrt(np.sum(valid_snrs ** 2)))
    else:
        max_frac = np.nan
    rep.max_single_transit_frac = max_frac

    if cand.sde < 7.0 or cand.snr < 7.0:
        rep.layer1_status = "CAUTION"
        rep.layer1_note = f"Borderline signal strength (SDE={cand.sde:.1f}, SNR={cand.snr:.1f})"
        score -= 15.0
    elif np.isfinite(max_frac) and max_frac > 0.85:
        rep.layer1_status = "FAIL"
        rep.layer1_note = f"Signal dominated by 1 transit (max transit = {max_frac*100:.0f}% of total SNR — likely glitch or single event)"
        rep.flags.append("SINGLE_TRANSIT_DOMINATED")
        score -= 35.0
    elif near_harm:
        rep.layer1_status = "CAUTION"
        rep.layer1_note = f"Period {cand.period:.3f} d is near TESS 13.7d orbit harmonic — verify not scattered light"
        rep.flags.append("NEAR_TESS_ORBIT")
        score -= 10.0
    else:
        rep.layer1_status = "PASS"
        rep.layer1_note = f"Strong periodic detection: SDE={cand.sde:.1f}, SNR={cand.snr:.1f}, N={cand.distinct_transit_count} transits"

    # --- Layer 2: Odd vs. Even Transit Depths ---
    odd_ppm, even_ppm, oe_sig = compute_odd_even(flat_time, flat_flux, cand.period, cand.t0, cand.duration)
    rep.odd_depth_ppm = odd_ppm
    rep.even_depth_ppm = even_ppm
    # Combine direct measurement and TLS odd_even_mismatch conservatively
    eff_oe = oe_sig if np.isfinite(oe_sig) else cand.odd_even_mismatch
    rep.odd_even_sigma = float(eff_oe) if np.isfinite(eff_oe) else np.nan

    if np.isfinite(rep.odd_even_sigma):
        if rep.odd_even_sigma > 3.5:
            rep.layer2_status = "FAIL"
            rep.layer2_note = (
                f"Odd/Even depth mismatch = {rep.odd_even_sigma:.1f}σ "
                f"(odd={odd_ppm:.0f} ppm vs even={even_ppm:.0f} ppm) — likely Eclipsing Binary at 2x period"
            )
            rep.flags.append("ODD_EVEN_MISMATCH")
            score -= 40.0
        elif rep.odd_even_sigma > 2.5:
            rep.layer2_status = "CAUTION"
            rep.layer2_note = f"Mild Odd/Even difference ({rep.odd_even_sigma:.1f}σ: odd={odd_ppm:.0f}, even={even_ppm:.0f} ppm)"
            score -= 10.0
        else:
            rep.layer2_status = "PASS"
            rep.layer2_note = f"Consistent Odd/Even depths ({rep.odd_even_sigma:.1f}σ: odd={odd_ppm:.0f}, even={even_ppm:.0f} ppm)"
    else:
        rep.layer2_status = "CAUTION"
        rep.layer2_note = "Insufficient transits for Odd/Even test"
        score -= 5.0

    # --- Layer 3: Secondary Eclipse & Out-of-Transit Phase Check ---
    sec_ppm, sec_snr, max_oot_ph, max_oot_snr = compute_secondary_eclipse(
        flat_time, flat_flux, cand.period, cand.t0, cand.duration
    )
    rep.secondary_depth_ppm = sec_ppm
    rep.secondary_snr = sec_snr
    rep.max_oot_dip_phase = max_oot_ph
    rep.max_oot_dip_snr = max_oot_snr

    sec_fail = (
        np.isfinite(sec_snr)
        and sec_snr > 4.5
        and np.isfinite(sec_ppm)
        and sec_ppm > 0.12 * cand.depth_ppm
        and sec_ppm > 250.0
    )
    ecc_sec_fail = (
        np.isfinite(max_oot_snr)
        and max_oot_snr > 5.5
        and cand.snr > 0
        and max_oot_snr > 0.25 * cand.snr
    )
    # Check for sinusoidal/starspot crests (both full-phase and near-transit shoulders)
    phase_all = ((flat_time - cand.t0) / cand.period) % 1.0
    dur_ph = cand.duration / cand.period
    oot_mask_l3 = (phase_all > max(0.08, 1.5 * dur_ph)) & (phase_all < min(0.92, 1.0 - 1.5 * dur_ph))
    sinusoid_fail = False
    oot_crest_ratio = 0.0
    if np.sum(oot_mask_l3) >= 40 and cand.depth_ppm > 0:
        edges = np.linspace(0.08, 0.92, 22)
        bmeds = [
            float(np.median(flat_flux[oot_mask_l3 & (phase_all >= edges[i]) & (phase_all < edges[i + 1])]))
            for i in range(len(edges) - 1)
            if np.sum(oot_mask_l3 & (phase_all >= edges[i]) & (phase_all < edges[i + 1])) >= 5
        ]
        if len(bmeds) >= 8:
            crest_ppm = (float(np.max(bmeds)) - float(np.median(bmeds))) * 1e6
            oot_crest_ratio = crest_ppm / cand.depth_ppm
            if oot_crest_ratio > 0.45 and crest_ppm > 200.0:
                sinusoid_fail = True

    # Also check local shoulders immediately flanking ingress/egress (catches high-harmonic starspot waves!)
    if not sinusoid_fail and cand.depth_ppm > 0:
        ep_l3 = np.round((flat_time - cand.t0) / cand.period)
        dt_l3 = flat_time - (cand.t0 + ep_l3 * cand.period)
        sh_m = (np.abs(dt_l3) >= 0.9 * cand.duration) & (np.abs(dt_l3) <= 3.5 * cand.duration)
        if np.sum(sh_m) >= 30:
            sh_edges = np.linspace(-3.5 * cand.duration, 3.5 * cand.duration, 19)
            sh_meds = [
                float(np.median(flat_flux[sh_m & (dt_l3 >= sh_edges[i]) & (dt_l3 < sh_edges[i + 1])]))
                for i in range(len(sh_edges) - 1)
                if np.sum(sh_m & (dt_l3 >= sh_edges[i]) & (dt_l3 < sh_edges[i + 1])) >= 5
            ]
            if len(sh_meds) >= 6:
                sh_crest_ppm = (float(np.max(sh_meds)) - 1.0) * 1e6
                sh_ratio = sh_crest_ppm / cand.depth_ppm
                if sh_ratio > 0.50 and sh_crest_ppm > 200.0:
                    sinusoid_fail = True
                    oot_crest_ratio = max(oot_crest_ratio, sh_ratio)

    if sinusoid_fail:
        rep.layer3_status = "FAIL"
        rep.layer3_note = f"Sinusoidal/starspot modulation (OOT crest = {oot_crest_ratio*100:.0f}% of dip depth — not a flat-baseline transit)"
        rep.flags.append("SINUSOIDAL_WAVE")
        score -= 45.0
    elif sec_fail:
        rep.layer3_status = "FAIL"
        rep.layer3_note = f"Secondary eclipse detected at phase 0.5 (depth={sec_ppm:.0f} ppm, SNR={sec_snr:.1f}) — Eclipsing Binary"
        rep.flags.append("SECONDARY_ECLIPSE")
        score -= 45.0
    elif ecc_sec_fail:
        rep.layer3_status = "CAUTION"
        rep.layer3_note = f"Out-of-transit dip at phase {max_oot_ph:.2f} (SNR={max_oot_snr:.1f}) — check eccentric secondary or extra planet"
        rep.flags.append("OOT_DIP")
        score -= 15.0
    else:
        rep.layer3_status = "PASS"
        sec_str = f"{sec_snr:.1f}" if np.isfinite(sec_snr) else "n/a"
        rep.layer3_note = f"No secondary eclipse (phase 0.5 SNR={sec_str}, max OOT SNR={max_oot_snr:.1f})"

    # --- Layer 4: Physical Plausibility (Radius, Duration, U vs V Trapezoid) ---
    rep.rp_earth_corr = cand.rp_earth
    t_max = _compute_keplerian_max_duration(cand.period, meta.r_star, meta.m_star, cand.rp_rs)
    rep.duration_ratio = float(cand.duration / t_max) if (np.isfinite(t_max) and t_max > 0) else np.nan

    # Fit trapezoid to phase-folded transit
    epoch_num = np.round((flat_time - cand.t0) / cand.period)
    dt_fold = flat_time - (cand.t0 + epoch_num * cand.period)
    _, _, flat_frac = fit_trapezoid_shape(dt_fold, flat_flux, cand.depth_ppm * 1e-6, cand.duration)
    rep.t23_over_t14 = flat_frac

    l4_issues = []
    l4_fail = False
    if np.isfinite(rep.rp_earth_corr) and rep.rp_earth_corr > 22.0:
        l4_fail = True
        l4_issues.append(f"Oversized Rp={rep.rp_earth_corr:.1f} Re (>22 Re -> likely stellar companion)")
        rep.flags.append("OVERSIZED_RADIUS")
        score -= 40.0
    elif np.isfinite(rep.rp_earth_corr) and rep.rp_earth_corr > 15.0:
        l4_issues.append(f"Large Rp={rep.rp_earth_corr:.1f} Re (inflated giant / brown dwarf regime)")
        score -= 10.0

    if np.isfinite(rep.duration_ratio) and rep.duration_ratio > 2.2:
        l4_issues.append(f"Duration {rep.duration_ratio:.2f}x circular max (possible giant blend or high eccentricity)")
        rep.flags.append("LONG_DURATION")
        score -= 12.0

    if np.isfinite(flat_frac) and flat_frac < 0.12 and cand.depth_ppm > 3000.0:
        l4_issues.append(f"V-shaped deep transit (T23/T14={flat_frac:.2f} -> grazing EB risk)")
        rep.flags.append("V_SHAPED")
        score -= 20.0
    elif np.isfinite(flat_frac) and flat_frac < 0.15:
        l4_issues.append(f"Mildly V-shaped (T23/T14={flat_frac:.2f})")
        score -= 5.0

    if l4_fail:
        rep.layer4_status = "FAIL"
        rep.layer4_note = "; ".join(l4_issues)
    elif l4_issues:
        rep.layer4_status = "CAUTION"
        rep.layer4_note = "; ".join(l4_issues)
    else:
        rep.layer4_status = "PASS"
        shape_str = f"T23/T14={flat_frac:.2f} (U-shaped)" if np.isfinite(flat_frac) else "shape n/a"
        dur_str = f"dur={rep.duration_ratio:.2f}x max" if np.isfinite(rep.duration_ratio) else ""
        rep.layer4_note = f"Planetary Rp={rep.rp_earth_corr:.2f} Re, {shape_str} {dur_str}".strip()

    # --- Layer 5: TPF Pixel-Level Vetting ---
    if run_pixel_check:
        best_sec = _choose_best_tpf_sector(lc, cand.transit_times)
        px = run_tpf_pixel_vet(
            tic_id=cand.tic_id,
            ra=meta.ra,
            dec=meta.dec,
            transit_centers=cand.transit_times,
            duration_days=cand.duration,
            preferred_sector=best_sec,
            cache_dir=cache_dir,
        )
        rep.pixel_vet = px
        rep.layer5_status = px.status
        rep.layer5_note = px.note
        if px.status == "FAIL":
            rep.flags.append("PIXEL_OFF_TARGET")
            score -= 45.0
        elif px.status == "CAUTION":
            score -= 12.0

    # --- Catalog & Neighbor Audit ---
    if run_catalog_check:
        cat = check_target_catalogs(
            cand.tic_id,
            ra=meta.ra,
            dec=meta.dec,
            catalogs=catalogs_cache,
            query_external=True,
            cache_dir=cache_dir,
        )
        rep.catalog_check = cat
        if any("EB" in str(m.get("type", "")) or "EA" in str(m.get("type", "")) or "EW" in str(m.get("type", "")) for m in cat.vsx_matches):
            rep.flags.append("NEARBY_VSX_EB")
            score -= 25.0
        if np.isfinite(cat.gaia_host_ruwe) and cat.gaia_host_ruwe > 1.4:
            rep.flags.append("HIGH_GAIA_RUWE")
            score -= 10.0

    # Final Verdict
    rep.score = float(np.clip(score, 0.0, 100.0))
    statuses = [rep.layer1_status, rep.layer2_status, rep.layer3_status, rep.layer4_status, rep.layer5_status]
    n_fail = sum(1 for s in statuses if s == "FAIL")
    n_caution = sum(1 for s in statuses if s == "CAUTION")

    if n_fail >= 1 or rep.score < 45.0:
        rep.overall_verdict = "LIKELY FALSE POSITIVE"
    elif n_caution == 0 and rep.score >= 85.0:
        rep.overall_verdict = "STRONG CANDIDATE"
    elif rep.score >= 65.0:
        rep.overall_verdict = "PROMISING"
    else:
        rep.overall_verdict = "CAUTION"

    return rep


def vet_single_transit_candidate(
    cand: SingleTransitCandidate,
    flat_time: np.ndarray,
    flat_flux: np.ndarray,
    meta: TargetMetadata,
    run_pixel_check: bool = True,
    run_catalog_check: bool = True,
    catalogs_cache: Optional[dict] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> VettingReport:
    """Vet an isolated single-transit (long-period) candidate."""
    rep = VettingReport(tic_id=cand.tic_id, mode="single", overall_verdict="PROMISING", score=100.0)
    score = 100.0

    # Layer 1: Signal & symmetry
    if cand.snr < 8.5:
        rep.layer1_status = "CAUTION"
        rep.layer1_note = f"Moderate single-transit SNR={cand.snr:.1f} (white={cand.white_snr:.1f})"
        score -= 15.0
    else:
        rep.layer1_status = "PASS"
        duo_note = f" [DUO-TRANSIT match dT={cand.duo_dt_days:.2f}d!]" if cand.duo_dt_days else ""
        rep.layer1_note = (
            f"Clean single dip: SNR={cand.snr:.1f}, depth={cand.depth_ppm:.0f} ppm, "
            f"dur={cand.duration_days*24:.1f}h, sym={cand.symmetry_ratio:.2f}{duo_note}"
        )

    rep.layer2_status = "SKIPPED"
    rep.layer2_note = "Single transit — Odd/Even N/A"
    rep.layer3_status = "SKIPPED"
    rep.layer3_note = "Single transit — Secondary phase N/A"

    # Layer 4: Radius & Trapezoid U-vs-V shape
    rep.rp_earth_corr = cand.rp_earth
    dt_local = flat_time - cand.t0
    _, _, flat_frac = fit_trapezoid_shape(dt_local, flat_flux, cand.depth_ppm * 1e-6, cand.duration_days)
    rep.t23_over_t14 = flat_frac

    if np.isfinite(cand.rp_earth) and cand.rp_earth > 22.0:
        rep.layer4_status = "FAIL"
        rep.layer4_note = f"Oversized Rp={cand.rp_earth:.1f} Re (>22 Re -> likely long-period EB)"
        rep.flags.append("OVERSIZED_RADIUS")
        score -= 45.0
    elif np.isfinite(flat_frac) and flat_frac < 0.15 and cand.depth_ppm > 3000.0:
        rep.layer4_status = "CAUTION"
        rep.layer4_note = f"V-shaped single dip (T23/T14={flat_frac:.2f}, Rp={cand.rp_earth:.1f} Re)"
        rep.flags.append("V_SHAPED")
        score -= 20.0
    else:
        rep.layer4_status = "PASS"
        shape_str = f"T23/T14={flat_frac:.2f}" if np.isfinite(flat_frac) else "n/a"
        rep.layer4_note = f"Planetary Rp={cand.rp_earth:.2f} Re, shape {shape_str}"

    # Layer 5: TPF Pixel Check at exact single-transit epoch
    if run_pixel_check:
        px = run_tpf_pixel_vet(
            tic_id=cand.tic_id,
            ra=meta.ra,
            dec=meta.dec,
            transit_centers=np.array([cand.t0]),
            duration_days=cand.duration_days,
            preferred_sector=cand.sector if cand.sector > 0 else None,
            cache_dir=cache_dir,
        )
        rep.pixel_vet = px
        rep.layer5_status = px.status
        rep.layer5_note = px.note
        if px.status == "FAIL":
            rep.flags.append("PIXEL_OFF_TARGET")
            score -= 45.0
        elif px.status == "CAUTION":
            score -= 12.0

    if run_catalog_check:
        cat = check_target_catalogs(
            cand.tic_id,
            ra=meta.ra,
            dec=meta.dec,
            catalogs=catalogs_cache,
            query_external=True,
            cache_dir=cache_dir,
        )
        rep.catalog_check = cat
        if any("EB" in str(m.get("type", "")) or "EA" in str(m.get("type", "")) for m in cat.vsx_matches):
            rep.flags.append("NEARBY_VSX_EB")
            score -= 25.0

    rep.score = float(np.clip(score, 0.0, 100.0))
    n_fail = sum(1 for s in (rep.layer1_status, rep.layer4_status, rep.layer5_status) if s == "FAIL")
    if n_fail >= 1 or rep.score < 45.0:
        rep.overall_verdict = "LIKELY FALSE POSITIVE"
    elif rep.score >= 85.0:
        rep.overall_verdict = "STRONG CANDIDATE"
    elif rep.score >= 65.0:
        rep.overall_verdict = "PROMISING"
    else:
        rep.overall_verdict = "CAUTION"

    return rep
