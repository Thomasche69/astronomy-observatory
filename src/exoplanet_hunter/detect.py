"""Detrending, iterative Transit Least Squares (TLS), and single-transit dip detection."""

from __future__ import annotations

import logging
import os
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

R_SUN_OVER_R_EARTH = 109.076


@dataclass
class PeriodicCandidate:
    tic_id: int
    rank: int                      # 1 = strongest signal, 2 = second after masking, etc.
    period: float                  # days
    t0: float                      # mid-transit epoch (BTJD)
    duration: float                # transit duration (days)
    depth_ppm: float               # transit depth in parts per million
    sde: float                     # TLS Signal Detection Efficiency
    snr: float                     # TLS total SNR
    transit_count: int
    distinct_transit_count: int
    odd_even_mismatch: float       # sigma
    rp_rs: float
    rp_earth: float                # estimated radius (Earth radii, dilution-corrected)
    transit_times: np.ndarray = field(default_factory=lambda: np.array([]))
    snr_per_transit: np.ndarray = field(default_factory=lambda: np.array([]))
    periods_grid: np.ndarray = field(default_factory=lambda: np.array([]))
    power_grid: np.ndarray = field(default_factory=lambda: np.array([]))
    folded_phase: np.ndarray = field(default_factory=lambda: np.array([]))
    folded_y: np.ndarray = field(default_factory=lambda: np.array([]))
    model_folded_phase: np.ndarray = field(default_factory=lambda: np.array([]))
    model_folded_model: np.ndarray = field(default_factory=lambda: np.array([]))


@dataclass
class SingleTransitCandidate:
    tic_id: int
    t0: float                      # dip center (BTJD)
    duration_days: float           # best-fit box duration (days)
    depth_ppm: float
    snr: float                     # red-noise-aware local SNR
    white_snr: float
    n_in_transit: int
    rp_earth: float
    symmetry_ratio: float          # |left_depth - right_depth| / depth (0 = perfectly symmetric)
    baseline_step_ratio: float     # |left_base - right_base| / depth (0 = flat baseline)
    sector: int = -1
    duo_partner_t0: Optional[float] = None
    duo_dt_days: Optional[float] = None


def _prewhiten_rapid_rotation(
    time: np.ndarray,
    flux: np.ndarray,
    min_period: float = 0.16,
    max_period: float = 2.5,
    power_threshold: float = 0.08,
) -> tuple[np.ndarray, Optional[float]]:
    """
    Detect and subtract rapid sinusoidal starspot rotation (P_rot < 2.5 d) per sector chunk
    using downward-masked 2-harmonic Lomb-Scargle modeling.
    Symmetry guard ensures real downward-only planetary transits are NEVER subtracted!
    """
    from astropy.timeseries import LombScargle

    t = np.asarray(time, dtype=float)
    f = np.asarray(flux, dtype=float).copy()
    if len(t) < 200:
        return f, None

    # Split into sector-scale chunks (gaps > 3 days) so evolving starspot phases/amplitudes are modeled cleanly
    gap_idx = np.where(np.diff(t) > 3.0)[0] + 1
    chunks = np.split(np.arange(len(t)), gap_idx)
    detected_periods = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx in chunks:
            if len(idx) < 200:
                continue
            tc = t[idx]
            fc = f[idx]
            span = tc[-1] - tc[0]
            if span < 3.0:
                continue

            # Check if variability is symmetric (starspot wave has bright crests AND dark troughs)
            med = float(np.median(fc))
            resid = fc - med
            pos_amp = float(np.percentile(resid, 95))
            neg_amp = float(-np.percentile(resid, 5))
            if neg_amp <= 1e-5:
                continue
            sym = pos_amp / neg_amp
            if not (0.55 <= sym <= 1.85):
                continue

            # Search up to 2 dominant sinusoidal rotation periods (handles differential rotation / two active longitudes)
            cur = fc.copy()
            for _ in range(2):
                ls = LombScargle(tc, cur, nterms=3)
                freq, power = ls.autopower(
                    minimum_frequency=1.0 / min(max_period, span / 2.5),
                    maximum_frequency=1.0 / min_period,
                    samples_per_peak=6,
                )
                if len(power) == 0:
                    break
                best_i = int(np.nanargmax(power))
                best_pow = float(power[best_i])
                if not np.isfinite(best_pow) or best_pow < power_threshold:
                    break
                best_freq = float(freq[best_i])

                # Fit 3-harmonic sinusoid while masking >3-sigma downward outliers (protects sharp transits!)
                model_init = ls.model(tc, best_freq)
                r0 = cur - model_init
                sig = 1.4826 * float(np.median(np.abs(r0 - np.median(r0))))
                keep_fit = (r0 > -3.0 * sig) if sig > 0 else np.ones(len(cur), dtype=bool)
                if keep_fit.sum() < 100:
                    keep_fit = np.ones(len(cur), dtype=bool)

                ls_clean = LombScargle(tc[keep_fit], cur[keep_fit], nterms=3)
                model_clean = ls_clean.model(tc, best_freq)
                cur = cur / (model_clean / np.median(model_clean))
                detected_periods.append(1.0 / best_freq)

            f[idx] = cur

    prot_med = float(np.median(detected_periods)) if detected_periods else None
    return f, prot_med


def _trim_gap_edges(time: np.ndarray, min_gap_days: float = 0.12, trim_days: float = 0.18) -> np.ndarray:
    """Mask TESS thermal/scattered-light ramps immediately adjacent to downlink or momentum-dump gaps (>2.9 hr)."""
    n = len(time)
    keep = np.ones(n, dtype=bool)
    if n < 20 or trim_days <= 0:
        return keep
    dt = np.diff(time)
    gap_idx = np.where(dt > min_gap_days)[0]
    # Also trim start and end of entire series
    keep &= (time >= time[0] + trim_days) & (time <= time[-1] - trim_days)
    for gi in gap_idx:
        t_left = time[gi]
        t_right = time[gi + 1]
        keep &= ~((time > t_left - trim_days) & (time <= t_left))
        keep &= ~((time >= t_right) & (time < t_right + trim_days))
    return keep


def detrend_lightcurve(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    window_length: float = 0.5,
    break_tolerance: float = 0.25,
    edge_cutoff: float = 0.05,
    mask_flares: bool = True,
    prewhiten_rotation: bool = True,
    trim_gap_ramps: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Detrend stellar variability using wotan's Tukey biweight filter plus optional
    downward-masked Lomb-Scargle pre-whitening for rapid starspot rotators (P_rot < 2.5 d)
    and gap-edge thermal ramp trimming around TESS downlink gaps.
    Returns: (time_clean, flat_flux, flat_err, trend)
    """
    from wotan import flatten

    t = np.asarray(time, dtype=float)
    f = np.asarray(flux, dtype=float)
    fe = np.asarray(flux_err, dtype=float)

    if trim_gap_ramps and len(t) > 200:
        keep_gap = _trim_gap_edges(t, min_gap_days=0.12, trim_days=0.18)
        if keep_gap.sum() > 100:
            t, f, fe = t[keep_gap], f[keep_gap], fe[keep_gap]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if prewhiten_rotation and len(t) > 200:
            f, prot = _prewhiten_rapid_rotation(t, f)
            if prot is not None:
                logger.info("Pre-whitened rapid stellar rotation (P_rot ≈ %.3f d)", prot)

        if mask_flares and len(t) > 100:
            # First quick pass to identify positive flare excursions
            rough_flat, _ = flatten(
                t, f,
                method="biweight",
                window_length=window_length,
                edge_cutoff=0.0,
                break_tolerance=break_tolerance,
                return_trend=True,
            )
            valid_r = np.isfinite(rough_flat)
            if valid_r.sum() > 50:
                resid = rough_flat - 1.0
                sigma = 1.4826 * np.nanmedian(np.abs(resid[valid_r]))
                if sigma > 0:
                    flare_pts = valid_r & (resid > 4.0 * sigma)
                    if np.any(flare_pts):
                        # Mask each flare plus a 35-minute decay tail (0.025 d)
                        flare_times = t[flare_pts]
                        keep = np.ones(len(t), dtype=bool)
                        for ft in flare_times:
                            keep &= ~((t >= ft - 0.004) & (t <= ft + 0.025))
                        if keep.sum() > 100:
                            t, f, fe = t[keep], f[keep], fe[keep]

        flat_flux, trend = flatten(
            t, f,
            method="biweight",
            window_length=window_length,
            edge_cutoff=edge_cutoff,
            break_tolerance=break_tolerance,
            return_trend=True,
        )

    valid = np.isfinite(t) & np.isfinite(flat_flux) & np.isfinite(trend) & (trend > 0)
    t = t[valid]
    flat_flux = flat_flux[valid]
    trend = trend[valid]
    flat_err = fe[valid] / trend

    return t, flat_flux, flat_err, trend


def select_longest_contiguous_block(
    time: np.ndarray,
    max_gap_days: float = 45.0,
) -> np.ndarray:
    """Return boolean mask of the longest contiguous multi-sector observing stretch (avoids 2-year gap TLS explosion)."""
    if len(time) < 2:
        return np.ones(len(time), dtype=bool)
    gaps = np.where(np.diff(time) > max_gap_days)[0] + 1
    chunks = np.split(np.arange(len(time)), gaps)
    best_chunk = max(chunks, key=lambda idx: len(idx))
    mask = np.zeros(len(time), dtype=bool)
    mask[best_chunk] = True
    return mask


def run_fast_bls_prescreen(
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    period_min: float = 0.5,
    period_max: float = 45.0,
) -> dict:
    """
    Ultra-fast Astropy Cython BoxLeastSquares across the ENTIRE multi-year stitched light curve.
    Runs in ~1-3s even on 100k+ points across multi-year gaps so we never miss shallow multi-year planets.
    """
    from astropy.timeseries import BoxLeastSquares

    if len(time) < 200:
        return {"snr": 0.0, "period": np.nan, "t0": np.nan, "duration": np.nan, "depth_ppm": 0.0}

    baseline = float(time[-1] - time[0])
    p_max = min(float(period_max), max(period_min + 0.5, baseline / 2.2))
    if p_max <= period_min:
        return {"snr": 0.0, "period": np.nan, "t0": np.nan, "duration": np.nan, "depth_ppm": 0.0}

    # Moderate frequency grid (frequency_factor=5.0 keeps multi-year run under ~2s while still sensitive)
    durations = np.array([0.03, 0.05, 0.08, 0.12, 0.18, 0.25])
    durations = durations[durations < 0.4 * period_min]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bls = BoxLeastSquares(time, flux, flux_err)
        # Cap total evaluated periods to ~60k so multi-year curves stay blazingly fast
        freq_min = 1.0 / p_max
        freq_max = 1.0 / period_min
        df_nat = 0.04 / (baseline ** 2) * 3.0
        n_periods = int(min(60000, max(5000, (freq_max - freq_min) / max(df_nat, 1e-6))))
        periods = 1.0 / np.linspace(freq_max, freq_min, n_periods)
        res = bls.power(periods, durations, objective="snr")

    idx = int(np.nanargmax(res.power))
    return {
        "snr": float(res.power[idx]) if np.isfinite(res.power[idx]) else 0.0,
        "period": float(res.period[idx]),
        "t0": float(res.transit_time[idx]),
        "duration": float(res.duration[idx]),
        "depth_ppm": float(res.depth[idx] * 1e6),
    }


def run_iterative_tls(
    tic_id: int,
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    r_star: float = 1.0,
    m_star: float = 1.0,
    u_ld: tuple[float, float] = (0.4, 0.25),
    contratio: float = 0.0,
    max_planets: int = 4,
    sde_threshold: float = 7.0,
    snr_threshold: float = 6.5,
    period_min: float = 0.5,
    period_max: Optional[float] = None,
    n_transits_min: int = 2,
    oversampling_factor: int = 3,
    n_threads: Optional[int] = None,
) -> tuple[list[PeriodicCandidate], np.ndarray]:
    """
    Run iterative Transit Least Squares (detect -> mask -> re-search) to uncover
    single and multi-planet systems down to super-Earth depths.
    Returns (candidates, residual_mask) where residual_mask is True for unmasked points.
    """
    from transitleastsquares import transitleastsquares, transit_mask

    t_work = np.asarray(time, dtype=float)
    f_work = np.asarray(flux, dtype=float)
    fe_work = np.asarray(flux_err, dtype=float)
    unmasked_global = np.ones(len(t_work), dtype=bool)

    if len(t_work) < 100:
        return [], unmasked_global

    # Sanitize stellar params for TLS
    r_s = float(r_star) if (np.isfinite(r_star) and 0.08 <= r_star <= 50.0) else 1.0
    m_s = float(m_star) if (np.isfinite(m_star) and 0.08 <= m_star <= 50.0) else 1.0
    u_clean = (float(u_ld[0]), float(u_ld[1])) if (u_ld and all(np.isfinite(u_ld))) else (0.4, 0.25)
    dil_factor = np.sqrt(1.0 + max(0.0, float(contratio) if np.isfinite(contratio) else 0.0))

    baseline = float(t_work[-1] - t_work[0])
    max_allowed_p = max(period_min + 0.5, baseline / max(n_transits_min, 2) - 0.1)
    if period_max is None:
        p_max = min(max_allowed_p, 60.0)
    else:
        p_max = min(float(period_max), max_allowed_p)

    if p_max <= period_min:
        return [], unmasked_global

    if n_threads is None:
        n_threads = max(1, min(os.cpu_count() or 4, 12))

    candidates: list[PeriodicCandidate] = []
    cur_mask = np.ones(len(t_work), dtype=bool)

    for rank in range(1, max_planets + 1):
        t_cur = t_work[cur_mask]
        f_cur = f_work[cur_mask]
        fe_cur = fe_work[cur_mask]
        if len(t_cur) < 100:
            break

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = transitleastsquares(t_cur, f_cur, fe_cur)
                res = model.power(
                    R_star=r_s,
                    R_star_min=min(0.10, r_s * 0.5),
                    R_star_max=max(3.5, r_s * 1.5),
                    M_star=m_s,
                    M_star_min=min(0.10, m_s * 0.5),
                    M_star_max=max(2.5, m_s * 1.5),
                    u=u_clean,
                    period_min=period_min,
                    period_max=p_max,
                    n_transits_min=n_transits_min,
                    oversampling_factor=oversampling_factor,
                    use_threads=n_threads,
                    show_progress_bar=False,
                )
            except Exception as exc:
                logger.warning("TLS failed for TIC %s (iter %d): %s", tic_id, rank, exc)
                break

        sde = float(res.SDE) if np.isfinite(res.SDE) else 0.0
        snr = float(res.snr) if np.isfinite(res.snr) else 0.0
        distinct_cnt = int(res.distinct_transit_count) if res.distinct_transit_count is not None else 0

        if sde < sde_threshold or snr < snr_threshold or distinct_cnt < n_transits_min:
            break

        # NOTE: In TLS, res.depth is relative flux at mid-transit (e.g., 0.996 -> 4000 ppm dip)
        depth_frac = max(0.0, 1.0 - float(res.depth))
        depth_ppm = depth_frac * 1e6
        rp_rs = float(res.rp_rs) if (res.rp_rs is not None and np.isfinite(res.rp_rs)) else np.sqrt(depth_frac)
        rp_earth = r_s * np.sqrt(depth_frac) * dil_factor * R_SUN_OVER_R_EARTH

        odd_even = float(res.odd_even_mismatch) if (res.odd_even_mismatch is not None and np.isfinite(res.odd_even_mismatch)) else np.nan
        t_times = np.asarray(res.transit_times, dtype=float) if res.transit_times is not None else np.array([])
        snr_each = np.asarray(res.snr_per_transit, dtype=float) if res.snr_per_transit is not None else np.array([])

        cand = PeriodicCandidate(
            tic_id=int(tic_id),
            rank=rank,
            period=float(res.period),
            t0=float(res.T0),
            duration=float(res.duration),
            depth_ppm=float(depth_ppm),
            sde=sde,
            snr=snr,
            transit_count=int(res.transit_count),
            distinct_transit_count=distinct_cnt,
            odd_even_mismatch=odd_even,
            rp_rs=rp_rs,
            rp_earth=float(rp_earth),
            transit_times=t_times,
            snr_per_transit=snr_each,
            periods_grid=np.asarray(res.periods, dtype=float),
            power_grid=np.asarray(res.power, dtype=float),
            folded_phase=np.asarray(res.folded_phase, dtype=float),
            folded_y=np.asarray(res.folded_y, dtype=float),
            model_folded_phase=np.asarray(res.model_folded_phase, dtype=float),
            model_folded_model=np.asarray(res.model_folded_model, dtype=float),
        )
        candidates.append(cand)

        # Mask this signal's transits (width = 2.0 * duration) before next search iteration
        in_tr = transit_mask(t_work, cand.period, min(2.0 * cand.duration, 0.4 * cand.period), cand.t0)
        cur_mask &= ~in_tr
        unmasked_global &= ~in_tr

    return candidates, unmasked_global


def run_single_transit_scan(
    tic_id: int,
    time: np.ndarray,
    flux: np.ndarray,
    flux_err: np.ndarray,
    sector_arr: Optional[np.ndarray] = None,
    r_star: float = 1.0,
    contratio: float = 0.0,
    durations_hours: tuple[float, ...] = (1.5, 2.5, 4.0, 6.0, 9.0, 12.0),
    snr_threshold: float = 8.0,
    edge_trim_days: float = 0.30,
    max_candidates: int = 5,
) -> list[SingleTransitCandidate]:
    """
    Scan a detrended light curve for isolated single-transit (long-period) U-shaped dips
    that standard periodic BLS/TLS pipelines drop.
    Includes red-noise-aware SNR, gap-edge trimming, step/ramp rejection, and symmetry scoring.
    """
    t = np.asarray(time, dtype=float)
    f = np.asarray(flux, dtype=float)
    fe = np.asarray(flux_err, dtype=float)
    s_arr = np.asarray(sector_arr, dtype=int) if sector_arr is not None else np.full(len(t), -1, dtype=int)

    if len(t) < 200:
        return []

    r_s = float(r_star) if (np.isfinite(r_star) and 0.08 <= r_star <= 50.0) else 1.0
    dil_factor = np.sqrt(1.0 + max(0.0, float(contratio) if np.isfinite(contratio) else 0.0))

    # Split into continuous chunks at gaps > 0.10 days (2.4 hr) so downlink/desat gaps never sit inside a dip!
    dt_steps = np.diff(t)
    cadence_days = float(np.median(dt_steps[dt_steps < 0.05])) if np.any(dt_steps < 0.05) else (120.0 / 86400.0)
    gap_indices = np.where(dt_steps > 0.10)[0] + 1
    chunks = np.split(np.arange(len(t)), gap_indices)

    raw_hits: list[SingleTransitCandidate] = []

    for idx_chunk in chunks:
        if len(idx_chunk) < 100:
            continue
        tc = t[idx_chunk]
        fc = f[idx_chunk]
        fec = fe[idx_chunk]
        sc = s_arr[idx_chunk]

        t_start = tc[0] + edge_trim_days
        t_end = tc[-1] - edge_trim_days
        if t_end <= t_start + 0.5:
            continue

        # Estimate chunk-level correlated noise on ~30-min bins
        bin_w = 0.0208  # 30 minutes in days
        n_bins = int((tc[-1] - tc[0]) / bin_w)
        if n_bins >= 12:
            edges = np.linspace(tc[0], tc[-1], n_bins + 1)
            bin_idx = np.digitize(tc, edges) - 1
            bin_meds = [np.median(fc[bin_idx == b]) for b in range(n_bins) if np.sum(bin_idx == b) >= 4]
            sigma_30m = 1.4826 * np.median(np.abs(np.asarray(bin_meds) - np.median(bin_meds))) if len(bin_meds) >= 8 else 0.0
        else:
            sigma_30m = 0.0

        for dur_h in durations_hours:
            dur = dur_h / 24.0
            half_d = 0.5 * dur
            step = max(dur / 4.0, 0.015)
            grid = np.arange(t_start + half_d, t_end - half_d, step)
            min_in_pts = max(8, int(0.5 * dur / max(cadence_days, 1e-4)))

            for t0 in grid:
                in_m = (tc >= t0 - half_d) & (tc <= t0 + half_d)
                n_in = int(np.sum(in_m))
                if n_in < min_in_pts:
                    continue

                # Require baseline on BOTH left and right sides to kill step/ramp glitches
                left_b = (tc >= t0 - 3.0 * dur) & (tc <= t0 - 0.85 * dur)
                right_b = (tc >= t0 + 0.85 * dur) & (tc <= t0 + 3.0 * dur)
                if np.sum(left_b) < min_in_pts or np.sum(right_b) < min_in_pts:
                    continue

                base_mask = left_b | right_b
                f_base = fc[base_mask]
                f_in = fc[in_m]
                t_in = tc[in_m]

                med_left = float(np.median(fc[left_b]))
                med_right = float(np.median(fc[right_b]))
                base_med = float(np.median(f_base))
                depth = base_med - float(np.mean(f_in))

                if depth <= 0:
                    continue

                # Reject step functions (large jump between left & right baseline)
                step_ratio = abs(med_left - med_right) / depth
                if step_ratio > 0.40:
                    continue

                # Robust local scatter
                sig_mad = 1.4826 * float(np.median(np.abs(f_base - base_med)))
                sig_pt = max(sig_mad, float(np.median(fec[base_mask])), 1e-5)

                # Reject if there's a big flare/positive spike right next to the dip (detrend overshoot)
                if np.max(f_base - base_med) > max(5.5 * sig_pt, 0.8 * depth):
                    continue

                # White-noise and red-noise-aware SNR
                white_err = sig_pt / np.sqrt(n_in)
                white_snr = depth / white_err
                if white_snr < snr_threshold:
                    continue

                # Combine white noise with correlated 30-min red noise scaled by sqrt(number of 30m bins in dip)
                n_red_bins = max(1.0, dur / bin_w)
                red_err = sigma_30m / np.sqrt(n_red_bins)
                eff_err = np.hypot(white_err, red_err)
                red_snr = depth / max(eff_err, 1e-7)

                if red_snr < snr_threshold:
                    continue

                # Symmetry check: left half vs right half of the dip
                left_in = f_in[t_in < t0]
                right_in = f_in[t_in >= t0]
                if len(left_in) < 3 or len(right_in) < 3:
                    continue
                d_left = base_med - float(np.mean(left_in))
                d_right = base_med - float(np.mean(right_in))
                if d_left <= 0 or d_right <= 0:
                    continue
                sym_ratio = abs(d_left - d_right) / depth
                if sym_ratio > 0.60:
                    continue

                # Ensure dip isn't a 1-2 point deep spike dragging down the mean
                if (base_med - float(np.median(f_in))) < 0.45 * depth:
                    continue

                rp_earth = r_s * np.sqrt(depth) * dil_factor * R_SUN_OVER_R_EARTH
                sec_num = int(np.median(sc[in_m]))
                raw_hits.append(
                    SingleTransitCandidate(
                        tic_id=int(tic_id),
                        t0=float(t0),
                        duration_days=float(dur),
                        depth_ppm=float(depth * 1e6),
                        snr=float(red_snr),
                        white_snr=float(white_snr),
                        n_in_transit=n_in,
                        rp_earth=float(rp_earth),
                        symmetry_ratio=float(sym_ratio),
                        baseline_step_ratio=float(step_ratio),
                        sector=sec_num,
                    )
                )

    if not raw_hits:
        return []

    # Non-maximum suppression: keep strongest SNR peak within +/- 0.5 days
    raw_hits.sort(key=lambda c: c.snr, reverse=True)
    selected: list[SingleTransitCandidate] = []
    for hit in raw_hits:
        if all(abs(hit.t0 - prev.t0) > max(0.5, 1.5 * max(hit.duration_days, prev.duration_days)) for prev in selected):
            selected.append(hit)
        if len(selected) >= max_candidates:
            break

    # Check for potential duo-transits (pairs with matching depth & duration across sectors)
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            a, b = selected[i], selected[j]
            depth_match = abs(a.depth_ppm - b.depth_ppm) / max(a.depth_ppm, b.depth_ppm, 1.0) < 0.35
            dur_match = abs(a.duration_days - b.duration_days) / max(a.duration_days, b.duration_days, 1e-4) < 0.45
            if depth_match and dur_match:
                dt_pair = abs(a.t0 - b.t0)
                if a.duo_dt_days is None:
                    a.duo_partner_t0 = b.t0
                    a.duo_dt_days = dt_pair
                if b.duo_dt_days is None:
                    b.duo_partner_t0 = a.t0
                    b.duo_dt_days = dt_pair

    return selected
