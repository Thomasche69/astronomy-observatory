"""
AstroNet / ExoMiner-inspired Two-Branch 1D CNN Transit Vetter (PyTorch Apple Silicon MPS).

Takes any detrended light curve + candidate (period, t0, duration, depth, R*, M*) and produces:
  - Global phase-folded view: (2, 201) [median flux + local scatter]
  - Local transit zoom view:  (3, 61)  [all-transit + odd-transit + even-transit]
  - Scalar diagnostic vector: (8,)     [physical + symmetry/secondary features]
and outputs a calibrated planetary probability p_planet in [0, 1].
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn

from .vet import _compute_keplerian_max_duration, compute_odd_even, compute_secondary_eclipse

DEFAULT_MODEL_PATH = Path("/Users/xiaomeiwang/Desktop/Astronomy/results/cnn_vetter/transit_vetter_mps.pt")

GLOBAL_BINS = 201
LOCAL_BINS = 61
N_SCALARS = 8


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _bin_view(x: np.ndarray, y: np.ndarray, x_min: float, x_max: float, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Bin (x, y) into n_bins across [x_min, x_max], returning (medians, mads) with linear interpolation across empty bins."""
    edges = np.linspace(x_min, x_max, n_bins + 1)
    idx = np.digitize(x, edges) - 1
    meds = np.full(n_bins, np.nan, dtype=np.float32)
    mads = np.full(n_bins, np.nan, dtype=np.float32)
    for b in range(n_bins):
        m = idx == b
        if np.any(m):
            vals = y[m]
            med = float(np.median(vals))
            meds[b] = med
            mads[b] = 1.4826 * float(np.median(np.abs(vals - med))) if len(vals) >= 2 else 0.0

    valid = np.isfinite(meds)
    if not np.any(valid):
        return np.zeros(n_bins, dtype=np.float32), np.zeros(n_bins, dtype=np.float32)
    if not np.all(valid):
        grid = np.arange(n_bins, dtype=np.float32)
        meds = np.interp(grid, grid[valid], meds[valid]).astype(np.float32)
        mads_v = np.isfinite(mads)
        if np.any(mads_v):
            mads = np.interp(grid, grid[mads_v], mads[mads_v]).astype(np.float32)
        else:
            mads = np.zeros(n_bins, dtype=np.float32)
    return meds, mads


def extract_cnn_views(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    duration_days: float,
    depth_ppm: float,
    r_star: float = 0.7,
    m_star: float = 0.7,
    contratio: float = 0.0,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Build normalized (global_view [2, 201], local_view [3, 61], scalars [8]) tensors
    for a periodic transit candidate.
    """
    if len(time) < 50 or not (np.isfinite(period) and period > 0 and np.isfinite(t0) and np.isfinite(duration_days) and duration_days > 0):
        return None

    # Phase in [-0.5, +0.5] centered at mid-transit (0.0)
    epoch_float = (time - t0) / period
    epoch_num = np.round(epoch_float).astype(int)
    phase = epoch_float - epoch_num  # in [-0.5, +0.5]
    dt_days = phase * period

    # Shift flux to offset around 0 and normalize by depth (so depth ~ -1.0 for every planet!)
    y_raw = flux - float(np.median(flux))
    dur_use = max(duration_days, 0.015)

    # Measure empirical in-transit depth if depth_ppm not reliable
    in_m = np.abs(dt_days) <= 0.42 * dur_use
    oot_m = np.abs(dt_days) >= 1.2 * dur_use
    if in_m.sum() < 4 or oot_m.sum() < 20:
        return None
    emp_depth = float(np.median(y_raw[oot_m]) - np.mean(y_raw[in_m]))
    scale = max(abs(depth_ppm * 1e-6) if np.isfinite(depth_ppm) and depth_ppm > 10 else 0.0, abs(emp_depth), 1e-4)

    y_norm = np.clip(y_raw / scale, -4.0, 4.0)

    # 1. Global view across full orbit [-0.5, +0.5]
    g_med, g_mad = _bin_view(phase, y_norm, -0.5, 0.5, GLOBAL_BINS)
    # Re-center out-of-transit median to 0
    oot_bins = np.abs(np.linspace(-0.5, 0.5, GLOBAL_BINS)) > max(0.06, 1.5 * dur_use / period)
    g_base = float(np.median(g_med[oot_bins])) if np.any(oot_bins) else 0.0
    g_med = np.clip(g_med - g_base, -3.5, 3.5)
    g_mad = np.clip(g_mad, 0.0, 3.0)
    global_view = np.stack([g_med, g_mad], axis=0).astype(np.float32)

    # 2. Local view across [-2.5*dur, +2.5*dur] for All, Odd, Even transits
    win = min(2.5 * dur_use, 0.48 * period)
    m_loc = np.abs(dt_days) <= win
    if m_loc.sum() < 12:
        return None
    l_all, _ = _bin_view(dt_days[m_loc], y_norm[m_loc], -win, win, LOCAL_BINS)

    m_odd = m_loc & ((epoch_num % 2) != 0)
    m_even = m_loc & ((epoch_num % 2) == 0)
    l_odd, _ = _bin_view(dt_days[m_odd], y_norm[m_odd], -win, win, LOCAL_BINS) if m_odd.sum() >= 6 else (l_all.copy(), np.zeros(LOCAL_BINS, dtype=np.float32))
    l_even, _ = _bin_view(dt_days[m_even], y_norm[m_even], -win, win, LOCAL_BINS) if m_even.sum() >= 6 else (l_all.copy(), np.zeros(LOCAL_BINS, dtype=np.float32))

    # Align local baseline using outer 20% edges
    edge_idx = np.r_[0:10, LOCAL_BINS - 10 : LOCAL_BINS]
    for arr in (l_all, l_odd, l_even):
        arr -= float(np.median(arr[edge_idx]))
        np.clip(arr, -3.5, 3.5, out=arr)
    local_view = np.stack([l_all, l_odd, l_even], axis=0).astype(np.float32)

    # 3. Scalar diagnostic features
    r_s = float(r_star) if (np.isfinite(r_star) and 0.08 <= r_star <= 50.0) else 0.8
    m_s = float(m_star) if (np.isfinite(m_star) and 0.08 <= m_star <= 50.0) else (r_s ** 1.05)
    dil = np.sqrt(1.0 + max(0.0, float(contratio) if np.isfinite(contratio) else 0.0))
    depth_f = max(scale, 1e-6)
    rp_rs = np.sqrt(depth_f)
    rp_earth = r_s * rp_rs * dil * 109.076

    t_max = _compute_keplerian_max_duration(period, r_s, m_s, rp_rs)
    dur_ratio = float(dur_use / t_max) if (np.isfinite(t_max) and t_max > 0) else 1.0
    _, _, oe_sig = compute_odd_even(time, flux, period, t0, dur_use)
    _, sec_snr, _, _ = compute_secondary_eclipse(time, flux, period, t0, dur_use)

    # OOT positive crest ratio (strong sinusoidal detector)
    oot_crest = float(np.percentile(g_med[oot_bins], 95)) if np.any(oot_bins) else 0.0

    scalars = np.array([
        np.log10(max(period, 0.1)),
        np.log10(max(dur_use * 24.0, 0.2)),
        np.log10(max(depth_f * 1e6, 10.0)),
        np.log10(max(rp_earth, 0.2)),
        np.clip(dur_ratio, 0.1, 8.0),
        np.clip(oe_sig if np.isfinite(oe_sig) else 0.0, 0.0, 15.0),
        np.clip(sec_snr if np.isfinite(sec_snr) else 0.0, -5.0, 20.0),
        np.clip(oot_crest, -1.0, 3.0),
    ], dtype=np.float32)

    if not (np.all(np.isfinite(global_view)) and np.all(np.isfinite(local_view)) and np.all(np.isfinite(scalars))):
        return None
    return global_view, local_view, scalars


class TransitVetterCNN(nn.Module):
    """Two-branch 1D CNN (Global + Local Odd/Even) + Tabular Physics MLP for TESS transit vetting."""

    def __init__(self, n_scalars: int = N_SCALARS):
        super().__init__()
        self.global_net = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.local_net = nn.Sequential(
            nn.Conv1d(3, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.scalar_net = nn.Sequential(
            nn.Linear(n_scalars, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.GELU(),
        )
        # Dual pooling (mean + max) over length -> 128 global + 128 local + 32 scalar = 288
        fused_dim = 64 * 2 + 64 * 2 + 32
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(fused_dim, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, x_global: torch.Tensor, x_local: torch.Tensor, x_scalar: torch.Tensor) -> torch.Tensor:
        fg_map = self.global_net(x_global)
        fg = torch.cat([fg_map.mean(dim=-1), fg_map.amax(dim=-1)], dim=1)
        fl_map = self.local_net(x_local)
        fl = torch.cat([fl_map.mean(dim=-1), fl_map.amax(dim=-1)], dim=1)
        fs = self.scalar_net(x_scalar)
        return self.head(torch.cat([fg, fl, fs], dim=1)).squeeze(-1)


class CNNTransitScorer:
    """Loaded checkpoint wrapper for fast inference on Apple Silicon MPS or CPU."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, device: Optional[torch.device] = None):
        self.device = device or get_device()
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        self.model = TransitVetterCNN(n_scalars=int(ckpt.get("n_scalars", N_SCALARS)))
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.scalar_mean = np.asarray(ckpt["scalar_mean"], dtype=np.float32)
        self.scalar_std = np.asarray(ckpt["scalar_std"], dtype=np.float32)
        self.metrics = ckpt.get("metrics", {})

    @torch.no_grad()
    def score_candidate(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        period: float,
        t0: float,
        duration_days: float,
        depth_ppm: float,
        r_star: float = 0.7,
        m_star: float = 0.7,
        contratio: float = 0.0,
    ) -> float:
        views = extract_cnn_views(time, flux, period, t0, duration_days, depth_ppm, r_star, m_star, contratio)
        if views is None:
            return float("nan")
        gv, lv, sc = views
        sc_norm = (sc - self.scalar_mean) / np.where(self.scalar_std > 1e-6, self.scalar_std, 1.0)
        xg = torch.from_numpy(gv[None, ...]).to(self.device)
        xl = torch.from_numpy(lv[None, ...]).to(self.device)
        xs = torch.from_numpy(sc_norm[None, ...]).to(self.device)
        logit = self.model(xg, xl, xs)
        return float(torch.sigmoid(logit).item())
