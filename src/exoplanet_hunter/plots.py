"""Publication-style multi-panel vetting report sheets (PNG)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

from .data import TargetLightCurve, TargetMetadata
from .detect import PeriodicCandidate, SingleTransitCandidate
from .vet import VettingReport


def _bin_xy(x: np.ndarray, y: np.ndarray, n_bins: int = 35, x_range: Optional[tuple[float, float]] = None):
    if x_range is None:
        x_min, x_max = float(np.min(x)), float(np.max(x))
    else:
        x_min, x_max = x_range
    edges = np.linspace(x_min, x_max, n_bins + 1)
    bx, by, berr = [], [], []
    for i in range(n_bins):
        m = (x >= edges[i]) & (x < edges[i + 1])
        if np.sum(m) >= 2:
            bx.append(0.5 * (edges[i] + edges[i + 1]))
            by.append(float(np.median(y[m])))
            berr.append(1.4826 * float(np.median(np.abs(y[m] - np.median(y[m])))) / np.sqrt(np.sum(m)))
    return np.asarray(bx), np.asarray(by), np.asarray(berr)


def _status_color(status: str) -> str:
    return {
        "PASS": "#22c55e",
        "STRONG CANDIDATE": "#22c55e",
        "PROMISING": "#38bdf8",
        "CAUTION": "#f59e0b",
        "FAIL": "#ef4444",
        "LIKELY FALSE POSITIVE": "#ef4444",
        "SKIPPED": "#94a3b8",
    }.get(status, "#e2e8f0")


def save_periodic_vetting_sheet(
    cand: PeriodicCandidate,
    report: VettingReport,
    lc: TargetLightCurve,
    flat_time: np.ndarray,
    flat_flux: np.ndarray,
    meta: TargetMetadata,
    out_path: Path,
    title_prefix: str = "",
) -> Path:
    """Render and save a 6-panel scientific vetting sheet for a periodic transit candidate."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#334155",
        "grid.alpha": 0.6,
    })

    fig = plt.figure(figsize=(16, 11), dpi=150)
    gs = gridspec.GridSpec(3, 3, figure=fig, height_ratios=[1.0, 1.15, 1.15], hspace=0.38, wspace=0.28)

    # Header title
    cat_tag = "UNCATALOGUED"
    if report.catalog_check is not None:
        if report.catalog_check.is_known_confirmed:
            names = ", ".join(p["pl_name"] for p in report.catalog_check.confirmed_planets[:3])
            cat_tag = f"CONFIRMED ({names})"
        elif report.catalog_check.is_known_toi:
            disps = ", ".join(f"TOI-{t['toi']} [{t['disp']}]" for t in report.catalog_check.toi_entries[:3])
            cat_tag = f"KNOWN TOI ({disps})"
        elif report.catalog_check.is_known_ctoi:
            cat_tag = "KNOWN CTOI"

    prefix = f"{title_prefix} | " if title_prefix else ""
    fig.suptitle(
        f"{prefix}TIC {cand.tic_id} (Signal #{cand.rank})  —  {report.overall_verdict} (Score {report.score:.0f}/100)  |  {cat_tag}",
        fontsize=14,
        fontweight="bold",
        color=_status_color(report.overall_verdict),
        y=0.98,
    )
    subtitle = (
        f"P = {cand.period:.5f} d  |  T0 = {cand.t0:.4f} BTJD  |  Dur = {cand.duration*24:.2f} hr  |  "
        f"Depth = {cand.depth_ppm:.0f} ppm  |  Rp ≈ {cand.rp_earth:.2f} R⊕  |  "
        f"Tmag = {meta.tmag:.2f}, R★ = {meta.r_star:.2f} R☉, Teff = {meta.teff:.0f} K, Sectors: {lc.sectors}"
    )
    fig.text(0.5, 0.945, subtitle, ha="center", fontsize=9.8, color="#cbd5e1")

    # Panel 1 (top, spans 2 cols): Full detrended light curve with observed transit markers only
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(flat_time, (flat_flux - 1.0) * 1e6, ".", ms=1.2, alpha=0.35, color="#94a3b8", rasterized=True)
    y_lo = np.nanpercentile((flat_flux - 1.0) * 1e6, 0.2)
    y_hi = np.nanpercentile((flat_flux - 1.0) * 1e6, 99.8)
    pad = max(500.0, 0.35 * (y_hi - y_lo))
    ax1.set_ylim(min(y_lo - pad, -1.6 * cand.depth_ppm), max(y_hi + pad, 1500.0))
    obs_transits = [tt for tt in cand.transit_times if np.min(np.abs(flat_time - tt)) < 0.20]
    for tt in obs_transits:
        ax1.axvline(tt, color="#f43f5e", alpha=0.5, lw=0.9)
        ax1.plot(tt, ax1.get_ylim()[0] * 0.92, "^", color="#f43f5e", ms=4.5)
    ax1.set_title(f"Detrended Light Curve ({len(lc.sectors)} TESS Sectors, {len(obs_transits)} Observed Transits)", fontsize=10.5)
    ax1.set_xlabel("Time (BTJD days)")
    ax1.set_ylabel("Flux Offset (ppm)")
    ax1.grid(True)

    # Panel 2 (top right): TLS Periodogram
    ax2 = fig.add_subplot(gs[0, 2])
    if len(cand.periods_grid) > 0:
        ax2.plot(cand.periods_grid, cand.power_grid, color="#38bdf8", lw=0.9)
        ax2.axvline(cand.period, color="#f43f5e", ls="--", lw=1.2, label=f"P={cand.period:.4f}d")
        if cand.period * 2 <= cand.periods_grid[-1]:
            ax2.axvline(cand.period * 2, color="#f59e0b", ls=":", lw=0.9, alpha=0.7, label="2P")
        if cand.period / 2 >= cand.periods_grid[0]:
            ax2.axvline(cand.period / 2, color="#f59e0b", ls=":", lw=0.9, alpha=0.7, label="P/2")
        ax2.axhline(7.0, color="#64748b", ls="--", lw=0.8)
        ax2.legend(fontsize=8, loc="upper right", facecolor="#0f172a", edgecolor="#475569")
    ax2.set_title(f"TLS Periodogram (SDE = {cand.sde:.1f}, SNR = {cand.snr:.1f})", fontsize=10.5)
    ax2.set_xlabel("Period (days)")
    ax2.set_ylabel("TLS SDE")
    ax2.grid(True)

    # Panel 3 (mid left): Phase-Folded Transit Zoom
    ax3 = fig.add_subplot(gs[1, 0])
    epoch_num = np.round((flat_time - cand.t0) / cand.period)
    dt_hr = (flat_time - (cand.t0 + epoch_num * cand.period)) * 24.0
    win_hr = max(3.5 * cand.duration * 24.0, 4.0)
    m_zoom = np.abs(dt_hr) <= win_hr
    ax3.plot(dt_hr[m_zoom], (flat_flux[m_zoom] - 1.0) * 1e6, ".", ms=2.2, alpha=0.25, color="#94a3b8")
    bx, by, berr = _bin_xy(dt_hr[m_zoom], (flat_flux[m_zoom] - 1.0) * 1e6, n_bins=30, x_range=(-win_hr, win_hr))
    ax3.errorbar(bx, by, yerr=berr, fmt="o", ms=4.5, color="#38bdf8", ecolor="#38bdf8", elinewidth=1.0, zorder=5, label="Binned")
    if len(cand.model_folded_phase) > 0:
        m_dt_hr = (cand.model_folded_phase - 0.5) * cand.period * 24.0
        mm = np.abs(m_dt_hr) <= win_hr
        ax3.plot(m_dt_hr[mm], (cand.model_folded_model[mm] - 1.0) * 1e6, color="#f43f5e", lw=2.0, zorder=6, label="TLS Model")
    ax3.axhline(0, color="#64748b", ls="--", lw=0.8)
    ax3.set_xlim(-win_hr, win_hr)
    ax3.set_title(f"Phase-Folded Transit (Depth={cand.depth_ppm:.0f} ppm, T23/T14={report.t23_over_t14:.2f})", fontsize=10)
    ax3.set_xlabel("Time from Mid-Transit (hours)")
    ax3.set_ylabel("Flux Offset (ppm)")
    ax3.legend(fontsize=8, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    ax3.grid(True)

    # Panel 4 (mid center): Odd vs Even Transits
    ax4 = fig.add_subplot(gs[1, 1])
    odd_m = m_zoom & ((epoch_num.astype(int) % 2) != 0)
    even_m = m_zoom & ((epoch_num.astype(int) % 2) == 0)
    if np.sum(odd_m) >= 5:
        bx_o, by_o, be_o = _bin_xy(dt_hr[odd_m], (flat_flux[odd_m] - 1.0) * 1e6, n_bins=24, x_range=(-win_hr, win_hr))
        ax4.errorbar(bx_o, by_o, yerr=be_o, fmt="o-", ms=3.8, lw=1.0, color="#38bdf8", label=f"Odd ({report.odd_depth_ppm:.0f} ppm)")
    if np.sum(even_m) >= 5:
        bx_e, by_e, be_e = _bin_xy(dt_hr[even_m], (flat_flux[even_m] - 1.0) * 1e6, n_bins=24, x_range=(-win_hr, win_hr))
        ax4.errorbar(bx_e, by_e, yerr=be_e, fmt="s-", ms=3.8, lw=1.0, color="#fb923c", label=f"Even ({report.even_depth_ppm:.0f} ppm)")
    ax4.axhline(0, color="#64748b", ls="--", lw=0.8)
    ax4.set_xlim(-win_hr, win_hr)
    ax4.set_title(f"Odd vs Even Check ({report.layer2_status}: {report.odd_even_sigma:.1f}σ)", fontsize=10, color=_status_color(report.layer2_status))
    ax4.set_xlabel("Time from Mid-Transit (hours)")
    ax4.set_ylabel("Flux Offset (ppm)")
    ax4.legend(fontsize=8, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    ax4.grid(True)

    # Panel 5 (mid right): Secondary Eclipse Check (Phase 0.5)
    ax5 = fig.add_subplot(gs[1, 2])
    phase = ((flat_time - cand.t0) / cand.period) % 1.0
    dt_sec_hr = (phase - 0.5) * cand.period * 24.0
    m_sec = np.abs(dt_sec_hr) <= win_hr
    if np.sum(m_sec) >= 10:
        ax5.plot(dt_sec_hr[m_sec], (flat_flux[m_sec] - 1.0) * 1e6, ".", ms=2.0, alpha=0.22, color="#94a3b8")
        bx_s, by_s, be_s = _bin_xy(dt_sec_hr[m_sec], (flat_flux[m_sec] - 1.0) * 1e6, n_bins=24, x_range=(-win_hr, win_hr))
        ax5.errorbar(bx_s, by_s, yerr=be_s, fmt="o", ms=4.0, color="#a78bfa", ecolor="#a78bfa")
    ax5.axhline(0, color="#64748b", ls="--", lw=0.8)
    ax5.axhline(-cand.depth_ppm, color="#f43f5e", ls=":", lw=0.9, alpha=0.6, label="Primary depth")
    ax5.set_xlim(-win_hr, win_hr)
    ax5.set_title(f"Secondary Eclipse @ Phase 0.5 ({report.layer3_status}: SNR={report.secondary_snr:.1f})", fontsize=10, color=_status_color(report.layer3_status))
    ax5.set_xlabel("Time from Phase 0.5 (hours)")
    ax5.set_ylabel("Flux Offset (ppm)")
    ax5.legend(fontsize=8, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    ax5.grid(True)

    # Panel 6 (bottom left): TPF Out-of-Transit Image
    px = report.pixel_vet
    ax6 = fig.add_subplot(gs[2, 0])
    if px.available and px.oot_image is not None:
        img = np.log10(np.clip(px.oot_image - np.nanmin(px.oot_image) + 1.0, 1.0, None))
        ax6.imshow(img, origin="lower", cmap="viridis")
        if px.pipeline_mask is not None:
            yy, xx = np.where(px.pipeline_mask)
            ax6.scatter(xx, yy, marker="s", s=70, facecolors="none", edgecolors="#f8fafc", lw=1.0, alpha=0.8, label="SPOC Aperture")
        ax6.plot(px.target_col, px.target_row, "*", color="#facc15", ms=12, markeredgecolor="black", label="Target Star")
        ax6.set_title(f"Sector {px.sector} TPF Mean Image (log flux)", fontsize=10)
        ax6.legend(fontsize=7.5, loc="upper right", facecolor="#0f172a", edgecolor="#475569")
    else:
        ax6.text(0.5, 0.5, "TPF Image Unavailable", ha="center", va="center", color="#94a3b8")
        ax6.set_title("TPF Mean Image", fontsize=10)
    ax6.set_xlabel("Detector Column (21\"/pix)")
    ax6.set_ylabel("Detector Row")

    # Panel 7 (bottom center): TPF Difference Image (OOT - IT)
    ax7 = fig.add_subplot(gs[2, 1])
    if px.available and px.diff_image is not None:
        vmax = np.nanpercentile(np.abs(px.diff_image), 99)
        vmax = vmax if (np.isfinite(vmax) and vmax > 0) else 1.0
        im = ax7.imshow(px.diff_image, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        fig.colorbar(im, ax=ax7, fraction=0.046, pad=0.04)
        ax7.plot(px.target_col, px.target_row, "*", color="#facc15", ms=12, markeredgecolor="black", label="Target WCS")
        ax7.plot(px.diff_centroid_col, px.diff_centroid_row, "x", color="#22c55e", ms=10, mew=2.5, label="Dip Centroid")
        ax7.set_title(f"Difference Image OOT−IT ({px.status}: Δ={px.diff_offset_arcsec:.1f}\")", fontsize=10, color=_status_color(px.status))
        ax7.legend(fontsize=7.5, loc="upper right", facecolor="#0f172a", edgecolor="#475569")
    else:
        ax7.text(0.5, 0.5, px.note or "TPF Skipped", ha="center", va="center", color="#94a3b8", wrap=True)
        ax7.set_title("TPF Difference Image", fontsize=10)
    ax7.set_xlabel("Detector Column (21\"/pix)")
    ax7.set_ylabel("Detector Row")

    # Panel 8 (bottom right): Vetting Scorecard Summary
    ax8 = fig.add_subplot(gs[2, 2])
    ax8.axis("off")
    lines = [
        ("VETTING SCORECARD", "#f8fafc", 10.5, "bold"),
        (f"L1 Signal:    [{report.layer1_status}] {report.layer1_note[:74]}", _status_color(report.layer1_status), 7.6, "normal"),
        (f"L2 Odd/Even:  [{report.layer2_status}] {report.layer2_note[:74]}", _status_color(report.layer2_status), 7.6, "normal"),
        (f"L3 Secondary: [{report.layer3_status}] {report.layer3_note[:74]}", _status_color(report.layer3_status), 7.6, "normal"),
        (f"L4 Physics:   [{report.layer4_status}] {report.layer4_note[:74]}", _status_color(report.layer4_status), 7.6, "normal"),
        (f"L5 Pixel TPF: [{report.layer5_status}] {report.layer5_note[:74]}", _status_color(report.layer5_status), 7.6, "normal"),
    ]
    if report.catalog_check is not None:
        cc = report.catalog_check
        ruwe_s = f"{cc.gaia_host_ruwe:.2f}" if np.isfinite(cc.gaia_host_ruwe) else "n/a"
        lines.append((f"Gaia RUWE: {ruwe_s} | ContRatio: {meta.contratio:.3f} | Dist: {meta.distance_pc:.1f} pc", "#cbd5e1", 8.2, "normal"))
        lines.append((f"SIMBAD: {cc.simbad_main_id or 'none'} ({cc.simbad_otype or 'n/a'}) | VSX(<42\"): {len(cc.vsx_matches)}", "#cbd5e1", 8.2, "normal"))
        n_blend = sum(1 for nb in cc.nearby_gaia_stars if nb.max_blended_depth_ppm >= cand.depth_ppm)
        lines.append((f"Gaia neighbors(<42\") capable of dip: {n_blend} / {len(cc.nearby_gaia_stars)}", "#cbd5e1", 8.2, "normal"))
    if report.flags:
        lines.append((f"FLAGS: {', '.join(report.flags)}", "#f59e0b", 8.5, "bold"))

    y_pos = 0.96
    for text, color, size, weight in lines:
        ax8.text(0.02, y_pos, text, transform=ax8.transAxes, fontsize=size, color=color, fontweight=weight, va="top", family="monospace")
        y_pos -= 0.102

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def save_single_transit_sheet(
    cand: SingleTransitCandidate,
    report: VettingReport,
    lc: TargetLightCurve,
    flat_time: np.ndarray,
    flat_flux: np.ndarray,
    meta: TargetMetadata,
    out_path: Path,
) -> Path:
    """Render and save a clean 4-panel vetting sheet for an isolated single-transit candidate."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#334155",
        "grid.alpha": 0.6,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150)
    fig.suptitle(
        f"SINGLE TRANSIT | TIC {cand.tic_id} (Sector {cand.sector}) — {report.overall_verdict} (Score {report.score:.0f}/100)",
        fontsize=13.5,
        fontweight="bold",
        color=_status_color(report.overall_verdict),
        y=0.98,
    )
    fig.text(
        0.5, 0.94,
        f"T0 = {cand.t0:.4f} BTJD | Dur = {cand.duration_days*24:.1f} hr | Depth = {cand.depth_ppm:.0f} ppm | "
        f"SNR = {cand.snr:.1f} | Rp ≈ {cand.rp_earth:.2f} R⊕ | Tmag = {meta.tmag:.2f}, R★ = {meta.r_star:.2f} R☉",
        ha="center", fontsize=9.5, color="#cbd5e1",
    )

    # Panel 1: Zoomed transit (+/- 4 durations)
    ax = axes[0, 0]
    dt_hr = (flat_time - cand.t0) * 24.0
    win_hr = max(4.0 * cand.duration_days * 24.0, 12.0)
    m = np.abs(dt_hr) <= win_hr
    ax.plot(dt_hr[m], (flat_flux[m] - 1.0) * 1e6, ".", ms=3.0, alpha=0.45, color="#94a3b8")
    bx, by, be = _bin_xy(dt_hr[m], (flat_flux[m] - 1.0) * 1e6, n_bins=30, x_range=(-win_hr, win_hr))
    ax.errorbar(bx, by, yerr=be, fmt="o-", ms=4.5, lw=1.2, color="#38bdf8")
    ax.axvspan(-0.5 * cand.duration_days * 24.0, 0.5 * cand.duration_days * 24.0, color="#f43f5e", alpha=0.14)
    ax.axhline(0, color="#64748b", ls="--", lw=0.8)
    ax.set_title(f"Single Transit Zoom (T23/T14={report.t23_over_t14:.2f}, sym={cand.symmetry_ratio:.2f})")
    ax.set_xlabel("Hours from Dip Center")
    ax.set_ylabel("Flux Offset (ppm)")
    ax.grid(True)

    # Panel 2: Context window (+/- 5 days around dip)
    ax = axes[0, 1]
    m_ctx = np.abs(flat_time - cand.t0) <= 5.0
    ax.plot(flat_time[m_ctx], (flat_flux[m_ctx] - 1.0) * 1e6, ".", ms=2.2, alpha=0.5, color="#cbd5e1")
    ax.axvline(cand.t0, color="#f43f5e", ls="--", lw=1.2)
    ax.set_title("±5 Day Context Window (Check Flares / Ramps / Sector Edges)")
    ax.set_xlabel("Time (BTJD days)")
    ax.set_ylabel("Flux Offset (ppm)")
    ax.grid(True)

    # Panel 3: TPF Difference Image
    px = report.pixel_vet
    ax = axes[1, 0]
    if px.available and px.diff_image is not None:
        vmax = np.nanpercentile(np.abs(px.diff_image), 99)
        vmax = vmax if (np.isfinite(vmax) and vmax > 0) else 1.0
        im = ax.imshow(px.diff_image, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.plot(px.target_col, px.target_row, "*", color="#facc15", ms=12, markeredgecolor="black", label="Target")
        ax.plot(px.diff_centroid_col, px.diff_centroid_row, "x", color="#22c55e", ms=10, mew=2.5, label="Dip Centroid")
        ax.legend(fontsize=8, facecolor="#0f172a")
        ax.set_title(f"Sector {px.sector} Difference Image ({px.status}: Δ={px.diff_offset_arcsec:.1f}\")", color=_status_color(px.status))
    else:
        ax.text(0.5, 0.5, px.note or "TPF Skipped", ha="center", va="center", color="#94a3b8")
        ax.set_title("TPF Difference Image")

    # Panel 4: Scorecard text
    ax = axes[1, 1]
    ax.axis("off")
    notes = [
        f"L1 Signal:  [{report.layer1_status}] {report.layer1_note}",
        f"L4 Physics: [{report.layer4_status}] {report.layer4_note}",
        f"L5 Pixel:   [{report.layer5_status}] {report.layer5_note}",
        f"Baseline step ratio: {cand.baseline_step_ratio:.2f} | N_in: {cand.n_in_transit}",
        f"Flags: {', '.join(report.flags) if report.flags else 'None'}",
    ]
    if cand.duo_dt_days:
        notes.append(f"DUO-TRANSIT CANDIDATE: partner at T0={cand.duo_partner_t0:.4f}, dT={cand.duo_dt_days:.3f} d!")
    y_pos = 0.90
    for line in notes:
        ax.text(0.02, y_pos, line, transform=ax.transAxes, fontsize=9, va="top", family="monospace", wrap=True)
        y_pos -= 0.16

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
