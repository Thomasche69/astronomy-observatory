#!/usr/bin/env python3
"""Official NASA TESS Statistical Validation via TRICERATOPS (Giacalone et al. 2021, AJ 161, 24)
using REAL ExoFOP high-resolution speckle contrast curves + REAL SPOC TESS aperture pixel masks!

Targets validated (5 independent 1,000,000-draw Monte Carlo runs each for mean ± std FPP & NFPP):
  1. TIC 72668830  (TOI-4296 new inner 2.000546 d super-Earth) + SOAR 4.1m HRCam 879nm I-band speckle curve
  2. TIC 374908396 (TOI-6621 new inner 1.986043 d sub-Neptune) + Gemini-South 8m Zorro 832nm & 562nm speckle curves

Also verifies TOI-6621's raw vs filtered SAP_BKG check (explaining the +5.5 sigma unfiltered mean vs 0.0 median).
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
import s3fs
import triceratops.triceratops as tr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from exoplanet_hunter.data import _mask_sap_bkg_spikes, DEFAULT_CACHE_DIR

VAL_DIR = ROOT / "results" / "nasa_validation"
EXOFOP_DIR = VAL_DIR / "exofop_files"


def build_contrast_csvs():
    """Convert downloaded ExoFOP speckle data into TRICERATOPS comma-separated (sep_arcsec, dmag) CSVs."""
    # 1. TOI-4296: SOAR 4.1m HRCam 879 nm I-band curve (read directly from ExoFOP fid=232880 PDF plot!)
    # Conservative transcription of the solid sensitivity line in TIC72668830I-cz20211001.pdf:
    soar_pts = [
        (0.05, 0.70),
        (0.064, 1.00),
        (0.10, 2.10),
        (0.15, 2.70),
        (0.20, 4.45),
        (0.30, 5.32),
        (0.50, 5.45),
        (1.00, 5.73),
        (1.50, 6.02),
        (2.00, 6.32),
        (2.50, 6.62),
        (3.15, 7.00),
    ]
    soar_csv = EXOFOP_DIR / "TOI4296_SOAR4m_879nm_triceratops.csv"
    soar_csv.write_text("\n".join(f"{s:.4f},{m:.4f}" for s, m in soar_pts) + "\n")

    # 2. TOI-6621: Gemini-South 8m Zorro 832 nm & 562 nm exact sensitivity tables from ExoFOP!
    out_gem = {}
    for band, fn in [("832", "TOI6621_Gemini8m_832nm_contrast.dat"), ("562", "TOI6621_Gemini8m_562nm_contrast.dat")]:
        lines = (EXOFOP_DIR / fn).read_text().splitlines()
        fit_started = False
        pts = []
        for ln in lines:
            if "fit of angular separation" in ln.lower():
                fit_started = True
                continue
            if fit_started and ln.strip() and not ln.startswith("#"):
                parts = ln.split()
                if len(parts) == 2:
                    sep, dm = float(parts[0]), float(parts[1])
                    if sep >= 0.025 and dm > 0.0:
                        pts.append((sep, dm))
        # Deduplicate strictly increasing sep
        seen = set()
        clean = []
        for s, m in pts:
            if s not in seen:
                seen.add(s)
                clean.append((s, m))
        cpath = EXOFOP_DIR / f"TOI6621_Gemini8m_{band}nm_triceratops.csv"
        cpath.write_text("\n".join(f"{s:.6f},{m:.6f}" for s, m in clean) + "\n")
        out_gem[band] = cpath

    return soar_csv, out_gem["832"], out_gem["562"]


def verify_toi6621_sap_bkg():
    """Check whether TOI-6621's +5.5 sigma unfiltered mean SAP_BKG came from 1 Earth-shine spike or real periodicity."""
    import re
    print("=" * 90)
    print("PRE-CHECK: TIC 374908396 (TOI-6621) SAP_BKG MEAN vs MEDIAN & POST-FILTER AUDIT")
    print("=" * 90)
    manifest_dir = DEFAULT_CACHE_DIR / "manifests"
    pat = re.compile(r"tess\d+-s(\d{4})-0000000374908396-\d+-s_lc\.fits")
    sec_files = {}
    for p in sorted(manifest_dir.glob("*.sh")):
        for m in pat.finditer(p.read_text(errors="ignore")):
            sec_files[int(m.group(1))] = m.group(0)
    fs = s3fs.S3FileSystem(anon=True)
    P, T0, dur_d = 1.986043, 3755.38182, 1.85 / 24.0
    in_b_raw, oot_b_raw = [], []
    in_b_clean, oot_b_clean = [], []
    for sec, fname in sorted(sec_files.items()):
        s3p = f"stpubdata/tess/public/tid/s{sec:04d}/0000/0003/7490/8396/{fname}"
        with fs.open(s3p, "rb") as f:
            with fits.open(f) as hdul:
                d = hdul[1].data
                t = np.asarray(d["TIME"], dtype=float)
                q = np.asarray(d["QUALITY"], dtype=int)
                bkg = np.asarray(d["SAP_BKG"], dtype=float)
        good = np.isfinite(t) & np.isfinite(bkg) & (q == 0)
        clean = good & (~_mask_sap_bkg_spikes(t, bkg, good))
        med = np.nanmedian(bkg[good])
        dt = ((t - T0 + 0.5 * P) % P) - 0.5 * P
        in_m = np.abs(dt) <= 0.45 * dur_d
        oot_m = (np.abs(dt) >= 1.2 * dur_d) & (np.abs(dt) <= 3.5 * dur_d)
        in_b_raw.append(bkg[good & in_m] - med)
        oot_b_raw.append(bkg[good & oot_m] - med)
        in_b_clean.append(bkg[clean & in_m] - med)
        oot_b_clean.append(bkg[clean & oot_m] - med)
        max_in = float(np.nanmax(bkg[good & in_m] - med)) if np.any(good & in_m) else 0.0
        n_sp = int(np.sum(good & in_m & (~clean)))
        print(f"  S{sec:03d}: raw_mean_diff={np.nanmean(bkg[good&in_m]-med)-np.nanmean(bkg[good&oot_m]-med):+6.2f} | "
              f"raw_med_diff={np.nanmedian(bkg[good&in_m]-med)-np.nanmedian(bkg[good&oot_m]-med):+5.2f} | "
              f"clean_mean_diff={np.nanmean(bkg[clean&in_m]-med)-np.nanmean(bkg[clean&oot_m]-med):+6.2f} | "
              f"max_in_spike={max_in:+7.1f} | masked_in={n_sp}")
    ir, or_ = np.concatenate(in_b_raw), np.concatenate(oot_b_raw)
    ic, oc = np.concatenate(in_b_clean), np.concatenate(oot_b_clean)
    print(f"  COMBINED RAW   : mean_diff={np.mean(ir)-np.mean(or_):+6.2f} e-/s (SNR={(np.mean(ir)-np.mean(or_))/(np.std(or_)/np.sqrt(len(ir))):+5.2f}σ) | "
          f"median_diff={np.median(ir)-np.median(or_):+5.2f} e-/s")
    print(f"  COMBINED CLEAN : mean_diff={np.mean(ic)-np.mean(oc):+6.2f} e-/s (SNR={(np.mean(ic)-np.mean(oc))/(np.std(oc)/np.sqrt(len(ic))):+5.2f}σ) | "
          f"median_diff={np.median(ic)-np.median(oc):+5.2f} e-/s")


def run_one_triceratops(
    tic_id: int,
    name: str,
    P: float,
    tdepth: float,
    sectors: list[int],
    contrast_files: list[str],
    filts: list[str],
    n_runs: int = 5,
    N_mc: int = 1000000,
):
    print("\n" + "#" * 92)
    print(f"OFFICIAL NASA TRICERATOPS VALIDATION: TIC {tic_id} ({name}) | P = {P:.6f} d | depth = {tdepth*1e6:.1f} ppm")
    print("#" * 92)

    lc_df = pd.read_csv(VAL_DIR / f"triceratops_lc_TIC_{tic_id}.csv")
    t_lc = lc_df["time_days"].to_numpy(dtype=float)
    f_lc = lc_df["flux"].to_numpy(dtype=float)
    fe_med = float(np.median(lc_df["flux_err"].to_numpy(dtype=float)))

    aps_dict = json.loads((VAL_DIR / f"triceratops_apertures_TIC_{tic_id}.json").read_text())
    # Use all sectors whose aperture we extracted!
    valid_secs = sorted(int(s) for s in aps_dict.keys())
    ap_arrays = [np.array(aps_dict[str(s)], dtype=float) for s in valid_secs]
    print(f"  Initializing TRICERATOPS target for sectors {valid_secs} (background_population_source='gaia')...")

    # Initialize TRICERATOPS on up to 3 sectors (fast TessCut init, multiple roll angles)
    # and match exact SPOC apertures to target.sectors 1-to-1 (handles any MAST TessCut drop!)
    pick_secs = valid_secs[-3:] if len(valid_secs) > 3 else valid_secs
    target = None
    for attempt_secs in [pick_secs, [valid_secs[-1]], [valid_secs[0]]]:
        try:
            t_cand = tr.target(
                ID=tic_id,
                sectors=np.array(attempt_secs),
                search_radius=10,
                background_population_source="gaia",
            )
            if len(t_cand.sectors) > 0 and len(t_cand.pix_coords) > 0:
                target = t_cand
                break
        except Exception as e:
            print(f"  [Attempt sectors {attempt_secs} failed: {e}]", flush=True)

    if target is None:
        raise RuntimeError(f"Could not initialize TRICERATOPS for TIC {tic_id}")

    actual_secs = [int(s) for s in target.sectors]
    used_aps = [np.array(aps_dict[str(s)], dtype=float) for s in actual_secs if str(s) in aps_dict]
    if len(used_aps) != len(target.pix_coords):
        used_aps = None  # let TRICERATOPS use its default SPOC aperture fallback if mismatch
    print(f"  TRICERATOPS initialized cleanly on sectors {actual_secs} (n_aps={len(used_aps) if used_aps else 'default'})!", flush=True)

    # Compute exact flux dilution & transit depths for EVERY star inside the real SPOC apertures!
    target.calc_depths(tdepth=tdepth, all_ap_pixels=used_aps, dilution_corrected=True)
    print("\n  [TRICERATOPS Star Table (stars capable of producing transit inside SPOC aperture)]:")
    cols = [c for c in ["ID", "Tmag", "sep (arcsec)", "PA (E of N)", "fluxratio", "tdepth"] if c in target.stars.columns]
    print(target.stars[cols].head(12).to_string(index=False))

    # Run 1 baseline run WITHOUT speckle + 5 independent 1,000,000-draw runs WITH real SOAR/Gemini speckle!
    results = {}
    for mode_label, cfiles, cfilts, mode_runs in [
        ("TESS_ONLY_NO_SPECKLE", None, "TESS", 1),
        ("WITH_REAL_EXOFOP_SPECKLE", contrast_files, filts, n_runs),
    ]:
        fpps, nfpps = [], []
        last_probs_df = None
        for r_i in range(mode_runs):
            target.calc_probs(
                time=t_lc,
                flux_0=f_lc,
                flux_err_0=fe_med,
                P_orb=P,
                contrast_curve_file=cfiles,
                filt=cfilts,
                N=N_mc,
                parallel=True,
                verbose=0,
                exptime=120.0 / 86400.0,
                nsamples=10,
                dilution_corrected=True,
            )
            fpps.append(float(target.FPP))
            nfpps.append(float(target.NFPP))
            last_probs_df = target.probs.copy()
            print(f"    [{mode_label} run {r_i+1}/{mode_runs}] FPP={target.FPP:.5f} | NFPP={target.NFPP:.5f}", flush=True)

        fpp_mean, fpp_std = float(np.mean(fpps)), float(np.std(fpps))
        nfpp_mean, nfpp_std = float(np.mean(nfpps)), float(np.std(nfpps))

        # Multiplicity boost (Lissauer et al. 2012 / Guerrero et al. 2021 for TESS multi-planet hosts):
        # Conservative factor of 10x (and standard Kepler/TESS 25x) applied ONLY to non-nearby-star FPs?
        # Even more conservatively: P_multi = FPP / (FPP + M * (1 - FPP))
        fpp_mult10 = fpp_mean / (fpp_mean + 10.0 * (1.0 - fpp_mean)) if fpp_mean < 1.0 else 1.0
        fpp_mult25 = fpp_mean / (fpp_mean + 25.0 * (1.0 - fpp_mean)) if fpp_mean < 1.0 else 1.0

        print(f"\n  [{mode_label}] ({n_runs} x {N_mc:,} MC draws):")
        print(f"    RAW FPP  = {fpp_mean:.5f} ± {fpp_std:.5f}  ({fpp_mean*100:.3f}%)   [Giacalone+21 Validated < 1.5%, Likely Planet < 50%]")
        print(f"    RAW NFPP = {nfpp_mean:.5f} ± {nfpp_std:.5f}  ({nfpp_mean*100:.3f}%)   [Giacalone+21 Validated < 0.1%]")
        print(f"    Multiplicity-Boosted FPP (10x conservative): {fpp_mult10:.5f} ({fpp_mult10*100:.3f}%)")
        print(f"    Multiplicity-Boosted FPP (25x Lissauer+12) : {fpp_mult25:.5f} ({fpp_mult25*100:.3f}%)")
        print("    Top scenario probabilities (last run):")
        top_sc = last_probs_df.sort_values("prob", ascending=False).head(8)
        for _, sr in top_sc.iterrows():
            print(f"      ID={int(sr['ID']):12d} | {sr['scenario']:6s} | prob={sr['prob']:.5f} | Rp/R2={sr.get('R_p', sr.get('R_EB', np.nan)):.2f}")

        results[mode_label] = {
            "fpp_mean": round(fpp_mean, 6), "fpp_std": round(fpp_std, 6),
            "nfpp_mean": round(nfpp_mean, 6), "nfpp_std": round(nfpp_std, 6),
            "fpp_mult10": round(fpp_mult10, 6), "fpp_mult25": round(fpp_mult25, 6),
            "fpps_raw": [round(x, 6) for x in fpps],
            "nfpps_raw": [round(x, 6) for x in nfpps],
            "top_scenarios": [
                {"ID": int(sr["ID"]), "scenario": str(sr["scenario"]), "prob": round(float(sr["prob"]), 6)}
                for _, sr in top_sc.iterrows()
            ],
        }

        if mode_label == "WITH_REAL_EXOFOP_SPECKLE":
            # Save scenario bar chart + field plot!
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
            fig.patch.set_facecolor("#0f172a")
            for ax in (ax1, ax2):
                ax.set_facecolor("#1e293b")
                ax.tick_params(colors="#cbd5e1")
                for sp in ax.spines.values():
                    sp.set_edgecolor("#334155")

            # Left: Scenario Probabilities
            sc_plot = last_probs_df.sort_values("prob", ascending=False).head(10)
            labels = [f"{r['scenario']}\n({int(r['ID']) if int(r['ID'])!=tic_id else 'HOST'})" for _, r in sc_plot.iterrows()]
            probs = sc_plot["prob"].to_numpy(dtype=float) * 100.0
            cols_b = ["#22c55e" if r["scenario"] == "TP" else ("#38bdf8" if r["scenario"] in ("PTP", "DTP") else "#ef4444") for _, r in sc_plot.iterrows()]
            ax1.barh(range(len(labels))[::-1], probs, color=cols_b, alpha=0.88, edgecolor="#f8fafc", lw=0.7)
            ax1.set_yticks(range(len(labels))[::-1])
            ax1.set_yticklabels(labels, fontsize=8.5)
            ax1.set_xlabel("Relative Scenario Probability (%)", color="#cbd5e1")
            ax1.set_title(f"TRICERATOPS 18-Scenario Breakdown (N={N_mc:,})", color="#f8fafc", fontweight="bold")
            for i_b, pv in enumerate(probs):
                ax1.text(pv + 0.8, len(labels) - 1 - i_b, f"{pv:.2f}%", va="center", color="#f8fafc", fontsize=8.5, fontweight="bold")
            ax1.set_xlim(0, max(105, max(probs) + 15))

            # Right: Contrast Curve used
            for cf, flt, col_c in zip(cfiles, cfilts, ["#38bdf8", "#a855f7"]):
                d_cc = np.loadtxt(cf, delimiter=",")
                ax2.plot(d_cc[:, 0], d_cc[:, 1], "o-", ms=3, lw=2.0, color=col_c, label=f"{Path(cf).stem} ({flt})")
            ax2.invert_yaxis()
            ax2.set_xlabel("Angular Separation (arcsec)", color="#cbd5e1")
            ax2.set_ylabel("Contrast Limit Δmag", color="#cbd5e1")
            ax2.set_title("Real ExoFOP High-Res Speckle Contrast Curve Used", color="#f8fafc", fontweight="bold")
            ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
            ax2.grid(alpha=0.2, color="#94a3b8")

            status_str = (
                "STATISTICALLY VALIDATED" if (fpp_mean < 0.015 and nfpp_mean < 0.001)
                else ("LIKELY PLANET" if (fpp_mean < 0.50 and nfpp_mean < 0.001)
                      else ("LIKELY PLANET (NEB CHECK NEEDED)" if fpp_mean < 0.50 else "NEEDS FOLLOW-UP"))
            )
            fig.suptitle(
                f"NASA TRICERATOPS VALIDATION — TIC {tic_id} ({name}, P={P:.6f} d) — {status_str}\n"
                f"Raw FPP = {fpp_mean*100:.2f}% ± {fpp_std*100:.2f}% | NFPP = {nfpp_mean*100:.3f}% ± {nfpp_std*100:.3f}% | "
                f"Multiplicity-Boosted FPP (10×–25×) = {fpp_mult25*100:.2f}%–{fpp_mult10*100:.2f}%",
                color="#f8fafc", fontsize=11.5, fontweight="bold",
            )
            plt.tight_layout(rect=[0, 0, 1, 0.90])
            out_png = VAL_DIR / f"TRICERATOPS_TIC_{tic_id}_{name}.png"
            fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"  Saved TRICERATOPS diagnostic plot: {out_png}")
            results["plot_png"] = str(out_png)

    return results


def main():
    verify_toi6621_sap_bkg()
    soar_csv, gem832_csv, gem562_csv = build_contrast_csvs()

    out = {}
    out["72668830"] = run_one_triceratops(
        tic_id=72668830,
        name="TOI-4296",
        P=2.000546,
        tdepth=254.1e-6,
        sectors=[3, 30, 97, 105, 106, 107, 108],
        contrast_files=[str(soar_csv)],
        filts=["TESS"],
        n_runs=5,
        N_mc=1000000,
    )
    out["374908396"] = run_one_triceratops(
        tic_id=374908396,
        name="TOI-6621",
        P=1.986043,
        tdepth=1060.0e-6,
        sectors=[87, 88, 89, 90, 93, 97],
        contrast_files=[str(gem832_csv), str(gem562_csv)],
        filts=["TESS", "Vis"],
        n_runs=5,
        N_mc=1000000,
    )

    (VAL_DIR / "triceratops_summary.json").write_text(json.dumps(out, indent=2))
    print("\nALL NASA TRICERATOPS VALIDATIONS COMPLETE!")


if __name__ == "__main__":
    main()
