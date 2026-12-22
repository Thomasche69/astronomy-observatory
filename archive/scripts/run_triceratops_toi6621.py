#!/usr/bin/env python3
"""Run Official NASA TRICERATOPS Validation for TIC 374908396 (TOI-6621, P = 1.986043 d)
using REAL AWS S3 SPOC TPFs (zero MAST TessCut timeouts!) + REAL Gemini-South 8m Zorro 832nm & 562nm contrast curves!
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightkurve as lk
import s3fs
import triceratops.triceratops as tr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from exoplanet_hunter.data import DEFAULT_CACHE_DIR

VAL_DIR = ROOT / "results" / "nasa_validation"
EXOFOP_DIR = VAL_DIR / "exofop_files"
TPF_CACHE = VAL_DIR / "tpf_cache"
TPF_CACHE.mkdir(parents=True, exist_ok=True)


def fetch_local_tpfs(tic_id: int, sectors: list[int]) -> dict[int, Path]:
    manifest_dir = DEFAULT_CACHE_DIR / "manifests"
    s16 = f"{tic_id:016d}"
    pat = re.compile(rf"tess\d+-s(\d{{4}})-{s16}-\d+-s_lc\.fits")
    sec_files = {}
    for p in sorted(manifest_dir.glob("*.sh")):
        for m in pat.finditer(p.read_text(errors="ignore")):
            sec_files[int(m.group(1))] = m.group(0)

    fs = s3fs.S3FileSystem(anon=True)
    out = {}
    for sec in sectors:
        fname = sec_files.get(sec)
        if not fname:
            continue
        tpf_name = fname.replace("_lc.fits", "_tp.fits")
        local_p = TPF_CACHE / tpf_name
        if not local_p.exists():
            s3p = f"stpubdata/tess/public/tid/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{tpf_name}"
            print(f"  Streaming real SPOC TPF S{sec} from AWS S3...", flush=True)
            fs.get(s3p, str(local_p))
        out[sec] = local_p
    return out


class _LocalCutoutResult:
    def __init__(self, tpf_path: Path):
        self._p = tpf_path

    def download_all(self, **kwargs):
        return [lk.TessTargetPixelFile(str(self._p))]


def main():
    tic_id = 374908396
    name = "TOI-6621"
    P = 1.986043
    tdepth = 1060.0e-6
    pick_secs = [87, 93, 97]
    N_mc = 1000000
    n_runs = 5

    print("=" * 92, flush=True)
    print(f"OFFICIAL NASA TRICERATOPS VALIDATION: TIC {tic_id} ({name}) | P = {P:.6f} d | depth = {tdepth*1e6:.1f} ppm", flush=True)
    print("=" * 92, flush=True)

    tpf_map = fetch_local_tpfs(tic_id, pick_secs)
    aps_dict = json.loads((VAL_DIR / f"triceratops_apertures_TIC_{tic_id}.json").read_text())
    used_secs = sorted(tpf_map.keys())
    used_aps = [np.array(aps_dict[str(s)], dtype=float) for s in used_secs]

    # Route TRICERATOPS's TessCut lookup to our real AWS S3 SPOC TPFs (exact WCS, zero MAST timeouts!)
    orig_search = lk.search_tesscut

    def _local_search_tesscut(target, sector=None, **kwargs):
        sec_i = int(sector)
        if sec_i in tpf_map:
            return _LocalCutoutResult(tpf_map[sec_i])
        return orig_search(target, sector=sector, **kwargs)

    lk.search_tesscut = _local_search_tesscut
    try:
        target = tr.target(
            ID=tic_id,
            sectors=np.array(used_secs),
            search_radius=4,  # 84 arcsec radius around target (plenty for 2x2 SPOC aperture, avoids 1000 distant LMC stars)
            background_population_source="gaia",
        )
    finally:
        lk.search_tesscut = orig_search

    print(f"  TRICERATOPS initialized cleanly on sectors {list(target.sectors)} (N_stars={len(target.stars)})!", flush=True)

    target.calc_depths(tdepth=tdepth, all_ap_pixels=used_aps, dilution_corrected=True)
    cols = [c for c in ["ID", "Tmag", "sep (arcsec)", "PA (E of N)", "fluxratio", "tdepth"] if c in target.stars.columns]
    cap = target.stars[target.stars["tdepth"] > 0]
    print(f"\n  [TRICERATOPS Star Table — {len(cap)} stars capable of producing transit inside SPOC aperture]:", flush=True)
    print(cap[cols].to_string(index=False), flush=True)

    lc_df = pd.read_csv(VAL_DIR / f"triceratops_lc_TIC_{tic_id}.csv")
    t_lc = lc_df["time_days"].to_numpy(dtype=float)
    f_lc = lc_df["flux"].to_numpy(dtype=float)
    fe_med = float(np.median(lc_df["flux_err"].to_numpy(dtype=float)))

    cfiles = [
        str(EXOFOP_DIR / "TOI6621_Gemini8m_832nm_triceratops.csv"),
        str(EXOFOP_DIR / "TOI6621_Gemini8m_562nm_triceratops.csv"),
    ]
    cfilts = ["TESS", "Vis"]

    results = {}
    for mode_label, cf, flt, m_runs in [
        ("TESS_ONLY_NO_SPECKLE", None, "TESS", 1),
        ("WITH_REAL_EXOFOP_SPECKLE", cfiles, cfilts, n_runs),
    ]:
        fpps, nfpps = [], []
        last_probs_df = None
        for r_i in range(m_runs):
            target.calc_probs(
                time=t_lc,
                flux_0=f_lc,
                flux_err_0=fe_med,
                P_orb=P,
                contrast_curve_file=cf,
                filt=flt,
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
            print(f"    [{mode_label} run {r_i+1}/{m_runs}] FPP={target.FPP:.5f} | NFPP={target.NFPP:.5f}", flush=True)

        fpp_mean, fpp_std = float(np.mean(fpps)), float(np.std(fpps))
        nfpp_mean, nfpp_std = float(np.mean(nfpps)), float(np.std(nfpps))
        fpp_mult10 = fpp_mean / (fpp_mean + 10.0 * (1.0 - fpp_mean)) if fpp_mean < 1.0 else 1.0
        fpp_mult25 = fpp_mean / (fpp_mean + 25.0 * (1.0 - fpp_mean)) if fpp_mean < 1.0 else 1.0

        # Also compute FPP excluding nearby stars (i.e. IF ground-based SG1 rules out the 4.2" neighbor!)
        p_df = last_probs_df.copy()
        non_neb = p_df[~p_df["scenario"].isin(["NTP", "NEB", "NEBx2P"])]
        s_nn = float(non_neb["prob"].sum())
        tp_sum = float(non_neb[non_neb["scenario"].isin(["TP", "PTP", "DTP"])]["prob"].sum())
        fpp_if_sg1_clears = 1.0 - (tp_sum / max(s_nn, 1e-12))

        print(f"\n  [{mode_label}] ({m_runs} x {N_mc:,} MC draws):", flush=True)
        print(f"    RAW FPP  = {fpp_mean:.5f} ± {fpp_std:.5f}  ({fpp_mean*100:.3f}%)", flush=True)
        print(f"    RAW NFPP = {nfpp_mean:.5f} ± {nfpp_std:.5f}  ({nfpp_mean*100:.3f}%)", flush=True)
        print(f"    FPP if SG1 clears nearby stars (4.2\"/5.3\"/6.9\") = {fpp_if_sg1_clears:.5f} ({fpp_if_sg1_clears*100:.3f}%)", flush=True)
        print(f"    Multiplicity-Boosted Raw FPP (10x / 25x) = {fpp_mult10*100:.3f}% / {fpp_mult25*100:.3f}%", flush=True)
        print("    Top scenario probabilities (last run):", flush=True)
        top_sc = p_df.sort_values("prob", ascending=False).head(10)
        for _, sr in top_sc.iterrows():
            print(f"      ID={int(sr['ID']):12d} | {sr['scenario']:6s} | prob={sr['prob']:.5f} | Rp/R2={sr.get('R_p', sr.get('R_EB', np.nan)):.2f}", flush=True)

        results[mode_label] = {
            "fpp_mean": round(fpp_mean, 6), "fpp_std": round(fpp_std, 6),
            "nfpp_mean": round(nfpp_mean, 6), "nfpp_std": round(nfpp_std, 6),
            "fpp_if_sg1_clears_neb": round(fpp_if_sg1_clears, 6),
            "fpp_mult10": round(fpp_mult10, 6), "fpp_mult25": round(fpp_mult25, 6),
            "top_scenarios": [
                {"ID": int(sr["ID"]), "scenario": str(sr["scenario"]), "prob": round(float(sr["prob"]), 6)}
                for _, sr in top_sc.iterrows()
            ],
        }

        if mode_label == "WITH_REAL_EXOFOP_SPECKLE":
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
            fig.patch.set_facecolor("#0f172a")
            for ax in (ax1, ax2):
                ax.set_facecolor("#1e293b")
                ax.tick_params(colors="#cbd5e1")
                for sp in ax.spines.values():
                    sp.set_edgecolor("#334155")

            sc_plot = top_sc.head(10)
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

            for cf_i, flt_i, col_c in zip(cfiles, cfilts, ["#38bdf8", "#a855f7"]):
                d_cc = np.loadtxt(cf_i, delimiter=",")
                ax2.plot(d_cc[:, 0], d_cc[:, 1], "-", lw=2.2, color=col_c, label=f"Gemini-8m Zorro {Path(cf_i).stem.split('_')[2]} ({flt_i})")
            ax2.invert_yaxis()
            ax2.set_xlabel("Angular Separation (arcsec)", color="#cbd5e1")
            ax2.set_ylabel("Contrast Limit Δmag", color="#cbd5e1")
            ax2.set_title("Real ExoFOP Gemini-South 8m Zorro Speckle Curves", color="#f8fafc", fontweight="bold")
            ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
            ax2.grid(alpha=0.2, color="#94a3b8")

            status_str = (
                "STATISTICALLY VALIDATED" if (fpp_mean < 0.015 and nfpp_mean < 0.001)
                else ("LIKELY PLANET" if (fpp_mean < 0.50 and nfpp_mean < 0.001)
                      else ("LIKELY PLANET (NEB CHECK NEEDED)" if fpp_mean < 0.50 else "NEEDS SG1 NEB CHECK"))
            )
            fig.suptitle(
                f"NASA TRICERATOPS VALIDATION — TIC {tic_id} ({name}, P={P:.6f} d) — {status_str}\n"
                f"Raw FPP = {fpp_mean*100:.2f}% ± {fpp_std*100:.2f}% | NFPP = {nfpp_mean*100:.2f}% ± {nfpp_std*100:.2f}% | "
                f"On-Host FPP (if SG1 clears 4.2\" blend) = {fpp_if_sg1_clears*100:.2f}%",
                color="#f8fafc", fontsize=11.5, fontweight="bold",
            )
            plt.tight_layout(rect=[0, 0, 1, 0.90])
            out_png = VAL_DIR / f"TRICERATOPS_TIC_{tic_id}_{name}.png"
            fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"  Saved TRICERATOPS diagnostic plot: {out_png}", flush=True)
            results["plot_png"] = str(out_png)

    (VAL_DIR / "triceratops_toi6621.json").write_text(json.dumps(results, indent=2))
    print("\nTOI-6621 TRICERATOPS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
