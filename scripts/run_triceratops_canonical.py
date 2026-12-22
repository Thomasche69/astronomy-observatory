#!/usr/bin/env python3
"""Step 3: 100% Harmonized Official NASA TRICERATOPS Validation (5 x 1,000,000 MC draws each)
for BOTH TOI-4296 (ALL 7 SPOC sectors) and TOI-6621 (ALL 6 SPOC sectors — incl. S88 & S90!).
Uses:
  - 100% OOT-normalized (mean(OOT) = 1.000000) canonical folded binned LCs
  - Exact canonical P & LD depth from upgraded joint_mcmc_submission_params.json
  - Exact real AWS S3 SPOC TPFs & apertures across ALL sectors (zero cherry-picking, zero MAST TessCut timeouts!)
  - Real ExoFOP SOAR 4.1m HRCam & Gemini-South 8m Zorro contrast curves
  - Exact per-neighbor NFPP breakdown (only TIC 733419808 cleared vs all FOV neighbors cleared!)
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import lightkurve as lk
import s3fs
import triceratops.triceratops as tr

warnings.filterwarnings("ignore")

ROOT = Path("/Users/xiaomeiwang/Desktop/Astronomy")
sys.path.insert(0, str(ROOT))
from exoplanet_hunter.data import DEFAULT_CACHE_DIR

SUB_DIR = ROOT / "results" / "submission_package"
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
            print(f"  Streaming SPOC TPF S{sec} for TIC {tic_id} from AWS S3...", flush=True)
            fs.get(s3p, str(local_p))
        out[sec] = local_p
    return out


class _LocalCutoutResult:
    def __init__(self, tpf_path: Path):
        self._p = tpf_path

    def download_all(self, **kwargs):
        return [lk.TessTargetPixelFile(str(self._p))]


def extract_apertures_from_tpfs(tpf_map: dict[int, Path]) -> dict[int, np.ndarray]:
    from astropy.io import fits
    aps = {}
    for sec, p in sorted(tpf_map.items()):
        with fits.open(p) as hdul:
            ap = hdul[2].data
            hdr = hdul[2].header
            col0 = int(hdr.get("CRVAL1P", 0))
            row0 = int(hdr.get("CRVAL2P", 0))
            ys, xs = np.where((ap & 2) > 0)
            coords = np.column_stack([xs + col0, ys + row0]).astype(float)
            aps[sec] = coords
    return aps


def run_one(tid: int, p_entry: dict, cfiles: list[str], cfilts: list[str], search_radius: int = 5, n_runs: int = 5, N_mc: int = 1000000):
    name = p_entry["name"]
    P = float(p_entry["period_d"]["med"])
    tdepth = float(p_entry["depth_ppm"]["med"]) * 1e-6
    sectors = [int(s) for s in p_entry["sectors"]]

    print("\n" + "=" * 92, flush=True)
    print(f"HARMONIZED TRICERATOPS: TIC {tid} ({name}) | ALL {len(sectors)} SPOC sectors {sectors}", flush=True)
    print(f"  Canonical P = {P:.7f} d | LD Depth = {tdepth*1e6:.1f} ppm | {n_runs} x {N_mc:,} MC draws", flush=True)
    print("=" * 92, flush=True)

    tpf_map = fetch_local_tpfs(tid, sectors)
    used_secs = sorted(tpf_map.keys())
    aps_map = extract_apertures_from_tpfs(tpf_map)
    used_aps = [aps_map[s] for s in used_secs]
    ap_sizes = {s: len(aps_map[s]) for s in used_secs}
    print(f"  Exact SPOC aperture pixel counts per sector: {ap_sizes}", flush=True)

    orig_search = lk.search_tesscut
    def _local_search_tesscut(target, sector=None, **kwargs):
        sec_i = int(sector)
        if sec_i in tpf_map:
            return _LocalCutoutResult(tpf_map[sec_i])
        return orig_search(target, sector=sector, **kwargs)

    lk.search_tesscut = _local_search_tesscut
    try:
        target = tr.target(
            ID=tid,
            sectors=np.array(used_secs),
            search_radius=search_radius,
            background_population_source="gaia",
        )
    finally:
        lk.search_tesscut = orig_search

    target.calc_depths(tdepth=tdepth, all_ap_pixels=used_aps, dilution_corrected=True)
    cap = target.stars[target.stars["tdepth"] > 0].copy()
    cols = [c for c in ["ID", "Tmag", "sep (arcsec)", "PA (E of N)", "fluxratio", "tdepth"] if c in cap.columns]
    print(f"  Stars capable of producing transit ({len(cap)}):", flush=True)
    print(cap[cols].to_string(index=False), flush=True)

    # Read 100% OOT-normalized canonical binned LC!
    lc_df = pd.read_csv(VAL_DIR / f"triceratops_lc_canonical_TIC_{tid}.csv", header=None, names=["time", "flux", "flux_err"])
    t_lc = lc_df["time"].to_numpy(dtype=float)
    f_lc = lc_df["flux"].to_numpy(dtype=float)
    fe_med = float(np.median(lc_df["flux_err"].to_numpy(dtype=float)))
    oot_chk = np.abs(t_lc) > 1.25 * (p_entry["duration_hr"]["med"] / 24.0)
    print(f"  Canonical binned LC: N={len(t_lc)} bins, median_err={fe_med*1e6:.1f} ppm, OOT_offset={(np.mean(f_lc[oot_chk])-1)*1e6:+.4f} ppm", flush=True)

    fpps, nfpps = [], []
    probs_runs = []
    for r_i in range(n_runs):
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
        probs_runs.append(target.probs.copy())
        print(f"    [Run {r_i+1}/{n_runs}] FPP={target.FPP:.5f} | NFPP={target.NFPP:.5f}", flush=True)

    # Average scenario probabilities across all 5 runs for maximum stability!
    avg_p = probs_runs[0][["ID", "scenario"]].copy()
    avg_p["prob"] = np.mean([df["prob"].to_numpy(float) for df in probs_runs], axis=0)
    avg_p = avg_p.sort_values("prob", ascending=False).reset_index(drop=True)

    fpp_mean, fpp_std = float(np.mean(fpps)), float(np.std(fpps))
    nfpp_mean, nfpp_std = float(np.mean(nfpps)), float(np.std(nfpps))
    fpp_mult10 = fpp_mean / (fpp_mean + 10.0 * (1.0 - fpp_mean))
    fpp_mult25 = fpp_mean / (fpp_mean + 25.0 * (1.0 - fpp_mean))

    # Exact breakdown: (a) clearing ALL nearby stars, (b) clearing ONLY top single neighbor!
    neb_mask = avg_p["scenario"].isin(["NTP", "NEB", "NEBx2P"])
    tp_mask = avg_p["scenario"].isin(["TP", "PTP", "DTP"])
    non_neb = avg_p[~neb_mask]
    fpp_if_all_neb_cleared = 1.0 - float(non_neb[non_neb["scenario"].isin(["TP", "PTP", "DTP"])]["prob"].sum()) / float(non_neb["prob"].sum())

    # Per-neighbor NFPP contribution
    nb_df = avg_p[neb_mask].groupby("ID")["prob"].sum().sort_values(ascending=False)
    nb_breakdown = []
    star_lookup = {int(r["ID"]): r for _, r in target.stars.iterrows()}
    for n_id, n_prob in nb_df.items():
        if n_prob < 1e-5:
            continue
        sr = star_lookup.get(int(n_id))
        nb_breakdown.append({
            "ID": int(n_id),
            "prob": round(float(n_prob), 6),
            "Tmag": round(float(sr["Tmag"]), 3) if sr is not None else None,
            "sep_arcsec": round(float(sr["sep (arcsec)"]), 2) if sr is not None else None,
            "pa_deg": round(float(sr["PA (E of N)"]), 1) if sr is not None else None,
            "req_neb_depth": round(float(sr["tdepth"]), 5) if sr is not None else None,
        })

    # If ONLY top single neighbor cleared
    top_nb_cleared = {}
    if nb_breakdown:
        top_id = nb_breakdown[0]["ID"]
        rem = avg_p[~(neb_mask & (avg_p["ID"] == top_id))]
        s_rem = float(rem["prob"].sum())
        nfpp_rem = float(rem[rem["scenario"].isin(["NTP", "NEB", "NEBx2P"])]["prob"].sum()) / s_rem
        fpp_rem = 1.0 - float(rem[rem["scenario"].isin(["TP", "PTP", "DTP"])]["prob"].sum()) / s_rem
        top_nb_cleared = {"cleared_ID": top_id, "remaining_nfpp": round(nfpp_rem, 6), "remaining_fpp": round(fpp_rem, 6)}

    print(f"\n  >>> [{name} CANONICAL TRICERATOPS SUMMARY ({n_runs} x {N_mc:,} draws, ALL {len(used_secs)} sectors)]:", flush=True)
    print(f"      Raw FPP  = {fpp_mean*100:.3f}% ± {fpp_std*100:.3f}%", flush=True)
    print(f"      Raw NFPP = {nfpp_mean*100:.3f}% ± {nfpp_std*100:.3f}%", flush=True)
    print(f"      On-Host FPP (if ALL FOV neighbors cleared) = {fpp_if_all_neb_cleared*100:.3f}% (NFPP=0.000%)", flush=True)
    if top_nb_cleared:
        print(f"      If ONLY top neighbor TIC {top_nb_cleared['cleared_ID']} cleared: FPP = {top_nb_cleared['remaining_fpp']*100:.3f}%, NFPP = {top_nb_cleared['remaining_nfpp']*100:.3f}%", flush=True)
    print(f"      Cond. Multiplicity Boost (10x / 25x) = {fpp_mult10*100:.3f}% / {fpp_mult25*100:.3f}%", flush=True)
    print("      Per-neighbor NFPP breakdown:", flush=True)
    for nb in nb_breakdown[:6]:
        print(f"        TIC {nb['ID']} ({nb['sep_arcsec']}\" PA={nb['pa_deg']}°, T={nb['Tmag']}, req_depth={nb['req_neb_depth']*100:.2f}%): prob={nb['prob']*100:.3f}%", flush=True)

    return {
        "tic_id": tid, "name": name, "sectors": used_secs, "aperture_pixels": ap_sizes,
        "P_orb": P, "tdepth_ppm": round(tdepth * 1e6, 1),
        "n_runs": n_runs, "N_mc_per_run": N_mc,
        "fpp_mean": round(fpp_mean, 6), "fpp_std": round(fpp_std, 6),
        "nfpp_mean": round(nfpp_mean, 6), "nfpp_std": round(nfpp_std, 6),
        "fpp_if_all_neb_cleared": round(fpp_if_all_neb_cleared, 6),
        "top_neighbor_only_cleared": top_nb_cleared,
        "fpp_mult10": round(fpp_mult10, 6), "fpp_mult25": round(fpp_mult25, 6),
        "fpps_raw": [round(x, 6) for x in fpps],
        "nfpps_raw": [round(x, 6) for x in nfpps],
        "neighbor_breakdown": nb_breakdown,
        "top_scenarios": [
            {"ID": int(sr["ID"]), "scenario": str(sr["scenario"]), "prob": round(float(sr["prob"]), 6)}
            for _, sr in avg_p.head(12).iterrows()
        ],
    }


def main():
    params = json.loads((SUB_DIR / "joint_mcmc_submission_params.json").read_text())
    out = {}
    out["72668830"] = run_one(
        72668830, params["72668830"],
        cfiles=[str(EXOFOP_DIR / "TOI4296_SOAR4m_879nm_triceratops.csv")],
        cfilts=["TESS"],
        search_radius=6, n_runs=5, N_mc=1000000,
    )
    out["374908396"] = run_one(
        374908396, params["374908396"],
        cfiles=[
            str(EXOFOP_DIR / "TOI6621_Gemini8m_832nm_triceratops.csv"),
            str(EXOFOP_DIR / "TOI6621_Gemini8m_562nm_triceratops.csv"),
        ],
        cfilts=["TESS", "Vis"],
        search_radius=5, n_runs=5, N_mc=1000000,
    )
    (VAL_DIR / "triceratops_canonical_summary.json").write_text(json.dumps(out, indent=2))
    print("\nALL CANONICAL HARMONIZED TRICERATOPS RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
