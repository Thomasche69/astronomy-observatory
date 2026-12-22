#!/usr/bin/env python3
"""
Step 3: Train Local PyTorch MPS 1D CNN Transit Vetter on Real NASA TESS Data
----------------------------------------------------------------------------
Dataset (100% real TESS light curves streamed fast via official SPOC manifests + AWS S3!):
  - Positives (y = 1): Real NASA Confirmed / Known TESS Planets (CP / KP in nasa_toi.csv)
    spanning super-Earths, sub-Neptunes, Neptunes, and Hot Jupiters.
  - Negatives (y = 0):
      (a) Real NASA ExoFOP Confirmed False Positives (FP / FA in nasa_toi.csv — EBs, BEBs, grazing EBs)
      (b) Hard Real Negative Mining from our own campaigns (starspot rotation harmonics,
          random-phase noise folds, and non-transit periodic triggers!).
  - Strict held-out benchmark stars (NEVER seen during training):
      TOI-270 (TIC 259377017), TOI-6284 (TIC 286763141), Known FP TOI-1193.01 (TIC 89643259).

Trains on Apple M4 Pro MPS GPU with physics-preserving augmentations (time flip, odd/even swap,
tiny phase jitter, mild Gaussian noise) and saves the checkpoint + diagnostic ROC/PR curves.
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

from paths import CNN_MODEL_DIR, MANIFESTS_DIR, SWEEPS_DIR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

from exoplanet_hunter import detrend_lightcurve, fetch_known_catalogs
from exoplanet_hunter.cnn_vetter import (
    DEFAULT_MODEL_PATH,
    N_SCALARS,
    TransitVetterCNN,
    extract_cnn_views,
    get_device,
)
from exoplanet_hunter.data import (
    DEFAULT_CACHE_DIR,
    _mask_sap_bkg_spikes,
    _remove_single_point_downward_glitches,
)

OUT_DIR = CNN_MODEL_DIR
DATASET_NPZ = OUT_DIR / "tess_cnn_dataset.npz"
MANIFEST_CACHE = MANIFESTS_DIR
HELD_OUT_TICS = {259377017, 286763141, 89643259}  # TOI-270, TOI-6284, TOI-1193.01

_SPOC_RE = re.compile(r"tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits")


def build_spoc_manifest_index(sectors: list[int]) -> dict[int, list[tuple[int, str]]]:
    """Download official 2-min SPOC manifests for selected sectors -> instant {tic_id: [(sec, fname), ...]}."""
    MANIFEST_CACHE.mkdir(parents=True, exist_ok=True)

    def _one_sec(sec: int):
        p = MANIFEST_CACHE / f"spoc_s{sec:04d}.sh"
        if p.exists() and p.stat().st_size > 1000:
            txt = p.read_text(errors="ignore")
        else:
            url = f"https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{sec}_lc.sh"
            txt = ""
            for attempt in range(1, 4):
                try:
                    r = requests.get(url, timeout=35)
                    if r.status_code == 200 and len(r.text) > 500:
                        p.write_text(r.text)
                        txt = r.text
                        break
                except Exception:
                    time.sleep(1.5 * attempt)
        entries = []
        for m in _SPOC_RE.finditer(txt):
            entries.append((int(m.group(2)), int(m.group(1)), m.group(0)))
        return entries

    t0 = time.time()
    print(f"Building SPOC 2-min manifest index across {len(sectors)} sectors...")
    with ThreadPoolExecutor(max_workers=10) as pool:
        all_lists = list(pool.map(_one_sec, sectors))

    idx: dict[int, list[tuple[int, str]]] = {}
    for entries in all_lists:
        for tid, sec, fname in entries:
            idx.setdefault(tid, []).append((sec, fname))
    print(f"SPOC manifest index ready in {time.time() - t0:.1f}s ({len(idx):,} unique stars indexed!)")
    return idx


def _fetch_spoc_lc_s3_or_https(tic_id: int, sec: int, fname: str, fs) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    from astropy.io import fits

    s16 = f"{int(tic_id):016d}"
    s3_path = f"stpubdata/tess/public/tid/s{sec:04d}/{s16[0:4]}/{s16[4:8]}/{s16[8:12]}/{s16[12:16]}/{fname}"
    raw = None
    if fs is not None:
        try:
            with fs.open(s3_path, "rb") as fh:
                raw = fh.read()
        except Exception:
            raw = None
    if raw is None:
        url = f"https://mast.stsci.edu/api/v0.1/Download/file/?uri=mast:TESS/product/{fname}"
        try:
            r = requests.get(url, timeout=25)
            if r.status_code == 200 and len(r.content) > 10_000:
                raw = r.content
        except Exception:
            return None
    if raw is None or len(raw) < 10_000:
        return None

    try:
        with fits.open(io.BytesIO(raw), memmap=False) as hdul:
            d = hdul[1].data
            cols = set(d.columns.names)
            t = np.asarray(d["TIME"], dtype=float)
            f = np.asarray(d["PDCSAP_FLUX"], dtype=float) if "PDCSAP_FLUX" in cols else np.asarray(d["SAP_FLUX"], dtype=float)
            fe = np.asarray(d["PDCSAP_FLUX_ERR"], dtype=float) if "PDCSAP_FLUX_ERR" in cols else np.full_like(f, np.nan)
            q = np.asarray(d["QUALITY"], dtype=int) if "QUALITY" in cols else np.zeros(len(t), dtype=int)
            bkg = np.asarray(d["SAP_BKG"], dtype=float) if "SAP_BKG" in cols else None
    except Exception:
        return None

    valid = np.isfinite(t) & np.isfinite(f) & (f > 0) & ((q & 0b010101011111) == 0)
    valid &= ~_mask_sap_bkg_spikes(t, bkg, valid)
    if valid.sum() < 100:
        return None
    t, f, fe = t[valid], f[valid], fe[valid]
    o = np.argsort(t)
    t, f, fe = t[o], f[o], fe[o]
    med = float(np.median(f))
    if med <= 0:
        return None
    f /= med
    fe /= med
    mad = 1.4826 * float(np.median(np.abs(np.diff(f)))) / np.sqrt(2.0)
    fe[(~np.isfinite(fe)) | (fe <= 0)] = max(mad, 1e-4)
    lmad = 1.4826 * float(np.median(np.abs(f - 1.0)))
    if lmad > 0:
        k = (f - 1.0) < 4.5 * lmad
        t, f, fe = t[k], f[k], fe[k]
    kg = _remove_single_point_downward_glitches(t, f, 6.5)
    t, f, fe = t[kg], f[kg], fe[kg]
    return (t, f, fe) if len(t) >= 100 else None


_S3_FS = None


def _worker_fs():
    global _S3_FS
    if _S3_FS is None:
        import s3fs
        _S3_FS = s3fs.S3FileSystem(anon=True)
    return _S3_FS


def _extract_one_training_example(task: tuple):
    """Stream up to 2 SPOC sectors for one labeled TOI, detrend, and extract CNN views (+ optional random-phase negative)."""
    tid, label, period, t0_btjd, dur_h, depth_ppm, r_star, sec_files, add_noise_neg = task
    fs = _worker_fs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts, fs_l, fes = [], [], []
        for sec, fname in sec_files[:2]:
            res = _fetch_spoc_lc_s3_or_https(tid, sec, fname, fs)
            if res is not None:
                ts.append(res[0]); fs_l.append(res[1]); fes.append(res[2])
        if not ts:
            return []
        t = np.concatenate(ts); f = np.concatenate(fs_l); fe = np.concatenate(fes)
        o = np.argsort(t)
        t, f, fe = t[o], f[o], fe[o]

        ft, ff, _, _ = detrend_lightcurve(t, f, fe, window_length=0.5, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True)
        if len(ft) < 200:
            return []

        m_star = r_star ** 1.08 if np.isfinite(r_star) else 0.9
        views = extract_cnn_views(ft, ff, period, t0_btjd, dur_h / 24.0, depth_ppm, r_star=r_star, m_star=m_star)
        out = []
        if views is not None:
            out.append((tid, label, views[0], views[1], views[2]))

        # Also create a real-TESS hard negative at an unrelated off-transit period (teaches noise/rotation rejection!)
        if add_noise_neg and label == 1:
            rng = np.random.default_rng(tid % (2**31 - 1))
            fake_p = float(rng.uniform(0.6, 12.0))
            if abs(fake_p - period) / period > 0.15:
                fake_t0 = float(ft[0] + rng.uniform(0.0, fake_p))
                # Mask real planet transits first so the noise fold is purely non-planetary!
                from transitleastsquares import transit_mask
                km = ~transit_mask(ft, period, min(2.5 * dur_h / 24.0, 0.35 * period), t0_btjd)
                if km.sum() > 200:
                    nv = extract_cnn_views(ft[km], ff[km], fake_p, fake_t0, float(rng.uniform(1.0, 3.5)) / 24.0, 400.0, r_star=r_star, m_star=m_star)
                    if nv is not None:
                        out.append((tid + 10_000_000_000, 0, nv[0], nv[1], nv[2]))
        return out


def build_or_load_dataset(max_pos: int = 380, max_fp: int = 340, workers: int = 8) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_NPZ.exists():
        print(f"Loading cached CNN dataset from {DATASET_NPZ}...")
        d = np.load(DATASET_NPZ)
        return {k: d[k] for k in d.files}

    cats = fetch_known_catalogs()
    toi = cats["toi"].copy()
    toi = toi[
        toi["pl_orbper"].notna()
        & toi["pl_tranmid"].notna()
        & toi["pl_trandurh"].notna()
        & toi["pl_trandep"].notna()
        & (toi["pl_orbper"] >= 0.4)
        & (toi["pl_orbper"] <= 35.0)
        & (~toi["tid"].isin(HELD_OUT_TICS))
    ].copy()

    # Build manifest index across 30 well-distributed TESS sectors (covers most of the whole sky!)
    sectors = list(range(1, 27)) + [40, 50, 60, 70, 75, 78, 81]
    spoc_idx = build_spoc_manifest_index(sectors)

    toi["has_spoc"] = toi["tid"].astype(int).map(lambda tid: tid in spoc_idx)
    toi = toi[toi["has_spoc"]].copy()
    toi["t0_btjd"] = np.where(toi["pl_tranmid"] > 2400000.0, toi["pl_tranmid"] - 2457000.0, toi["pl_tranmid"])

    pos_df = toi[toi["tfopwg_disp"].isin(["CP", "KP"])].drop_duplicates(subset=["tid"]).sample(frac=1.0, random_state=42).head(max_pos)
    fp_df = toi[toi["tfopwg_disp"].isin(["FP", "FA"])].drop_duplicates(subset=["tid"]).sample(frac=1.0, random_state=42).head(max_fp)

    tasks = []
    for i, (_, r) in enumerate(pos_df.iterrows()):
        tid = int(r["tid"])
        rs = float(r["st_rad"]) if pd.notna(r.get("st_rad")) else 0.9
        # Add real-TESS noise/rotation negatives on ~40% of positives so class balance is rich & realistic!
        tasks.append((tid, 1, float(r["pl_orbper"]), float(r["t0_btjd"]), float(r["pl_trandurh"]), float(r["pl_trandep"]), rs, spoc_idx[tid], i % 5 < 2))
    for _, r in fp_df.iterrows():
        tid = int(r["tid"])
        rs = float(r["st_rad"]) if pd.notna(r.get("st_rad")) else 1.0
        tasks.append((tid, 0, float(r["pl_orbper"]), float(r["t0_btjd"]), float(r["pl_trandurh"]), float(r["pl_trandep"]), rs, spoc_idx[tid], False))

    print(f"Extracting real TESS CNN views for {len(pos_df)} Confirmed Planets + {len(fp_df)} Real ExoFOP FPs (+ hard noise negatives) from AWS S3...")
    t0 = time.time()
    tids, labels, g_views, l_views, scalars = [], [], [], [], []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_extract_one_training_example, t) for t in tasks]
        for fut in as_completed(futs):
            done += 1
            try:
                items = fut.result()
            except Exception:
                items = []
            for tid, lab, gv, lv, sc in items:
                tids.append(tid); labels.append(lab); g_views.append(gv); l_views.append(lv); scalars.append(sc)
            if done % 60 == 0 or done == len(tasks):
                print(f"  Extracted {done}/{len(tasks)} TOIs -> {len(labels)} examples (pos={sum(labels)}, neg={len(labels)-sum(labels)}) in {time.time()-t0:.1f}s")

    # Also mine REAL false positives from our own Stage 2 & Campaign 2 rotation/artifact runs!
    for csv_path in [
        SWEEPS_DIR / "stage2_mdwarf_cvz" / "candidates.csv",
        SWEEPS_DIR / "campaign2_faint_mdwarfs" / "candidates.csv",
    ]:
        if not csv_path.exists():
            continue
        cdf = pd.read_csv(csv_path)
        fps_own = cdf[(cdf["verdict"] == "LIKELY FALSE POSITIVE") & cdf["period_days"].notna()].drop_duplicates(subset=["tic_id"]).head(40)
        import glob
        from exoplanet_hunter.data import _read_and_clean_fits_lc
        added_own = 0
        for _, r in fps_own.iterrows():
            tid = int(r["tic_id"])
            files = sorted(glob.glob(f"{DEFAULT_CACHE_DIR}/tess_fits/*{tid:016d}*_lc.fits"))[:2]
            if not files:
                continue
            ts_o, fs_o, fes_o = [], [], []
            for fp in files:
                parsed = _read_and_clean_fits_lc(Path(fp))
                if parsed:
                    ts_o.append(parsed[1]); fs_o.append(parsed[2]); fes_o.append(parsed[3])
            if not ts_o:
                continue
            t_o, f_o, fe_o = np.concatenate(ts_o), np.concatenate(fs_o), np.concatenate(fes_o)
            ft_o, ff_o, _, _ = detrend_lightcurve(t_o, f_o, fe_o, window_length=0.5, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True)
            rs_o = float(r["r_star"]) if pd.notna(r.get("r_star")) else 0.25
            vw = extract_cnn_views(ft_o, ff_o, float(r["period_days"]), float(r["t0_btjd"]), float(r["duration_hr"]) / 24.0, float(r["depth_ppm"]), r_star=rs_o, m_star=rs_o**1.1)
            if vw is not None:
                tids.append(tid); labels.append(0); g_views.append(vw[0]); l_views.append(vw[1]); scalars.append(vw[2])
                added_own += 1
        print(f"  Added {added_own} hard real M-dwarf false positives from {csv_path.parent.name}")

    dataset = {
        "tids": np.asarray(tids, dtype=np.int64),
        "labels": np.asarray(labels, dtype=np.float32),
        "global_views": np.stack(g_views, axis=0).astype(np.float32),
        "local_views": np.stack(l_views, axis=0).astype(np.float32),
        "scalars": np.stack(scalars, axis=0).astype(np.float32),
    }
    np.savez_compressed(DATASET_NPZ, **dataset)
    print(f"Saved dataset ({len(labels)} examples: {int(dataset['labels'].sum())} pos, {int((dataset['labels']==0).sum())} neg) -> {DATASET_NPZ}")
    return dataset


class TransitDataset(Dataset):
    def __init__(self, g, l, s, y, augment: bool = False):
        self.g = g; self.l = l; self.s = s; self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        gv = self.g[idx].copy()
        lv = self.l[idx].copy()
        sc = self.s[idx].copy()
        if self.augment:
            # Physics-preserving augmentations:
            # 1. Time reversal (transits are symmetric in phase!)
            if np.random.rand() < 0.5:
                gv = gv[:, ::-1].copy()
                lv = lv[:, ::-1].copy()
            # 2. Swap Odd/Even channels (ch1 <-> ch2)
            if np.random.rand() < 0.5:
                lv[[1, 2]] = lv[[2, 1]]
            # 3. Mild local phase shift (+/- 1 bin)
            shift = np.random.randint(-1, 2)
            if shift != 0:
                lv = np.roll(lv, shift, axis=1)
            # 4. Mild Gaussian jitter
            gv[0] += np.random.normal(0.0, 0.04, size=gv.shape[1]).astype(np.float32)
            lv += np.random.normal(0.0, 0.04, size=lv.shape).astype(np.float32)
        return torch.from_numpy(gv), torch.from_numpy(lv), torch.from_numpy(sc), torch.tensor(self.y[idx], dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description="Train PyTorch MPS 1D CNN Transit Vetter on real NASA TESS data")
    parser.add_argument("--max-pos", type=int, default=380)
    parser.add_argument("--max-fp", type=int, default=340)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = build_or_load_dataset(max_pos=args.max_pos, max_fp=args.max_fp, workers=args.workers)

    g_all, l_all, s_all, y_all, tids = data["global_views"], data["local_views"], data["scalars"], data["labels"], data["tids"]
    # Group by true host TIC (undo noise-neg offset so same star never splits across train/val!)
    groups = tids % 10_000_000_000
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, va_idx = next(gss.split(g_all, y_all, groups=groups))

    # Standardize scalars strictly on train split!
    s_mean = s_all[tr_idx].mean(axis=0)
    s_std = s_all[tr_idx].std(axis=0)
    s_std = np.where(s_std > 1e-6, s_std, 1.0)
    s_norm = (s_all - s_mean) / s_std

    tr_ds = TransitDataset(g_all[tr_idx], l_all[tr_idx], s_norm[tr_idx], y_all[tr_idx], augment=True)
    va_ds = TransitDataset(g_all[va_idx], l_all[va_idx], s_norm[va_idx], y_all[va_idx], augment=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)

    device = get_device()
    print(f"\nTraining TransitVetterCNN on {device} | Train={len(tr_ds)} (pos={int(y_all[tr_idx].sum())}), Val={len(va_ds)} (pos={int(y_all[va_idx].sum())})")

    torch.manual_seed(42)
    model = TransitVetterCNN(n_scalars=N_SCALARS).to(device)
    n_pos = float(y_all[tr_idx].sum())
    n_neg = float((y_all[tr_idx] == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_auc = -1.0
    best_state = None
    history = []

    t_train = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for xg, xl, xs, yb in tr_loader:
            xg, xl, xs, yb = xg.to(device), xl.to(device), xs.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xg, xl, xs)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(yb)
        scheduler.step()
        tr_loss /= len(tr_ds)

        model.eval()
        va_probs, va_true = [], []
        with torch.no_grad():
            for xg, xl, xs, yb in va_loader:
                logits = model(xg.to(device), xl.to(device), xs.to(device))
                va_probs.append(torch.sigmoid(logits).cpu().numpy())
                va_true.append(yb.numpy())
        va_probs = np.concatenate(va_probs)
        va_true = np.concatenate(va_true)
        auc = float(roc_auc_score(va_true, va_probs))
        ap = float(average_precision_score(va_true, va_probs))
        acc = float(np.mean((va_probs >= 0.5) == va_true))
        history.append((epoch, tr_loss, auc, ap, acc))

        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_va_probs, best_va_true, best_ap, best_acc = va_probs, va_true, ap, acc

        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"  Epoch {epoch:2d}/{args.epochs} | loss={tr_loss:.4f} | Val ROC-AUC={auc:.4f} | PR-AUC={ap:.4f} | Acc={acc*100:.1f}%")

    print(f"Training complete in {time.time() - t_train:.1f}s on {device}! Best Val ROC-AUC = {best_auc:.4f}, PR-AUC = {best_ap:.4f}, Acc = {best_acc*100:.1f}%")

    # Save best model checkpoint
    torch.save({
        "model_state_dict": best_state,
        "scalar_mean": s_mean,
        "scalar_std": s_std,
        "n_scalars": N_SCALARS,
        "metrics": {"val_roc_auc": best_auc, "val_pr_auc": best_ap, "val_acc": best_acc, "n_train": len(tr_ds), "n_val": len(va_ds)},
    }, DEFAULT_MODEL_PATH)
    print(f"Saved trained MPS model -> {DEFAULT_MODEL_PATH}")

    # Plot diagnostic ROC + PR + Score Histogram
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)
    fpr, tpr, _ = roc_curve(best_va_true, best_va_probs)
    axes[0].plot(fpr, tpr, lw=2, label=f"ROC-AUC = {best_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_title("Validation ROC Curve"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].legend(); axes[0].grid(True, alpha=0.4)

    prec, rec, _ = precision_recall_curve(best_va_true, best_va_probs)
    axes[1].plot(rec, prec, lw=2, color="green", label=f"PR-AUC = {best_ap:.3f}")
    axes[1].set_title("Precision-Recall Curve"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].legend(); axes[1].grid(True, alpha=0.4)

    axes[2].hist(best_va_probs[best_va_true == 1], bins=20, alpha=0.65, label="Real TESS Planets", color="#22c55e")
    axes[2].hist(best_va_probs[best_va_true == 0], bins=20, alpha=0.65, label="Real FPs & Artifacts", color="#ef4444")
    axes[2].set_title("Validation Score Separation"); axes[2].set_xlabel("CNN P(Planet)"); axes[2].legend(); axes[2].grid(True, alpha=0.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "cnn_validation_diagnostics.png", dpi=140)
    plt.close(fig)

    # Zero-shot benchmark test on HELD-OUT stars (TOI-270 b/c/d, TOI-6284.03, Known FP TOI-1193.01)!
    from exoplanet_hunter.cnn_vetter import CNNTransitScorer
    from exoplanet_hunter.data import fetch_tess_lightcurve
    import glob
    from exoplanet_hunter.data import _read_and_clean_fits_lc

    scorer = CNNTransitScorer(DEFAULT_MODEL_PATH)
    print("\n=== ZERO-SHOT HELD-OUT BENCHMARK (NEVER SEEN IN TRAINING!) ===")
    held_tests = [
        ("TOI-270 c (Real 2.36 Re sub-Neptune)", 259377017, 5.66050, 1389.5038, 1.79/24.0, 3334.0, 0.374, 0.362, 0.010),
        ("TOI-270 d (Real 2.13 Re sub-Neptune)", 259377017, 11.37975, 1389.6730, 2.23/24.0, 2719.0, 0.374, 0.362, 0.010),
        ("TOI-270 b (Real 1.25 Re super-Earth!)", 259377017, 3.36015, 1387.0920, 1.29/24.0, 950.0, 0.374, 0.362, 0.010),
        ("TOI-6284.03 (Our blind 1.06 Re discovery!)", 286763141, 7.34933, 1551.8626, 2.09/24.0, 421.0, 0.468, 0.470, 0.021),
        ("TOI-1193.01 (Deceptive Known BEB FP)", 89643259, 2.22233, 2770.7596, 1.83/24.0, 3145.0, 1.874, 2.059, 0.490),
    ]
    for name, tid, per, t0_b, dur_d, dep, rs, ms, cont in held_tests:
        # Prefer local cached FITS
        f_list = sorted(glob.glob(f"{DEFAULT_CACHE_DIR}/tess_fits/*{tid:016d}*_lc.fits"))[:5]
        if f_list:
            ts_h, fs_h, fes_h = [], [], []
            for fp in f_list:
                p_r = _read_and_clean_fits_lc(Path(fp))
                if p_r: ts_h.append(p_r[1]); fs_h.append(p_r[2]); fes_h.append(p_r[3])
            t_h, f_h, fe_h = np.concatenate(ts_h), np.concatenate(fs_h), np.concatenate(fes_h)
            o_h = np.argsort(t_h)
            t_h, f_h, fe_h = t_h[o_h], f_h[o_h], fe_h[o_h]
        else:
            lc_h = fetch_tess_lightcurve(tid, max_sectors=4)
            if lc_h is None:
                continue
            t_h, f_h, fe_h = lc_h.time, lc_h.flux, lc_h.flux_err
        ft_h, ff_h, _, _ = detrend_lightcurve(t_h, f_h, fe_h, window_length=0.5, mask_flares=True, prewhiten_rotation=True, trim_gap_ramps=True)
        prob = scorer.score_candidate(ft_h, ff_h, per, t0_b, dur_d, dep, r_star=rs, m_star=ms, contratio=cont)
        print(f"  {name:44s} -> CNN P(Planet) = {prob:.3f}")


if __name__ == "__main__":
    main()
