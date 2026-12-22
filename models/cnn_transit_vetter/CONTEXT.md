# CNN Transit Vetter (PyTorch MPS)

One job: store the trained two-branch 1D CNN transit vetter weights, cached training dataset, and held-out validation diagnostics used to score sweep candidates.

## Inputs

- Training script: [../../workflows/ml/train_cnn_vetter.py](../../workflows/ml/train_cnn_vetter.py)
- Model definition & inference API: [../../src/exoplanet_hunter/cnn_vetter.py](../../src/exoplanet_hunter/cnn_vetter.py)
- Training catalogs & light curves: `../../data/catalogs/`, `../../data/manifests/`, `../../data/tess_fits/`
- Hard negative mining sources: `../../campaigns/exoplanet_sweeps/stage2_mdwarf_cvz/candidates.csv`, `../../campaigns/exoplanet_sweeps/campaign2_faint_mdwarfs/candidates.csv`

## Artifacts (Gitignored Binaries)

- `transit_vetter_mps.pt` — Trained Apple Silicon MPS checkpoint (`CNN_MODEL_PATH` in [../../src/paths.py](../../src/paths.py))
- `tess_cnn_dataset.npz` — Cached `(global_view [2, 201], local_view [3, 61], scalars [8])` training set
- `cnn_validation_diagnostics.png` — ROC / PR curves and held-out benchmark scores

## Check

Retraining via `/opt/anaconda3/envs/exoplanet/bin/python workflows/ml/train_cnn_vetter.py` must maintain strong separation on held-out benchmark stars (`TOI-270`, `TOI-6284`, known FP `TOI-1193.01`).
