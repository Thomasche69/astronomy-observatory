# Astronomy Observatory

A local-first archival astrophysics hobby lab powered by public NASA TESS, ESA Gaia DR3, ZTF, SIMBAD, VSX, and ExoFOP-TESS data — running on Apple Silicon (PyTorch MPS + multi-core CPU + direct AWS S3 streaming).

See [AGENTS.md](AGENTS.md) for the quick routing map, [targets/_index.md](targets/_index.md) for promoted planet discoveries, and [campaigns/CONTEXT.md](campaigns/CONTEXT.md) for all active science campaigns.

## Setup

Uses the dedicated Python 3.11 conda environment `exoplanet`:

```bash
conda activate exoplanet
# Or invoke directly without activating:
/opt/anaconda3/envs/exoplanet/bin/python --version
```

## Workspace Structure

```text
Astronomy/
├─ AGENTS.md          # Short map & routing table (humans + AI sessions)
├─ src/               # Reusable libraries (paths.py, exoplanet_hunter/, astro_campaigns/)
├─ workflows/         # Runnable scripts: 01_sweeps/, 02_vetting/, 03_submission/, 04_campaigns/, ml/
├─ targets/           # Self-contained dossiers per promoted discovery (e.g. TOI-4296, TOI-6621)
├─ campaigns/         # Broad survey & multi-domain campaign outputs + CONTEXT.md contracts
├─ models/            # Trained PyTorch MPS CNN transit vetter checkpoint & diagnostics
├─ data/              # ~22.7 GB cached TESS/FFI/TPF FITS, S3 manifests, NASA/ExoFOP catalogs (gitignored)
├─ docs/              # Vetting methodology & ExoFOP submission reference templates
├─ _templates/        # Copy-to-start stamps for new target dossiers and campaigns
├─ _tools/            # Standard-library link checker (links.py) and index generator (index.py)
└─ archive/           # Superseded v1 sweeps and earlier iterative drafts
```

## Quick Start Commands

Run all commands from the workspace root (`/Users/xiaomeiwang/Desktop/Astronomy`):

```bash
PY=/opt/anaconda3/envs/exoplanet/bin/python

# 1. Exoplanet Stage 1 Benchmark (TOI-270 multi-planet + known false positive)
$PY workflows/01_sweeps/run_stage1_benchmark.py

# 2. Exoplanet Sweeps
$PY workflows/01_sweeps/run_stage2_hunt.py --limit 40 --max-sectors 12
$PY workflows/01_sweeps/run_campaign1_siblings_800.py
$PY workflows/01_sweeps/run_campaign2_faint_mdwarfs.py
$PY workflows/01_sweeps/run_campaign3_ffi_1000.py

# 3. Multi-Domain Archival Campaigns (TTVs, FP retirement, non-standard transits, flares, LISA, BH/NS)
$PY workflows/04_campaigns/run_campaign.py --list
$PY workflows/04_campaigns/run_campaign.py 1a
$PY workflows/04_campaigns/run_campaign.py 2b

# 4. Deep Vetting, Canonical MCMC, TRICERATOPS, & Harmonized PDF Dossiers
$PY workflows/02_vetting/run_upgraded_joint_mcmc.py
$PY workflows/02_vetting/run_triceratops_canonical.py
$PY workflows/03_submission/build_upgraded_submission_package.py

# 5. Train / Re-evaluate Local MPS 1D CNN Transit Vetter
$PY workflows/ml/train_cnn_vetter.py

# 6. Workspace Health Checks
python3 -I _tools/index.py targets
python3 -I _tools/links.py
```

## Starting Something New

- **Promote a new candidate discovery:**
  1. Copy `_templates/target-dossier/` to `targets/TIC_<id>_<name>/`.
  2. Update its `CONTEXT.md` status (`candidate` -> `vetted` -> `validated` -> `ready-for-submission` -> `submitted`).
  3. Regenerate the target index: `python3 -I _tools/index.py targets`.
- **Launch a new science campaign:**
  1. Add the campaign module in `src/astro_campaigns/` (or a script in `workflows/`).
  2. Copy `_templates/campaign/CONTEXT.md` into `campaigns/<track>/<campaign_name>/CONTEXT.md`.
  3. Run `python3 -I _tools/links.py` to verify all links resolve.
