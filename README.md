# Exoplanet Hunter (Local M4 Pro / NASA TESS)

Local-first exoplanet transit detection and 5-layer vetting toolkit built on public NASA TESS data (MAST).

## Setup

Uses the dedicated Python 3.11 conda environment `exoplanet`:

```bash
conda activate exoplanet
```

## Run Stage 1 Benchmark (TOI-270 Multi-Planet + Known False Positive)

```bash
/opt/anaconda3/envs/exoplanet/bin/python scripts/run_stage1_benchmark.py
```

## Run Stage 2 High-Value Nearby Quiet CVZ M-Dwarf Sweep

```bash
/opt/anaconda3/envs/exoplanet/bin/python scripts/run_stage2_hunt.py --limit 40 --max-sectors 12
```

Outputs (progress CSVs, ranked candidates, and PNG vetting report sheets) are written to `results/`.
