---
title: Campaign 3D — Wide-Field (31 sq deg) Blind TESS Asteroid Discovery Sweep
description: Fused 2-channel MPS GPU Shift-and-Stack across 30.8 sq deg of fresh 2025 Sector 91 southern ecliptic opposition FFIs with analytical 3D parallax cross-matching and automatic Night-2 linkage verification
status: completed
track: planetary_defense
---

# Campaign 3D — Wide-Field Blind TESS Asteroid Discovery Sweep

One job: push Apple Silicon MPS GPU Synthetic Tracking to `30.8 sq deg` and `12.2 hr` (`220 × 200s` frames) on fresh 2025 NASA TESS Sector 91 southern ecliptic opposition FFIs, hunting genuinely uncatalogued Solar System asteroids and fast NEAs with automatic Night-2 linkage verification.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Working (archive cache): `../../../data/ffi_fits/planetary_defense/`
- Live APIs: NASA TESS AWS S3 public FFI mirror, IMCCE SkyBoT, NASA/JPL Horizons (TESS ICRF state vector & `@-95`)

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 3d` from workspace root.
2. Visually inspect `plots/MOSAIC_S91_31sqdeg_discovery_map.png` and every `STAMP_*_UNMATCHED.png` / `STAMP_*_N2LINKED.png` before external MPC verification.

## Outputs

- `wide_blind_moving_objects.csv` — Full catalog of all blindly detected moving objects across the 30.8 sq deg mosaic
- `mpc_tracklets_s91.txt` — Minor Planet Center (`C57`) 80-column single-night and two-night astrometric tracklets
- `plots/MOSAIC_S91_31sqdeg_discovery_map.png` & `plots/STAMP_*.png`
- `summary.json`

## Check

Verify median analytical TESS-centric residual against both SkyBoT and direct Horizons `@-95` is `< 10"`, and manually vet Night-1 + Night-2 stamps and MPC Checker for every unmatched candidate.
