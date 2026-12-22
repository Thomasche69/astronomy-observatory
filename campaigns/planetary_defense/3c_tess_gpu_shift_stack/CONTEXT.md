---
title: Campaign 3C — MPS GPU Shift-and-Stack TESS Asteroid Hunter
description: PyTorch Apple Silicon MPS GPU Synthetic Tracking blind asteroid discovery on NASA TESS 200s ecliptic-plane FFIs
status: completed
track: planetary_defense
---

# Campaign 3C — MPS GPU Shift-and-Stack TESS Asteroid Hunter

One job: blindly detect Main-Belt and Near-Earth Asteroids streaming through NASA TESS ecliptic-plane Full-Frame Images using GPU shift-and-stack, cross-match against IMCCE SkyBoT, and export MPC 80-column tracklets.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Working (archive cache): `../../../data/ffi_fits/planetary_defense/`
- Live APIs: NASA TESS AWS S3 public FFI mirror, IMCCE SkyBoT, NASA/JPL Horizons (TESS-centric `@-95`)

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 3c` from workspace root.
2. Visually inspect Full / H1 / H2 verification stamps in `plots/` for both recovered known asteroids and any unmatched moving-object candidates.

## Outputs

- `blind_moving_objects.csv` — All split-half verified moving detections with WCS astrometry, TESS magnitudes, and SkyBoT cross-matches
- `mpc_tracklets.txt` — Minor Planet Center (C57 = TESS) 80-column astrometry tracklets
- `plots/FIELD_MAP_*.png` & `plots/STAMP_*.png`
- `summary.json`

## Check

Confirm known SkyBoT asteroids are blindly recovered at high SNR in both H1 and H2, and manually verify split-half stamps before reporting any unmatched tracklet to the MPC.
