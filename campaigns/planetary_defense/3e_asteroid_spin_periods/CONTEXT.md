---
title: Campaign 3E — Continuous 5-Day TESS Asteroid Spin Period & Shape Survey
description: Continuous 96-120 hour 200-second TESS photometry, LTC-corrected 2-harmonic bimodal rotation periods, minimum axis ratios, tumbler/binary checks, and ALCDEF exports for JPL-SBDB-unmeasured asteroids
status: completed
track: planetary_defense
---

# Campaign 3E — Continuous 5-Day TESS Asteroid Spin Period & Shape Survey

One job: measure unbroken multi-day space-based rotation periods, shape elongations (`a/b`), and tumbler/binary signatures for Mars-Crossers and Main-Belt Asteroids with no published rotation period in JPL SBDB, calibrated against known-period benchmarks and exported in ALCDEF format.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Working (archive cache): `../../../data/ffi_fits/planetary_defense/`
- Live APIs: NASA TESS AWS S3 public FFI mirror, NASA/JPL Horizons (TESS-centric `@-95`)

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 3e` from workspace root.
2. Visually inspect split-half phase-folded rotation dossiers in `plots/SPIN_*.png` and cross-check every `U=3` new period against LCDB/literature.

## Outputs

- `asteroid_spin_catalog.csv` — Full catalog of measured rotation periods, bootstrap uncertainties, amplitudes, axis ratios, and split-half agreement
- `alcdef/` — ALCDEF-standard LTC-corrected, distance-reduced photometry files (`MPCCODE=C57`)
- `plots/SPIN_*.png` — 4-panel continuous light curve, 2-harmonic periodogram, split-half phase fold, and residual tumbler/binary check
- `summary.json`

## Check

Confirm known-period benchmarks (`(852) Wladilena` `4.6134 hr`, `(2052) Tamriko` `7.4702 hr`) are recovered to `< 0.01 hr`, verify split-half coherence visually on every `U=3` discovery, and check LCDB/literature before claiming a first-ever measurement.
