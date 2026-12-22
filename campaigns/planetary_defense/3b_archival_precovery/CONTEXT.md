---
title: Campaign 3B — Pre-Discovery Archival Precovery Finder
description: Search multi-observatory archives (DECam, HSC, MegaCam, Pan-STARRS) via CADC SSOIS + JPL Horizons for pre-discovery NEA detections
status: completed
track: planetary_defense
---

# Campaign 3B — Pre-Discovery Archival Precovery Finder

One job: find pre-discovery archival optical exposures of short-arc Sentry Virtual Impactors and PHAs where predicted brightness and 3σ uncertainty allow real precovery astrometry.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Working: [../3a_nea_threat_tracker/precovery_priority_targets.csv](../3a_nea_threat_tracker/precovery_priority_targets.csv)
- Live APIs: CADC SSOIS + NASA/JPL Horizons

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 3b` from workspace root.
2. Inspect `detectable_precovery_gems.csv` and `plots/precovery_opportunities_map.png`.

## Outputs

- `archival_precovery_opportunities.csv` — All pre-discovery optical survey hits with Horizons `V_pred`, trailing loss, and `3σ` error ellipses
- `detectable_precovery_gems.csv` — High-feasibility pre-discovery exposures with direct CADC FITS datalinks
- `2021_GX9_precovery/` — Pixel-level Gaia-calibrated difference-imaging precovery analysis of `2021 GX9` on CTIO-4m/DECam `c4d_210326_043621` (`S27`, HDU 6) via [../../../src/astro_campaigns/precovery_2021gx9_decam.py](../../../src/astro_campaigns/precovery_2021gx9_decam.py)
- `plots/precovery_opportunities_map.png`
- `summary.json`

## Check

Verify strictly pre-discovery MJDs (`years_before_disc > 0`), realistic trailing penalties, and valid CADC datalinks.
