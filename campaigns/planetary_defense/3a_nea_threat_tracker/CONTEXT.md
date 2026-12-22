---
title: Campaign 3A — Live NEA Threat Monitor & 3D Orbit Propagator
description: Live NASA JPL Sentry, Scout NEOCP, <15 LD close-approach tracker, and exact Keplerian 3D orbit propagation
status: completed
track: planetary_defense
---

# Campaign 3A — Live NEA Threat Monitor & 3D Orbit Propagator

One job: ingest live NASA/JPL CNEOS threat streams (Sentry, Scout NEOCP, CAD, SBDB), propagate exact 3D Keplerian orbits, and rank short-arc Virtual Impactors for precovery.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Live APIs: NASA/JPL `sentry.api`, `scout.api`, `cad.api`, `sbdb.api`

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 3a` from workspace root.
2. Inspect `summary.json`, `precovery_priority_targets.csv`, `scout_live_neocp.csv`, and diagnostic plots in `plots/`.

## Outputs

- `sentry_impact_risk.csv` — Full active Sentry Virtual Impactor catalog with computed impact energies
- `scout_live_neocp.csv` — Live unconfirmed NEOCP discoveries
- `close_approaches_2027.csv` — All Earth close approaches `< 15 LD` through Dec 2027
- `priority_nea_orbits.csv` & `precovery_priority_targets.csv` — Propagated osculating orbits & short-arc precovery targets
- `plots/solar_system_nea_orbits_map.png` & `plots/close_approaches_and_risk_dashboard.png`
- `summary.json`

## Check

Verify Sentry, Scout, and CAD counts are populated and famous benchmarks (`99942 Apophis`, `101955 Bennu`, `137108` 2027-Aug-07 1-LD flyby) appear cleanly.
