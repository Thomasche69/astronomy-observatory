---
title: Campaign 4A — Joint ZTF + NEOWISE-R TDE & Mid-IR Dust Echo Hunt
description: Hunt unreported/unclassified Tidal Disruption Events, mid-IR dust echoes, and extreme nuclear transients using ZTF alert photometry, 10.5-year NEOWISE-R W1/W2 light curves, host-galaxy catalogs, and live IAU TNS verification.
status: active
track: extragalactic_transients
---

# Campaign 4A — Joint ZTF + NEOWISE-R TDE & Mid-IR Dust Echo Hunt

One job: harvest high-probability extragalactic TDE and superluminous transient candidates from live ALeRCE ZTF forced-photometry classifiers (`ATAT` and `BHRF`), vet them against Gaia DR3 foreground stars, Milliquas AGNs, AAVSO VSX variables, GLADE+/SDSS/AllWISE host galaxies, and official live IAU TNS records, and uncover delayed mid-infrared dust echoes in 10.5-year IRSA NEOWISE-R (`W1`/`W2`) light curves.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Working (archive cache): `../../../data/catalogs/`

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 4a` from workspace root (supports `--pilot` / `--max-vet N` CLI flags).
2. Inspect `summary.json`, `benchmarks_verification.csv`, `tde_dust_echo_candidates.csv`, and 4-panel diagnostic plots in `plots/` (DESI Legacy DR10 host stamp, ZTF `g/r` + `t^{-5/3}` fallback fit, 10.5-yr NEOWISE `W1/W2` dust echo, and color trajectories).
3. Promote vetted discovery candidates to `targets/` or prepare IAU TNS / ATel reporting bundles.

## Outputs

- `summary.json` — Run counts, benchmark recovery metrics, and top discovery highlights
- `benchmarks_verification.csv` — Recovery metrics on `TDE 2019qiz`, `TDE 2019dsg`, and `TDE 2021ehb`
- `tde_dust_echo_candidates.csv` — Full vetted & ranked candidate catalog with optical, mid-IR dust echo, host, and live IAU TNS columns
- `alerce_harvest_raw.csv` — Deduplicated raw ALeRCE candidate harvest
- `plots/` — Overview chart and 4-panel vetting sheets per top candidate and benchmark (gitignored)

## Check

Verify `TDE 2019qiz` and `TDE 2019dsg` both recover `STRONG_DUST_ECHO` (`ΔW2 >= 1.0 mag`, `SNR >= 10`) while dust-poor control `TDE 2021ehb` shows quiescent IR stability (`|ΔW2| < 0.10 mag`), and visually verify RGB host stamps + light curves for every Tier-1 / Tier-2 candidate.
