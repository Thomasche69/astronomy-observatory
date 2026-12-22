---
title: Campaign 4B — IR-First MirONG & Dust-Obscured TDE Hunt (1,250 E+A & Dusty LIRG Galaxies)
description: Blind 10.5-year NEOWISE-R mid-infrared outburst scan across 1,250 SDSS DR17 E+A and dusty LIRG galaxies (1,147 analyzed, 12,044 effective gal-yr), packaged for RNAAS / arXiv & ATel submission.
status: done
track: extragalactic_transients
---

# Campaign 4B — IR-First MirONG & Dust-Obscured TDE Hunt

One job: flip the discovery direction from optical-first to **infrared-first** by scanning 1,250 nearby SDSS DR17 quiescent post-starburst (E+A) and bright dusty star-forming/LIRG galaxies across 10.5 years of batch-queried IRSA NEOWISE-R (`2014–2024`) photometry using an exact change-point onset + dual-band hot-dust reddening detector, then validating every candidate via raw NASA NEOWISE-R L1b pixel difference imaging, archival SDSS DR17 spectroscopy, 7-year ZTF DR light curves, 4-epoch VLA Sky Survey (VLASS 1.1–4.1, 2018–2025) 3 GHz cutouts, and live official IAU TNS novelty audits.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Working (archive cache): `../../../data/catalogs/`

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 4b` from workspace root.
2. Run pixel-level NASA NEOWISE-R L1b differencing, SDSS DR17 spectroscopic validation, and 4-epoch VLASS 3 GHz radio audits via `src/astro_campaigns/validate_sdss_j170_obscured_tde.py` and `src/astro_campaigns/validate_cgcg009_and_vlass.py`.
3. Harmonize canonical metrics, build publication figures, and compile the submission package via `src/astro_campaigns/build_track4_pub_assets.py` and `/opt/homebrew/bin/tectonic submission_package/mirong_obscured_tdes_4b.tex`.

## Outputs

- **Submission Package (`submission_package/`):**
  - [submission_package/SUBMISSION_CHECKLIST.md](submission_package/SUBMISSION_CHECKLIST.md) — Step-by-step RNAAS / arXiv, ATel, and IAU TNS submission checklist
  - `submission_package/mirong_obscured_tdes_4b.pdf` & `.tex` — 13-page visually audited LaTeX/PDF manuscript
  - `submission_package/canonical_manuscript_data.json` — Single-source harmonized dataset
  - `submission_package/catalog_5_mirong_discoveries.csv` — Machine-readable catalog of all 5 blind eruptions
  - `submission_package/ATEL_CGCG_009-041.txt`, `submission_package/ATEL_SDSS_J112306_020254.txt`, `submission_package/TNS_REPORT_ZTF25aajznaa.txt` — Ready-to-post external drafts
  - `submission_package/figures/` — Eight 240-DPI publication figures (`fig1`–`fig8`)
- **Raw Sweep Outputs:** `summary.json`, `benchmarks_verification.csv`, `mirong_ir_scan_all.csv`, `mirong_discoveries_vetted.csv`, `plots/`

## Check

Verify `3/3` Stage-0 benchmarks pass, confirm all manuscript/ATel/TNS numbers match `submission_package/canonical_manuscript_data.json`, and run a fresh live IAU TNS & NASA ADS check immediately prior to external upload.
