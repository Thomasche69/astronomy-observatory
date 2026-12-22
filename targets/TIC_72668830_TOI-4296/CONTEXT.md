---
title: TIC 72668830 (TOI-4296 inner 2.00 d super-Earth)
description: Uncatalogued inner 1.67 R_Earth sibling candidate in TOI-4296; MES=10.95, raw FPP=3.56%
status: ready-for-submission
tic_id: 72668830
host_name: TOI-4296
period_d: 2.000545
rp_rearth: 1.67
raw_fpp_pct: 3.56
---

# TIC 72668830 — TOI-4296 Inner Sibling Candidate (P = 2.000545 d)

One job: hold all validation evidence, ExoFOP follow-up inputs, and final submission artifacts for the uncatalogued inner super-Earth candidate in TOI-4296.

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (external ExoFOP): `exofop_data/TOI4296_SOAR4m_879nm_triceratops.csv`, `exofop_data/TOI4296_SOAR4m_879nm_speckle.pdf`, `exofop_data/TOI4296_LCO_notes.txt`
- Working (canonical batch JSONs): `../_batches/20261220_exofop_ctoi_batch1/joint_mcmc_submission_params.json`, `../_batches/20261220_exofop_ctoi_batch1/triceratops_canonical_summary.json`

## Key Canonical Parameters

- **Data:** 7 TESS SPOC 2-min sectors (`S3, S30, S97, S105–S108`, 8-year baseline, 79 transits)
- **Known siblings masked:** `TOI-4296.02` (`5.10 d`, PC), `TOI-4296.03` (`12.49 d`, PC); `.01` is retired FA
- **Period / Epoch:** `P = 2.000545 +/- 0.000003 d`, `T0 = BJD_TDB 2460985.55178 +/- 0.00135`
- **Depth / Size:** `295.8 +/- 27.4 ppm` (LD) / `277 +/- 23 ppm` (12.1 sigma box), `Rp = 1.67 +/- 0.14 R_Earth`
- **Vetting & TRICERATOPS (5 x 1M):** White MES `10.95`, Red-Noise SNR `11.25 sigma`, leave-S105-out `10.0 sigma`; Raw FPP `3.56 +/- 0.23%` ("Likely Planet", zero boost), NFPP `0.097%` (~0% after aperture test ruling out 35.3" neighbor).
- **Caveats / Follow-up:** Gaia DR3 `RUWE = 1.345` (check for <50 mas companion); `0.32 mmag` depth is suited for CHEOPS, large-aperture transit, or joint RV monitoring rather than 1m SG1.

## Outputs

- Final PDF dossier: [dossier/Vetting_Dossier_TIC72668830_TOI4296_2p00d.pdf](dossier/Vetting_Dossier_TIC72668830_TOI4296_2p00d.pdf)
- ExoFOP observing note: [dossier/obsnote_TIC72668830_20261220.txt](dossier/obsnote_TIC72668830_20261220.txt)
- Harmonized figures: `dossier/figures/` (3 PNGs)
- Validation chains & TRICERATOPS inputs: `validation/`
- Combined ExoFOP upload batch: [../_batches/20261220_exofop_ctoi_batch1/CONTEXT.md](../_batches/20261220_exofop_ctoi_batch1/CONTEXT.md)

## Check

Human review of the ExoFOP upload placeholders (`<YOUR_EXOFOP_USERNAME>`, `<PUBLISHED_PAPER_OR_DOI_URL>`) and live ExoFOP status before uploading `TIC72668830.01`.
