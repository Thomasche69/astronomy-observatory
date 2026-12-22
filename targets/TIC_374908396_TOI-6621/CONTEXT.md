---
title: TIC 374908396 (TOI-6621 inner 1.99 d sub-Neptune)
description: Uncatalogued inner 2.45 R_Earth sibling candidate in TOI-6621; 26 sectors / 4 cycles, raw FPP=0.29%
status: ready-for-submission
tic_id: 374908396
host_name: TOI-6621
period_d: 1.986076
rp_rearth: 2.45
raw_fpp_pct: 0.29
---

# TIC 374908396 — TOI-6621 Inner Sibling Candidate (P = 1.986076 d)

One job: hold all validation evidence, ExoFOP follow-up inputs, and final submission artifacts for the uncatalogued inner sub-Neptune candidate in TOI-6621.

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (external ExoFOP): `exofop_data/TOI6621_Gemini8m_832nm_triceratops.csv`, `exofop_data/TOI6621_Gemini8m_562nm_triceratops.csv`, `exofop_data/TOI6621_LCO_NEBcheck.txt`
- Working (canonical batch JSONs): `../_batches/20261220_exofop_ctoi_batch1/joint_mcmc_submission_params.json`, `../_batches/20261220_exofop_ctoi_batch1/triceratops_canonical_summary.json`

## Key Canonical Parameters

- **Data:** 26 TESS sectors across 4 Cycles / 7.3 years (6 Cycle 7 SPOC 2-min sectors `S87–S90, S93, S97` + 20 earlier QLP FFI sectors in Cycles 1, 3, 5)
- **Known sibling masked:** `TOI-6621.01` (`4.28078 d`, PC)
- **Period / Epoch:** `P = 1.986076 +/- 0.000003 d`, `T0 = BJD_TDB 2460755.38014 +/- 0.00137` (`+/- 3.0 min` Jan 2027 timing)
- **Depth / Size:** `1275.0 +/- 96.4 ppm` (LD) / `1186 +/- 80 ppm` (14.8 sigma box), `Rp = 2.45 +/- 0.23 R_Earth`
- **Vetting & TRICERATOPS (5 x 1M):** White MES `12.84`, Red-Noise SNR `13.78 sigma`, Gaia DR3 `RUWE = 1.006`, free stellar density `2.77 g/cm^3` (`Delta-chi^2 = 0.06` vs TIC v8 `2.93`); Raw FPP `0.29 +/- 0.02%` (zero boost), Raw NFPP `0.17%`.
- **Follow-up Strategy:** Clearing dominant neighbor `TIC 733419808` (4.19" NW) + wider FOV stars under good seeing (<1.0") or 2m-class transit drops NFPP to `0.00%`.

## Outputs

- Final PDF dossier: [dossier/Vetting_Dossier_TIC374908396_TOI6621_1p99d.pdf](dossier/Vetting_Dossier_TIC374908396_TOI6621_1p99d.pdf)
- ExoFOP observing note: [dossier/obsnote_TIC374908396_20261220.txt](dossier/obsnote_TIC374908396_20261220.txt)
- Harmonized figures: `dossier/figures/` (3 PNGs)
- Validation chains, early QLP data & TRICERATOPS inputs: `validation/`
- Combined ExoFOP upload batch: [../_batches/20261220_exofop_ctoi_batch1/CONTEXT.md](../_batches/20261220_exofop_ctoi_batch1/CONTEXT.md)

## Check

Human review of the ExoFOP upload placeholders (`<YOUR_EXOFOP_USERNAME>`, `<PUBLISHED_PAPER_OR_DOI_URL>`) and live ExoFOP status before uploading `TIC374908396.01`.
