# ExoFOP CTOI Submission Batch 1 (2026-12-20)

One job: hold the combined multi-target ExoFOP bulk upload files and harmonized canonical JSON summaries for our first sibling-planet discovery batch.

## Included Targets

- [../../TIC_72668830_TOI-4296/CONTEXT.md](../../TIC_72668830_TOI-4296/CONTEXT.md) (`TIC72668830.01`, P = 2.000545 d, Rp = 1.67 R_Earth)
- [../../TIC_374908396_TOI-6621/CONTEXT.md](../../TIC_374908396_TOI-6621/CONTEXT.md) (`TIC374908396.01`, P = 1.986076 d, Rp = 2.45 R_Earth)

## Batch Files

- [rnaas_toi4296_toi6621_siblings.tex](rnaas_toi4296_toi6621_siblings.tex) & [rnaas_toi4296_toi6621_siblings.pdf](rnaas_toi4296_toi6621_siblings.pdf) — Concise RNAAS-ready Research Note (<1,500 words, 1 table) covering both candidates
- [ZENODO_METADATA.json](ZENODO_METADATA.json) & [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) — Zenodo archive metadata & RNAAS/ExoFOP upload sequence
- [params_planet_20261220_001.txt](params_planet_20261220_001.txt) — ExoFOP pipe-delimited bulk planet parameter upload file
- [obsnotes-20261220-001.txt](obsnotes-20261220-001.txt) — ExoFOP bulk observing note manifest
- [joint_mcmc_submission_params.json](joint_mcmc_submission_params.json) — Canonical joint 6-param Mandel-Agol MCMC posteriors
- [triceratops_canonical_summary.json](triceratops_canonical_summary.json) — Harmonized 5 x 1M TRICERATOPS summaries
- [harmonized_audit.json](harmonized_audit.json) — Stacked WCS centroid, aperture depth, and leave-S105-out audit
- [nasa_dv_mcmc_summary.json](nasa_dv_mcmc_summary.json) — NASA DV red-noise, bootstrap FAP, and telemetry null results

## Rebuild Pipeline

Run from the workspace root:

1. `/opt/anaconda3/envs/exoplanet/bin/python workflows/02_vetting/run_upgraded_joint_mcmc.py`
2. `/opt/anaconda3/envs/exoplanet/bin/python workflows/02_vetting/run_triceratops_canonical.py`
3. `/opt/anaconda3/envs/exoplanet/bin/python workflows/03_submission/build_upgraded_submission_package.py`

## Check

Verify all placeholder tags in [params_planet_20261220_001.txt](params_planet_20261220_001.txt) and [obsnotes-20261220-001.txt](obsnotes-20261220-001.txt) are filled before submission against [../../../docs/exofop_official_template.txt](../../../docs/exofop_official_template.txt).
