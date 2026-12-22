---
title: TIC {TIC_ID} ({SHORT_NAME})
description: {ONE_LINE_SUMMARY}
status: candidate
tic_id: {TIC_ID}
host_name: {HOST_NAME}
period_d: {PERIOD_DAYS}
rp_rearth: {RP_REARTH}
raw_fpp_pct: null
---

# TIC {TIC_ID} — {SHORT_NAME}

One job: hold all validation evidence, external follow-up data, and final submission artifacts for this candidate.

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (source sweep): `../../campaigns/exoplanet_sweeps/{SWEEP_DIR}/candidates.csv`

## Key Parameters

- **Discovery sweep:** {SWEEP_NAME}
- **TESS sectors / cadence:** {SECTORS}
- **Period / Epoch:** `P = {PERIOD_DAYS} d`, `T0 = {T0_BJD}`
- **Depth / Radius:** `{DEPTH_PPM} ppm`, `Rp = {RP_REARTH} R_Earth`
- **Host / Gaia DR3:** `Tmag = {TMAG}`, `R* = {R_STAR} R_Sun`, `RUWE = {RUWE}`

## Validation Checklist

- [ ] 5-layer automated vetting & multi-sector coherence check
- [ ] WCS-stacked TPF difference image & aperture-size depth test
- [ ] Joint Mandel-Agol MCMC + free-density `Delta-chi^2` check
- [ ] TRICERATOPS (5 x 1M draws) with ExoFOP contrast curves
- [ ] Harmonized 2-page PDF dossier + ExoFOP observing note

## Outputs

- `dossier/` — Final PDF dossier, ExoFOP observing note, and `figures/`
- `validation/` — MCMC chains, TRICERATOPS LCs/apertures, diagnostic plots
- `exofop_data/` — Speckle contrast curves and ground follow-up notes

## Check

Confirm all checklist items above pass [../../docs/methodology.md](../../docs/methodology.md), update `status:` in frontmatter, and run `python3 -I _tools/index.py targets`.
