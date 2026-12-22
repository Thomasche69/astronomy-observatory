# Targets — Promoted Discovery Dossiers

Record library of individual candidates promoted out of broad sweeps into full statistical validation and ExoFOP submission dossiers.

See the auto-generated roster in [_index.md](_index.md) (rebuild via `python3 -I _tools/index.py targets`).

## Target Lifecycle

`candidate` -> `deep-vetted` -> `validated` -> `ready-for-submission` -> `submitted` (or `retired-fp`)

## Uniform Record Shape

Every target folder (`TIC_<id>_<name>/`) is stamped from [../_templates/target-dossier/CONTEXT.md](../_templates/target-dossier/CONTEXT.md):

- `CONTEXT.md` — YAML frontmatter (`title`, `description`, `status`) + canonical parameters, scorecard, and next action
- `dossier/` — Final 2-page PDF vetting dossier, ExoFOP observing note, and `figures/`
- `validation/` — Canonical MCMC chains (`.npz`), TRICERATOPS light curves & apertures, DV plots
- `exofop_data/` — External follow-up inputs (speckle contrast curves, LCO notes)

Combined multi-target ExoFOP bulk upload files and cross-target JSON summaries live in `_batches/` (current: [_batches/20261220_exofop_ctoi_batch1/CONTEXT.md](_batches/20261220_exofop_ctoi_batch1/CONTEXT.md)).

## Check

Before moving a target to `ready-for-submission`, verify every requirement in [../docs/methodology.md](../docs/methodology.md) (Sections 2 & 4).
