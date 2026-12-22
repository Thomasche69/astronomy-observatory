---
title: {CAMPAIGN_TITLE}
description: {ONE_LINE_SCIENCE_GOAL}
status: planned
track: {TRACK_NAME}
---

# {CAMPAIGN_TITLE}

One job: {CONCISE_GOAL_OF_THIS_CAMPAIGN}.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Working (archive cache): `../../../data/catalogs/` and `../../../data/manifests/`

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python {SCRIPT_PATH}` from workspace root.
2. Inspect generated summary JSON, ranked CSV catalog, and diagnostic plots.
3. Promote any top candidates to `targets/` using `_templates/target-dossier/`.

## Outputs

- `summary.json` — Run counts and top highlights
- `*.csv` — Ranked candidate tables
- `plots/` — Diagnostic plots (gitignored)

## Check

Verify `summary.json` is populated, known benchmarks (if applicable) are recovered cleanly, and top candidates pass manual inspection before promotion.
