# Campaigns — Surveys & Multi-Domain Science Runs

Overview of all broad survey sweeps and archival astrophysics campaigns.

## Tracks

| Track | Folder & Contract | Scope |
|---|---|---|
| Benchmarks | `benchmarks/stage1_benchmark/` | TOI-270 multi-planet recovery + known false-positive verification |
| Exoplanet Sweeps | [exoplanet_sweeps/CONTEXT.md](exoplanet_sweeps/CONTEXT.md) | CVZ M-dwarfs, 800-host sibling planets, faint M-dwarfs, 1,000-star FFI sweep |
| Immediate Wins (1A–1D) | [immediate_wins/CONTEXT.md](immediate_wins/CONTEXT.md) | TTV/orbital decay, ExoFOP FP retirement, non-standard transits, M-dwarf superflares |
| Compact Objects (2A–2B) | [compact_objects/CONTEXT.md](compact_objects/CONTEXT.md) | LISA verification ultra-compact binaries & Gaia DR3 dormant BH/NS companions |

## Adding a New Campaign

1. Place reusable science code in `src/astro_campaigns/` (or a runnable workflow script in `workflows/`).
2. Copy [../_templates/campaign/CONTEXT.md](../_templates/campaign/CONTEXT.md) into `campaigns/<track>/<campaign_name>/CONTEXT.md`.
3. Add the new campaign to the track's `CONTEXT.md` table and run `python3 -I _tools/links.py`.
