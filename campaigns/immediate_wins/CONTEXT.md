# Immediate-Win Archival Campaigns (1A–1D)

One job: run high-impact archival astrophysics analyses on public TESS, Gaia DR3, and ExoFOP data with immediate publishable or community-useful deliverables.

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (shared archive cache): `../../data/manifests/`, `../../data/tess_fits/`, `../../data/catalogs/`

## Campaigns & Key Outputs

Run any campaign via `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py <id>`:

| ID | Folder | Module | Key Outputs | Latest Run Highlights |
|---|---|---|---|---|
| `1a` | `1a_ttv_ephemeris/` | [../../src/astro_campaigns/campaign_1a_ttv_ephemeris.py](../../src/astro_campaigns/campaign_1a_ttv_ephemeris.py) | `ttv_ephemeris_catalog.csv`, `jwst_ephemeris_drift_updates.csv`, `summary.json` | 47 systems analyzed; 5 with `Delta-BIC >= 6` (incl. TOI-270 c, KELT-1 b); 12 drifting >= 10 min by 2027 |
| `1b` | `1b_fp_retirement/` | [../../src/astro_campaigns/campaign_1b_fp_retirement.py](../../src/astro_campaigns/campaign_1b_fp_retirement.py) | `fp_retirement_audit.csv`, `confirmed_false_positives.csv`, `exofop_notes/`, `summary.json` | 72 TOIs audited; 15 flagged `RETIRE_EB_SEC` with drafted ExoFOP retirement notes |
| `1c` | `1c_nonstandard_transits/` | [../../src/astro_campaigns/campaign_1c_nonstandard_transits.py](../../src/astro_campaigns/campaign_1c_nonstandard_transits.py) | `track1_exocomet_asymmetric_dips.csv`, `track2_triple_eb_circumbinary.csv`, `track3_white_dwarf_tess_transits.csv`, `summary.json` | 29 triple-EB candidates (8 with extra eclipses), 6 white-dwarf dipper candidates |
| `1d` | `1d_mdwarf_flares/` | [../../src/astro_campaigns/campaign_1d_mdwarf_flares.py](../../src/astro_campaigns/campaign_1d_mdwarf_flares.py) | `mdwarf_space_weather_catalog.csv`, `individual_flares_catalog.csv`, `summary.json` | 45 M-dwarf hosts audited; 643 flares cataloged (2 `EXTREME_STRIPPING`: GJ 896 A, Proxima Cen) |

## Check

Confirm each folder's `summary.json` and CSVs regenerated cleanly without empty tables, and review `plots/` for top-ranked systems before publishing notes.
