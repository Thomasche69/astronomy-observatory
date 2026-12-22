# Compact Objects Campaigns (2A–2B)

One job: search archival TESS 20s/2min photometry and Gaia DR3 astrometry/spectroscopy for ultra-compact gravitational-wave binaries and dormant black holes / neutron stars.

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (shared archive cache): `../../data/manifests/`, `../../data/tess_fits/`

## Campaigns & Key Outputs

Run via `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py <id>`:

| ID | Folder | Module | Key Outputs | Latest Run Highlights |
|---|---|---|---|---|
| `2a` | `2a_lisa_binaries/` | [../../src/astro_campaigns/campaign_2a_lisa_binaries.py](../../src/astro_campaigns/campaign_2a_lisa_binaries.py) | `lisa_ultracompact_candidates.csv`, `summary.json` | 50 targets scanned; 7 coherent ultra-compact binaries, 5 LISA-detectable (`SNR >= 7`), 3 potentially uncatalogued |
| `2b` | `2b_dormant_bh_ns/` | [../../src/astro_campaigns/campaign_2b_dormant_bh_ns.py](../../src/astro_campaigns/campaign_2b_dormant_bh_ns.py) | `top_bh_ns_candidates_vetted.csv`, `gaia_dr3_class3_all_dark_companions.csv`, `gaia_dr3_high_fm_sb1.csv`, `summary.json` | 1,348 astrometric binaries queried; recovered Gaia BH1 & BH2 benchmarks; 21 clean BH/NS candidates vetted |

## Check

Verify known benchmarks (e.g., Gaia BH1 / Gaia BH2 in `2b_dormant_bh_ns/summary.json`) remain recovered cleanly and inspect `plots/` for uncatalogued top candidates.
