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
| `2b` | `2b_dormant_bh_ns/` | [../../src/astro_campaigns/campaign_2b_dormant_bh_ns.py](../../src/astro_campaigns/campaign_2b_dormant_bh_ns.py) · [../../src/astro_campaigns/deep_vet_2b_leads.py](../../src/astro_campaigns/deep_vet_2b_leads.py) | `top_bh_ns_candidates_vetted.csv`, `gaia_dr3_class3_all_dark_companions.csv`, `gaia_dr3_high_fm_sb1.csv`, `gaia_dr3_ellipsoidal_compact_companions.csv`, `summary.json`, `plots/` (3 figures), `deep_vet/` (15 4-panel dossiers + `deep_vet_top15_summary.csv`) | v2 upgraded: 3,500 Gaia DR3 orbits -> 420 strict Class III (169 MS, 54 subgiant, 196 giant, 1 sdB); recovered 2/2 DR3 BHs (BH1, BH2) & 20/21 El-Badry+24 NSs (31 confirmed NS total); 46 open/unstudied leads -> deep archival follow-up of top 15 (full `corr_vec` covariance MC, TESS QLP S3, ZTF, GALEX+Gaia+2MASS+AllWISE SEDs, X-ray/radio/RV surveys) promotes **6 Gold NS leads** (led by brand-new `AstroSpectroSB1` F3V `3416706995764557568` and open MS `6687541573416724608`) + **4 Silver DR4/RV leads** (led by $2.11\,M_\odot$ `6842264299919674752`) |

## Check

Verify known benchmarks (Gaia BH1, Gaia BH2, and >= 20/21 El-Badry+24 NSs in `2b_dormant_bh_ns/summary.json`) remain recovered cleanly and inspect `plots/` (AMRF discovery map, dereddened CMD, and 3D `AstroSpectroSB1` darkness diagnostic).
