---
title: Campaign 3F — Deep 4-Meter CTIO/DECam Blind Hunt for Undiscovered Asteroids
description: Apple Silicon MPS GPU difference-imaging shift-and-stack discovery of 19 Newtonian-verified multi-night uncatalogued asteroids (including flagship 3-night 14.10-day C/B-type Themis discovery D25U27 with g,r,i colors), 117 Gaia DR3 MPC/ADES observations, and LaTeX manuscript
status: completed
track: planetary_defense
---

# Campaign 3F — Deep 4-Meter CTIO/DECam Blind Hunt for Undiscovered Asteroids

One job: push past the `V ≈ 22` completeness limit of routine surveys using public October 2025 CTIO-4m/DECam `VR`, `g`, `r`, and `i` sequences (NOIRLab `2025B-213846`, `1.12"–1.26"` seeing) to blindly discover genuinely uncatalogued sub-kilometer asteroids (`VR = 22.7–25.5`), verify them with exact topocentric ICRF 2-body Newtonian orbit fitting across 2–3 nights (`46.5 hr` to `14.10 days`), and measure multiband rock colors.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Working (archive cache): `../../../data/ffi_fits/planetary_defense/decam_3f_nepmoons/`
- Live APIs: NOIRLab Astro Data Archive (single-HDU DECam InstCal), ESA Gaia DR3 & Pan-STARRS DR1 (VizieR), NASA/JPL `sb_ident` & Horizons (`W84@399`), IMCCE SkyBoT

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 3f` (Night 1 blind search on CCDs `S18` & `S24`).
2. Run `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/link_night2_expand_S18_S22.py` (independent Night 2 blind search on `S11`, `S17`, `S18`, `S22` + exact topocentric ICRF 2-body Newtonian fitting).
3. Run `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/recover_night3_14day.py` (Night 3 `2025 Oct 26` `r`-band recovery + 9-epoch 14.10-day 6-element Keplerian orbit fit + `g, r, i` rock color photometry).

## Outputs

- `submission_package/decam_19_undiscovered_asteroids.tex` & `.pdf` — Complete publication-grade LaTeX manuscript & compiled PDF
- `submission_package/ades_19_multinight_discoveries.psv` & `mpc80_19_multinight_discoveries.txt` — **117** official `W84` Gaia DR3 astrometry records (9 epochs for 3-night `D25U27` + 6 epochs each for 18 two-night discoveries)
- `linked_multinight_19_discoveries.csv`, `linked_3night_14day_orbits.json`, `d25u27_gri_colors.json` — Master orbital & color catalogs
- `plots_3night/`, `plots_linked/`, `paper_figures/` — 9-panel 3-night & `g,r,i` color plates for `D25U27`, 2-night split-half forensic plates, and Kirkwood-gap orbital overview map

## Check

Verify all 5 Night-1 benchmarks match JPL Horizons (`0.01"–0.08"` multi-opposition; `(2021 RM110)` 2-body fit `0.016"` RMS predicting Night 3 to `52"`), confirm every retained linked discovery obeys a bound 2-body Newtonian orbit (`0.021"–0.168"` RMS; rejecting hyperbolic `D25U38`), confirm `D25U27` 9-epoch 14.10-day orbit (`0.139"` RMS) + `g,r,i` detections, and verify zero catalog matches across all 3 nights (`>17,500` JPL `sb_ident` records + `>1,450` exact Horizons ephemerides + SkyBoT).
