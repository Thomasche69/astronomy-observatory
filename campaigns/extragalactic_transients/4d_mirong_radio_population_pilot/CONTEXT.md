---
title: Campaign 4D — Dust-Obscured TDE / MirONG 30-Year Multi-Frequency Radio Outflow Pilot
description: Population-level test of canonical Fermi DSA vs. steep/thermal synchrotron cutoffs and late-time radio outflow rates across Masterson+24 WTP TDEs, Jiang+21 MirONGs, and Track 4B discoveries.
status: pilot-complete
track: extragalactic_transients
---

# Campaign 4D — Dust-Obscured TDE / MirONG Radio Outflow Pilot

One job: test across the published dust-obscured TDE / MirONG population whether `CGCG 009-041`'s failure of canonical Fermi DSA ($p=2.5$) and steep high-frequency cutoff is universal (Branch A) or selective (Branch B / evolutionary dichotomy), while measuring the resolution-proof late-time radio outflow rate in dusty galactic nuclei.

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Prior physics baseline: [../4c_cgcg009_physics_theory/CONTEXT.md](../4c_cgcg009_physics_theory/CONTEXT.md)
- Live archival surveys queried: VizieR (Jiang+21 catalog, NVSS, FIRST, VLASS Epoch 1), CASDA TAP (ASKAP RACS-low1, mid1, high1, low2, and VAST DR1), SkyView (NVSS 45" forced photometry), CADC SIAv2 + SODA (VLASS 1.1–4.1 2018–2025 and Single-Epoch spectral-index maps), and Masterson et al. (2024, arXiv 2401.01403) Gold+Silver WTP catalog.

## Process

1. Stage 1 catalog cross-match across 104 Jiang+21 + Track 4B MirONGs (`Dec < +40°`):
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4d_mirong_radio_pilot.py`
2. Stage 2 direct 4-epoch VLASS (2018–2025) FITS cutouts & time-matched ASKAP spectral indices across 25 priority targets:
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4d_mirong_radio_stage2.py`
3. Resolution-proof audit (`1995 NVSS 45"` forced photometry + `ASKAP RACS` compactness $S_{\rm tot}/S_{\rm peak}$ + `VLASS-SE` 8" apertures + `WTP15acbuuv` physics fit):
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4d_audit_and_physics.py`
4. Complete 18/18 Masterson+24 census synthesis & 3-panel diagnostic figure:
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4d_pilot_summary_and_plot.py`

## Key Pilot Findings

- **Complete 18/18 Masterson+24 WTP Radio Census (`15` in 4-epoch VLASS, `3` deep-south ASKAP):**
  - **2/15 (`13.3%`, 95% CI `3.7%–37.9%`)** launched luminous, compact, resolution-proof 3 GHz nuclear outflows (`WTP14adeqka`: `26.1 → 66.1 → 29.4 mJy`, `226σ`, Golay+25; **`WTP15acbuuv`**: `9.69 → 5.60 → 1.28 → 0.96 mJy`, **`38.3σ` fade**, `-90%`, newly modeled at 0.89–3.0 GHz here).
  - `WTP15acbgpn` is a persistent pre-flare radio AGN (`NVSS = 9.7 mJy`, `FIRST = 5.96 mJy`) with mild `3.8σ` core variability (`3.21 → 3.98 → 3.70 → 3.13 mJy`).
  - All 12 remaining VLASS-monitored WTP TDEs are 3 GHz-quiet/steady (`< 0.8 mJy`, `< 2σ` variability through late 2025).
- **The Resolution-Trap Discovery (90% False-Positive Warning for Naive RACS–VLASS Surveys):**
  - 9 out of 10 apparent "ultra-steep ($\alpha \le -1.5$)" MirONGs/WTPs (`J010320`, `WTP16aatsnw`, `WTP18aajkmk`, `WTP17aalzpx`, `WTP14adbjsh`, `WTP18aampwj`, `J140950`, `J020552`, `IC 1011`) were proven to be **extended star-forming host disks** (`RACS S_tot/S_peak = 1.38–22.5`, already present at `1.4–30.2 mJy` in 1995 NVSS 45" forced photometry, and resolved out by VLASS's `2.5"` beam).
- **Theory Verdict (Naive Branch A Refuted → Hybrid / Evolutionary Dichotomy):**
  - Canonical Fermi DSA ($p \approx 2.3\text{–}2.5$) **holds** on rising/peak dust-obscured outflows (`WTP14adeqka`: $p = 2.31 \pm 0.09$, Golay+25; `VT J1548`: `0.34 → 1.43 → 3.47 → 1.86 mJy`, `14.6σ`, VLASS-SE $\alpha = -0.40 \to +0.24$).
  - However, **both late-time fading outflows** (`CGCG 009-041` at `5–9 yr`, $\Delta\text{BIC} = -71$; and **`WTP15acbuuv`** at `5–10 yr`, where 3 GHz crashes as $t^{-3.7\text{ to }-6}$ while 0.9 GHz stays flat at `3.51 → 3.37 mJy`, $\Delta\chi^2 = -5.3$) exhibit the **same late-time 0.9 GHz plateau + 3 GHz collapse**, pointing toward rapid late-time high-frequency electron cooling/cutoff or shock-shell exit in dusty nuclei.

## Outputs

- `pilot_verdict_summary.json` — Machine-readable pilot counts, resolution audit, and theory verdict
- `masterson24_wtp_18_complete_census.csv` — Complete 18/18 Masterson+24 Gold+Silver WTP radio census
- `pilot_stage2_resolution_audit.csv` — 25-target 1995 NVSS forced + RACS compactness + 4-epoch VLASS audit
- `pilot_stage2_4epoch_vlass_askap_table.csv` — Raw Stage 2 4-epoch VLASS + ASKAP broadband table
- `pilot_stage2_full_audit.json` — Full CASDA RACS, NVSS forced, VLASS-SE aperture, and `WTP15acbuuv` model fits
- `mirong_radio_crossmatch_stage1.csv` — Full 104-target Jiang+21 + Track 4B Stage 1 radio cross-match
- `plots/fig1_pilot_mirong_radio_population.png` — 3-panel resolution-trap, 4-epoch VLASS, and broadband physics figure (gitignored)

## Check

Verify `pilot_verdict_summary.json` and `masterson24_wtp_18_complete_census.csv` are populated, `WTP14adeqka` and `VT J1548` benchmarks are recovered cleanly, and `plots/fig1_pilot_mirong_radio_population.png` renders with zero label overlap.
