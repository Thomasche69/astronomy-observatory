---
title: Campaign 4E — Full-Population 154-Target Dust-Obscured TDE & MirONG 30-Year Radio Census
description: Complete 4-epoch VLASS (2017–2025) + 4-band ASKAP RACS + 1995 NVSS-forced + LOFAR LoTSS DR2 census of all 137 Jiang+21 MIRONGs, 18 Masterson+24 WTP TDEs, and Track 4B discoveries.
status: complete
track: extragalactic_transients
---

# Campaign 4E — Full-Population Dust-Obscured TDE & MirONG Radio Census

One job: deliver a 100%-complete, resolution-proof 30-year multi-frequency radio outflow census and shock-physics test across ALL published dust-obscured TDEs and MirONGs (`N = 154` unique targets: 137 Jiang+21 MIRONGs + 18 Masterson+24 Gold/Silver WTP TDEs + Track 4B + `TDE 2018hyz` calibration benchmark, with 5 overlaps deduplicated).

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Prior physics & pilot baselines: [../4c_cgcg009_physics_theory/CONTEXT.md](../4c_cgcg009_physics_theory/CONTEXT.md) and [../4d_mirong_radio_population_pilot/CONTEXT.md](../4d_mirong_radio_population_pilot/CONTEXT.md)
- Live archival surveys: VizieR (Jiang+21 MIRONG catalog, NVSS, FIRST, VLASS1, LOFAR LoTSS DR2 144 MHz `Speak`/`SpeakTot`/`Maj`, eRASS1, 2SXPS, 4XMM-DR13, CSC2, 2RXS, Milliquas v8), IRSA Gator (10.5-yr NEOWISE-R single-exposure IR light curves), ALeRCE ZTF API (2018–2025 optical alert audit), CASDA TAP (ASKAP RACS-low1, mid1, high1, low2 compactness and flux), SkyView (1995 NVSS 45" forced photometry), CADC SIAv2 + SODA (VLASS 1.1–4.1 Single-Epoch preferred with 2–4 GHz spectral-index maps and in-tile field-control stability stars), and arXiv literature cross-checks (Dai+20, Somalwar+23, Wołowska+24, Golay+25).

## Process

1. Full 154-target unified catalog & 4-epoch VLASS cutout sweep (100% completion across all 151 VLASS targets):
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4e_full_mirong_radio_census.py`
2. Full 4-band ASKAP RACS backfill, 1995 NVSS forced photometry, population statistical tests, and unified shock-physics modeling:
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4e_deep_audit_and_physics.py`
3. Sub-arcsecond pixel-centroid astrometry, sidelobe cleanliness, LOFAR 144 MHz, arXiv novelty, and redshift-controlled statistics:
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4e_verify_new_discoveries.py`
4. Archival strengthening upgrades (exact NEOWISE-R IR flare onset/peak delays, 6-catalog X-ray + ALeRCE ZTF optical-flare audit, LoTSS DR2 144 MHz peak-vs-total compactness & 3 GHz SF floor, and in-tile VLASS field-control calibration check):
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4e_archival_upgrades.py`
5. Publication-grade Paper II master figures (including 3-panel Figure 2 with exact $\nu L_\nu$ vs. $\Delta t$):
   `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/campaign_4e_make_paper2_figures.py`

## Key Discoveries & Population Verdicts

1. **10 Confirmed Compact 3 GHz Radio Outflows (+1 Newborn LINER Jet + `TDE 2018hyz` Benchmark):**
   - **4 brand-new optically silent (zero ZTF alerts 2018–2025), X-ray-quiet, non-Milliquas, sub-Hills-mass buried TDE radio outflows** (all `0.13"–0.77"` nuclear, flat in-tile controls `1.14x–1.33x` / `5.3%–10.9%` RMS, and LoTSS 144 MHz peak `0.40–1.26 mJy/bm` proving `10x–50x` excess over quiescent star formation): `J155437.26+525526.4` (`9.8σ` sys fade, `2.81 → 0.58 mJy`), `J132259.94+330121.9` (`5.5σ` delayed flare, `0.18 → 1.23 → 0.24 mJy`), `J114922.02+544151.4` (`4.1σ` Star-forming delayed flare, `0.17 → 1.12 → 0.27 mJy`), and `J083536.49+493542.7` (`3.7σ` fade, `1.10 → 0.30 mJy`).
   - **2 newly proven VLASS transients with persistent ZTF optical variability (weak-AGN / changing-look outbursts, X-ray quiet):** `J113355.93+670107.0` (`ZTF18aasuray`, `9.9σ` sys fade `3.42 → 0.90 mJy`, turning Dai+20's single-epoch VLA detection into a proven decaying outflow; flat control `1.20x`) and `J144227.57+555846.3` (`ZTF18aamukfx`, `4.4σ` rise/fall `0.65 → 1.48 → 1.12 mJy`, SSA-to-DSA transition `+0.53 → -1.04`).
   - **1 newborn self-absorbed AGN jet above the Hills mass ($\log M_{\rm BH} = 8.83$):** `J134849.38+155902.0` (`5.5σ` rise `5.20 → 8.06 mJy`, `+5.9σ` spectral inversion $\alpha_{\rm SE} = -0.60 \to +0.34$, in-tile field control flat to `1.03x` / `1.5%` RMS).
   - **4 confirmed outflows from literature / Track 4B (all ZTF-silent, X-ray quiet except `VT J1548` `4XMM`):** `WTP14adeqka` (`10.3σ` sys, Golay+25), `WTP15acbuuv` (`16.2σ` sys, Wołowska+24 + our VLASS 4.1 decay), `VT J1548` (`12.0σ` sys), and `CGCG 009-041` (`6.6σ` sys, Track 4B).
   - **Exact NEOWISE-R IR-to-Radio Delays:** All 10 dusty outflows peak at $\Delta t \approx 1.4\text{–}7.2\text{ yr}$ (median `4.0 yr`) after mid-IR flare onset, matching Cendes+24's `2–6 yr` delayed optical TDE radio window.
2. **Shock-Physics Verdict (Branch B Confirmed — 90% Obey Canonical DSA, `CGCG 009-041` Is a Genuine 10% Outlier!):**
   - **9 out of 10 (`90%`)** compact dust-obscured outflows (`WTP14adeqka`, `WTP15acbuuv`, `VT J1548`, `J113355`, `J155437`, `J132259`, `J144227`, `J114922`, `J083536`) have same-beam `VLASS-SE` or VLA spectral indices $\alpha \in [-1.04, +0.54]$, fully consistent with canonical synchrotron self-absorption + Fermi DSA ($p \approx 2.3\text{–}2.6$).
   - **`CGCG 009-041` (`1/10 = 10%`)** stands completely alone as an extreme ultra-steep / thermal-cutoff outlier (`VLASS-SE` $\bar{\alpha} = -1.44 \pm 0.39$ across two independent epochs + 6-yr 0.9–1.4 GHz plateau, $\Delta\text{BIC} = -71$ vs. canonical DSA).
3. **Seyfert Radio-Outflow Desert & Redshift-Controlled Mid-IR Amplitude Correlation:**
   - Full VLASS population (`N = 150`): **Non-Seyfert `10 / 111` (`9.0%`)** vs. **Seyfert `0 / 39` (`0.0%`)** (Fisher $p_{\rm 1-sided} = 0.044$, $p_{\rm 2-sided} = 0.064$).
   - Volume-limited (`z < 0.07`, `N = 48`): overall **`8 / 48` (`16.7%`)**, Non-Seyfert **`8 / 37` (`21.6%`)** vs. Seyfert **`0 / 11` (`0.0%`)**.
   - Even controlling for redshift (`z < 0.08`, `N = 60`), radio-outflow hosts have significantly larger mid-IR flare amplitudes (**median $\Delta W2 = 1.35\text{ mag}$ vs. $0.83\text{ mag}$, Mann-Whitney $p = 0.034$**), linking luminous radio outflows directly to high-amplitude catastrophic TDE disruptions rather than low-amplitude Seyfert variability.
4. **Full-Population Resolution-Trap Warning (`94.1%` False-Positive Rate):**
   - Across `N = 114` ASKAP+VLASS overlap targets, **16 of 17 (`94.1%`)** naive ultra-steep ($\alpha \le -1.3$) RACS–VLASS matches are extended star-forming host disks resolved out by VLASS's `2.5"` beam.

## Outputs

- `submission_package/mirong_radio_outflow_census_4e.pdf` & `.tex` — Publication-ready Paper II 13-page manuscript (4 figures, 5 tables, complete 154-target census, all 4 archival upgrades, and Campaign 4C outlier physics)
- `submission_package/arxiv_mirong_radio_outflow_census_4e.tar.gz` — Self-contained arXiv LaTeX + figures upload archive (verified clean isolated build)
- `submission_package/ZENODO_METADATA.json` & `SUBMISSION_CHECKLIST.md` — Ready-to-upload Zenodo metadata (`continues` Paper I `10.5281/zenodo.25516086`) and submission checklist
- `submission_package/ATEL_4_BURIED_TDE_RADIO_OUTFLOWS.txt` & `ATEL_J134849_NEWBORN_LINER_JET.txt` — Ready-to-post Astronomer's Telegram drafts for the 4 optically silent buried TDE outflows (+2 weak-AGN outflows) and brightening newborn LINER jet `J134849`
- `full_mirong_radio_census_final.csv` — Complete 154-target master catalog (all host properties, 4 RACS bands, NVSS/FIRST/LoTSS, 4-epoch VLASS, and final classifications)
- `confirmed_12_variables_master_table.csv` — Complete table of all 12 confirmed 4-epoch VLASS variables with exact NEOWISE-R IR onset/delay, X-ray/ZTF audit, in-tile controls, LoTSS 144 MHz compactness, sub-arcsecond nuclear astrometry & spectral indices
- `campaign_4e_audit_summary.json` — Population outflow counts, host-group breakdown, resolution-trap audit, and multi-frequency shock fits
- `campaign_4e_verified_stats.json` — Sub-arcsecond astrometry audit, LOFAR 144 MHz fluxes, and full/volume-limited exact Fisher & Mann-Whitney statistics
- `campaign_4e_archival_upgrades.json` — Full archival upgrade dataset (NEOWISE-R 10.5-yr IR delays, 6-catalog X-ray + ALeRCE ZTF audit, LoTSS DR2 `Speak`/`SpeakTot`/`Maj`, and in-tile VLASS field controls)
- `vlass_4epoch_checkpoints.jsonl` — Complete 151-target homogeneous VLASS cutout photometry checkpoints
- `plots/fig1_4e_population_census_and_host_dichotomy.png` — 3-panel resolution trap, host-class dichotomy, and redshift-controlled $\Delta W2$ figure (gitignored)
- `plots/fig2_4e_outflow_lightcurves_and_dsa_physics.png` — 3-panel 4-epoch VLASS outflow atlas, exact $\nu L_\nu$ vs. $\Delta t$ IR-to-radio delay evolution, & complete population DSA spectral-index test (gitignored)

## Check

Verify all 151 VLASS targets have $\ge 3$ epochs in `full_mirong_radio_census_final.csv`, `TDE 2018hyz`, `WTP14adeqka`, and `VT J1548` benchmarks are recovered cleanly, and both figures in `plots/` render cleanly with zero label overlap.
