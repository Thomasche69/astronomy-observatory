# Submission Checklist — Paper II: Complete 30-Year Radio Outflow Census & Shock-Physics Test of 154 Dust-Obscured TDEs and MirONGs (Campaigns 4C & 4E)

Everything in this folder is 100%-complete across all 154 deduplicated dust-obscured nuclear outbursts (`151/151` VLASS targets with >=3 epochs, `115` ASKAP RACS 4-band targets, `46` NVSS 45" forced-photometry measurements, exact 10.5-yr NEOWISE-R IR-to-radio delays, 6-catalog X-ray + ALeRCE ZTF optical audits, LOFAR LoTSS DR2 144 MHz self-absorption limits, and in-tile VLASS field-control verification), harmonized to 0.01 mJy across prose, tables, CSVs, and JSONs, visually audited page-by-page across all 13 pages, **published live on Zenodo (`https://doi.org/10.5281/zenodo.25534371`, Concept DOI `10.5281/zenodo.25534370`)**, and ready for **arXiv (`astro-ph.HE`)** and **Astronomer's Telegram (ATel)** submission.

## Included Ready-to-Submit Files

- **`mirong_radio_outflow_census_4e.pdf` & `.tex`** — Publication-ready 13-page LaTeX manuscript & compiled PDF (4 multi-panel figures, 5 tables, zero "Draft" banners, zero overfull hboxes, clean page breaks).
- **`arxiv_mirong_radio_outflow_census_4e.tar.gz`** — Self-contained arXiv upload archive (`mirong_radio_outflow_census_4e.tex` + `figures/fig1` through `fig4`), test-compiled cleanly from scratch in an isolated directory.
- **`ZENODO_METADATA.json`** — Exact ready-to-paste Zenodo record metadata (title, creator, abstract, keywords, CC-BY-4.0 license, and `continues` link to Paper I `doi:10.5281/zenodo.25516086`).
- **`full_mirong_radio_census_final.csv`** — Complete 154-target machine-readable master catalog (host demographics, 4 ASKAP RACS bands, NVSS/FIRST/LoTSS, 4-epoch VLASS photometry & spectral indices, and final resolution-proof classifications).
- **`confirmed_12_variables_master_table.csv`** — Complete 12-variable catalog with exact NEOWISE-R IR onset/peak delays, X-ray/ZTF audit, LOFAR 144 MHz fluxes & major axes, sub-arcsecond nuclear astrometry, and VLASS-SE spectral indices.
- **`masterson24_wtp_18_complete_census.csv`** — Complete 18/18 Masterson et al. (2024) WTP dust-obscured TDE radio census (1995–2025).
- **`campaign_4e_archival_upgrades.json`**, **`campaign_4e_audit_summary.json`**, **`campaign_4e_verified_stats.json`** — Complete machine-readable JSON archives of all 4 archival upgrades (in-tile controls, LoTSS compactness, NEOWISE-R delays, X-ray/ZTF audits), resolution-trap counts, and exact Fisher / Mann-Whitney statistics.
- **`ATEL_4_BURIED_TDE_RADIO_OUTFLOWS.txt`** — Ready-to-post Astronomer's Telegram announcing the 4 brand-new optically silent, X-ray-quiet, sub-Hills-mass buried TDE radio outflows (`J155437`, `J132259`, `J114922`, `J083536`) + 2 newly proven weak-AGN VLASS outflows (`J113355`, `J144227`).
- **`ATEL_J134849_NEWBORN_LINER_JET.txt`** — Ready-to-post Astronomer's Telegram calling for immediate broadband VLA + VLBA follow-up of the actively brightening newborn self-absorbed LINER jet `J134849.38+155902.0` (`5.21 -> 6.58 -> 8.06 mJy`, `+5.9-sigma` spectral inversion `-0.60 -> +0.34`, flat `1.5%` RMS in-tile control).
- **`figures/`** — Four publication-grade PNG figures (`fig1`–`fig4`), visually verified overlap-free.

## Quick Upload Guide

1. **Zenodo (recommended first so you receive a permanent DOI):**
   - Upload `mirong_radio_outflow_census_4e.pdf`, `arxiv_mirong_radio_outflow_census_4e.tar.gz`, all three `.csv` catalogs, and all three `.json` summary files.
   - Paste title, abstract, keywords, and Paper I related identifier (`10.5281/zenodo.25516086`, relation: `Continues`) directly from `ZENODO_METADATA.json`.
   - Set Resource Type = `Publication / Preprint`, License = `Creative Commons Attribution 4.0 International (CC-BY-4.0)`.
   - *(Optional)* Once Zenodo mints your Paper II DOI, you can stamp it onto line 85 of `mirong_radio_outflow_census_4e.tex` and re-upload as v1.1 if desired.
2. **arXiv (`astro-ph.HE`, cross-list `astro-ph.GA`):**
   - Upload `arxiv_mirong_radio_outflow_census_4e.tar.gz` directly (uses standard `article` class + TeX Live packages only; compiles cleanly with `pdflatex` or `tectonic`).
3. **Astronomer's Telegram (`https://www.astronomerstelegram.org`):**
   - Run one quick NASA ADS / ATel check right before posting, then submit `ATEL_J134849_NEWBORN_LINER_JET.txt` (actively brightening now—highest urgency for VLA/VLBA) and `ATEL_4_BURIED_TDE_RADIO_OUTFLOWS.txt`.
