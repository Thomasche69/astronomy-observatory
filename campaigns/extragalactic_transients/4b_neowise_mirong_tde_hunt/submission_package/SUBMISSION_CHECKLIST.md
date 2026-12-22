# Submission Checklist — Track 4 Dust-Obscured Nuclear Outbursts & Unreported Transients (Campaigns 4A & 4B)

Everything in this folder is single-source harmonized (`canonical_manuscript_data.json`), direct pixel-difference verified, VLASS 4-epoch radio calibrated against in-tile field controls, visually audited page-by-page, **published live on Zenodo (`https://doi.org/10.5281/zenodo.25516086`)**, and ready for RNAAS / arXiv, Astronomer's Telegram, and IAU Transient Name Server submission.

## Included Files

- **`mirong_obscured_tdes_4b.tex` & `.pdf`** — Publication-grade 13-page LaTeX manuscript & compiled PDF covering our 1,250-galaxy (1,147 analyzed, 12,044 effective galaxy-years) NEOWISE-R survey, 3/3 Stage-0 TDE benchmarks, 2 blind literature rediscoveries (`J112916.12+513123.5` and `TDE 2018hyz`), flagship novel discoveries **`CGCG 009-041`** (May 2017 mid-IR eruption + 4-epoch VLASS 3 GHz $-60\%$ radio fade at $8.35\sigma$) and **`SDSS J112306.14+020254.8`** (May–Dec 2023 $14.4\sigma$ pixel-diff verified optically & radio-silent E+A dust echo), secondary lead **`IC 1011`**, and companion Campaign `4a` lead **`ZTF25aajznaa`**.
- **`canonical_manuscript_data.json`** — Single-source machine-readable record of every survey count, pixel-diff SNR/centroid, 4-epoch VLASS flux & in-tile control measurement, SDSS BPT/EW measurement, ZTF DR seasonal median, and Gehrels Poisson rate bound.
- **`catalog_5_mirong_discoveries.csv`** — Harmonized machine-readable CSV catalog of all 5 blind Campaign `4b` mid-IR eruptions.
- **`ATEL_CGCG_009-041.txt`** — Ready-to-post plain-text Astronomer's Telegram draft for `CGCG 009-041 / IRAS 10243-0017`.
- **`ATEL_SDSS_J112306_020254.txt`** — Ready-to-post plain-text Astronomer's Telegram draft for `SDSS J112306.14+020254.8`.
- **`TNS_REPORT_ZTF25aajznaa.txt`** — Ready-to-submit IAU Transient Name Server (TNS) astronomical transient report & form fields for `ZTF25aajznaa`.
- **`figures/`** — Eight 240-DPI publication figures (`fig1` through `fig8`), all visually verified overlap-free.

## Steps Before External Submission

1. **Author metadata stamped (`Thomas L. Chen`):** Already populated across `mirong_obscured_tdes_4b.tex`/`.pdf`, `ATEL_CGCG_009-041.txt`, `ATEL_SDSS_J112306_020254.txt`, and `TNS_REPORT_ZTF25aajznaa.txt` (only `<YOUR_TNS_GROUP>` remains to be selected from your approved TNS Reporting Group dropdown).
2. **Run one fresh live IAU TNS & NASA ADS check right before upload** to confirm no competing report or paper was posted for `CGCG 009-041`, `SDSS J112306.14+020254.8`, or `ZTF25aajznaa` between now and your submission date.
3. **Recommended Submission Channels:**
   - **RNAAS / arXiv (`astro-ph.HE`):** Upload `mirong_obscured_tdes_4b.tex`, `figures/`, and `catalog_5_mirong_discoveries.csv` (or submit a concise 1,000-word RNAAS adaptation pointing to the full arXiv preprint).
   - **Astronomer's Telegram (`https://www.astronomerstelegram.org`):** Post `ATEL_CGCG_009-041.txt` and `ATEL_SDSS_J112306_020254.txt` (subjects: `Infrared`, `Radio`, `Tidal Disruption Events`, `Transients`) to trigger VLA/MeerKAT & optical/NIR follow-up spectroscopy.
   - **IAU Transient Name Server (`https://www.wis-tns.org`):** Submit `ZTF25aajznaa` as a new Astronomical Transient (AT) using the exact coordinates, peak MJD/mag, and remarks in `TNS_REPORT_ZTF25aajznaa.txt`.
