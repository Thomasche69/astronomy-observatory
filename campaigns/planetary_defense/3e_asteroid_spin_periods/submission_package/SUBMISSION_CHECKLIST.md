# Submission Checklist — 7 New TESS Asteroid Rotation Periods (Campaign 3E)

Everything in this folder is packaged, calibrated to `0.36 s` against `(852) Wladilena`, stamped with author metadata (`Thomas L. Chen`), and ready for **Zenodo**, **ALCDEF**, and ***Minor Planet Bulletin* (MPB)** submission.

## Included Files

- **`tess_7_asteroid_rotation_periods.tex` & `.pdf`** — Publication-grade LaTeX manuscript & compiled PDF (*Minor Planet Bulletin* / Research Note style).
- **`ZENODO_METADATA.json`** — Ready-to-paste Zenodo metadata (title, creator, abstract, keywords, CC-BY-4.0 license, and exact file list).
- **`figures/`** — High-resolution diagnostic 4-panel plots for all 7 discoveries + benchmark `(852) Wladilena`.
- **`alcdef_ready/`** — 9 ALCDEF-standard photometry files (`MPCCODE=C57`, `LTCTYPE=TRUE`, `REDUCEDMAGS=TRUE`, `OBSERVERS=Thomas L. Chen ...`): 7 first-ever `U=3` discoveries + 2 calibration benchmarks (`(852) Wladilena` and `(2052) Tamriko`).

## Upload Steps

1. **Zenodo (recommended first to mint a permanent DOI & link to ORCID):**
   - Upload `tess_7_asteroid_rotation_periods.pdf`, `tess_7_asteroid_rotation_periods.tex`, and the `alcdef_ready/` files using `ZENODO_METADATA.json` (paste your ORCID iD in the Creator field).
2. **ALCDEF (`https://alcdef.org/`):**
   - Sign in once observer account approval is complete and upload the 7 discovery files (and optionally the 2 benchmark files) from `alcdef_ready/`. *(Optional: add `CONTACTNAME=` and `CONTACTINFO=` inside `STARTMETADATA..ENDMETADATA` per ALCDEF v2.0 spec.)*
3. ***Minor Planet Bulletin* (`https://mpbulletin.org/`, free & NASA ADS-indexed) or RNAAS:**
   - Submit the PDF / LaTeX + lightcurve figures to MPB, citing the ALCDEF upload and Zenodo DOI.
