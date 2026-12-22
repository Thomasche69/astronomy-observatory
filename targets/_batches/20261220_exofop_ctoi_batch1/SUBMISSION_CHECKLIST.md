# Submission Checklist — ExoFOP CTOI Batch 1 (`TOI-6621` & `TOI-4296` Inner Siblings)

Everything in this folder is single-source harmonized against `joint_mcmc_submission_params.json`, `triceratops_canonical_summary.json`, `harmonized_audit.json`, and `nasa_dv_mcmc_summary.json`, and ready for **RNAAS (NASA ADS-indexed, \$0 fee)**, **Zenodo**, and **ExoFOP-TESS** upload.

## Included Files

- **`rnaas_toi4296_toi6621_siblings.tex` & `.pdf`** — Concise Research Note (<1,500 words, 1 table) matching AAS *Research Notes of the AAS* (RNAAS) limits.
- **`ZENODO_METADATA.json`** — Ready-to-paste Zenodo metadata to archive the research note, both 2-page vetting PDF dossiers, and canonical JSON files.
- **`params_planet_20261220_001.txt`** — ExoFOP pipe-delimited bulk planet parameter upload table.
- **`obsnotes-20261220-001.txt`** — ExoFOP bulk observing-note manifest (pointing to `obsnote_TIC72668830_20261220.txt` and `obsnote_TIC374908396_20261220.txt`).

## Recommended Submission Order (Gets You an ADS-Indexed DOI for ExoFOP)

1. **Mint a Zenodo DOI or submit to RNAAS first (both are \$0):**
   - **Fastest (5 min):** Upload to **Zenodo** using `ZENODO_METADATA.json` (paste your ORCID iD in Creator) to get a permanent DOI immediately.
   - **NASA ADS-indexed (a few days):** Submit `rnaas_toi4296_toi6621_siblings.tex` to ***Research Notes of the AAS*** (`https://journals.aas.org/research-notes/`) via your ORCID login (zero APC; note the 1,500-word and 1-table limit is already met).
2. **Double-check live ExoFOP status** for `TIC 374908396` (`TOI-6621`) and `TIC 72668830` (`TOI-4296`) right before uploading to ensure no competing CTOI/TOI appeared.
3. **Fill the two final placeholders once your ExoFOP account + DOI are live:**
   - Replace `<YOUR_EXOFOP_USERNAME>` in `params_planet_20261220_001.txt` and `obsnotes-20261220-001.txt`.
   - Replace `<PUBLISHED_PAPER_OR_DOI_URL>` in `params_planet_20261220_001.txt` with your RNAAS or Zenodo DOI URL.
4. **Upload to ExoFOP-TESS** (`https://exofop.ipac.caltech.edu/tess/`) along with the two observing note files and 2-page PDF vetting dossiers from `../../TIC_374908396_TOI-6621/dossier/` and `../../TIC_72668830_TOI-4296/dossier/`.
