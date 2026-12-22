# Submission Checklist — 19 Multi-Night Undiscovered Asteroids & 14-Day Discovery D25U27 (Campaign 3F)

Everything in this folder is packaged, Newtonian-verified, visually inspected, stamped with author metadata (`Thomas L. Chen`), and ready for **Zenodo** and **Minor Planet Center (MPC ADES)** submission.

## Included Files

- **`decam_19_undiscovered_asteroids.tex` & `.pdf`** — Upgraded publication-grade LaTeX manuscript & compiled PDF covering all **19 Newtonian-verified multi-night discoveries** (`0.021"–0.168"` 2-body fit RMS), flagship 3-night (`14.10-day`) discovery **`D25U27`** (`a = 3.1040 AU, e = 0.1435, i = 1.359°`, `0.139"` 9-epoch RMS, primitive C/B-type colors `g - r = +0.40 ± 0.13`, `r - i = -0.29 ± 0.17`), and Kirkwood-gap orbital architecture.
- **`ZENODO_METADATA.json`** — Ready-to-paste Zenodo metadata (title, creator, abstract, keywords, CC-BY-4.0 license, and exact file list).
- **`ades_19_multinight_discoveries.psv`** — **117 official ADES v2017 astrometry records** (9 epochs across 3 nights for `D25U27` + 6 epochs across 2 nights for each of the other 18 discoveries; `astCat=Gaia3`, `notes=K`, author stamped `Thomas L. Chen`).
- **`mpc80_19_multinight_discoveries.txt`** — **117 official MPC 80-column optical astrometry records** (`W84`).
- **`linked_multinight_19_discoveries.csv`** — Machine-readable catalog of all 19 discoveries with fitted ICRF 2-body orbital elements, `H`, and diameters.
- **`figures/`** — Multi-night sky map + Kirkwood-gap orbital architecture plot, 9-panel 3-night forensic plate & `g/r/i` rock-color plate for `D25U27`, and all 2-night forensic plates.

## Upload Steps

1. **Run one fresh live MPChecker pass right before MPC upload** to confirm no new provisional designations were issued between now and your submission date.
2. **Submit astrometry to the Minor Planet Center (`https://minorplanetcenter.net/submit_obs`):**
   - Upload `ades_19_multinight_discoveries.psv` following MPC archival-measurement attribution guidelines for `W84` DECam Proposal `2025B-213846` (`notes=K`).
   - *(Tip: Submit to MPC before publicizing on social media/MPML so provisional designations lock in cleanly.)*
3. **Mint Zenodo DOI (preprint + catalog archive):**
   - Upload `decam_19_undiscovered_asteroids.pdf`, `linked_multinight_19_discoveries.csv`, `ades_19_multinight_discoveries.psv`, and `mpc80_19_multinight_discoveries.txt` using `ZENODO_METADATA.json` (paste your ORCID iD in the Creator field).
4. **Optional ADS-indexed note & community recovery:**
   - Once MPC acknowledges the submission, consider posting a brief summary to the **Minor Planet Mailing List (MPML)** and an **RNAAS** or *Minor Planet Bulletin* note (especially highlighting `D25U27` for next-opposition recovery).
