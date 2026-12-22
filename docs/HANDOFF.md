# Astronomy Observatory — Session Handoff

**Updated:** 2026-12-22
**Workspace:** `.` (ICM repo layout; follow `AGENTS.md`)
**Runtime:** Python 3.11 conda env `/opt/anaconda3/envs/exoplanet/bin/python` (Apple Silicon PyTorch MPS GPU available) · LaTeX via `/opt/homebrew/bin/tectonic`
**Important Disk Note:** Root volume `/` has **~2.7 GB free** — keep Track 4 focused on lightweight catalog/API queries and small image cutouts; avoid downloading multi-GB raw FITS archives without cleaning temporary caches immediately.

---

## 1. Where We Are At (Completed Tracks)

| Track | Scope & Status | Key Deliverables |
|---|---|---|
| **Track 0 — Exoplanets** | TESS transit sweeps, PyTorch MPS 1D CNN transit vetter, promoted target dossiers (**Done**) | `campaigns/exoplanet_sweeps/`, `targets/_index.md`, `models/cnn_transit_vetter/` |
| **Track 1 — Immediate Wins (`1A–1D`)** | TTV/orbital decay, ExoFOP false-positive retirement, non-standard transits, M-dwarf superflares (**Done**) | `campaigns/immediate_wins/` |
| **Track 2 — Compact Objects (`2A–2B`)** | LISA verification ultra-compact binaries & Gaia DR3 dormant BH/NS companions (**Done**) | `campaigns/compact_objects/` |
| **Track 3 — Planetary Defense (`3A–3F`)** | Live NEA threat tracker (`3a`), archival `2021 GX9` precovery (`3b`), TESS GPU shift-and-stack sweeps (`3c–3d`), **7 brand-new TESS asteroid rotation periods (`3e`)**, and **19 Newtonian-verified multi-night DECam undiscovered asteroids (`3f`)** (**Done & Submission-Packaged**) | `campaigns/planetary_defense/` |
| **Track 4 — Extragalactic Transients & Exotic Anomalies (`4A–4B`)** | Optical-first ZTF+NEOWISE (`4a` + `deep_vet/`) & IR-first 10.5-yr NEOWISE-R scan across **1,250 SDSS DR17 galaxies (`1,147` analyzed = `12,044` effective gal-yr; `3/3` benchmarks passed; blindly rediscovered Jiang+21 `J112916+513123` & `TDE 2018hyz`)**, yielding 2 pixel-verified flagship discoveries (**`CGCG 009-041`**: `+79.2σ` W2 / `+111.3σ` W1 pixel diff + 4-epoch VLASS 3 GHz `-60%` / `8.35σ` radio fade vs flat in-tile controls; **`SDSS J112306.14+020254.8`**: `14.4σ` pixel-diff May–Dec 2023 E+A echo, silent in 602 ZTF & 4 VLASS epochs) + TNS-ready **`ZTF25aajznaa`** (**Done & Submission-Packaged**) | `campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/`, `targets/_index.md` |

### Ready-to-Submit Packages (Pending User's External Account Approval)
1. **Campaign `3e` — 7 First-Ever TESS Asteroid Rotation Periods (`U=3`):**
   - Package folder: `campaigns/planetary_defense/3e_asteroid_spin_periods/submission_package/`
   - Compiled PDF & LaTeX: `tess_7_asteroid_rotation_periods.pdf` / `.tex`
   - Data & checklist: `alcdef_ready/` (9 ALCDEF files: 7 discoveries + 2 benchmarks) & `SUBMISSION_CHECKLIST.md`
2. **Campaign `3f` — 19 Newtonian-Verified Multi-Night Uncatalogued DECam Asteroids (`W84`):**
   - Flagship **3-night (`14.10-day`) discovery `D25U27`**: complete 6-element Keplerian orbit (`a = 3.1040 AU`, `e = 0.1435`, `i = 1.359°`, `P = 5.47 yr`, `0.139"` 9-epoch RMS) + Pan-STARRS-calibrated colors (`g-r = +0.40 ± 0.13`, `r-i = -0.29 ± 0.17` → primitive C/B-type Themis-family asteroid, `D ≈ 450 m`).
   - All 19 discoveries passed exact topocentric ICRF 2-body Newtonian fits (`0.021"–0.168"` RMS; Kirkwood 3:1, 5:2, 2:1 gaps visible; unphysical hyperbolic link `D25U38` rejected) and multi-night novelty checks against `>17,500` JPL `sb_ident`, `horizons` (`W84@399`), and SkyBoT records.
   - Package folder: `campaigns/planetary_defense/3f_decam_undiscovered_hunt/submission_package/`
   - Compiled PDF & LaTeX: `decam_19_undiscovered_asteroids.pdf` / `.tex`
   - Official MPC files (`117` Gaia DR3 `W84` measurements): `ades_19_multinight_discoveries.psv`, `mpc80_19_multinight_discoveries.txt`, `linked_multinight_19_discoveries.csv`, `SUBMISSION_CHECKLIST.md`.
3. **Track 4 (`4A–4B`) — Dust-Obscured Nuclear Outbursts Across 12,044 Galaxy-Years of NEOWISE-R:**
   - **Discovery 1 (`CGCG 009-041` / `IRAS 10243-0017`, $z=0.03457$):** Pure BPT star-forming LIRG ($A_V \approx 2.3\text{ mag}$, $\log M_{\text{BH}}=6.94$); May 2017 nuclear mid-IR outburst (`+79.2σ` W2 / `+111.3σ` W1 direct NASA L1b pixel diff, `0.26"` centroid, $E_{\text{IR}}=2.8\times 10^{50}\text{ erg}$) followed by a co-spatial (`0.25"`) **4-epoch VLASS 3 GHz radio synchrotron fade** (`2.98 -> 1.72 -> 1.23 -> 1.20 mJy/bm`, `-60%`, `8.35σ`) directly down to the 1998 FIRST-extrapolated star-forming floor (`1.20 mJy/bm`), while two in-tile VLASS calibration controls stay flat (`V1.1/V4.1 = 0.907`).
   - **Discovery 2 (`SDSS J112306.14+020254.8`, $z=0.13783$):** Textbook quiescent merging E+A host (`EW(Hδ)=+6.59 Å`, absent `[O III]`, `Hα` in absorption, $\log M_{\text{BH}}=7.58$); May–Dec 2023 hot-dust echo (**`14.4σ` direct NASA pixel diff**, $T_{\text{dust}}=949\text{ K}$, $E_{\text{IR}}=1.2\times 10^{50}\text{ erg}$, $10''$ SE companion ruled out to `0.6–1.6σ`), silent across **602 ZTF DR optical epochs** and **4 VLASS radio epochs (`2018–2025`)**.
   - **Companion & Secondary Leads:** Early-2014 decay in `IC 1011` (`6.65σ`) & TNS-unreported 2024–2025 `+0.98 mag g` nuclear turn-on `ZTF25aajznaa` (`4,437` ZTF DR pts, radio/X-ray-quiet).
   - **Published Preprint DOI (Live on Zenodo):** `https://doi.org/10.5281/zenodo.25516086` (Concept DOI `10.5281/zenodo.25516085`; Author: `Thomas L. Chen`, CC BY 4.0)
   - Package folder: `campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/`
   - Compiled 13-page PDF & LaTeX: `mirong_obscured_tdes_4b.pdf` / `.tex`
   - Canonical data & drafts: `canonical_manuscript_data.json`, `catalog_5_mirong_discoveries.csv`, `ATEL_CGCG_009-041.txt`, `ATEL_SDSS_J112306_020254.txt`, `TNS_REPORT_ZTF25aajznaa.txt`, `SUBMISSION_CHECKLIST.md`.

---

## 2. What We Plan to Do Next: Launch Track 5 (A Brand-New Field)

Track 4 (`4A–4B`, Extragalactic Transients & Dust-Obscured TDEs) is **Done & Submission-Packaged**. Whenever ready to explore the next frontier as **Track 5**, pick one below, scaffold `campaigns/<new_track>/` from `_templates/campaign/CONTEXT.md`, register it in `campaigns/CONTEXT.md` and `workflows/04_campaigns/run_campaign.py`, and launch a live pilot sweep.

### Proposed Track 5 Frontiers (Disk-Friendly & Public-Data Ready)
1. **Strong Gravitational Lenses & Einstein Rings (Cosmology & Dark Matter):** Hunt undiscovered galaxy–galaxy Einstein rings, lensed blue arcs, and quadruply-imaged quasars in DESI Legacy Imaging Survey (`g,r,z`) cutouts using an Apple Silicon PyTorch MPS vision model + Gaia/WISE filtering.
2. **Hypervelocity Stars & Galactic Archaeology (Milky Way Center & Dark Halo):** Mine Gaia DR3 6D kinematics + DESI/SDSS radial velocities with Milky Way gravitational orbit back-integration to find unbound hypervelocity stars (`>500–1,000 km/s`) ejected by Sgr A* or Type Ia supernovae, or hidden stellar streams.
3. **Solar-Neighborhood Ultra-Cool Brown Dwarfs & Rogue Planets:** Cross-match CatWISE2020 / unWISE high-proper-motion infrared movers against optical non-detections (Pan-STARRS / Legacy Survey / Gaia) to uncover unseen T/Y brown dwarfs or free-floating planetary-mass neighbors within `~30–100 ly`.
4. **Unidentified Gamma-Ray Mysteries (High-Energy & Multi-Messenger Astrophysics):** Cross-match NASA Fermi-LAT 4FGL unassociated gamma-ray sources against radio (VLASS/RACS), X-ray (Swift/Chandra/eROSITA), infrared blazar colors (WISE), and optical flares (ZTF) to identify unknown blazars or millisecond pulsars.

*(Or any other field the user prefers — e.g., JWST high-redshift galaxies, Fast Radio Bursts, or SETI/technosignatures.)*

---

## 3. Useful Technical Gotchas to Remember
- **Path & ICM conventions:** Always resolve paths via `src/paths.py`, keep `data/` and binary artifacts out of Git, and verify workspace integrity after `CONTEXT.md` updates with `python3 -I _tools/links.py`.
- **LaTeX builds:** Use `/opt/homebrew/bin/tectonic` with portable `\usepackage[T1]{fontenc}\usepackage{mathpazo}` (avoid `fontspec` system-font lookups) and ASCII dashes (`---`/`--`).
- **Disk hygiene:** Check `df -h /` before bulk downloads and clean temporary raw caches once processed.
