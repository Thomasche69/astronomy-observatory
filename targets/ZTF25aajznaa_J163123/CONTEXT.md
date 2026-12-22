---
title: ZTF25aajznaa (SDSS J163123.64+393735.4 Unreported Nuclear Turn-On)
description: Radio- and X-ray-quiet TNS-unreported 2024–2025 +0.98 mag nuclear turn-on (M_abs=-20.26) in a merging z=0.2399 spiral galaxy; candidate Changing-Look AGN / ANT packaged for IAU TNS
status: ready-for-submission
ra_deg: 247.84850
dec_deg: 39.62650
redshift: 0.2399
track: extragalactic_transients
---

# ZTF25aajznaa — Unreported 2024–2025 Nuclear Turn-On in SDSS J163123.64+393735.4

One job: hold multi-wavelength deep-vetting evidence and ready-to-submit IAU TNS reporting notes for the unreported, radio/X-ray-quiet nuclear outburst `ZTF25aajznaa` in a merging $z = 0.2399$ spiral galaxy.

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (source sweep): `../../campaigns/extragalactic_transients/4a_ztf_neowise_tde_hunt/tde_dust_echo_candidates.csv`
- Working (deep multi-wavelength vetting): `../../campaigns/extragalactic_transients/4a_ztf_neowise_tde_hunt/deep_vet/deep_vet_summary.json`

## Key Canonical Parameters

- **Discovery Sweep:** Campaign `4a` joint ZTF + NEOWISE-R nuclear transient hunt
- **Coordinates (ICRS):** `RA = 247.84850 deg` (`16h 31m 23.64s`), `Dec = +39.62650 deg` (`+39d 37m 35.4s`)
- **Host Galaxy:** `SDSS J163123.64+393735.4` / `GLADE+ 16331728` — merging/tidally-disturbed spiral galaxy with prominent tidal tail in DESI Legacy DR10; $z = 0.2399$ ($d_L = 1202.6\text{ Mpc}$)
- **7-Year IRSA ZTF DR Direct Photometry (4,437 exposures, 2018–2025):** Steady 2018–2023 baseline ($g = 20.46$, $r = 19.47$, $i = 19.01$), followed by a smooth **$+0.98\text{ mag}$ brightening in $g$** ($20.46 \to 19.47$) and **$+0.55\text{ mag}$ in $r$** ($19.47 \to 18.93$) starting early 2024, peaking March 2025 (`MJD 60750.5`, $M_{\text{abs}} = -20.26$, $\log_{10} L_{\text{opt}} = 43.48\text{ erg s}^{-1}$, zero cooling over 100d), and remaining elevated through late 2025
- **10.5-Year NEOWISE-R Baseline:** Stable across 2014–2023 ($\text{W1 RMS} = 0.047\text{ mag}$, $W1 - W2 = +0.63$), catching the start of the turn-on right before mission end at MJD 60516 ($\Delta W2 = +0.21\text{ mag}$, $W1 - W2 \to +0.74$, $T_{\text{dust}} \approx 643\text{ K}$)
- **Multi-Wavelength Novelty Audit:** Radio-quiet (`VLASS`, `FIRST`, `NVSS`), X-ray-quiet (`eRASS1`, `4XMM`, `2SXPS`, `CSC2`, `2RXS`), absent from `Milliquas v8`, `Veron-Cetty`, `Assef WISE AGN`, and `Jiang+21 MirONG`, and **`TNS_UNREPORTED`** (0 matches within $30''$ on live official IAU TNS)
- **Physical Interpretation:** Candidate **Changing-Look AGN (CL-AGN) turn-on** or **Ambiguous Nuclear Transient (ANT)** triggered by galaxy interaction

## Validation Checklist

- [x] 4,437-epoch 7-year IRSA ZTF DR optical baseline & outburst confirmation
- [x] 10.5-year NEOWISE-R pre-flare stability & 2024 onset confirmation
- [x] 18-catalog multi-wavelength radio/X-ray/AGN exclusion audit
- [x] Live official IAU TNS novelty check (`30"` cone: 0 matches)
- [x] Packaged into compiled Track 4 manuscript & ready-to-submit IAU TNS report

## Outputs

- Ready-to-submit IAU TNS report: [../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/TNS_REPORT_ZTF25aajznaa.txt](../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/TNS_REPORT_ZTF25aajznaa.txt)
- Submission checklist & manuscript bundle: [../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/SUBMISSION_CHECKLIST.md](../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/SUBMISSION_CHECKLIST.md)
- 6-panel deep-vetting sheet: [../../campaigns/extragalactic_transients/4a_ztf_neowise_tde_hunt/deep_vet/DEEP_VET_ZTF25aajznaa.png](../../campaigns/extragalactic_transients/4a_ztf_neowise_tde_hunt/deep_vet/DEEP_VET_ZTF25aajznaa.png)
- TNS reporting notes: [dossier/TNS_REPORT_DRAFT.md](dossier/TNS_REPORT_DRAFT.md)

## Check

Verify live IAU TNS status immediately prior to submitting the TNS AT report for `ZTF25aajznaa`.
