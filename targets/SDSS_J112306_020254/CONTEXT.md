---
title: SDSS J112306.14+020254.8 (2023 Obscured E+A TDE Candidate)
description: Unreported 14.4-sigma pixel-verified May–Dec 2023 NEOWISE-R mid-IR dust echo (T_dust=949 K, log E_IR=50.09) in a quiescent merging E+A galaxy (z=0.13783); silent across 602 ZTF DR & 4 VLASS epochs (2018–2025)
status: ready-for-submission
ra_deg: 170.77560
dec_deg: 2.048548
redshift: 0.13783
track: extragalactic_transients
---

# SDSS J112306.14+020254.8 — 2023 Optically & Radio-Silent Obscured E+A TDE Candidate

One job: hold pixel-level NASA NEOWISE-R difference imaging, official SDSS DR17 spectroscopic host proof, 602-epoch ZTF DR optical silence audit, 4-epoch VLASS radio upper limits (2018–2025), and publication/ATel submission links for `SDSS J112306.14+020254.8` (`SDSS_J170d7756+02d0485`).

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (canonical data): `../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/canonical_manuscript_data.json`
- Working (pixel & spectral validation): `validation/pixel_and_spec_validation.json`
- Working (4-epoch VLASS radio): `validation/vlass_4epoch_radio.json`

## Key Canonical Parameters

- **Discovery Sweep:** Campaign `4b` IR-first 10.5-yr NEOWISE-R scan of `800` SDSS DR17 quiescent post-starburst (E+A) galaxies (`757` analyzed, `7,948.5` gal-yr; found alongside blind rediscovery of `TDE 2018hyz`)
- **Coordinates (ICRS):** `RA = 170.77560 deg` (`11h 23m 06.14s`), `Dec = +2.04855 deg` (`+02d 02m 54.8s`)
- **Host Galaxy (`SDSS DR17 Plate 511, MJD 52636, Fiber 109`, $S/N = 24.3$):** Merging post-starburst E+A spiral galaxy with tidal tails and a $10''$ SE companion; $z = 0.13783$ ($d_L = 650.3\text{ Mpc}$), $\sigma_* = 147.9\text{ km s}^{-1} \to \log_{10}(M_{\text{BH}}/M_\odot) = 7.58$ (inside the Hills TDE disruption limit)
- **Host Quiescence:** Deep A-star Balmer absorption (`Lick Hδ_A = +6.54 Å`, measured `EW(Hδ) = +6.59 Å`, `EW(Hβ) = +6.00 Å`), absent `[O III] 5007` (`EW = +0.22 Å`), and `Hα` in pure absorption (`EW = +2.69 Å`) — zero pre-existing AGN or starburst emission
- **Catalog NEOWISE-R Outburst:** 9.5-yr quiescent baseline (`W1 = 14.089 ± 0.014`, `W2 = 13.763 ± 0.018`, `W1 - W2 = +0.250`); eruption peak at **MJD 60083.7 (2023-05-19)** across `12` clean frames (`cc_flags=0000`, `ph_qual=AA/AB`, offsets `0.07"–0.47"`): `W1 = 13.964`, `W2 = 13.548` (`W1 - W2 = +0.416`, `5.57σ` dual-band), coherent decay visit at **MJD 60292.0 (2023-12-04)** (`11` clean frames), returning to quiescence by **MJD 60450.9 (2024-05-11)**
- **Direct NASA NEOWISE-R L1b Pixel Difference Imaging (`May 2023 − 2018–2022 Ref`):**
  - **W2 (4.6 μm):** **`+7.51σ`** ($\Delta W2 = +0.351\text{ mag}$, centroid `1.19"`); Dec 2023 decay `+1.79σ`; May 2024 null **`-0.80σ`**
  - **W1 (3.4 μm):** **`+12.29σ`** ($\Delta W1 = +0.202\text{ mag}$, centroid `0.91"`); Dec 2023 decay **`+6.38σ`** ($\Delta W1 = +0.100$); May 2024 null **`+1.13σ`**
  - **Combined Direct Pixel Significance:** **`14.4σ`**; $10''$ SE companion subtracts cleanly to noise (`+0.61σ` W1, `+1.63σ` W2)
- **Mid-IR Dust Echo Physics:** $T_{\text{dust}} = 949\text{ K}$, $L_{\text{dust}} = 7.8 \times 10^{42}\text{ erg s}^{-1}$ ($\log_{10} L_{\text{dust}} = 42.89$), $E_{\text{IR}} = 1.2 \times 10^{50}\text{ erg}$ ($\log_{10} E_{\text{IR}} = 50.09$), $R_{\text{dust}} = 0.038\text{ pc}$
- **Optical & 4-Epoch VLASS Radio Silence:** Flat across **602 IRSA ZTF DR observations (`2018–2025`)** (`2022–23 pre-peak MJD 59872–60105`: `g=18.01, r=17.38`, zero ALeRCE alerts). Radio-quiet across **all 4 VLASS 3 GHz epochs (`2018-01`, `2020-08`, `2023-02`, and post-flare `VLASS 4.1` on `2025-11-10`)**: `3σ` nuclear limits `<0.47, <0.62, <0.38, <0.48 mJy/bm` (`VLASS 4.1` $5''$ integrated flux `+0.04 ± 0.60 mJy`, $\nu L_\nu(3\text{ GHz}) < 7.3 \times 10^{38}\text{ erg s}^{-1}$). Zero hits in FIRST, NVSS, eRASS1, 4XMM, 2SXPS, 2RXS, Milliquas, Jiang+21, Masterson+24 WTP, or live IAU TNS.

## Validation Checklist

- [x] Blind IR-first NEOWISE-R change-point + dual-band detection (`757` E+A galaxies analyzed; `TDE 2018hyz` recovered alongside)
- [x] Single-exposure NEOWISE-R `cc_flags=0000` / `ph_qual=AA,AB` frame-by-frame audit across peak (12 frames) & decay (11 frames)
- [x] Direct WCS-aligned NASA NEOWISE-R L1b pixel difference imaging (`14.4σ` nuclear residual; SE companion ruled out; 2024 null verified)
- [x] Official SDSS DR17 optical spectrum audit confirming quiescent E+A Balmer-absorption host with zero pre-existing AGN lines
- [x] 602-epoch ZTF DR optical silence + 4-epoch VLASS (`2018–2025`) radio non-detections + multi-wavelength/TNS novelty audit
- [x] Packaged into compiled LaTeX/PDF manuscript & ready-to-post ATel draft

## Outputs

- Compiled manuscript & submission bundle: [../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/SUBMISSION_CHECKLIST.md](../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/SUBMISSION_CHECKLIST.md)
- Ready-to-post Astronomer's Telegram draft: [../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/ATEL_SDSS_J112306_020254.txt](../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/ATEL_SDSS_J112306_020254.txt)
- Direct pixel-level difference imaging proof: `validation/neowise_pixel_difference_imaging.png`
- Official SDSS DR17 host spectrum plot: `validation/sdss_dr17_ea_host_spectrum.png`
- Draft notes: [dossier/ATEL_RNAAS_DRAFT.md](dossier/ATEL_RNAAS_DRAFT.md)

## Check

Before external submission to RNAAS / arXiv / ATel, fill in author/affiliation placeholders and re-check live IAU TNS & NASA ADS for `SDSS J112306.14+020254.8`.
