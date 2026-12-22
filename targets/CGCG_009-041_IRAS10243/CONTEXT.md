---
title: CGCG 009-041 / IRAS 10243-0017 (2017 Dust-Obscured LIRG MirONG / TDE Candidate)
description: Unreported May 2017 NEOWISE-R mid-IR eruption (79.2-sigma W2 / 111.3-sigma W1 pixel diff, E_IR=2.8e50 erg) + co-spatial 4-epoch VLASS 3 GHz radio fade (2.98->1.20 mJy/bm, -60%, 8.35-sigma) in a pure BPT SF LIRG (z=0.03457)
status: ready-for-submission
ra_deg: 156.72749
dec_deg: -0.54150
redshift: 0.03457
track: extragalactic_transients
---

# CGCG 009-041 / IRAS 10243-0017 — 2017 Nuclear Mid-IR Eruption & 4-Epoch VLASS Radio Fade

One job: hold pixel-level NEOWISE-R difference imaging, 4-epoch VLASS 3 GHz radio synchrotron light curve & in-tile control validation, official SDSS DR17 BPT/extinction spectroscopy, post-flare ZTF DR optical quiescence proof, and submission links for `CGCG 009-041` (`IRAS 10243-0017`, `PGC 30703`, `SDSS J102654.60-003229.4`).

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (canonical data): `../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/canonical_manuscript_data.json`
- Working (pixel, spectral & VLASS metrics): `validation/cgcg009_pixel_spec_vlass_validation.json`

## Key Canonical Parameters

- **Discovery Sweep:** Campaign `4b` 1,250-galaxy (`1,147` analyzed, `12,043.5` effective gal-yr) IR-first 10.5-yr NEOWISE-R scan (found alongside blind rediscoveries of Jiang+21 MirONG `J112916.12+513123.5` and `TDE 2018hyz`)
- **Coordinates (ICRS):** `RA = 156.72749 deg` (`10h 26m 54.60s`), `Dec = -0.54150 deg` (`-00d 32m 29.4s`)
- **Host Galaxy (`SDSS DR17 Plate 272, MJD 51941, Fiber 102`, $S/N = 42.0$):** Pure BPT star-forming LIRG (`bptclass = 1`) at $z = 0.03457$ ($d_L = 152.0\text{ Mpc}$), $\sigma_* = 113.9\text{ km s}^{-1} \to \log_{10}(M_{\text{BH}}/M_\odot) = 6.94$ (inside the Hills TDE limit)
- **BPT Purity & Nuclear Dust Screen:** $\log_{10}([\text{O III}]/H\beta) = -0.624$, $\log_{10}([\text{N II}]/H\alpha) = -0.418$ (deep inside pure H II locus; zero pre-existing optical AGN), `Lick Hδ_A = +3.99 Å`, heavy Balmer decrement $H\alpha / H\beta = 5.95 \implies A_V \approx 2.3\text{ mag}$
- **Catalog NEOWISE-R Outburst:** 6 years flat (`AllWISE 2010`: `W1=11.60, W2=11.44`; `2014–2016`: `W1=11.623 ± 0.017, W2=11.494 ± 0.027, W1-W2=+0.125`), erupting sharply at **MJD 57885.3 (2017-05-12)** across `12/12` clean frames (`cc_flags=0000`, `ph_qual=AA`, offset `0.10"`): $\Delta W2 = +0.428\text{ mag}$ (`9.53σ`), $\Delta W1 = +0.172\text{ mag}$ (`5.09σ`, `10.81σ` combined, `4` consecutive $\ge 3\sigma$ visits, $W1-W2: +0.125 \to +0.385$), decaying smoothly over 2.5 yr to a 4-yr flat floor (`2020–2024`)
- **Direct NASA NEOWISE-R L1b Pixel Difference Imaging (`May 2017 − 2014–2016 Ref`):** **`+79.18σ` W2** ($\Delta W2 = 0.418\text{ mag}$, centroid `0.26"`) and **`+111.33σ` W1** ($\Delta W1 = 0.208\text{ mag}$, centroid `0.76"`; **`136.6σ` combined**); May 2018 decay **`+41.44σ` W2** (`0.44"`) / **`+38.07σ` W1**; 2021–2024 null settles to $\Delta W2 = 0.024\text{ mag}$ / $\Delta W1 = 0.006\text{ mag}$
- **Dust Echo Energetics:** $T_{\text{dust}} = 773\text{ K}$, $L_{\text{dust}} = 6.8 \times 10^{42}\text{ erg s}^{-1}$ ($\log_{10} L_{\text{dust}} = 42.83$), $E_{\text{IR}} = 2.8 \times 10^{50}\text{ erg}$ ($\log_{10} E_{\text{IR}} = 50.45$), $R_{\text{dust}} = 0.053\text{ pc}$
- **Smoking-Gun 4-Epoch VLASS 3 GHz Radio Synchrotron Fade (`T10t16.J102600-003000`, `2018–2025`):**
  - `VLASS 1.1 (2018-01-06, +0.65 yr post-IR)`: **`2.978 ± 0.143 mJy/bm`** (`+20.9σ`, `int(5") = 4.17 ± 0.45 mJy`, `sep = 0.25"`, beam `2.92"×2.35"`)
  - `VLASS 2.1 (2020-09-12, +3.34 yr)`: **`1.721 ± 0.148 mJy/bm`** (`+11.6σ`, `int(5") = 3.18 ± 0.47 mJy`, `sep = 0.17"`, beam `3.04"×2.27"`)
  - `VLASS 3.1 (2023-01-31, +5.72 yr)`: **`1.231 ± 0.143 mJy/bm`** (`+8.6σ`, `int(5") = 2.48 ± 0.47 mJy`, `sep = 0.25"`, beam `2.79"×2.23"`)
  - `VLASS 4.1 (2025-11-15, +8.51 yr)`: **`1.199 ± 0.158 mJy/bm`** (`+7.6σ`, `int(5") = 3.06 ± 0.54 mJy`, `sep = 0.76"`, beam `2.79"×2.08"`)
  - Monotonic **`-60%` (`-1.78 ± 0.21 mJy/bm`, `8.35σ`) fade** directly back to the 1998.6 FIRST star-forming host floor ($2.04 \times (3.0/1.4)^{-0.70} = 1.20\text{ mJy/bm}$), while two in-tile field check controls (`J102630-003553` at `7.0'` and `J102631-002606` at `8.6'`) remain completely flat (`V1.1/V4.1 = 0.907`). Transient radio luminosity $\nu L_\nu(3\text{ GHz}) = 1.48\text{–}1.73 \times 10^{38}\text{ erg s}^{-1}$.
- **X-Ray, Optical & Novelty Audit:** Tentative marginal 2020 eROSITA `eRASS1` soft X-ray match (`1eRASS J102654.9-003223`, `8.50"` NE, `DetLike0 = 6.33`, `3.8 (+2.5/-1.7)` cts, $L_X = 1.23 \times 10^{41}\text{ erg s}^{-1}$); post-flare `743`-epoch ZTF DR (`2018–2025`) optically steady ($g=16.62, r=15.83$); **0 hits** in `Jiang+21 MirONG`, `Masterson+24 WTP`, `Milliquas v8`, `SIMBAD`, and `IAU TNS` (unrelated off-nuclear `SN 2020afja` occurred `14"` SW in Oct 2020).

## Validation Checklist

- [x] Blind IR-first 10.5-yr NEOWISE-R change-point detection (`10.81σ`, 4 consecutive $\ge 3\sigma$ visits)
- [x] Single-exposure `cc_flags=0000`, `ph_qual=AA`, `0.10"` nuclear astrometry audit (`12/12` peak frames)
- [x] Direct NASA NEOWISE-R L1b pixel difference imaging (`+79.2σ` W2 / `+111.3σ` W1, `0.26"` nuclear centroid)
- [x] 4-epoch VLASS 3 GHz radio fade (`2.98 -> 1.20 mJy/bm`, `8.35σ`) calibrated against 2 steady in-tile controls & FIRST floor
- [x] Official SDSS DR17 BPT purity & Balmer extinction (`A_V ≈ 2.3 mag`) + 743-epoch ZTF DR post-flare optical audit
- [x] Packaged into compiled LaTeX/PDF manuscript & ready-to-post ATel draft

## Outputs

- Compiled manuscript & submission bundle: [../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/SUBMISSION_CHECKLIST.md](../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/SUBMISSION_CHECKLIST.md)
- Ready-to-post Astronomer's Telegram draft: [../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/ATEL_CGCG_009-041.txt](../../campaigns/extragalactic_transients/4b_neowise_mirong_tde_hunt/submission_package/ATEL_CGCG_009-041.txt)
- Direct pixel-diff & 4-epoch VLASS proof plate: `validation/cgcg009_neowise_diff_and_vlass_4epoch.png`
- Official SDSS DR17 spectrum & BPT plot: `validation/cgcg009_sdss_spec_and_bpt.png`
- Draft notes: [dossier/ATEL_RNAAS_DRAFT.md](dossier/ATEL_RNAAS_DRAFT.md)

## Check

Before uploading externally to RNAAS/arXiv/ATel, fill in author/affiliation placeholders and run one fresh live IAU TNS & NASA ADS check for `CGCG 009-041` / `IRAS 10243-0017`.
