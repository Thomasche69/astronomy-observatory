# Draft Research Note / Astronomer's Telegram — SDSS J112306.14+020254.8

**Title:** Discovery of an Unreported 2023 Mid-Infrared Nuclear Outburst (`ΔW2 = +0.35 mag`, `14.4σ`) in the Quiescent Merging Post-Starburst (E+A) Galaxy SDSS J112306.14+020254.8: A Candidate Optically Obscured Tidal Disruption Event

## Summary

During a systematic 10.5-year NEOWISE-R infrared-first search across spectroscopically confirmed quiescent post-starburst (E+A) galaxies from SDSS DR17 (which independently blindly recovered the canonical E+A tidal disruption event `TDE 2018hyz` at $8.46\sigma$), we identified a previously unreported, coherent 2023 mid-infrared nuclear eruption in the merging E+A galaxy **SDSS J112306.14+020254.8** ($\alpha = 170.77560^\circ$, $\delta = +2.04855^\circ$, $z = 0.13783$, $d_L = 650.3\text{ Mpc}$).

## Key Observational Evidence

1. **Quiescent Post-Starburst Host (SDSS DR17 Plate 511, MJD 52636, Fiber 109):**
   - DESI Legacy DR10 imaging shows a disturbed spiral host with prominent tidal tails and a companion galaxy $\sim 10''$ to the SE.
   - The archival SDSS spectrum ($S/N = 24.3$) displays strong A-star Balmer absorption ($\text{Lick } H\delta_A = +6.54\text{ Å}$, measured $\text{EW}(H\delta) = +6.59\text{ Å}$, $\text{EW}(H\beta) = +6.00\text{ Å}$) with **no** `[O III] 5007` emission ($\text{EW} = +0.22\text{ Å}$) and $H\alpha$ in pure absorption ($\text{EW} = +2.69\text{ Å}$), ruling out a pre-existing optical AGN.
   - The stellar velocity dispersion $\sigma_* = 147.9\text{ km s}^{-1}$ implies a central supermassive black hole mass of $\log_{10}(M_{\text{BH}}/M_\odot) = 7.58$ (McConnell & Ma 2013), squarely below the Hills tidal disruption mass limit.

2. **Direct Pixel-Verified 2023 Mid-IR Eruption in NEOWISE-R:**
   - Following 9.5 years of stable pre-flare photometry (2014–2022; $W1 = 14.09 \pm 0.014$, $W2 \approx 13.82$, $W1 - W2 = +0.25$), the nucleus erupted at **MJD 60083.7 (2023 May 19)** across 12 clean single exposures (`cc_flags = 0000`, `ph_qual = AA/AB`, offsets $0.07''\text{–}0.47''$) to $W1 = 13.96$, $W2 = 13.55$ ($W1 - W2 = +0.42$), remained elevated during a coherent decay visit 208 days later at **MJD 60292.0 (2023 Dec 04)** ($W1 = 14.05$, $W2 = 13.71$, 11 clean frames), and returned to its quiescent floor by **MJD 60450.9 (2024 May 11)** ($W2 = 13.96$).
   - Direct WCS-registered difference imaging of raw NASA NEOWISE-R L1b frames (`May 2023 − 2018–2022 Reference`) confirms a **$+7.51\sigma$** residual in W2 ($\Delta W2 = +0.351\text{ mag}$, centroid separation $1.19''$) and a **$+12.29\sigma$** residual in W1 ($\Delta W1 = +0.202\text{ mag}$, centroid separation $0.91''$; **$14.4\sigma$ combined**), while the $10''$ SE companion subtracts cleanly to noise ($+0.6\sigma$ W1, $+1.6\sigma$ W2). The Dec 2023 decay epoch remains detected at $+6.38\sigma$ in W1 pixel differencing, and the May 2024 null control returns cleanly to zero ($-0.80\sigma$ W2, $+1.13\sigma$ W1).

3. **Physical Dust Echo Energetics & Multi-Wavelength Silence:**
   - Host-subtracted excess fluxes indicate hot nuclear dust heated to $T_{\text{dust}} \approx 949\text{ K}$ at a blackbody sublimation radius $R_{\text{dust}} \approx 0.038\text{ pc}$, with peak mid-IR luminosity $L_{\text{dust}} \approx 7.8 \times 10^{42}\text{ erg s}^{-1}$ and integrated radiated mid-IR energy $E_{\text{IR}} \approx 1.2 \times 10^{50}\text{ erg}$.
   - Archival IRSA ZTF DR direct PSF photometry ($N = 550$ epochs across 2018–2025, including dense `2022–2023` coverage from MJD $59872.5\text{–}60105.2$ directly preceding and overlapping the IR peak) shows zero optical outburst ($g = 18.01$, $r = 17.38$; zero ALeRCE alerts), pointing to either an **optically obscured TDE** or an optical peak concealed in the August–October 2022 solar conjunction window.
   - No counterparts exist in VLASS QL1, FIRST, NVSS, eRASS1, 4XMM-DR13, 2SXPS, 2RXS, Milliquas v8, Assef WISE AGN, Jiang+21 MirONG, or IAU TNS.

## Recommended Follow-Up

Late-time radio continuum observations (VLA / MeerKAT, motivated by late-rising relativistic outflows in E+A TDEs such as `TDE 2018hyz`) and optical/NIR spectroscopy (to search for extreme coronal emission lines or transient Balmer features) are encouraged.
