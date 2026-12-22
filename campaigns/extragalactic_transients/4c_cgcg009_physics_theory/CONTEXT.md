---
title: Campaign 4C — Deep Physics & Theory Verification of CGCG 009-041 (IRAS 10243-0017)
description: Quantitative tests of 3D TDE dust-reverberation theory, DECam 2016 nuclear extinction, Chevalier/Barniol-Duran synchrotron equipartition, and 5 radio blast-wave theories across 22 multi-frequency radio observables (0.89–3.0 GHz, 1995–2025).
status: done
track: extragalactic_transients
---

# Campaign 4C — Deep Physics & Theory Verification of CGCG 009-041

One job: rigorously test whether current theoretical astrophysics (3D dust reverberation, TDE fallback calorimetry, Chevalier/Barniol-Duran synchrotron blast-wave physics, and canonical Fermi shock acceleration) holds up against the full multi-wavelength archival dataset of flagship Track 4 discovery `CGCG 009-041` (`IRAS 10243-0017`, $z = 0.03457$, $d_L = 152.0\text{ Mpc}$, $\log_{10} M_{\rm BH}/M_\odot = 6.94$).

## Inputs

- Reference (every run): [../../../docs/methodology.md](../../../docs/methodology.md)
- Paper I dossier & data: [../../../targets/CGCG_009-041_IRAS10243/CONTEXT.md](../../../targets/CGCG_009-041_IRAS10243/CONTEXT.md) · `../4b_neowise_mirong_tde_hunt/neowise_4b_visits_cache.csv`
- New multi-wavelength archives queried in 4C:
  - **49 DECam NSC DR2 epochs (2013–2018)** including a direct exposure on **2016-12-29 (`MJD 57751.3`)** during the rising IR outburst (silent to $\Delta r < 0.03\text{ mag}$, $m_r > 20.1$ AB)
  - **14 ASKAP radio epochs (2019–2025)** across 4 frequencies (`RACS-low1` 888 MHz, `RACS-mid1` 1368 MHz, `RACS-high1` 1656 MHz, `RACS-low2` 944 MHz, plus **10 VAST DR1 888 MHz epochs** spanning Jun 2023–Apr 2025), calibrated against 22 nearby field controls (`median RACS-mid/NVSS = 0.990`)
  - **VLASS 2.1 & 3.1 Single-Epoch (`se`) in-band 2–4 GHz spectral indices** ($\alpha = -1.48 \pm 0.36$ in Sep 2020; $\alpha = -1.37 \pm 0.43$ in Jan 2023; flat-spectrum tile control `CTRL1` verifies $\alpha = -0.12 \pm 0.17$)
  - **1995 NVSS (`2.70 ± 0.50 mJy`, direct SkyView FITS verified)**, **1998 FIRST (`2.78 mJy`)**, **IRAS FSC/PSC**, **AKARI FIS**, and **eRASS1** band-resolved soft X-rays (100% of counts $< 1.0\text{ keV}$, zero counts $1\text{–}5\text{ keV}$)

## Process

1. Run `/opt/anaconda3/envs/exoplanet/bin/python src/astro_campaigns/physics_cgcg009_theory.py` from workspace root.
2. Inspect `physics_theory_summary.json`, `cgcg009_neowise_cooling_table.csv`, and both diagnostic figures in `plots/`.

## Key Physics Results

- **3D Dust Reverberation Theory PASSES ($\chi^2/\text{dof} = 0.54\text{–}0.58$):** Canonical $t^{-5/3}$ TDE fallback convolved with a 3D paraboloidal dust shell reproduces all 21 NEOWISE visits and the gentle 2-year cooling curve ($T_{\rm BB}: 922 \to 761\text{ K}$ while flux falls $6\times$, proving geometric reverberation). Disruption epoch locks to **May 2016 (`MJD 57528–57544`)**, physical dust radius $R_{\rm dust} = 0.12\text{–}0.17\text{ pc}$ ($2.5\text{–}3\times$ larger than naive $R_{\rm BB}$), fallback timescale $t_{\rm fb} = 156\text{–}269\text{ d}$ (matching theoretical $121\text{ d}$ for $M_{\rm BH} = 8.7\times 10^6\,M_\odot$), and bolometric energy $E_{\rm bol} = 10^{51.0}\text{–}10^{52.1}\text{ erg}$ for intermediate/large grains ($\beta = 0\text{–}1$, $f_{\rm cov} = 2\text{–}22\%$) or $2.4\times 10^{50}\text{ erg}$ at $f_{\rm cov} \approx 87\%$ for $0.1\,\mu\text{m}$ grains.
- **Shock–Torus Impact Coincidence:** Equipartition radio shock radius expands from $R_{\rm eq} = 0.033\text{ pc}$ (2018) $\to 0.092\text{ pc}$ (2021) at constant $\beta = 0.067$ ($\approx 20{,}000\text{ km s}^{-1}$, $\log E_{\rm eq} = 49.6\text{–}50.1$, CNM density $n(r) \propto r^{-1.70}$) for a spherical wind — or $0.093 \to 0.26\text{ pc}$ at $\beta = 0.19$ for a collimated jet — plowing directly through the $0.12\text{–}0.17\text{ pc}$ dust-sublimation wall.
- **Standard Continuous-Injection Fermi DSA (`p = 2.5`) FAILS ($\chi^2 = 82.5/17$, $\text{BIC} = 97.9$):** Across 22 radio observables (`0.89–3.0 GHz`, `1995–2025`), standard DSA (even with a continuous cooling break $\Delta\alpha = -0.5$, $\chi^2 = 34.0/15$) fails because **1.37 GHz jumped $+113\%$ to `5.91 mJy` in Jan 2021** and **0.888 GHz stayed rock-steady at `6.21 ± 0.11 mJy` across 10 VAST epochs (2023–2025)** (`+2.33 mJy` above the SF host) even after 3.0 GHz faded completely back to zero excess. An unconstrained power law forces an unphysical $p = 6.73$.
- **Aged Exponential-Cutoff / Thermal-Electron Synchrotron (`M4`) PASSES ($\chi^2 = 5.3/15$, $\text{BIC} = 26.9$, $\Delta\text{BIC} = -71.0$):** Keeping canonical $p = 2.5$ and standard SF host $\alpha_h = -0.75$ with an exponential high-frequency cutoff $\nu_{\rm cut}(t) = 2.49\text{ GHz}\,(t/\text{yr})^{-0.59}$ fits all 22 radio observables cleanly — consistent with either (a) post-shutoff synchrotron+IC electron aging ($B_{\rm eff} \approx 0.25\text{–}0.53\text{ G}$) or (b) **Margalit & Quataert (2021) relativistic thermal-electron synchrotron emission** in a $\beta \approx 0.07\text{–}0.19$ ($\Theta_e \approx 0.7\text{–}5$) shock!

## Outputs

- `physics_theory_summary.json` — Full quantitative parameter posteriors, equipartition values, and 5-theory radio falsification scorecard
- `cgcg009_neowise_cooling_table.csv` — Visit-by-visit host-subtracted W1/W2 fluxes and modified-blackbody cooling temperatures
- `plots/fig1_cgcg009_dust_reverberation_theory.png` — 4-panel dust reverberation, cooling, shock–torus radius, and bolometric calorimetry plate
- `plots/fig2_cgcg009_radio_blastwave_stress_test.png` — 4-panel 5-frequency radio light curves, evolving SED, equipartition locus, and 5-theory falsification plate

## Check

Verify `ASASSN-14li` equipartition benchmark inside `physics_theory_summary.json` matches Alexander+16 (`B ≈ 0.7 G`, `β ≈ 0.05–0.06`, `log E ≈ 48–48.5`), verify `fig1` and `fig2` render cleanly with no label collisions, and confirm `python3 -I _tools/links.py` passes.
