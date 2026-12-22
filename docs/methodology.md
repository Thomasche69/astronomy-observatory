# Observatory Methodology & Vetting Standards

Stable rules and quality gates shared across all exoplanet hunts, target validations, and archival astrophysics campaigns.

## 1. Five-Layer Automated Transit Vetting (`exoplanet_hunter.vet`)

Every candidate flagged in a sweep must pass automated checks before promotion to `targets/`:

1. **Detection & Coherence:** White MES >= 7.1, Pont (2006) red-noise-corrected SNR check, bootstrap FAP, and multi-sector consistency (positive across individual sectors, not driven by a single spike or momentum-dump desat).
2. **Odd/Even & Secondary Eclipse Nulls:** Odd/even depth discrepancy < 3 sigma; phase-0.5 secondary eclipse and all-phase OOT secondary < 3 sigma; ellipsoidal modulation null check.
3. **Spacecraft Telemetry Nulls:** Robust (median / 3-sigma clipped) in-transit vs out-of-transit checks on `SAP_BKG`, `MOM_CENTR1/2`, `POS_CORR1/2`, and `QUALITY` flag ratio.
4. **Pixel-Level / WCS Difference Image:** Per-transit locally detrended TPF difference images stacked in sky coordinates `(dRA, dDec)` with Gaia DR3 overlays, plus aperture-size depth test (tight 2x2 core vs SPOC aperture vs halo vs brightest neighbor pixel).
5. **Catalog & Neighbor Audit:** Cross-match against NASA Exoplanet Archive (TOI & Confirmed Planets), ExoFOP CTOI, SPOC `*_dvt.fits` TCEs, SIMBAD, VSX, and Gaia DR3 (host RUWE and nearby stars capable of causing the depth as a 100% EB).

## 2. Publication-Grade Statistical Validation & Harmonization

Before declaring a CTOI-ready discovery in `targets/`:

- **Canonical Ephemeris & Transit Model:** Joint 6-parameter Mandel-Agol MCMC (`P, T0, Rp/R*, a/R*, b, f0`) using Claret (2017) quadratic TESS limb-darkening coefficients, candidate-masked biweight detrending, and exact barycentric light-travel-time UTC ephemerides.
- **Stellar Density Sanity Check:** Unclipped free-density MCMC (no density prior) plus multi-start profile `Delta-chi^2` against TIC v8 stellar density and any known sibling planets in the same system.
- **TRICERATOPS:** 5 independent runs x 1,000,000 Monte Carlo draws using ALL available SPOC sector apertures, 100% OOT-normalized binned light curves, and real ExoFOP high-resolution speckle contrast curves when available.
- **Conservative Multiplicity Policy:** Never apply a multiplicity FPP boost unless a sibling in the system is already confirmed or statistically validated; if siblings remain unconfirmed ExoFOP PCs, report raw unboosted FPP as the headline metric.
- **Single-Source Harmonization:** All figures, observing notes, PDF dossiers, and ExoFOP pipe-delimited bulk tables must pull from the exact same canonical JSON solution.

## 3. Data & Archive Best Practices

- **Prefer AWS S3 STScI public buckets** (`stpubdata/tess/public/...`, `stpubdata/mast/hlsp/...`) via local SPOC/HLSP shell manifests in `data/manifests/` to avoid MAST Portal timeouts.
- **Centralize all paths in [../src/paths.py](../src/paths.py):** Never scatter FITS caches inside `campaigns/` or `targets/`, and never commit files under `data/`.
- **TRICERATOPS scratch CSVs:** TRICERATOPS writes `<tic_id>_gaia_background.csv` into the current working directory; keep them under `targets/<target>/validation/` (gitignored).

## 4. ExoFOP-TESS Upload Checklist

- Reference format: [exofop_official_template.txt](exofop_official_template.txt)
- Replace placeholder `<YOUR_EXOFOP_USERNAME>` and `<PUBLISHED_PAPER_OR_DOI_URL>` in `params_planet_YYYYMMDD_nnn.txt` and `obsnotes-YYYYMMDD-nnn.txt`.
- Confirm each target note is <= 120 characters in the pipe-delimited `notes` column.
- Double-check live ExoFOP status right before uploading to ensure no competing CTOI/TOI appeared since the last catalog refresh.
