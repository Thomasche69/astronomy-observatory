# Exoplanet Sweeps

One job: run systematic TESS transit searches across high-value stellar populations and surface uncatalogued candidates for deep vetting and promotion to [../../targets/CONTEXT.md](../../targets/CONTEXT.md).

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (cached TESS & catalogs): `../../data/manifests/`, `../../data/tess_fits/`, `../../data/ffi_fits/`, `../../data/catalogs/`
- Working (trained CNN scorer): `../../models/cnn_transit_vetter/transit_vetter_mps.pt`

## Active Sweeps

| Sweep | Runner | Output Folder | Notes |
|---|---|---|---|
| Stage 2 CVZ M-Dwarfs | [../../workflows/01_sweeps/run_stage2_hunt.py](../../workflows/01_sweeps/run_stage2_hunt.py) | `stage2_mdwarf_cvz/` | Quiet nearby M-dwarfs in TESS Continuous Viewing Zones |
| Campaign 1 Siblings (800 hosts) | [../../workflows/01_sweeps/run_campaign1_siblings_800.py](../../workflows/01_sweeps/run_campaign1_siblings_800.py) | `campaign1_siblings_800/` | AWS S3 + MPS CNN vetter; discovered TOI-4296 & TOI-6621 inner siblings |
| Campaign 2 Faint M-Dwarfs | [../../workflows/01_sweeps/run_campaign2_faint_mdwarfs.py](../../workflows/01_sweeps/run_campaign2_faint_mdwarfs.py) | `campaign2_faint_mdwarfs/` | 250 under-searched fainter M-dwarfs (`Tmag 12.0–14.2`) |
| Campaign 3 FFI 1000 | [../../workflows/01_sweeps/run_campaign3_ffi_1000.py](../../workflows/01_sweeps/run_campaign3_ffi_1000.py) | `campaign3_ffi_1000/` | 1,000+ FFI-only stars via TESS-SPOC HLSP manifests |

*(Earlier pilot runs live in [../../archive/CONTEXT.md](../../archive/CONTEXT.md).)*

## Check

Inspect each sweep's `candidates.csv` and `vetting_sheets/`. Promote candidates passing 5-layer vetting and forensic checks (`workflows/02_vetting/`) into `targets/`.
