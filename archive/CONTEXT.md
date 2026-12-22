# Archive — Superseded Sweeps & Draft Scripts

Read-only historical record of earlier pilot sweeps and iterative validation/submission drafts preserved for provenance. Nothing in `src/` or `workflows/` imports from here.

## Contents

- `campaigns/campaign1_sibling_planets_v1/` — Initial 80-host sibling planet pilot (superseded by `campaigns/exoplanet_sweeps/campaign1_siblings_800/`, which still reads `sweep_progress.csv` here to avoid re-scanning pilot stars)
- `campaigns/campaign3_ffi_single_v1/` — Initial FFI single-transit pilot (superseded by `campaigns/exoplanet_sweeps/campaign3_ffi_1000/`, which reads `sweep_progress.csv` here to avoid re-scanning)
- `scripts/` — Superseded iterative scripts from the Dec 2026 sibling-planet validation sprint:
  - `run_campaign1_siblings.py` -> replaced by [../workflows/01_sweeps/run_campaign1_siblings_800.py](../workflows/01_sweeps/run_campaign1_siblings_800.py)
  - `run_campaign3_ffi_single.py` -> replaced by [../workflows/01_sweeps/run_campaign3_ffi_1000.py](../workflows/01_sweeps/run_campaign3_ffi_1000.py)
  - `run_joint_mcmc_submission.py` -> replaced by [../workflows/02_vetting/run_upgraded_joint_mcmc.py](../workflows/02_vetting/run_upgraded_joint_mcmc.py)
  - `run_triceratops.py`, `run_triceratops_toi6621.py` -> replaced by [../workflows/02_vetting/run_triceratops_canonical.py](../workflows/02_vetting/run_triceratops_canonical.py)
  - `build_submission_package.py`, `harmonize_submission_package.py`, `fix_profile_dchi2.py`, `polish_final_submission.py` -> replaced by [../workflows/03_submission/build_upgraded_submission_package.py](../workflows/03_submission/build_upgraded_submission_package.py) (reusable helpers moved to [../src/exoplanet_hunter/vetting_utils.py](../src/exoplanet_hunter/vetting_utils.py))
