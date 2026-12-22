# Astronomy Observatory

Local-first archival astrophysics lab (NASA TESS, Gaia DR3, ZTF, SIMBAD, VSX, ExoFOP) running on Python 3.11 conda env `exoplanet` (`/opt/anaconda3/envs/exoplanet/bin/python`).

## Where Everything Lives

| Area | Path | Role |
|---|---|---|
| Core libraries | [src/paths.py](src/paths.py), `src/exoplanet_hunter/`, `src/astro_campaigns/` | Reusable detection, vetting, archive, and campaign code |
| Runnable workflows | `workflows/` (`01_sweeps/`, `02_vetting/`, `03_submission/`, `04_campaigns/`, `ml/`) | CLI entry points grouped by pipeline stage |
| Promoted targets | [targets/CONTEXT.md](targets/CONTEXT.md) · [targets/_index.md](targets/_index.md) | Record library: one self-contained dossier per candidate |
| Science campaigns | [campaigns/CONTEXT.md](campaigns/CONTEXT.md) | Outputs from benchmarks, exoplanet sweeps, immediate wins, compact objects, planetary defense, transients |
| Findings webpage | [web/CONTEXT.md](web/CONTEXT.md) | Space-themed React + 21st.dev showcase summarizing verified findings |
| Trained models | [models/cnn_transit_vetter/CONTEXT.md](models/cnn_transit_vetter/CONTEXT.md) | PyTorch MPS 1D CNN transit vetter weights and dataset |
| Local data cache | `data/` (`tess_fits/`, `ffi_fits/`, `tpf_fits/`, `manifests/`, `catalogs/`, `mastDownload/`) | ~22.7 GB cached FITS/catalogs (gitignored; never commit or duplicate) |
| Standards & guides | [docs/methodology.md](docs/methodology.md) | Vetting rules, MCMC/TRICERATOPS standards, ExoFOP checklist |
| Templates | `_templates/target-dossier/`, `_templates/campaign/` | Copy-to-start stamps for new targets or campaigns |
| Archive | [archive/CONTEXT.md](archive/CONTEXT.md) | Superseded v1 sweeps and earlier draft scripts (read-only) |

## Routing by Task

- **Run a multi-domain campaign (1A–1D, 2A–2B):** `python workflows/04_campaigns/run_campaign.py --list` (see [campaigns/CONTEXT.md](campaigns/CONTEXT.md))
- **Run an exoplanet sweep:** pick a script in `workflows/01_sweeps/` (see [campaigns/exoplanet_sweeps/CONTEXT.md](campaigns/exoplanet_sweeps/CONTEXT.md))
- **Vet or validate a candidate:** use `workflows/02_vetting/` and follow [docs/methodology.md](docs/methodology.md)
- **Promote a new discovery:** copy `_templates/target-dossier/` to `targets/TIC_<id>_<name>/`, fill its `CONTEXT.md`, then run `python3 -I _tools/index.py targets`
- **Start a new science campaign:** copy `_templates/campaign/CONTEXT.md` into the new folder under `campaigns/`
- **Preview the findings webpage:** `cd web && npm run dev` (see [web/CONTEXT.md](web/CONTEXT.md))
- **Verify links & contracts:** `python3 -I _tools/links.py`

## Conventions

- All paths resolve dynamically via [src/paths.py](src/paths.py); never hardcode `/Users/...` or write caches into `campaigns/` or `targets/`.
- Keep `data/` and binary artifacts (`*.fits`, `*.npz`, `*.pt`) out of Git (enforced by `.gitignore`).
- Never edit `targets/_index.md` by hand — regenerate with `python3 -I _tools/index.py targets`.
