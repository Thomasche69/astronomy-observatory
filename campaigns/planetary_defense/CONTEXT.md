# Planetary Defense Campaigns (3A–3F)

One job: track nearby Near-Earth Asteroids and live unconfirmed NEOCP objects, uncover archival pre-discovery precovery plates to collapse orbit uncertainties, blindly hunt moving asteroids in NASA TESS ecliptic-plane FFIs and deep 4-meter CTIO/DECam sequences using Apple Silicon GPU Shift-and-Stack ("Synthetic Tracking"), and measure space-based asteroid rotation periods.

## Inputs

- Reference (every run): [../../docs/methodology.md](../../docs/methodology.md)
- Working (archive cache): `../../data/ffi_fits/`, `../../data/catalogs/`

## Campaigns & Key Outputs

Run via `/opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py <id>`:

| ID | Folder | Module | Key Outputs | Scope |
|---|---|---|---|---|
| `3a` | `3a_nea_threat_tracker/` | [../../src/astro_campaigns/campaign_3a_nea_threat_tracker.py](../../src/astro_campaigns/campaign_3a_nea_threat_tracker.py) | `sentry_impact_risk.csv`, `scout_live_neocp.csv`, `close_approaches_2027.csv`, `precovery_priority_targets.csv`, `summary.json` | Live NASA JPL Sentry, Scout NEOCP, `< 15 LD` close approaches, & exact 3D Keplerian orbit propagation |
| `3b` | `3b_archival_precovery/` | [../../src/astro_campaigns/campaign_3b_archival_precovery.py](../../src/astro_campaigns/campaign_3b_archival_precovery.py) | `archival_precovery_opportunities.csv`, `summary.json` | Pre-discovery archival exposure search via CADC SSOIS + JPL Horizons 3σ error ellipses & Vmag limits |
| `3c` | `3c_tess_gpu_shift_stack/` | [../../src/astro_campaigns/campaign_3c_tess_gpu_shift_stack.py](../../src/astro_campaigns/campaign_3c_tess_gpu_shift_stack.py) | `blind_moving_objects.csv`, `mpc_tracklets.txt`, `summary.json` | PyTorch MPS GPU Shift-and-Stack blind asteroid search on TESS ecliptic-plane FFIs + IMCCE SkyBoT cross-match |
| `3d` | `3d_wide_blind_discovery/` | [../../src/astro_campaigns/campaign_3d_wide_blind_discovery.py](../../src/astro_campaigns/campaign_3d_wide_blind_discovery.py) | `wide_blind_moving_objects.csv`, `mpc_tracklets_s91.txt`, `summary.json` | Wide-field (`30.8 sq deg`, `220` frames) Sector 91 southern ecliptic opposition GPU discovery sweep + Night-2 linkage |
| `3e` | `3e_asteroid_spin_periods/` | [../../src/astro_campaigns/campaign_3e_asteroid_spin_periods.py](../../src/astro_campaigns/campaign_3e_asteroid_spin_periods.py) | `asteroid_spin_catalog.csv`, `alcdef/`, `submission_package/` | Continuous 5-day TESS space-based asteroid spin periods, shape elongations (`a/b`), ALCDEF exports, & LaTeX manuscript |
| `3f` | `3f_decam_undiscovered_hunt/` | [../../src/astro_campaigns/campaign_3f_decam_undiscovered_hunt.py](../../src/astro_campaigns/campaign_3f_decam_undiscovered_hunt.py) | `linked_2night_discoveries.csv`, `submission_package/` | Deep 4-m CTIO/DECam MPS GPU blind hunt for genuinely undiscovered asteroids (`VR = 22.7–25.5`) + 46.5-hr Night-2 linkage & MPC/ADES/LaTeX bundle |

## Check

Verify known benchmarks (e.g., Sentry top impactors in `3a`, pre-discovery survey hits in `3b`, and SkyBoT-matched Main-Belt/Near-Earth asteroids in `3c`) are cleanly recovered, and visually inspect split-half stamps for any unmatched moving-object tracklet before reporting astrometry to the Minor Planet Center (MPC).
