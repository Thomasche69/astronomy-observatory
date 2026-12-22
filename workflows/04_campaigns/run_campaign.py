#!/usr/bin/env python3
"""Unified CLI launcher for multi-domain archival astrophysics campaigns (1A–1D, 2A–2B, 3A–3F, 4A–4B).

Usage:
    /opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py --list
    /opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 1a
    /opt/anaconda3/envs/exoplanet/bin/python workflows/04_campaigns/run_campaign.py 2b [extra args...]
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CAMPAIGNS: dict[str, tuple[str, str]] = {
    "1a": ("astro_campaigns.campaign_1a_ttv_ephemeris", "TTVs, Orbital Decay & JWST/Ariel Ephemeris Maintenance"),
    "1b": ("astro_campaigns.campaign_1b_fp_retirement", "Systematic ExoFOP False-Positive (NEB/EB) Retirement Audit"),
    "1c": ("astro_campaigns.campaign_1c_nonstandard_transits", "Non-Standard Transits (Exocomets, Triple EBs, White Dwarfs)"),
    "1d": ("astro_campaigns.campaign_1d_mdwarf_flares", "M-Dwarf Superflare & Habitability Space-Weather Audit"),
    "2a": ("astro_campaigns.campaign_2a_lisa_binaries", "LISA Verification Ultra-Compact Binaries (< 100 min)"),
    "2b": ("astro_campaigns.campaign_2b_dormant_bh_ns", "Dormant Black Holes & Neutron Stars (Gaia DR3 Astrometry)"),
    "3a": ("astro_campaigns.campaign_3a_nea_threat_tracker", "Live NEA Threat Monitor, Scout NEOCP & 3D Orbit Propagator"),
    "3b": ("astro_campaigns.campaign_3b_archival_precovery", "Archival Pre-Discovery Precovery Finder (CADC SSOIS + Horizons)"),
    "3c": ("astro_campaigns.campaign_3c_tess_gpu_shift_stack", "MPS GPU Shift-and-Stack Blind Asteroid Hunter on TESS Ecliptic FFIs"),
    "3d": ("astro_campaigns.campaign_3d_wide_blind_discovery", "Wide-Field (31 sq deg) Blind Asteroid Discovery Sweep + Night-2 Linkage"),
    "3e": ("astro_campaigns.campaign_3e_asteroid_spin_periods", "Continuous 5-Day TESS Asteroid Rotation Period & Shape Survey (ALCDEF)"),
    "3f": ("astro_campaigns.campaign_3f_decam_undiscovered_hunt", "Deep 4-m CTIO/DECam MPS GPU Hunt for Undiscovered Asteroids + 2-Night Linkage"),
    "4a": ("astro_campaigns.campaign_4a_ztf_neowise_tde_hunt", "Joint ZTF + NEOWISE-R Hunt for Unreported TDEs, Mid-IR Dust Echoes & Extreme Nuclear Transients"),
    "4b": ("astro_campaigns.campaign_4b_neowise_mirong_tde_hunt", "IR-First 10.5-Yr NEOWISE-R MirONG & Dust-Obscured TDE Hunt in Quiescent Post-Starburst (E+A) Galaxies"),
}


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "--list"):
        print("Available multi-domain campaigns:\n")
        for key, (mod, desc) in CAMPAIGNS.items():
            print(f"  {key}   {desc}\n       module: {mod}")
        print("\nRun: python workflows/04_campaigns/run_campaign.py <id> [args...]")
        return

    key = args[0].lower()
    if key not in CAMPAIGNS:
        sys.exit(f"Unknown campaign '{key}'. Valid IDs: {', '.join(CAMPAIGNS)}")

    mod_name = CAMPAIGNS[key][0]
    sys.argv = [mod_name, *args[1:]]
    runpy.run_module(mod_name, run_name="__main__")


if __name__ == "__main__":
    main()
