#!/usr/bin/env python3
"""Unified CLI launcher for multi-domain archival astrophysics campaigns (1A–1D, 2A–2B).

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
