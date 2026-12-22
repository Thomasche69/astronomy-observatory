"""Local-first TESS exoplanet detection and vetting toolkit."""

from .data import TargetLightCurve, TargetMetadata, fetch_tess_lightcurve, fetch_tic_metadata, fetch_tpf
from .detect import PeriodicCandidate, SingleTransitCandidate, detrend_lightcurve, run_iterative_tls, run_single_transit_scan
from .vet import VettingReport, vet_periodic_candidate, vet_single_transit_candidate
from .catalogs import CatalogCheckResult, check_target_catalogs, fetch_known_catalogs, query_high_value_mdwarfs
from .plots import save_periodic_vetting_sheet, save_single_transit_sheet

__all__ = [
    "TargetLightCurve",
    "TargetMetadata",
    "fetch_tess_lightcurve",
    "fetch_tic_metadata",
    "fetch_tpf",
    "PeriodicCandidate",
    "SingleTransitCandidate",
    "detrend_lightcurve",
    "run_iterative_tls",
    "run_single_transit_scan",
    "VettingReport",
    "vet_periodic_candidate",
    "vet_single_transit_candidate",
    "CatalogCheckResult",
    "check_target_catalogs",
    "fetch_known_catalogs",
    "query_high_value_mdwarfs",
    "save_periodic_vetting_sheet",
    "save_single_transit_sheet",
]
