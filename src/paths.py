"""Single source of truth for all workspace paths in the Astronomy Observatory."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"

# Raw data & local archive caches (~22+ GB; gitignored)
DATA_DIR = ROOT / "data"
CATALOGS_DIR = DATA_DIR / "catalogs"
MANIFESTS_DIR = DATA_DIR / "manifests"
TESS_FITS_DIR = DATA_DIR / "tess_fits"
FFI_FITS_DIR = DATA_DIR / "ffi_fits"
TPF_FITS_DIR = DATA_DIR / "tpf_fits"
MAST_DOWNLOAD_DIR = DATA_DIR / "mastDownload"

# Trained machine learning models
MODELS_DIR = ROOT / "models"
CNN_MODEL_DIR = MODELS_DIR / "cnn_transit_vetter"
CNN_MODEL_PATH = CNN_MODEL_DIR / "transit_vetter_mps.pt"

# Broad survey & multi-domain science campaign outputs
CAMPAIGNS_DIR = ROOT / "campaigns"
BENCHMARKS_DIR = CAMPAIGNS_DIR / "benchmarks"
SWEEPS_DIR = CAMPAIGNS_DIR / "exoplanet_sweeps"
IMMEDIATE_WINS_DIR = CAMPAIGNS_DIR / "immediate_wins"
COMPACT_OBJECTS_DIR = CAMPAIGNS_DIR / "compact_objects"
PLANETARY_DEFENSE_DIR = CAMPAIGNS_DIR / "planetary_defense"
EXTRAGALACTIC_TRANSIENTS_DIR = CAMPAIGNS_DIR / "extragalactic_transients"

# Promoted individual target dossiers & ExoFOP submission batches
TARGETS_DIR = ROOT / "targets"
BATCHES_DIR = TARGETS_DIR / "_batches"
DEFAULT_BATCH_DIR = BATCHES_DIR / "20261220_exofop_ctoi_batch1"

# Reference docs, templates, tools, and archive
DOCS_DIR = ROOT / "docs"
TEMPLATES_DIR = ROOT / "_templates"
TOOLS_DIR = ROOT / "_tools"
ARCHIVE_DIR = ROOT / "archive"

# Known promoted targets (add new entries or rely on TIC_<id>* glob discovery)
TARGET_SLUGS: dict[int, str] = {
    72668830: "TIC_72668830_TOI-4296",
    374908396: "TIC_374908396_TOI-6621",
}


def target_dir(tic_id: int | str) -> Path:
    """Resolve the dossier directory for a promoted target by TIC ID or folder slug."""
    if isinstance(tic_id, int) or (isinstance(tic_id, str) and tic_id.isdigit()):
        tid = int(tic_id)
        if tid in TARGET_SLUGS:
            return TARGETS_DIR / TARGET_SLUGS[tid]
        matches = sorted(p for p in TARGETS_DIR.glob(f"TIC_{tid}*") if p.is_dir())
        if matches:
            return matches[0]
        return TARGETS_DIR / f"TIC_{tid}"
    return TARGETS_DIR / str(tic_id)
