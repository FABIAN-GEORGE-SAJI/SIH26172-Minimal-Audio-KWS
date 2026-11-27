"""Project-wide path configuration for SIH26172 Minimal Audio KWS.

All scripts, notebooks, and the FastAPI app import paths from here
so the project works from any working directory and on any machine.

Override the project root by setting the KWS_PROJECT_ROOT environment variable.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
# Default: two directories up from this file (src/config.py -> project root)
# Override: set KWS_PROJECT_ROOT in the environment.

_env_root = os.environ.get("KWS_PROJECT_ROOT")
PROJECT_ROOT: Path = Path(_env_root).resolve() if _env_root else Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Standard subdirectories
# ---------------------------------------------------------------------------

DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
MFCC_FULL_DIR: Path = DATA_PROCESSED_DIR / "mfcc_full"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

MODELS_DIR: Path = PROJECT_ROOT / "models"
DEMO_ASSETS_DIR: Path = MODELS_DIR / "demo_assets"

SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"
APP_DIR: Path = PROJECT_ROOT / "app"
