from pathlib import Path

# Project root: assumes this file is at src/utils/paths.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
DIAGNOSTICS_DIR = OUTPUTS_DIR / "diagnostics"
BACKTESTS_DIR = OUTPUTS_DIR / "backtests"
REPORTS_DIR = OUTPUTS_DIR / "reports"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    dirs = [
        DATA_DIR,
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        OUTPUTS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        DIAGNOSTICS_DIR,
        BACKTESTS_DIR,
        REPORTS_DIR,
        NOTEBOOKS_DIR,
        SCRIPTS_DIR,
        PROCESSED_DATA_DIR / "factor_panels",
        PROCESSED_DATA_DIR / "normalized_factors",
        PROCESSED_DATA_DIR / "targets",
        PROCESSED_DATA_DIR / "signals",
        PROCESSED_DATA_DIR / "model_inputs",
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)