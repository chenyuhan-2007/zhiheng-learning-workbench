from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MATERIALS_DIR = DATA_DIR / "materials"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
RESULTS_DIR = BASE_DIR / "results"
RUNTIME_DIR = BASE_DIR / "runtime"
UPLOADS_DIR = RUNTIME_DIR / "uploads"
DATABASE_PATH = RUNTIME_DIR / "studyguard.db"
PAIRS_PATH = DATA_DIR / "semantic_pairs.csv"


def ensure_directories() -> None:
    for path in (
        DATA_DIR,
        MATERIALS_DIR,
        ARTIFACTS_DIR,
        RESULTS_DIR,
        RUNTIME_DIR,
        UPLOADS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
