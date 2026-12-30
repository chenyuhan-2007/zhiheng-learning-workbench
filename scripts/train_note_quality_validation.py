"""Train the teammate 500-row validation note-quality classifier."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studyguard.note_quality import train_model


if __name__ == "__main__":
    metrics = train_model()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
