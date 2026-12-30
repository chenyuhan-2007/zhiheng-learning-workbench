import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard.train import train_and_evaluate


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
