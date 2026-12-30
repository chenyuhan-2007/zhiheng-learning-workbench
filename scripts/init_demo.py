import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard import db
from studyguard.config import ensure_directories
from studyguard.services import seed_demo_data


if __name__ == "__main__":
    ensure_directories()
    db.init_db()
    summary = seed_demo_data(force=False)
    print("演示资料初始化完成：", summary)
