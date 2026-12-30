from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard import db
from studyguard.config import RUNTIME_DIR, UPLOADS_DIR


def main() -> None:
    db.init_db()
    removed = db.clear_uploaded_learning_data()
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    deleted_files = 0
    for path in UPLOADS_DIR.iterdir():
        if path.is_file():
            path.unlink()
            deleted_files += 1
    # Keep the next application start in a genuinely empty state instead of
    # re-seeding built-in demo materials.
    (RUNTIME_DIR / ".skip_demo_seed").write_text(
        "Data cleared by user; import materials manually.\n",
        encoding="utf-8",
    )
    print(f"已清理上传文件 {deleted_files} 个。")
    print(removed)
    print("训练数据、模型和实验评测结果未改动。")


if __name__ == "__main__":
    main()
