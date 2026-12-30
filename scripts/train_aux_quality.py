from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard.auxiliary_quality import train_auxiliary_models
from studyguard.wordvec import MODEL_PATH, train as train_wordvec


def main() -> None:
    quality = train_auxiliary_models()
    print("标题与笔记质量辅助模型训练完成。")
    print(json.dumps(quality, ensure_ascii=False, indent=2))

    try:
        vector = train_wordvec()
    except Exception as exc:
        # Word2Vec remains optional; BGE is still the primary model.
        vector = {
            "status": "skipped",
            "reason": str(exc),
        }
        print(vector["reason"])
    else:
        print(f"领域词向量已保存到 {MODEL_PATH}")
        print(json.dumps(vector, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
