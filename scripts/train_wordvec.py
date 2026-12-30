"""训练本地词向量：把教材/笔记语料全部切开训练 Word2Vec。

用法：
    cd D:\DL1\知衡学习工作台
    .\.venv\Scripts\python.exe scripts\train_wordvec.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studyguard.config import RESULTS_DIR  # noqa: E402
from studyguard import wordvec  # noqa: E402


def collect_material_texts() -> list[str]:
    """把库里所有资料（教材示例、笔记、试卷）正文当作训练语料。"""
    texts: list[str] = []
    try:
        from studyguard import db

        for material in db.list_materials():
            content = (material.get("content") or "").strip()
            if content:
                texts.append(content)
    except Exception:
        pass
    return texts


def main() -> int:
    metrics = wordvec.train(extra_texts=collect_material_texts())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "wordvec_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
