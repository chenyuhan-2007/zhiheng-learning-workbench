from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard.roberta_semantic import (
    DEFAULT_ROBERTA_MODEL,
    FULL_ROBERTA_MODEL,
    merge_roberta_metrics_into_unified,
    train_roberta,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="微调本地中文RoBERTa/BERT语义一致性分类模型"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_ROBERTA_MODEL,
        help=(
            f"开源模型名称，默认 {DEFAULT_ROBERTA_MODEL}；"
            f"完整模型可使用 {FULL_ROBERTA_MODEL}"
        ),
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    args = parser.parse_args()

    summary = train_roberta(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
    )
    merge_roberta_metrics_into_unified()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"训练失败：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc
