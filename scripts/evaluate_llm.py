from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard.config import RESULTS_DIR
from studyguard.dataset import write_pairs_csv
from studyguard.llm import LLMClient, LLMConfig
from studyguard.semantic import binary_metrics


def main() -> None:
    client = LLMClient(LLMConfig.from_env())
    if not client.configured:
        print(
            "未配置LLM_API_KEY。请先设置环境变量 LLM_API_KEY、LLM_MODEL 和可选的 LLM_API_BASE。"
        )
        return
    pairs_path = ROOT / "data" / "semantic_pairs.csv"
    if not pairs_path.exists():
        write_pairs_csv(pairs_path)
    frame = pd.read_csv(pairs_path)
    test = frame[frame["split"] == "test"].copy()
    predictions: list[int] = []
    reasons: list[str] = []
    for _, row in test.iterrows():
        result = client.judge_pair(str(row["textbook"]), str(row["note"]))
        predictions.append(int(result["label"]))
        reasons.append(str(result["reason"]))
        print(f"{row['group_id']} 预测={result['label']} 原因={result['reason']}")
    metrics = binary_metrics(test["label"].astype(int).tolist(), predictions)
    test["大模型预测"] = predictions
    test["大模型理由"] = reasons
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test.to_csv(
        RESULTS_DIR / "llm_predictions.csv", index=False, encoding="utf-8-sig"
    )
    (RESULTS_DIR / "llm_metrics.json").write_text(
        json.dumps(
            {
                "model": client.config.model,
                "api_base": client.config.api_base,
                "metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
