"""训练通用配对判别模型（知衡工程版）：分组 5 折 + 留出 test + 分层指标。

数据是 data/build_500/pair_500.csv 加 data/build_pair/pair_extra.csv（增广集），
按 group_id 分组切分，避免同源近句跨集泄漏；模型输入只有两句话本身，
特征全部是通用线索（字面 n-gram、自训练词向量余弦、数字/单位/否定/比较/条件差异），
换任何课件与笔记都能直接用。

产物：artifacts/pair_clf.joblib，指标：results/pair_model_metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from studyguard.pair_model import (  # noqa: E402
    PairClassifier,
    build_pipeline,
    dump_metrics,
    save_bundle,
)
from studyguard.semantic import RuleBasedComparator, binary_metrics  # noqa: E402

PAIR = ROOT / "data" / "build_500" / "pair_500.csv"
EXTRA = ROOT / "data" / "build_pair" / "pair_extra.csv"
DOMAIN = ROOT / "data" / "build_pair" / "domain_extra.csv"
HARDC = ROOT / "data" / "build_pair" / "hard_cases_v2.csv"
CROSS = ROOT / "data" / "build_pair" / "hard_cases_v4.csv"
OPP = ROOT / "data" / "build_pair" / "hard_cases_v5.csv"

frame = pd.read_csv(PAIR)
for path in (EXTRA, DOMAIN, HARDC, CROSS, OPP):
    if not path.exists():
        continue
    extra = pd.read_csv(path)
    frame = pd.concat([frame, extra], ignore_index=True)
    print("增广集：", len(extra), "条（", path.name, "）")
print("数据：", len(frame), "条，正例", int((frame["label"] == 1).sum()))
print("差异类型分布：", frame["diff_type"].value_counts().to_dict())

x = [(row.textbook, row.note) for row in frame.itertuples()]
y = [int(value) for value in frame["label"]]
groups = frame["group_id"].astype(str).tolist()

fold_scores: list[float] = []
for train_idx, valid_idx in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(x, y, groups):
    model = build_pipeline().fit([x[i] for i in train_idx], [y[i] for i in train_idx])
    pred = [int(v) for v in model.predict([x[i] for i in valid_idx])]
    fold_scores.append(f1_score([y[i] for i in valid_idx], pred, average="macro", zero_division=0))
print(f"分组 5 折 macro-F1：{np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")

train = frame[frame["split"] == "train"]
test = frame[frame["split"] == "test"]
x_train = [(row.textbook, row.note) for row in train.itertuples()]
y_train = [int(value) for value in train["label"]]
x_test = [(row.textbook, row.note) for row in test.itertuples()]
y_test = [int(value) for value in test["label"]]

model = build_pipeline().fit(x_train, y_train)
pred = [int(value) for value in model.predict(x_test)]
probs = model.predict_proba(x_test)[:, 1]

metrics = binary_metrics(y_test, pred)
print(
    f"留出 test({len(test)})：准确率 {metrics['accuracy']:.4f} "
    f"精确率 {metrics['precision']:.4f} 召回 {metrics['recall']:.4f} F1 {metrics['f1']:.4f}"
)

by_type = {}
for diff_type, group in test.assign(prediction=pred).groupby("diff_type"):
    by_type[diff_type] = {
        "n": int(len(group)),
        "accuracy": round(float(accuracy_score(group["label"], group["prediction"])), 4),
    }
print("分层准确率：", json.dumps(by_type, ensure_ascii=False))

threshold_scan = {}
for threshold in (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
    scanned = [1 if p >= threshold else 0 for p in probs]
    threshold_scan[str(threshold)] = {
        "precision": round(float(precision_score(y_test, scanned, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, scanned, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, scanned, zero_division=0)), 4),
    }
print("阈值扫描：", json.dumps(threshold_scan, ensure_ascii=False))

rule = RuleBasedComparator()
strong = {
    "否定词变化",
    "比较符号变化",
    "数字或单位变化",
    "前提条件变化",
    "结论方向变化",
    "概念或关键词变化",
}
rule_strong = [1 if (set(rule.compare(a, b)["diff_types"]) & strong) else 0 for a, b in x_test]
fused_scan = {}
for threshold in (0.30, 0.35, 0.40, 0.50, 0.60):
    fused = [1 if (p >= threshold or flag) else 0 for p, flag in zip(probs, rule_strong)]
    fused_scan[str(threshold)] = {
        "precision": round(float(precision_score(y_test, fused, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, fused, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, fused, zero_division=0)), 4),
    }
print("融合（模型或规则强证据）：", json.dumps(fused_scan, ensure_ascii=False))

summary = {
    "dataset": {
        "total": int(len(frame)),
        "train": int(len(train)),
        "dev": int(len(frame[frame["split"] == "dev"])),
        "test": int(len(test)),
        "positive_rate": round(float(frame["label"].mean()), 4),
    },
    "cv_macro_f1": round(float(np.mean(fold_scores)), 4),
    "cv_std": round(float(np.std(fold_scores)), 4),
    "test": metrics,
    "fused": fused_scan,
    "by_diff_type": by_type,
    "threshold_scan": threshold_scan,
    "feature_version": "pair-general-v3",
    "features": [
        "bigram_jaccard",
        "wordvec_cosine",
        "entity_overlap",
        "numbers_equal",
        "numbers_symdiff",
        "negation_gap",
        "comparator_gap",
        "condition_gap",
        "unit_gap",
        "opposite_hits",
        "length_ratio",
        "length_gap",
        "cjk_gap",
        "length_norm",
        "diff_ratio",
        "block_count",
        "longest_diff",
        "diff_opposite_hits",
        "diff_sim",
        "op_flip",
        "short_diff",
        "diff_is_small",
        "char_ngram_tfidf",
    ],
}

saved = save_bundle(model, summary)
metrics_path = dump_metrics(summary)
print("模型已保存：", saved)
print("指标已保存：", metrics_path)
classifier = PairClassifier()
print("模型可用：", classifier.ready)
print(
    "样例：",
    classifier.predict("HTTP 工作在应用层，由下层 TCP 保证可靠性。", "HTTP 工作在网络层，由 TCP 保证。"),
)
