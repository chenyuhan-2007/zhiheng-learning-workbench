"""训练“差异段判别器”：输入只取两句里最长的那一处不同（左右各带一点上下文），
判断这处替换是不是把意思改错了。

和整句模型的分工：
- 整句模型看“整体像不像”，长句只改一处时会被共有的那一大段稀释；
- 这个模型只看“不同的那一小段”，信号不被稀释，能判“偏南/偏北、越陡/越缓、越大/越小”。
训练数据同样来自通用语料（含对立替换负样本），不绑定任何课程。

产物：artifacts/diff_clf.joblib，指标：results/diff_clf_metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from studyguard.diff_align import diff_window  # noqa: E402
from studyguard.pair_model import build_pipeline  # noqa: E402

PAIR = ROOT / "data" / "build_500" / "pair_500.csv"
OTHERS = [
    ROOT / "data" / "build_pair" / "pair_extra.csv",
    ROOT / "data" / "build_pair" / "hard_cases_v2.csv",
    ROOT / "data" / "build_pair" / "hard_cases_v4.csv",
    ROOT / "data" / "build_pair" / "hard_cases_v5.csv",
]
OUT_MODEL = ROOT / "artifacts" / "diff_clf.joblib"
OUT_METRICS = ROOT / "results" / "diff_clf_metrics.json"
CONTEXT = 6
DIFF_MODEL_PATH = OUT_MODEL
DIFF_THRESHOLD = 0.60

frame = pd.read_csv(PAIR)
for path in OTHERS:
    if path.exists():
        frame = pd.concat([frame, pd.read_csv(path)], ignore_index=True)


def diff_window_of(textbook: str, note: str) -> tuple[str, str] | None:
    """取最长差异段（与推理端共用一个实现）。"""
    return diff_window(textbook, note, CONTEXT)


pairs, labels, groups = [], [], []
skipped = 0
for row in frame.itertuples():
    window = diff_window_of(str(row.textbook), str(row.note))
    if window is None:
        skipped += 1
        continue
    pairs.append(window)
    labels.append(int(row.label))
    groups.append(str(row.group_id))
print("样本：", len(pairs), "正例", sum(labels), "跳过（无差异）", skipped)

folds = []
for train_idx, valid_idx in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
    pairs, labels, groups
):
    model = build_pipeline().fit([pairs[i] for i in train_idx], [labels[i] for i in train_idx])
    pred = model.predict([pairs[i] for i in valid_idx])
    folds.append(f1_score([labels[i] for i in valid_idx], pred, average="macro", zero_division=0))
print(f"分组 5 折 macro-F1：{np.mean(folds):.4f} ± {np.std(folds):.4f}")

split = frame["split"].astype(str).tolist()
train_pairs = [p for p, s in zip(pairs, split) if s == "train"]
train_labels = [l for l, s in zip(labels, split) if s == "train"]
test_pairs = [p for p, s in zip(pairs, split) if s == "test"]
test_labels = [l for l, s in zip(labels, split) if s == "test"]

model = build_pipeline().fit(train_pairs, train_labels)
probs = model.predict_proba(test_pairs)[:, 1]
best = None
for threshold in (0.4, 0.5, 0.55, 0.6, 0.65, 0.7):
    pred = [1 if p >= threshold else 0 for p in probs]
    score = f1_score(test_labels, pred, zero_division=0)
    if best is None or score > best[1]:
        best = (threshold, score)
print("留出 test 最佳阈值：", best)

import joblib  # noqa: E402

joblib.dump(
    {"model": model, "threshold": DIFF_THRESHOLD, "context": CONTEXT, "cv_f1": float(np.mean(folds))},
    DIFF_MODEL_PATH,
)
OUT_METRICS.write_text(
    json.dumps(
        {"samples": len(pairs), "cv_macro_f1": float(np.mean(folds)), "best_test": best, "threshold": DIFF_THRESHOLD},
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
print("已保存：", DIFF_MODEL_PATH)
