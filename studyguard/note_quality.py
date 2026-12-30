"""Teammate note-sentence validator: 知识点 / 问题 / 噪声.

This artifact is validation-specific and deliberately separate from the
auxiliary note model used by OCR knowledge extraction.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from .config import ARTIFACTS_DIR, DATA_DIR, RESULTS_DIR


LABELS = ("知识点", "问题", "噪声")
DATASET_PATH = DATA_DIR / "build_500" / "note_500.csv"
MODEL_PATH = ARTIFACTS_DIR / "validation_note_quality.joblib"
METRICS_PATH = RESULTS_DIR / "validation_note_quality_metrics.json"


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(1, 3),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    C=1.0,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def train_model(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict:
    frame = pd.read_csv(dataset_path)
    train = frame[frame["split"] == "train"]
    if train.empty:
        raise ValueError("队友校验语感训练集为空。")
    model = _pipeline().fit(train["text"], train["label"])
    metrics: dict = {
        "source": "teammate-build-500",
        "samples": int(len(frame)),
        "labels": list(LABELS),
        "label_distribution": frame["label"]
        .value_counts()
        .to_dict(),
    }
    for name in ("dev", "test"):
        part = frame[frame["split"] == name]
        if part.empty:
            continue
        report = classification_report(
            part["label"],
            model.predict(part["text"]),
            labels=list(LABELS),
            output_dict=True,
            zero_division=0,
        )
        metrics[name] = {
            "n": int(len(part)),
            "accuracy": round(
                float(report["accuracy"]), 4
            ),
            "macro_f1": round(
                float(report["macro avg"]["f1-score"]), 4
            ),
            "per_label": {
                label: {
                    "precision": round(
                        float(report[label]["precision"]), 4
                    ),
                    "recall": round(
                        float(report[label]["recall"]), 4
                    ),
                    "f1": round(
                        float(report[label]["f1-score"]), 4
                    ),
                    "support": int(report[label]["support"]),
                }
                for label in LABELS
                if label in report
            },
        }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics


@lru_cache(maxsize=1)
def load_model(path: Path = MODEL_PATH):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


def classify(sentence: str) -> tuple[str, float] | None:
    model = load_model()
    if model is None or not str(sentence or "").strip():
        return None
    try:
        probabilities = model.predict_proba(
            [str(sentence)]
        )[0]
        labels = list(model.classes_)
        index = int(probabilities.argmax())
        return str(labels[index]), float(probabilities[index])
    except Exception:
        return None
