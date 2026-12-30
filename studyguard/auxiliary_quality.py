"""Conservative auxiliary filters for knowledge-tree generation.

The two small linear models here are *not* the primary semantic model. They
help the rule extractor and BGE clustering discard obvious page furniture,
OCR fragments and truncated headings. Both models are trained from local
materials with weak labels; callers therefore use high-confidence veto
thresholds and retain uncertain lines for review.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ARTIFACTS_DIR, DATA_DIR, MATERIALS_DIR, RESULTS_DIR


TITLE_MODEL_PATH = ARTIFACTS_DIR / "title_quality.joblib"
TITLE_METRICS_PATH = RESULTS_DIR / "title_quality_metrics.json"
NOTE_MODEL_PATH = ARTIFACTS_DIR / "note_quality.joblib"
NOTE_METRICS_PATH = RESULTS_DIR / "note_quality_metrics.json"

TITLE_LABELS = ("标题", "碎片")
NOTE_LABELS = ("知识点", "问题", "噪声")
TITLE_VETO_THRESHOLD = 0.80
NOTE_VETO_THRESHOLD = 0.90

TAILS = tuple("的正在了是就都也才将使让这那它其把")
CONTINUATION = (
    "而",
    "即",
    "也",
    "并且",
    "以及",
    "从而",
    "使得",
    "所以",
    "因此",
    "其中",
)
NOISE_LITERALS = (
    "目录",
    "答案：略",
    "（此处省略）",
    "康奈尔笔记",
    "线索栏",
    "笔记栏",
    "续上页",
    "见下页",
    "……",
)


def _core(text: str) -> str:
    return re.sub(r"[\W_]+", "", str(text or ""))


class StructuralFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for raw in X:
            text = str(raw or "").strip()
            core = _core(text)
            cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
            ascii_chars = len(re.findall(r"[A-Za-z]", text))
            digits = len(re.findall(r"\d", text))
            rows.append(
                [
                    len(core),
                    cjk,
                    ascii_chars,
                    digits,
                    ascii_chars / max(len(text), 1),
                    cjk / max(len(text), 1),
                    float(text.endswith(("？", "?"))),
                    float(text.endswith(TAILS)),
                    float(bool(re.match(r"^\d+\s*[.、．]", text))),
                    float("：" in text or ":" in text),
                    float(bool(re.search(r"[，,。；;！!]", text))),
                    float(text.startswith(CONTINUATION)),
                    len(re.findall(r"[，,、]", text)),
                    float(bool(re.fullmatch(r"[\d\W_]+", text))),
                ]
            )
        return np.asarray(rows, dtype=float)


def _features() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(1, 4),
                    min_df=1,
                    sublinear_tf=True,
                    max_features=18000,
                ),
            ),
            (
                "struct",
                Pipeline(
                    [
                        ("extract", StructuralFeatures()),
                        ("scale", StandardScaler()),
                    ]
                ),
            ),
        ]
    )


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            ("features", _features()),
            (
                "classifier",
                LogisticRegression(
                    C=2.0,
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def _material_sentences() -> list[tuple[str, ...]]:
    from . import db
    from .knowledge import split_sentences

    rows: list[tuple[str, str]] = []
    seen: set[str] = set()

    def push(text: str, source: str) -> None:
        value = re.sub(r"\s+", " ", str(text or "")).strip()
        if not value or value in seen:
            return
        seen.add(value)
        rows.append((value, source))

    for path in sorted(MATERIALS_DIR.glob("*.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for sentence in split_sentences(text):
            push(sentence, f"material:{path.stem}")

    try:
        materials = db.list_materials()
    except Exception:
        materials = []
    for material in materials:
        content = str(material.get("content") or "")
        source = (
            f"db:{material.get('id')}:"
            f"{material.get('title') or '资料'}"
        )
        for sentence in split_sentences(content):
            push(sentence, source)

        # Low-confidence OCR rows are useful hard negatives for the note
        # quality filter. They are kept as weak "噪声" examples only when very
        # short; longer lines may still contain valid handwritten knowledge.
        raw_meta = material.get("ocr_meta")
        if isinstance(raw_meta, str):
            try:
                raw_meta = json.loads(raw_meta or "[]")
            except json.JSONDecodeError:
                raw_meta = []
        stack = list(raw_meta) if isinstance(raw_meta, list) else []
        while stack:
            item = stack.pop()
            if not isinstance(item, dict):
                continue
            blocks = item.get("blocks")
            if isinstance(blocks, list):
                stack.extend(blocks)
                continue
            lines = item.get("lines")
            if isinstance(lines, list):
                stack.extend(lines)
                continue
            text = str(item.get("text") or "").strip()
            confidence = float(item.get("confidence") or 0.0)
            if text and (
                len(_core(text)) <= 4
                or (
                    confidence < 0.78
                    and len(_core(text)) <= 8
                )
            ):
                rows.append(
                    (
                        text,
                        f"ocr-low:{material.get('id')}",
                        "噪声",
                    )
                )
    return rows


def _is_noise(text: str, size: int | None = None) -> bool:
    size = _core_size(text) if size is None else int(size)
    if size <= 4:
        return True
    if re.fullmatch(r"[\d\W_]+", text):
        return True
    if re.fullmatch(
        r"(?:第\s*\d+\s*页|P\.?\s*\d+|\d+\s*/\s*\d+|"
        r"[-—]{2,}\s*\d+\s*[-—]{2,})",
        text,
        flags=re.IGNORECASE,
    ):
        return True
    if text in NOISE_LITERALS:
        return True
    if re.match(
        r"^(?:日期|时间|课程|课题|姓名|班级)\s*[：:]", text
    ):
        return True
    return text.endswith(TAILS) and len(_core(text)) <= 14


def _title_rows(
    material_rows: list[tuple[str, ...]],
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    def push(text: str, label: str, group: str) -> None:
        value = str(text or "").strip("·•-– ")
        if not value or value in seen:
            return
        seen.add(value)
        rows.append({"text": value, "label": label, "group": group})

    for item in material_rows:
        text, source = item[0], item[1]
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ] or [text]
        for index, line in enumerate(lines):
            numbered = re.match(
                r"^\d+\s*[.、．）)]\s*(.+)$", line
            ) or re.match(r"^[一二三四五六七八九十]+[、.]\s*(.+)$", line)
            candidate = numbered.group(1).strip() if numbered else line
            core = _core(candidate)
            if not (3 <= len(core) <= 18):
                continue
            if re.search(r"[，,。；;！!]", candidate):
                continue
            following = lines[index + 1] if index + 1 < len(lines) else ""
            evidence = bool(numbered) or (
                len(core) <= 14
                and len(_core(following)) >= len(core) + 3
            )
            if evidence and not candidate.endswith(TAILS):
                push(candidate, "标题", source)

            # Truncated sentence prefixes, tails and continuation rows are the
            # realistic hard negatives that textual rules often miss.
            if len(core) >= 12:
                for match in list(
                    re.finditer(r"[，,；;：:]", candidate)
                )[:2]:
                    fragment = candidate[: match.start()].strip()
                    if 2 <= len(_core(fragment)) <= 12:
                        push(fragment, "碎片", source)
                tail = candidate[-12:].strip()
                if 4 <= len(_core(tail)) <= 12:
                    push(tail, "碎片", source)
                for cut in (0, 2, 4):
                    fragment = candidate[cut : cut + 10].strip()
                    if (
                        3 <= len(_core(fragment)) <= 12
                        and fragment.startswith(CONTINUATION)
                    ):
                        push(fragment, "碎片", source)

    # Always include a small set of layout-truncated fragments. These are
    # structural negatives that are uncommon in clean semantic-pair text but
    # frequently appear after OCR and slide extraction.
    for sample in (
        "够大",
        "你就站",
        "构培养",
        "而原因在于",
        "所以系统",
        "并且能够自动",
        "由哪些",
        "主要负责",
        "化的技术",
    ):
        push(sample, "碎片", "synthetic:fragment-layout")
    for sample in (
        "云计算服务模式",
        "虚拟化技术",
        "知识清单",
        "容器编排平台",
        "分布式文件系统",
        "数据采集与预处理",
    ):
        push(sample, "标题", "synthetic:title-valid")
    return pd.DataFrame(rows)


def _note_rows(
    material_rows: list[tuple[str, ...]],
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    def push(text: str, label: str, group: str) -> None:
        value = re.sub(r"\s+", " ", str(text or "")).strip()
        if not value or value in seen:
            return
        seen.add(value)
        rows.append(
            {"text": value, "label": label, "group": group}
        )

    for item in material_rows:
        text, source = item[0], item[1]
        forced = item[2] if len(item) > 2 else ""
        core = _core_size(text)
        if forced == "噪声" or _is_noise(text, core):
            push(text, "噪声", source)
        elif text.rstrip().endswith(("？", "?")):
            push(text, "问题", source)
        elif core >= 8:
            push(text, "知识点", source)
        elif core >= 4:
            push(text, "噪声", source)

    # Ensure all classes exist even when a fresh workspace contains only one
    # short PPT. These are clearly marked synthetic fallbacks, not real data.
    if not any(row["label"] == "问题" for row in rows):
        for sample in ("什么是云计算？", "虚拟化有哪些特点？"):
            push(sample, "问题", "synthetic:question")
    if not any(row["label"] == "噪声" for row in rows):
        for sample in ("第 12 页", "目录", "—— 3 ——", "答案：略"):
            push(sample, "噪声", "synthetic:noise")
    if not any(row["label"] == "知识点" for row in rows):
        for sample in (
            "云计算通过网络提供可伸缩的计算资源。",
            "虚拟化可以使多台虚拟机相互隔离。",
        ):
            push(sample, "知识点", "synthetic:knowledge")
    return pd.DataFrame(rows)


def _core_size(text: str) -> int:
    return len(_core(text))


def build_training_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    material_rows = _material_sentences()
    title_frame = _title_rows(material_rows)
    note_rows = _note_rows(material_rows)

    # Balance title data because fragments are much cheaper to generate than
    # trustworthy headings. Preserve source groups for later diagnostics.
    if not title_frame.empty:
        counts = title_frame["label"].value_counts()
        if len(counts) == 2:
            minority = int(counts.min())
            majority = str(counts.idxmax())
            limit = max(minority * 2, 40)
            if int(counts.max()) > limit:
                keep = title_frame[title_frame["label"] != majority]
                majority_frame = title_frame[
                    title_frame["label"] == majority
                ]
                protected = majority_frame[
                    majority_frame["group"].astype(str).str.startswith(
                        "synthetic:"
                    )
                ]
                remaining = majority_frame.drop(
                    index=protected.index
                )
                remaining_count = max(
                    limit - len(protected), 0
                )
                sampled = pd.concat(
                    [
                        protected,
                        remaining.sample(
                            n=min(remaining_count, len(remaining)),
                            random_state=42,
                        ),
                    ]
                )
                title_frame = (
                    pd.concat([keep, sampled])
                    .sample(frac=1, random_state=42)
                    .reset_index(drop=True)
                )
    return title_frame, note_rows


def _fit_and_metrics(
    frame: pd.DataFrame,
    labels: tuple[str, ...],
    model_path: Path,
    metrics_path: Path,
) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty:
        model_path.unlink(missing_ok=True)
        metrics = {
            "samples": 0,
            "status": "skipped-empty",
        }
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return metrics

    frame = frame[frame["label"].isin(labels)].copy()
    groups = sorted(set(frame["group"].astype(str)))
    # Group-based deterministic holdout avoids putting a sentence and its
    # synthetic truncations on opposite sides of the split.
    dev_groups = {
        group
        for index, group in enumerate(groups)
        if (
            len(groups) >= 5
            and index % 5 == 0
            and not str(group).startswith("synthetic:")
        )
    }
    dev = frame[frame["group"].isin(dev_groups)]
    train = frame[~frame["group"].isin(dev_groups)]
    if dev.empty or set(dev["label"]) != set(labels):
        # Small local datasets often cannot support a reliable group holdout.
        # Fit on all samples and expose that fact in metrics instead of
        # fabricating "validation" numbers.
        train = frame
        dev = frame.iloc[0:0]
    if train["label"].nunique() < 2:
        model_path.unlink(missing_ok=True)
        metrics = {
            "samples": int(len(frame)),
            "labels": frame["label"].value_counts().to_dict(),
            "status": "skipped-single-class",
        }
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return metrics

    model = _pipeline()
    model.fit(train["text"], train["label"])
    metrics: dict[str, Any] = {
        "samples": int(len(frame)),
        "label_distribution": frame["label"].value_counts().to_dict(),
        "status": "weak-supervision",
        "note": (
            "本地资料弱监督训练；指标仅用于稳定性检查，"
            "不代表人工真值准确率。"
        ),
    }
    if not dev.empty:
        predictions = model.predict(dev["text"])
        report = classification_report(
            dev["label"],
            predictions,
            labels=list(labels),
            output_dict=True,
            zero_division=0,
        )
        metrics["group_holdout"] = {
            "n": int(len(dev)),
            "accuracy": round(
                float(report["accuracy"]), 4
            ),
            "macro_f1": round(
                float(report["macro avg"]["f1-score"]), 4
            ),
        }

    joblib.dump(model, model_path)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics


def train_auxiliary_models() -> dict[str, Any]:
    title_frame, note_frame = build_training_frames()
    title_frame.to_csv(
        DATA_DIR / "title_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    note_frame.to_csv(
        DATA_DIR / "note_sentences.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return {
        "title": _fit_and_metrics(
            title_frame,
            TITLE_LABELS,
            TITLE_MODEL_PATH,
            TITLE_METRICS_PATH,
        ),
        "note": _fit_and_metrics(
            note_frame,
            NOTE_LABELS,
            NOTE_MODEL_PATH,
            NOTE_METRICS_PATH,
        ),
    }


@lru_cache(maxsize=2)
def _load(path_text: str):
    path = Path(path_text)
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


def _predict(
    text: str, path: Path
) -> tuple[str, float] | None:
    model = _load(str(path))
    if model is None or not str(text or "").strip():
        return None
    try:
        probabilities = model.predict_proba([str(text)])[0]
        labels = list(model.classes_)
        index = int(np.argmax(probabilities))
        return str(labels[index]), float(probabilities[index])
    except Exception:
        return None


def is_fragment_term(
    term: str,
    threshold: float = TITLE_VETO_THRESHOLD,
) -> bool:
    """Return True only for a high-confidence fragment veto."""
    text = str(term or "").strip()
    if (
        not text
        or text.endswith(("？", "?"))
        or re.match(r"^\d+\s*[.、．]", text)
    ):
        return False
    result = _predict(text, TITLE_MODEL_PATH)
    if result is None:
        return False
    label, confidence = result
    core_length = len(_core(text))
    # Two/three-character OCR halves such as "够大"/"构培养" are common and
    # the linear model is less confident on them. Longer terms require a much
    # higher veto threshold so valid headings such as "主要功能" survive.
    effective_threshold = min(threshold, 0.50) if core_length <= 3 else threshold
    return label == "碎片" and confidence >= effective_threshold


def is_noise_sentence(
    sentence: str,
    threshold: float = NOTE_VETO_THRESHOLD,
) -> bool:
    """Return True only for high-confidence page furniture/OCR noise."""
    text = str(sentence or "").strip()
    if not text:
        return True
    # Obvious page furniture is safe to remove even without a trained model.
    if _is_noise(text, _core_size(text)):
        return True
    result = _predict(text, NOTE_MODEL_PATH)
    if result is None:
        return False
    label, confidence = result
    return label == "噪声" and confidence >= threshold


def available_models() -> dict[str, bool]:
    return {
        "title": TITLE_MODEL_PATH.exists(),
        "note": NOTE_MODEL_PATH.exists(),
    }
