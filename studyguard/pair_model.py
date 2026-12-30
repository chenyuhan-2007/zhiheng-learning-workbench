"""通用的“两句是不是一个意思”判别模型。

和逐份数据调规则不同，这里的输入只有两句话，特征全部是通用语言/数值线索：
字面相似、自训练词向量余弦、数字与单位差异、否定数量、比较符号、条件词、
通用反义概念对。训练一次、任意课件与笔记都能用，规则只负责事后给差异定位。

产物：artifacts/pair_clf.joblib（模型 + 阈值 + 特征版本 + 训练指标）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import ARTIFACTS_DIR
from .diff_align import diff_vector
from .semantic import (
    NUMBER_RE,
    OPPOSITE_PAIRS,
    _canonicalize,
    _extract_negations,
    _extract_numbers,
    char_ngrams,
    ngram_jaccard,
)

FEATURE_VERSION = "pair-general-v3"
MODEL_PATH = ARTIFACTS_DIR / "pair_clf.joblib"
THRESHOLD = 0.55


def _value_tokens(text: str) -> set[str]:
    """真正的“数值”token；排除嵌在英文缩写里的数字（K8s、IPv4、UTF-8 不是数量）。"""
    values: set[str] = set()
    for match in NUMBER_RE.finditer(text):
        before = text[match.start() - 1] if match.start() > 0 else ""
        after = text[match.end()] if match.end() < len(text) else ""
        if before.isascii() and before.isalpha():
            continue
        if after.isascii() and after.isalpha():
            continue
        values.add(match.group())
    return values

UNIT_RE = re.compile(r"[%‰]|(?<=\d)\s?(?:TB|GB|MB|KB|TB|M|G|K|毫秒|ms|秒|分钟|小时|元|个|条|次|台|核)", re.I)
CONDITION_RE = re.compile(r"(?:如果|若|只要|只有|除非|当|在.{0,8}时|前提|否则|不然)")
COMPARATOR_RE = re.compile(r"≥|≤|≠|>|<|大于|小于|等于|不超过|不低于|至少|最多")
STOP_CHARS = set("的了是在和与或为以及而且但并，。；：、（）()【】[]")


def _sentence_vectors() -> Any:
    try:
        from .wordvec import available, get_word_vector_space

        if available():
            return get_word_vector_space()
    except Exception:
        return None
    return None


def _cosine(left: str, right: str, space: Any) -> float:
    if space is None:
        return 0.0
    try:
        return float(space.similarity(left, right))
    except Exception:
        return 0.0


def _token_overlap(left: str, right: str) -> float:
    """ASCII 术语与数字这类“实体”的重合率，同义改写时依然稳。"""
    def tokens(text: str) -> set[str]:
        found = set(re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,20}", text))
        found |= set(re.findall(r"\d+(?:\.\d+)?", text))
        return {token.lower() for token in found}

    a, b = tokens(left), tokens(right)
    if not a and not b:
        return 0.0
    return len(a & b) / max(len(a | b), 1)


def general_features(left: str, right: str, space: Any = None) -> list[float]:
    """两句话的通用差异特征，与具体课程内容无关。"""
    a = re.sub(r"\s+", "", left or "")
    b = re.sub(r"\s+", "", right or "")
    ratio = len(b) / max(len(a), 1)
    numbers_a = _value_tokens(a)
    numbers_b = _value_tokens(b)
    numeric_sym = len(numbers_a ^ numbers_b) / max(len(numbers_a | numbers_b), 1)
    units_a = set(UNIT_RE.findall(a))
    units_b = set(UNIT_RE.findall(b))
    neg_a = len(_extract_negations(a))
    neg_b = len(_extract_negations(b))
    cond_a = len(CONDITION_RE.findall(a))
    cond_b = len(CONDITION_RE.findall(b))
    cmp_a = len(COMPARATOR_RE.findall(a))
    cmp_b = len(COMPARATOR_RE.findall(b))
    opposite_hits = 0
    for first, second in OPPOSITE_PAIRS:
        if (first in a and second in b and second not in a and first not in b) or (
            second in a and first in b and first not in a and second not in b
        ):
            opposite_hits += 1
    cjk_a = len(re.findall(r"[\u4e00-\u9fff]", a))
    cjk_b = len(re.findall(r"[\u4e00-\u9fff]", b))
    return [
        ngram_jaccard(a, b, 2),
        _cosine(a, b, space),
        _token_overlap(a, b),
        1.0 if numbers_a == numbers_b else 0.0,
        numeric_sym,
        abs(neg_a - neg_b),
        abs(cmp_a - cmp_b),
        abs(cond_a - cond_b),
        len(units_a ^ units_b),
        opposite_hits,
        ratio,
        abs(1.0 - ratio),
        min(abs(cjk_a - cjk_b) / 100.0, 1.0),
        min(len(a) / 200.0, 1.0),
    ] + diff_vector(a, b, space)


class PairFeatures:
    """字符 n-gram + 通用差异特征。数字特征本身已归一，不再做标准化。"""

    def __init__(self, max_features: int = 20000, ngram_max: int = 4):
        self.max_features = max_features
        self.ngram_max = ngram_max

    def _texts(self, pairs: Iterable[tuple[str, str]]) -> list[str]:
        return [f"课件：{a} [SEP] 笔记：{b}" for a, b in pairs]

    def fit(self, X: Iterable[tuple[str, str]], y=None):
        pairs = list(X)
        self.vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, self.ngram_max),
            max_features=self.max_features,
            min_df=1,
            sublinear_tf=True,
        )
        self.vectorizer_.fit(self._texts(pairs))
        self.space_ = _sentence_vectors()
        return self

    def transform(self, X: Iterable[tuple[str, str]]):
        pairs = list(X)
        tfidf = self.vectorizer_.transform(self._texts(pairs))
        general = np.asarray(
            [general_features(a, b, self.space_) for a, b in pairs], dtype=float
        )
        return sparse.hstack([tfidf, sparse.csr_matrix(general)], format="csr")


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("features", PairFeatures()),
            (
                "clf",
                LogisticRegression(
                    C=2.0,
                    max_iter=2000,
                    class_weight="balanced",
                    solver="liblinear",
                ),
            ),
        ]
    )


class PairClassifier:
    """推理侧：加载训练好的通用模型，给出一致 / 不一致的概率。"""

    def __init__(self, path: Path = MODEL_PATH):
        self.path = Path(path)
        self.bundle: dict[str, Any] | None = None
        self.reload()

    def reload(self) -> None:
        self.bundle = joblib.load(self.path) if self.path.exists() else None
        if self.bundle:
            model = self.bundle.get("model")
            for _, estimator in getattr(model, "steps", []):
                # Models trained with scikit-learn 1.10 no longer persist this
                # attribute, while 1.6 expects it during predict_proba().
                if (
                    estimator is not None
                    and not hasattr(estimator, "multi_class")
                ):
                    try:
                        estimator.multi_class = "ovr"
                    except Exception:
                        pass

    @property
    def ready(self) -> bool:
        return self.bundle is not None

    @property
    def metrics(self) -> dict[str, Any]:
        return (self.bundle or {}).get("metrics", {})

    def predict(self, left: str, right: str) -> dict[str, Any]:
        if not self.bundle:
            return {"label": 0, "confidence": 0.0, "probability_inconsistent": 0.0, "available": False}
        model = self.bundle["model"]
        pair = [(left, right)]
        probability = float(model.predict_proba(pair)[0][1])
        threshold = float(self.bundle.get("threshold", THRESHOLD))
        label = int(probability >= threshold)
        confidence = probability if label else 1.0 - probability
        return {
            "label": label,
            "confidence": round(confidence, 4),
            "probability_inconsistent": round(probability, 4),
            "available": True,
            "feature_version": self.bundle.get("feature_version", FEATURE_VERSION),
        }


def save_bundle(model: Pipeline, metrics: dict[str, Any], path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "threshold": THRESHOLD,
            "feature_version": FEATURE_VERSION,
            "metrics": metrics,
        },
        path,
    )
    return path


def dump_metrics(metrics: dict[str, Any], path: Path | None = None) -> Path:
    target = path or (ARTIFACTS_DIR.parent / "results" / "pair_model_metrics.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


