"""公开语料训练的「三分类」语义判定器（entailment / neutral / contradiction）。

用途与现有 pair_clf 不同：
- pair_clf 只有两个答案（一致 / 不一致），遇到「笔记讲的课件根本没提」也会往最近的一句强行对齐，
  于是把「无关」误判成「写错」。
- 本模块在 CMNLI（39 万对）+ OCNLI（5 万对）上训练，第三类 neutral 正好就是「课件没讲到这件事」，
  因此可以给前端一个「未涉及，不算错」的出口。

标签约定（与 CLUE / MNLI 一致）：0=entailment(一致) 1=neutral(未涉及) 2=contradiction(不一致)。

产物：artifacts/nli_judge.joblib（模型 + 阈值 + 版本 + 指标）。
"""

from __future__ import annotations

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

FEATURE_VERSION = "nli-3class-v1"
MODEL_PATH = ARTIFACTS_DIR / "nli_judge.joblib"

# 标签顺序必须与训练数据的 ClassLabel 一致：
# CLUE 的 cmnli / ocnli parquet 里 names = ["neutral", "entailment", "contradiction"]（已核对元数据），
# 即 0=未涉及 1=一致 2=不一致。不要按 MNLI 的习惯写成 0=entailment。
LABELS = ("未涉及", "一致", "不一致")
CODE_NEUTRAL = 0
CODE_ENTAILMENT = 1
CODE_CONTRADICTION = 2

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
NEGATION_RE = re.compile(r"不|没|无|未|非|否|未|勿|别|莫|毫无|从未|并非")
DIRECTION_A = ("增加", "上升", "提高", "提升", "增大", "升高", "更快", "变快", "提前", "优于", "大于")
DIRECTION_B = ("减少", "下降", "降低", "减小", "变慢", "滞后", "劣于", "小于")
RANGE_NARROW = ("只", "仅", "只需", "只要", "单独")
RANGE_WIDE = ("所有", "都", "任何", "全部", "一律")


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _numbers(text: str) -> set[str]:
    return set(NUMBER_RE.findall(text))


def _direction_score(text: str) -> tuple[int, int]:
    up = sum(text.count(word) for word in DIRECTION_A)
    down = sum(text.count(word) for word in DIRECTION_B)
    return up, down


def pair_features(left: str, right: str) -> list[float]:
    """与课程内容无关的通用差异线索，作为 tfidf 之外的补充。"""
    a = _norm(left)
    b = _norm(right)
    ratio = len(b) / max(len(a), 1)
    na, nb = _numbers(a), _numbers(b)
    neg_a = len(NEGATION_RE.findall(a))
    neg_b = len(NEGATION_RE.findall(b))
    up_a, down_a = _direction_score(a)
    up_b, down_b = _direction_score(b)
    narrow_a = sum(a.count(word) for word in RANGE_NARROW)
    wide_a = sum(a.count(word) for word in RANGE_WIDE)
    narrow_b = sum(b.count(word) for word in RANGE_NARROW)
    wide_b = sum(b.count(word) for word in RANGE_WIDE)
    return [
        1.0 if na == nb else 0.0,
        len(na ^ nb) / max(len(na | nb), 1),
        abs(neg_a - neg_b),
        1 if (up_a - down_a) * (up_b - down_b) < 0 else 0,
        1 if (narrow_a + wide_b) > 0 and (wide_a + narrow_b) > 0 else 0,
        ratio,
        abs(1.0 - ratio),
        min(len(b) / 120.0, 1.0),
    ]


class NliPairFeatures:
    """两句话各自 tfidf 后拼接：原文向量 + 差值向量，让线性模型看到「哪部分不一样」。"""

    def __init__(self, max_features: int = 30000, ngram_max: int = 3, min_df: int = 2):
        self.max_features = max_features
        self.ngram_max = ngram_max
        self.min_df = min_df

    def fit(self, X: Iterable[tuple[str, str]], y=None):
        pairs = list(X)
        self.vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, self.ngram_max),
            max_features=self.max_features,
            min_df=self.min_df,
            sublinear_tf=True,
        )
        corpus = [_norm(a) for a, _ in pairs] + [_norm(b) for _, b in pairs]
        self.vectorizer_.fit(corpus)
        return self

    def transform(self, X: Iterable[tuple[str, str]]):
        pairs = list(X)
        left = [_norm(a) for a, _ in pairs]
        right = [_norm(b) for _, b in pairs]
        va = self.vectorizer_.transform(left)
        vb = self.vectorizer_.transform(right)
        diff = abs(va - vb)
        general = np.asarray([pair_features(a, b) for a, b in pairs], dtype=float)
        return sparse.hstack([va, vb, diff, sparse.csr_matrix(general)], format="csr")


def build_pipeline(max_features: int = 30000, min_df: int = 2) -> Pipeline:
    return Pipeline(
        [
            ("features", NliPairFeatures(max_features=max_features, min_df=min_df)),
            (
                "clf",
                # sklearn 1.10 的 liblinear 已不支持多类，这里用 lbfgs（multinomial）
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


class NliJudge:
    """推理侧：给出「一致 / 未涉及 / 不一致」三分类结果。"""

    def __init__(self, path: Path = MODEL_PATH):
        self.path = Path(path)
        self.bundle: dict[str, Any] | None = None
        self.reload()

    def reload(self) -> None:
        self.bundle = joblib.load(self.path) if self.path.exists() else None

    @property
    def ready(self) -> bool:
        return self.bundle is not None

    @property
    def metrics(self) -> dict[str, Any]:
        return (self.bundle or {}).get("metrics", {})

    def predict(self, left: str, right: str) -> dict[str, Any]:
        if not self.bundle:
            return {
                "available": False,
                "label": "",
                "code": -1,
                "confidence": 0.0,
                "probabilities": {},
            }
        model = self.bundle["model"]
        pair = [(left, right)]
        probs = model.predict_proba(pair)[0]
        code = int(np.argmax(probs))
        return {
            "available": True,
            "label": LABELS[code],
            "code": code,
            "confidence": round(float(probs[code]), 4),
            "probabilities": {LABELS[i]: round(float(p), 4) for i, p in enumerate(probs)},
            "feature_version": self.bundle.get("feature_version", FEATURE_VERSION),
        }


def judge_available() -> bool:
    return MODEL_PATH.exists()


def get_judge() -> NliJudge:
    return NliJudge()


def save_bundle(model: Pipeline, metrics: dict[str, Any], path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "labels": list(LABELS),
            "feature_version": FEATURE_VERSION,
            "metrics": metrics,
        },
        path,
    )
    return path
