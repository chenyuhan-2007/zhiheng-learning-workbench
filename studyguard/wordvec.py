"""Optional domain Word2Vec helper ported from the auxiliary project.

It is deliberately optional and secondary to BGE. When local ``jieba`` and
``gensim`` are installed, it supplies an offline similarity fallback and
candidate-alignment evidence. BGE remains the primary clustering and retrieval
model whenever it is available.
"""
from __future__ import annotations

import csv
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import ARTIFACTS_DIR, DATA_DIR


MODEL_PATH = ARTIFACTS_DIR / "wordvec.model"
IDF_PATH = ARTIFACTS_DIR / "wordvec_idf.json"


def _tokens(text: str) -> list[str]:
    """Use jieba when available, otherwise Chinese bigrams/ASCII words."""
    value = str(text or "").strip()
    if not value:
        return []
    try:
        import jieba

        tokens = [
            token.strip()
            for token in jieba.lcut_for_search(value)
            if token.strip() and not re.fullmatch(r"[\W_]+", token)
        ]
        if tokens:
            return tokens
    except ImportError:
        pass
    tokens: list[str] = []
    tokens.extend(
        token.lower()
        for token in re.findall(r"[A-Za-z0-9_.+-]+", value)
    )
    for chunk in re.findall(r"[\u4e00-\u9fff]+", value):
        if len(chunk) == 1:
            tokens.append(chunk)
        else:
            tokens.extend(
                chunk[index : index + 2]
                for index in range(len(chunk) - 1)
            )
    return tokens


def corpus_lines(extra_texts: Iterable[str] = ()) -> list[str]:
    lines: list[str] = []
    for path in sorted(DATA_DIR.glob("*.csv")):
        try:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                columns = set(reader.fieldnames or [])
                if not ({"textbook", "note"} & columns):
                    continue
                for row in reader:
                    for key in ("textbook", "note"):
                        value = str(row.get(key) or "").strip()
                        if value:
                            lines.append(value)
        except OSError:
            continue
    for path in sorted((DATA_DIR / "materials").glob("*.txt")):
        try:
            content = path.read_text(
                encoding="utf-8", errors="ignore"
            )
        except OSError:
            continue
        lines.extend(
            line.strip()
            for line in re.split(r"[\n。！？]+", content)
            if line.strip()
        )
    lines.extend(
        str(text).strip()
        for text in extra_texts
        if str(text).strip()
    )
    return lines


def _idf(sentences: list[list[str]]) -> dict[str, float]:
    document_frequency: dict[str, int] = {}
    for tokens in sentences:
        for token in set(tokens):
            document_frequency[token] = (
                document_frequency.get(token, 0) + 1
            )
    total = max(len(sentences), 1)
    return {
        token: math.log((total + 1) / (count + 1)) + 1.0
        for token, count in document_frequency.items()
    }


def train(
    extra_texts: Iterable[str] = (),
    *,
    vector_size: int = 96,
    epochs: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    try:
        from gensim.models import Word2Vec
    except ImportError as exc:
        raise RuntimeError(
            "未安装可选词向量组件，请执行：pip install gensim jieba"
        ) from exc
    lines = corpus_lines(extra_texts)
    tokenised = [
        tokens
        for tokens in (_tokens(line) for line in lines)
        if len(tokens) >= 2
    ]
    if len(tokenised) < 10:
        raise ValueError("本地语料不足，无法训练领域词向量。")
    model = Word2Vec(
        sentences=tokenised,
        vector_size=vector_size,
        window=5,
        min_count=1,
        sg=1,
        negative=8,
        epochs=epochs,
        seed=seed,
        workers=1,
    )
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    IDF_PATH.write_text(
        json.dumps(_idf(tokenised), ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "sentences": len(tokenised),
        "vocab": len(model.wv),
        "vector_size": vector_size,
        "epochs": epochs,
        "window": 5,
        "sg": 1,
        "train_units": sum(len(tokens) for tokens in tokenised),
    }


class WordVectorSpace:
    def __init__(self) -> None:
        self.model = None
        self.idf: dict[str, float] = {}
        self.default_idf = 1.0

    @property
    def ready(self) -> bool:
        return self.model is not None

    def load(self) -> "WordVectorSpace":
        if not MODEL_PATH.exists():
            return self
        try:
            from gensim.models import Word2Vec

            self.model = Word2Vec.load(str(MODEL_PATH))
        except Exception:
            self.model = None
            return self
        if IDF_PATH.exists():
            try:
                self.idf = json.loads(
                    IDF_PATH.read_text(encoding="utf-8")
                )
                values = sorted(self.idf.values())
                self.default_idf = (
                    values[len(values) // 2] if values else 1.0
                )
            except Exception:
                self.idf = {}
        return self

    def embed(self, text: str) -> np.ndarray:
        if not self.ready:
            return np.zeros(1, dtype=float)
        vectors: list[np.ndarray] = []
        weights: list[float] = []
        for token in _tokens(text):
            try:
                vector = self.model.wv[token]
            except KeyError:
                continue
            vectors.append(vector)
            weights.append(self.idf.get(token, self.default_idf))
        if not vectors:
            return np.zeros(
                self.model.wv.vector_size, dtype=float
            )
        matrix = np.vstack(vectors)
        weight = np.asarray(weights, dtype=float)
        value = (
            matrix * weight[:, None]
        ).sum(axis=0) / max(float(weight.sum()), 1e-9)
        norm = float(np.linalg.norm(value))
        return value / norm if norm else value

    def similarity(self, one: str, other: str) -> float:
        if not self.ready:
            return 0.0
        left, right = self.embed(one), self.embed(other)
        if not left.any() or not right.any():
            return 0.0
        return float(np.clip(left @ right, -1.0, 1.0))


@lru_cache(maxsize=1)
def get_word_vector_space() -> WordVectorSpace:
    return WordVectorSpace().load()


def available() -> bool:
    return MODEL_PATH.exists()
