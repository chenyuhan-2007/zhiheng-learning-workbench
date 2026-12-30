"""词向量级“逐词对齐”：不只看整句余弦，还把笔记每个词在课件里找最像的词。

用途是给语义校验加两个可解释的量：
1. `similarity`：IDF 加权句向量余弦，两句“整体像不像”；
2. `aligned_score`：笔记的每个内容词，在课件里最相似的词的平均相似度（逐词对齐）；
3. `worst_pairs`：对齐最差的几对词，直接告诉用户“哪里对不上”。

全部基于本地自训词向量（`chain/wordvec.py`），不引入外部模型。
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import ARTIFACTS_DIR
from .wordvec import WordVectorSpace, get_word_vector_space

BIG_MODEL = ARTIFACTS_DIR / "wordvec_big.model"
BIG_IDF = ARTIFACTS_DIR / "wordvec_big_idf.json"


@lru_cache(maxsize=1)
def get_compare_space() -> WordVectorSpace:
    """对比展示用的词向量：优先大语料模型（12554 句 / 词表 5497），缺失时退回线上模型。

    配对模型的特征仍用线上小模型，两者互不影响：训练与推理口径保持一致。
    """
    if not (BIG_MODEL.exists() and BIG_IDF.exists()):
        return get_word_vector_space()
    from gensim.models import Word2Vec

    space = WordVectorSpace()
    space.model = Word2Vec.load(str(BIG_MODEL))
    space.idf = json.loads(Path(BIG_IDF).read_text(encoding="utf-8"))
    counts = sorted(space.idf.values())
    space.default_idf = counts[len(counts) // 2] if counts else 1.0
    return space

STOPWORDS = {
    "这个", "那个", "这样", "那样", "可以", "能够", "我们", "他们", "自己",
    "进行", "使用", "以及", "就是", "从而", "因此", "所以", "但是", "并且",
    "如果", "那么", "随着", "通过", "方面", "情况", "问题", "相关", "一般",
    "一定", "往往", "通常", "可能", "需要", "包括", "具有", "属于", "产生",
}


@lru_cache(maxsize=4096)
def content_tokens(text: str) -> tuple[str, ...]:
    """内容词：≥2 字的中文/英文词，去停用词，保留数字与英文术语。"""
    import jieba

    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", " ", text or "")
    tokens: list[str] = []
    for token in jieba.lcut_for_search(cleaned):
        token = token.strip()
        if len(token) < 2 or token in STOPWORDS:
            continue
        if re.fullmatch(r"[\W_]+", token):
            continue
        tokens.append(token)
    return tuple(dict.fromkeys(tokens))


def align_words(textbook: str, note: str, space=None) -> dict[str, Any]:
    """返回整体相似度、逐词对齐分数与最不一致的词对。"""
    space = space or get_compare_space()
    note_tokens = content_tokens(note)
    text_tokens = content_tokens(textbook)
    result: dict[str, Any] = {
        "available": bool(space.ready),
        "similarity": 0.0,
        "aligned_score": 0.0,
        "pairs": [],
        "worst_pairs": [],
    }
    if not space.ready or not note_tokens or not text_tokens:
        return result

    result["similarity"] = round(float(space.similarity(textbook, note)), 4)
    pairs: list[tuple[str, str, float]] = []
    for token in note_tokens:
        best_word, best_score = "", 0.0
        for other in text_tokens:
            if token == other:
                best_word, best_score = other, 1.0
                break
            try:
                one = space.model.wv[token]
                two = space.model.wv[other]
            except KeyError:
                continue
            score = float(np.clip(one @ two / (np.linalg.norm(one) * np.linalg.norm(two)), -1, 1))
            if score > best_score:
                best_word, best_score = other, score
        if best_word:
            pairs.append((token, best_word, round(best_score, 3)))

    if pairs:
        result["pairs"] = pairs
        result["aligned_score"] = round(float(np.mean([item[2] for item in pairs])), 4)
    worst = sorted(
        (item for item in pairs if item[2] < 0.62),
        key=lambda item: item[2],
    )[:4]
    result["worst_pairs"] = worst
    return result


def format_pairs(pairs: list[tuple[str, str, float]], limit: int = 3) -> str:
    """把最不一致的词对写成“笔记词↔课件词(0.31)”这种短语。"""
    if not pairs:
        return ""
    parts = []
    for note_word, text_word, score in pairs[:limit]:
        parts.append(f"{note_word}↔{text_word}({score:.2f})")
    return "；".join(parts)
