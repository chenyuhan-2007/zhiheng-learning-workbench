from __future__ import annotations

import os
import re
import threading
from collections import Counter
from functools import lru_cache
from typing import Any

import numpy as np


class MultilingualSentenceMatcher:
    """Optional semantic alignment using the teammate's multilingual MiniLM model."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model: Any = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def best_match(self, query: str, candidates: list[str]) -> tuple[str, float]:
        if not query.strip() or not candidates:
            return "", 0.0
        model = self._load()
        embeddings = model.encode(
            [query] + candidates,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vector = embeddings[0]
        scores = embeddings[1:] @ query_vector
        index = int(scores.argmax())
        return candidates[index], float(scores[index])


@lru_cache(maxsize=1)
def get_embedding_matcher() -> MultilingualSentenceMatcher | None:
    if os.getenv("ENABLE_EMBEDDING_ALIGNMENT", "1").lower() in {"0", "false", "no"}:
        return None
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return None
    model_name = os.getenv(
        "SEMANTIC_EMBEDDING_MODEL",
        "paraphrase-multilingual-MiniLM-L12-v2",
    )
    return MultilingualSentenceMatcher(model_name)


DEFAULT_KNOWLEDGE_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"


class BgeKnowledgeEncoder:
    """Local Chinese BGE sentence encoder based on Transformers + Torch."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._tokenizer: Any = None
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._embedding_cache: dict[str, np.ndarray] = {}

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        force_local = os.getenv(
            "KNOWLEDGE_EMBEDDING_LOCAL_ONLY", "0"
        ).lower() in {"1", "true", "yes"}
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=True
            )
            self._model = AutoModel.from_pretrained(
                self.model_name, local_files_only=True
            )
        except Exception:
            if force_local:
                raise
            # First use on a new machine may download the open-source model.
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
        self._model.eval()

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        self._load()
        import torch

        normalized_texts = [
            str(text or "").strip()
            for text in texts
        ]
        missing_indices = [
            index
            for index, text in enumerate(normalized_texts)
            if text not in self._embedding_cache
        ]
        vectors: list[np.ndarray] = []
        if missing_indices:
            with torch.no_grad():
                for start in range(
                    0, len(missing_indices), batch_size
                ):
                    batch_indices = missing_indices[
                        start : start + batch_size
                    ]
                    batch = [
                        normalized_texts[index]
                        for index in batch_indices
                    ]
                    encoded = self._tokenizer(
                        batch,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    )
                    output = self._model(**encoded)
                    hidden = output.last_hidden_state
                    mask = encoded["attention_mask"].unsqueeze(-1).float()
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(
                        dim=1
                    ).clamp(min=1e-9)
                    pooled = torch.nn.functional.normalize(
                        pooled, p=2, dim=1
                    )
                    batch_vectors = (
                        pooled.cpu().numpy().astype(np.float32)
                    )
                    for index, vector in zip(
                        batch_indices, batch_vectors
                    ):
                        self._embedding_cache[
                            normalized_texts[index]
                        ] = vector
        vectors = [
            self._embedding_cache[text]
            for text in normalized_texts
        ]
        return np.vstack(vectors)


@lru_cache(maxsize=1)
def get_knowledge_encoder() -> BgeKnowledgeEncoder | None:
    if os.getenv("ENABLE_KNOWLEDGE_BGE", "1").lower() in {
        "0",
        "false",
        "no",
    }:
        return None
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return None
    model_name = os.getenv(
        "KNOWLEDGE_EMBEDDING_MODEL",
        DEFAULT_KNOWLEDGE_EMBEDDING_MODEL,
    )
    return BgeKnowledgeEncoder(model_name)


def _normalized_key(value: str) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").lower())


def _compatible_terms(left: str, right: str) -> bool:
    def base(value: str) -> str:
        value = re.sub(r"[（(][^）)]*[）)]", "", str(value or ""))
        return _normalized_key(value)

    a, b = base(left), base(right)
    if not a or not b:
        return False
    return a == b or a in b or b in a


def _annotate_without_encoder(
    items: list[dict[str, Any]],
    *,
    reason: str,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, item in enumerate(items, start=1):
        score = float(item.get("rule_score") or 0.0)
        importance = (
            "重点掌握"
            if score >= 5.0
            else ("一般了解" if score >= 2.8 else "基础内容")
        )
        result.append(
            {
                **item,
                "topic_id": index,
                "importance": item.get("importance") or importance,
                "cluster_score": round(score * 10, 2),
                "generation_mode": reason,
                "source_ids": [f"K{index:03d}"],
            }
        )
    return result


def organize_knowledge_with_bge(
    candidates: list[dict[str, Any]],
    *,
    similarity_threshold: float = 0.70,
    topic_similarity_threshold: float = 0.55,
) -> list[dict[str, Any]]:
    """Merge semantically similar candidates using local BGE embeddings.

    Rule extraction provides traceable candidates. BGE cosine similarity and
    average-linkage AgglomerativeClustering remove paraphrased duplicates and
    produce topic-level knowledge cards. If the model is not installed/cached,
    the function degrades to rule-only cards without failing.
    """
    if not candidates:
        return []
    deduped: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for item in candidates:
        key = _normalized_key(
            f"{item.get('term', '')}|{item.get('key_sentence', '')}"
        )
        if key in seen:
            current = deduped[seen[key]]
            if float(item.get("rule_score") or 0) > float(
                current.get("rule_score") or 0
            ):
                deduped[seen[key]] = item
            continue
        seen[key] = len(deduped)
        deduped.append(item)
    candidates = deduped
    if len(candidates) == 1:
        return _annotate_without_encoder(
            candidates, reason="规则抽取（候选唯一）"
        )

    encoder = get_knowledge_encoder()
    if encoder is None:
        return _annotate_without_encoder(
            candidates, reason="规则抽取（BGE不可用，已降级）"
        )
    texts = [
        f"{item.get('term', '')}。{item.get('explanation', '')}"
        for item in candidates
    ]
    try:
        embeddings = encoder.encode(texts)
        similarity = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
        distance = np.clip(1.0 - similarity, 0.0, 2.0)
        for left in range(len(candidates)):
            for right in range(left + 1, len(candidates)):
                if not _compatible_terms(
                    candidates[left].get("term", ""),
                    candidates[right].get("term", ""),
                ):
                    distance[left, right] = 2.0
                    distance[right, left] = 2.0
        from sklearn.cluster import AgglomerativeClustering

        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=max(0.01, 1.0 - similarity_threshold),
        )
        labels = clusterer.fit_predict(distance)
    except Exception:
        return _annotate_without_encoder(
            candidates, reason="规则抽取（BGE推理失败，已降级）"
        )

    clusters: dict[int, list[int]] = {}
    for index, label in enumerate(labels.tolist()):
        clusters.setdefault(int(label), []).append(index)

    organized: list[dict[str, Any]] = []
    for topic_id, (_, indices) in enumerate(
        sorted(
            clusters.items(),
            key=lambda pair: min(pair[1]),
        ),
        start=1,
    ):
        centralities: dict[int, float] = {}
        for index in indices:
            others = [other for other in indices if other != index]
            centralities[index] = (
                float(np.mean([similarity[index, other] for other in others]))
                if others
                else 1.0
            )
        representative_index = max(
            indices,
            key=lambda index: (
                float(candidates[index].get("rule_score") or 0.0)
                + centralities[index] * 3.0
            ),
        )
        representative = dict(candidates[representative_index])
        explanations: list[str] = []
        for index in sorted(
            indices,
            key=lambda idx: float(
                candidates[idx].get("rule_score") or 0.0
            ),
            reverse=True,
        ):
            value = str(
                candidates[index].get("explanation")
                or candidates[index].get("key_sentence")
                or ""
            ).strip("。；; ")
            if not value:
                continue
            if any(
                value in existing or existing in value
                for existing in explanations
            ):
                continue
            explanations.append(value)
            if len(explanations) >= 4:
                break
        if explanations:
            representative["explanation"] = "；".join(explanations) + "。"
        category_counter = Counter(
            str(candidates[index].get("category") or "").strip()
            for index in indices
            if str(candidates[index].get("category") or "").strip()
        )
        if category_counter:
            representative["category"] = category_counter.most_common(1)[0][0]
        rule_score = float(representative.get("rule_score") or 0.0)
        if rule_score >= 5.0 or len(indices) >= 3:
            importance = "重点掌握"
        elif rule_score >= 2.8 or len(indices) == 2:
            importance = "一般了解"
        else:
            importance = "基础内容"
        representative.update(
            {
                "topic_id": topic_id,
                "importance": importance,
                "cluster_score": round(
                    centralities[representative_index] * 100, 2
                ),
                "generation_mode": "规则抽取+BGE句向量聚类",
                "source_ids": [f"K{index + 1:03d}" for index in indices],
                "source_pages": sorted(
                    {
                        int(candidates[index].get("source_page") or 0)
                        for index in indices
                        if int(candidates[index].get("source_page") or 0) > 0
                    }
                ),
                "source_block_ids": list(
                    dict.fromkeys(
                        block_id
                        for index in indices
                        for block_id in (
                            candidates[index].get("source_block_ids") or []
                        )
                    )
                ),
                "needs_review": any(
                    bool(candidates[index].get("needs_review"))
                    for index in indices
                ),
            }
        )
        if not representative.get("source_page"):
            pages = representative.get("source_pages") or []
            if pages:
                representative["source_page"] = int(pages[0])
        organized.append(representative)
    return organized

    topic_clusters: dict[int, list[int]] = {}
    for index, label in enumerate(topic_labels.tolist()):
        topic_clusters.setdefault(int(label), []).append(index)
    for topic_index, (_, indices) in enumerate(
        sorted(topic_clusters.items(), key=lambda pair: min(pair[1])),
        start=1,
    ):
        category_choices: list[str] = []
        for index in indices:
            raw_category = str(
                organized[index].get("category") or ""
            )
            parts = [
                part.strip()
                for part in re.split(r"\s*>\s*", raw_category)
                if part.strip()
            ]
            if parts:
                value = parts[-1]
                if (
                    value not in {"核心知识点", "待复核章节"}
                    and 2 <= len(value) <= 28
                ):
                    category_choices.append(value)
        if category_choices:
            label = Counter(category_choices).most_common(1)[0][0]
        else:
            candidates_for_label = sorted(
                (organized[index] for index in indices),
                key=lambda item: (
                    len(str(item.get("term") or "")),
                    -float(item.get("rule_score") or 0.0),
                ),
            )
            label = str(
                candidates_for_label[0].get("term") or "知识主题"
            )[:28]
        for index in indices:
            raw_category = str(
                organized[index].get("category") or ""
            ).strip()
            organized[index]["source_category"] = raw_category
            parts = [
                part.strip()
                for part in re.split(r"\s*>\s*", raw_category)
                if part.strip()
            ]
            root_label = parts[0] if parts else label
            organized[index]["category"] = (
                root_label
                if root_label == label
                else f"{root_label} > {label}"
            )
            organized[index]["tree_topic"] = label
            organized[index]["topic_id"] = topic_index
            organized[index]["generation_mode"] = (
                "规则抽取+BGE句向量同义聚类+BGE主题树聚类"
            )
    return organized
