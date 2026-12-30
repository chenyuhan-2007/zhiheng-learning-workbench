"""Curated curriculum pairs extracted from the two rewrite-sample DOCX files."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document

from .config import DATA_DIR


SAMPLE_DIR = DATA_DIR / "rewrite_samples"
REFERENCE_DOC = SAMPLE_DIR / "课件知识点样本-标准表述.docx"
REWRITE_DOC = SAMPLE_DIR / "笔记改写样本-含正误对照.docx"

# 1/4/6/8/10 are faithful paraphrases; 2/3/5/7/9 reverse or corrupt a fact.
LABELS = [0, 1, 1, 0, 1, 0, 1, 0, 1, 0]


def _body_paragraphs(path: Path) -> list[str]:
    document = Document(path)
    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]
    if not paragraphs:
        raise ValueError(f"样本文档为空：{path}")
    return paragraphs[1:]


def load_curated_pairs() -> pd.DataFrame:
    """Return the ten supplied reference/note pairs as training rows."""
    if not REFERENCE_DOC.exists() or not REWRITE_DOC.exists():
        return pd.DataFrame(
            columns=[
                "group_id",
                "textbook",
                "note",
                "intent",
                "label",
                "diff_type",
                "split",
                "augmentation",
            ]
        )
    references = _body_paragraphs(REFERENCE_DOC)
    rewrites = _body_paragraphs(REWRITE_DOC)
    if len(references) != len(LABELS) or len(rewrites) != len(LABELS):
        raise ValueError(
            "改写样本应为10组，实际为"
            f"{len(references)}组标准表述、{len(rewrites)}组笔记。"
        )
    rows: list[dict[str, object]] = []
    for index, (textbook, note, label) in enumerate(
        zip(references, rewrites, LABELS),
        start=1,
    ):
        rows.append(
            {
                "group_id": f"curated-rewrite-{index:02d}",
                "textbook": textbook,
                "note": note,
                "intent": index,
                "label": label,
                "diff_type": "语义一致" if label == 0 else "综合语义冲突",
                "split": "train",
                "augmentation": "curated-rewrite",
            }
        )
    return pd.DataFrame(rows)
