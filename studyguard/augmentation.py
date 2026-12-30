from __future__ import annotations

import re
from typing import Any

import pandas as pd


PARAPHRASE_GROUPS = [
    (("如果", "假如"), ("那么", "则"), ("可以", "能够")),
    (("若", "如果"), ("则", "那么"), ("通常", "一般")),
    (("大于等于", "不小于"), ("小于等于", "不大于"), ("一定", "必定")),
    (("包括", "包含"), ("称为", "叫做"), ("是一种", "属于一种")),
    (("必须", "需要"), ("不能", "不可"), ("所有", "任意一个")),
    (("等于", "为"), ("说明", "表明"), ("具有", "拥有")),
]


def paraphrase_text(text: str, variant: int) -> str:
    """Apply conservative, meaning-preserving surface substitutions."""
    result = str(text).strip()
    replacements = PARAPHRASE_GROUPS[variant % len(PARAPHRASE_GROUPS)]
    for source, target in replacements:
        if source in result:
            result = result.replace(source, target, 1)
    if variant % 3 == 0:
        result = result.replace("，", "， ")
        result = re.sub(r"\s+", " ", result)
    if variant == 5:
        result = "根据资料：" + result
    return result.strip()


def expand_pairs_dataframe(base: pd.DataFrame) -> pd.DataFrame:
    """Expand the compact seed data with grouped paraphrase variants.

    All variants stay in the same group/split, so the independent test set does
    not share a textbook fact with the training set.
    """
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(row: dict[str, Any], note: str, source_kind: str) -> None:
        key = (
            str(row["group_id"]),
            str(row["textbook"]).strip(),
            str(note).strip(),
        )
        if key in seen:
            return
        seen.add(key)
        new_row = dict(row)
        new_row["note"] = str(note).strip()
        new_row["augmentation"] = source_kind
        rows.append(new_row)

    for _, series in base.iterrows():
        row = series.to_dict()
        note = str(row["note"]).strip()
        handwritten = str(row.get("group_id") or "").startswith("hw")
        tag_prefix = "手写笔记-" if handwritten else ""
        add(row, note, f"{tag_prefix}原始数据")
        if int(row["label"]) == 0:
            # Positive pairs receive more variants to reduce false positives on
            # legitimate paraphrases.
            for variant in range(6):
                candidate = paraphrase_text(note, variant)
                if candidate != note:
                    add(
                        row,
                        candidate,
                        f"{tag_prefix}同义改写-{variant + 1}",
                    )
        else:
            # Negative pairs preserve their original conflict while changing
            # harmless surface expressions.
            for variant in range(3):
                candidate = paraphrase_text(note, variant)
                if candidate != note:
                    add(
                        row,
                        candidate,
                        f"{tag_prefix}错误表述改写-{variant + 1}",
                    )

    frame = pd.DataFrame(rows)
    frame["label"] = frame["label"].astype(int)
    return frame
