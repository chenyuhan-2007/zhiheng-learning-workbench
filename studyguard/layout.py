"""Reconstruct two-column/Cornell note reading order from OCR boxes.

This module is an auxiliary layer only. It never changes the recognised text;
it changes the order in which OCR lines are sent to knowledge extraction and
semantic checking.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

import numpy as np


QUESTION_WORDS = (
    "什么",
    "为什么",
    "怎么",
    "怎样",
    "如何",
    "哪些",
    "哪个",
    "是否",
)
SECTION_HEAD_RE = re.compile(r"^\s*(\d+)\s*[.、．]\s*(.+)$")
TERMINAL_PUNCTUATION = ("。", "！", "？", "!", "?", "；", ";")
NUMBERED_START_RE = re.compile(
    r"^\s*(?:"
    r"第[一二三四五六七八九十0-9]+[章节部分]|"
    r"[一二三四五六七八九十]+\s*[,，、.．]|"
    r"\d{1,2}\s*[.、．)]|"
    r"[（(]\d{1,2}[)）]|"
    r"[①②③④⑤⑥⑦⑧⑨⑩]|"
    r"[A-Z][.、．)]|"
    r"\[(?:例|注|证明|解)\]|"
    r"(?:例|注|证明|解)\s*[:：]"
    r")"
)
SENTENCE_START_RE = re.compile(
    r"^(?:若|把|用|对|对于|为了|如果|当|设|则|称|记作|所谓)"
)
CONTINUATION_START_RE = re.compile(
    r"^(?:的|了|和|与|及|或|而|则|为|是|在|其|这|那|"
    r"可|能|也|都|又|再|并|且|但|使|由|从|到|与|及)"
)
TOPIC_END_RE = re.compile(
    r"(?:样本空间|事件|概率|运算|关系|概念|定义|性质|"
    r"方法|手法|作用|类型|特点|步骤|原则|公式|定理|"
    r"规律|分类|空间|函数|集合)$"
)


def _bbox(line: dict[str, Any]) -> tuple[float, float, float, float]:
    box = line.get("box") or []
    if box:
        try:
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
            return min(xs), min(ys), max(xs), max(ys)
        except (TypeError, ValueError, IndexError):
            pass
    left = float(line.get("left") or 0.0)
    top = float(line.get("top") or 0.0)
    return (
        left,
        top,
        left + float(line.get("width") or 0.0),
        top + float(line.get("height") or 0.0),
    )


def _looks_like_question(text: str) -> bool:
    stripped = str(text or "").strip()
    return stripped.endswith(("？", "?")) or any(
        word in stripped for word in QUESTION_WORDS
    )


def _looks_like_heading_line(text: str) -> bool:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if not value or len(value) > 40:
        return False
    if NUMBERED_START_RE.match(value):
        remainder = NUMBERED_START_RE.sub("", value, count=1).strip()
        # Numbered content bullets such as “1.比喻。答题方式…” can wrap;
        # only short, punctuation-free lines are real heading boundaries.
        return (
            1 <= len(remainder) <= 24
            and not re.search(r"[，,。；;：:！？!?]", remainder)
        )
    core = re.sub(r"[\W_]+", "", value)
    return (
        2 <= len(core) <= 18
        and not re.search(r"[，,。；;：:！？!?]", value)
        and bool(TOPIC_END_RE.search(value))
    )


def _join_wrapped_text(left: str, right: str) -> str:
    left = str(left or "").rstrip()
    right = str(right or "").lstrip()
    if not left:
        return right
    if not right:
        return left
    if (
        left[-1].isascii()
        and left[-1].isalnum()
        and right[0].isascii()
        and right[0].isalnum()
    ):
        return f"{left} {right}"
    return left + right


def _merge_text_overlap(left: str, right: str) -> str | None:
    """Merge two OCR fragments when a long suffix/prefix was recognised twice."""
    left = str(left or "").rstrip()
    right = str(right or "").lstrip()
    if len(left) < 8 or len(right) < 8:
        return None
    matcher = SequenceMatcher(
        None, left, right, autojunk=False
    )
    match = matcher.find_longest_match(
        0, len(left), 0, len(right)
    )
    if match.size < 8:
        return None
    left_ends = match.a + match.size >= len(left) - 3
    right_starts = match.b <= 3
    if not (left_ends and right_starts):
        return None
    return (
        left[: match.a + match.size]
        + right[match.b + match.size :]
    )


def _compact_for_dedup(text: str) -> str:
    return re.sub(r"[\W_]+", "", str(text or "")).lower()


def _dedupe_overlapping_lines(
    lines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop OCR boxes that duplicate a longer line on the same physical row."""
    kept: list[dict[str, Any]] = []
    for line in lines:
        compact = _compact_for_dedup(line["text"])
        duplicate_index: int | None = None
        for index in range(max(0, len(kept) - 4), len(kept)):
            other = kept[index]
            overlap = min(line["bottom"], other["bottom"]) - max(
                line["top"], other["top"]
            )
            row_height = max(
                1.0,
                min(
                    line["bottom"] - line["top"],
                    other["bottom"] - other["top"],
                ),
            )
            other_compact = _compact_for_dedup(other["text"])
            if overlap / row_height >= 0.55 and (
                compact in other_compact
                or other_compact in compact
            ):
                duplicate_index = index
                break
        if duplicate_index is None:
            kept.append(line)
            continue
        if len(compact) > len(
            _compact_for_dedup(kept[duplicate_index]["text"])
        ):
            kept[duplicate_index] = line
    return kept


def reflow_ordered_text(text: str) -> str:
    """Join wrapped lines in text that is already in reading order."""
    raw_lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in str(text or "").splitlines()
        if line.strip()
    ]
    lines: list[str] = []
    for line in raw_lines:
        compact = _compact_for_dedup(line)
        if not compact:
            continue
        # OCR column slicing often leaves a tiny punctuation-leading remnant
        # duplicating the end of the previous full line.
        if (
            line.startswith(("，", ",", "。", "；", ";"))
            and len(compact) <= 12
            and lines
            and compact in _compact_for_dedup(lines[-1])
        ):
            continue
        if lines and (
            compact in _compact_for_dedup(lines[-1])
            or _compact_for_dedup(lines[-1]) in compact
        ):
            if len(compact) > len(_compact_for_dedup(lines[-1])):
                lines[-1] = line
            continue
        if lines:
            overlapped = _merge_text_overlap(lines[-1], line)
            if overlapped is not None:
                lines[-1] = overlapped
                continue
        lines.append(line)

    paragraphs: list[str] = []
    previous_text = ""
    for line in lines:
        heading = _looks_like_heading_line(line)
        numbered_start = bool(NUMBERED_START_RE.match(line))
        previous_terminal = previous_text.endswith(
            TERMINAL_PUNCTUATION
        )
        should_break = (
            not previous_text
            or heading
            or numbered_start
            or previous_terminal
        )
        if should_break:
            paragraphs.append(line)
        else:
            overlapped = _merge_text_overlap(
                paragraphs[-1], line
            )
            paragraphs[-1] = (
                overlapped
                if overlapped is not None
                else _join_wrapped_text(paragraphs[-1], line)
            )
        previous_text = paragraphs[-1]
    return "\n".join(paragraphs)


def reflow_ocr_lines(
    meta: list[dict[str, Any]],
) -> str:
    """Join physical OCR line wraps into the paragraphs shown in the image.

    Headings, numbered items, examples, large vertical gaps and indented new
    items remain separate. A line that reaches the right margin and has no
    terminal punctuation is treated as a wrapped continuation of the previous
    line.
    """
    lines = _lines(meta)
    if not lines:
        return ""
    lines.sort(key=lambda item: (item["top"], item["left"]))
    lines = _dedupe_overlapping_lines(lines)
    heights = [
        max(item["bottom"] - item["top"], 1.0)
        for item in lines
    ]
    median_height = float(np.median(heights))
    gaps = [
        max(0.0, lines[index]["top"] - lines[index - 1]["bottom"])
        for index in range(1, len(lines))
    ]
    median_gap = float(np.median(gaps)) if gaps else 0.0
    right_limit = max(item["right"] for item in lines)

    paragraphs: list[str] = []
    previous: dict[str, Any] | None = None
    previous_text = ""
    for line in lines:
        text = str(line["text"]).strip()
        if not text:
            continue
        if previous is None:
            paragraphs.append(text)
            previous = line
            previous_text = text
            continue

        vertical_gap = max(
            0.0, line["top"] - previous["bottom"]
        )
        large_gap = vertical_gap > max(
            median_height * 1.75,
            median_gap * 2.2,
            10.0,
        )
        previous_heading = _looks_like_heading_line(
            previous_text
        )
        current_heading = _looks_like_heading_line(text)
        structural_start = bool(NUMBERED_START_RE.match(text))
        previous_terminal = previous_text.endswith(
            TERMINAL_PUNCTUATION
        )
        previous_reaches_margin = (
            previous["right"] >= right_limit - median_height * 3.0
        )
        current_indented = (
            line["left"] - previous["left"]
            > max(median_height * 1.8, 18.0)
        )
        current_continues = bool(
            CONTINUATION_START_RE.match(text)
        )

        should_break = (
            previous_heading
            or current_heading
            or structural_start
            or previous_terminal
            or large_gap
            or (
                current_indented
                and not current_continues
                and not previous_text.endswith(("，", ",", "：", ":"))
            )
            or (
                not previous_reaches_margin
                and not current_continues
                and not previous_text.endswith(("，", ",", "：", ":", "、"))
            )
        )
        if should_break:
            paragraphs.append(text)
        else:
            joined = _merge_text_overlap(
                previous_text, text
            )
            if joined is None:
                joined = _join_wrapped_text(
                    previous_text, text
                )
            # OCR sometimes drops the full stop at a sentence boundary. When
            # a known sentence opener starts after a full-width wrapped line,
            # restore a visible separator without changing any wording.
            if (
                SENTENCE_START_RE.match(text)
                and not previous_text.endswith(
                    TERMINAL_PUNCTUATION
                    + ("，", ",", "：", ":", "、")
                )
                and previous_reaches_margin
            ):
                joined = (
                    previous_text.rstrip("，,、 ")
                    + "。"
                    + text
                )
            paragraphs[-1] = joined
        previous = line
        previous_text = paragraphs[-1]
    return "\n".join(paragraphs)


def _lines(meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Some files store one page object with a nested lines/blocks field.
    expanded: list[dict[str, Any]] = []
    for item in meta or []:
        if not isinstance(item, dict):
            continue
        nested = item.get("lines")
        if isinstance(nested, list):
            expanded.extend(
                line for line in nested if isinstance(line, dict)
            )
        else:
            expanded.append(item)

    prepared: list[dict[str, Any]] = []
    for order, item in enumerate(expanded):
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        if all(
            key in item
            for key in ("left", "top", "right", "bottom")
        ):
            left = float(item["left"])
            top = float(item["top"])
            right = float(item["right"])
            bottom = float(item["bottom"])
        else:
            left, top, right, bottom = _bbox(item)
        if right <= left or bottom <= top:
            continue
        prepared.append(
            {
                "order": order,
                "text": text,
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "confidence": float(item.get("confidence") or 0.0),
                "needs_review": bool(item.get("needs_review")),
            }
        )
    return prepared


def find_gutter(
    lines: list[dict[str, Any]], page_width: float
) -> float | None:
    """Find a stable vertical whitespace gutter between clue and note columns."""
    if len(lines) < 6 or page_width <= 0:
        return None
    narrow = [
        line
        for line in lines
        if line["right"] <= page_width * 0.42
    ]
    wide = [
        line
        for line in lines
        if line["left"] >= page_width * 0.42
    ]
    if len(narrow) < 2 or len(wide) < 2:
        return None
    left_edge = max(line["right"] for line in narrow)
    right_edge = min(line["left"] for line in wide)
    if right_edge - left_edge < max(page_width * 0.008, 6):
        return None
    if left_edge > page_width * 0.58:
        return None
    return (left_edge + right_edge) / 2.0


def _numbered_sections(
    notes: list[dict[str, Any]]
) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    current: tuple[str, list[str]] | None = None
    for line in notes:
        match = SECTION_HEAD_RE.match(line["text"])
        if match:
            if current is not None:
                sections.append(current)
            current = (match.group(2).strip(), [])
        elif current is not None:
            current[1].append(line["text"])
    if current is not None:
        sections.append(current)
    return sections


def rebuild_text(meta: list[dict[str, Any]]) -> str:
    """Return OCR lines in reconstructed reading order without editing text."""
    lines = _lines(meta)
    if not lines:
        return ""
    page_width = max(line["right"] for line in lines)
    gutter = find_gutter(lines, page_width)
    if gutter is None:
        return reflow_ocr_lines(lines)

    left = [
        line for line in lines if line["right"] <= gutter
    ]
    right = [
        line for line in lines if line["left"] > gutter
    ]
    questions = [
        line for line in left if _looks_like_question(line["text"])
    ]
    if len(questions) < 2 or not right:
        return reflow_ocr_lines(lines)

    questions.sort(key=lambda item: item["top"])
    right.sort(key=lambda item: (item["top"], item["left"]))
    header = sorted(
        [
            line
            for line in left
            if not _looks_like_question(line["text"])
        ],
        key=lambda item: item["top"],
    )
    sections = _numbered_sections(right)
    output = [line["text"] for line in header]

    if (
        len(sections) >= 2
        and abs(len(questions) - len(sections)) <= 1
    ):
        for index, question in enumerate(questions):
            asked = question["text"].rstrip()
            if not asked.endswith(("？", "?")):
                asked += "？"
            output.append(asked)
            if index < len(sections):
                _title, body = sections[index]
                if body:
                    output.extend(
                        piece.strip("·• ")
                        for piece in body
                        if piece.strip()
                    )
        for _title, body in sections[len(questions) :]:
            output.extend(
                piece.strip("·• ")
                for piece in body
                if piece.strip()
            )
        return "\n".join(output)

    # The page is clearly two-column but question numbering does not align.
    # Keep each column coherent instead of interleaving lines from both sides.
    left.sort(key=lambda item: item["top"])
    output.extend(line["text"] for line in left)
    output.extend(line["text"] for line in right)
    return "\n".join(output)


def column_stats(meta: list[dict[str, Any]]) -> dict[str, Any]:
    lines = _lines(meta)
    if not lines:
        return {"lines": 0, "two_column": False}
    page_width = max(line["right"] for line in lines)
    gutter = find_gutter(lines, page_width)
    return {
        "lines": len(lines),
        "two_column": gutter is not None,
        "gutter": gutter,
        "clue": sum(
            1
            for line in lines
            if gutter is not None and line["right"] <= gutter
        ),
        "notes": sum(
            1
            for line in lines
            if gutter is not None and line["left"] > gutter
        ),
    }
