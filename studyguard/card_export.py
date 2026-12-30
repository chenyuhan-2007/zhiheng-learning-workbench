"""Export a generated knowledge tree as a polished PNG notebook card."""
from __future__ import annotations

import io
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


CARD_WIDTH = 1200
PADDING = 58
INNER_LEFT = 86
INNER_RIGHT = CARD_WIDTH - 86
CONTENT_WIDTH = INNER_RIGHT - INNER_LEFT

PALETTE = {
    "page": "#F4F0E4",
    "paper": "#FFFDF7",
    "moss": "#37594A",
    "text": "#344A42",
    "muted": "#74817B",
    "line": "#A9B8A9",
    "line_soft": "#DDE5D8",
    "sage": "#EAF3E5",
    "yellow": "#FFF2C9",
    "coral": "#E8795A",
}


def _font_candidates(bold: bool) -> list[str]:
    if bold:
        names = (
            "msyhbd.ttc",
            "simhei.ttf",
            "STXIHEI.TTF",
            "NotoSansCJK-Bold.ttc",
            "NotoSansCJK-Regular.ttc",
        )
    else:
        names = (
            "msyh.ttc",
            "simhei.ttf",
            "STXIHEI.TTF",
            "NotoSansCJK-Regular.ttc",
        )
    candidates = [
        str(Path("C:/Windows/Fonts") / name) for name in names
    ]
    candidates.extend(
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    return candidates


@lru_cache(maxsize=64)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for candidate in _font_candidates(bold):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: object,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    *,
    max_lines: int | None = None,
) -> list[str]:
    value = _clean(text)
    if not value:
        return []
    lines: list[str] = []
    current = ""
    for character in value:
        candidate = current + character
        if current and draw.textlength(candidate, font=font) > max_width:
            lines.append(current.rstrip())
            current = character.lstrip()
        else:
            current = candidate
        if max_lines and len(lines) >= max_lines:
            break
    if current and (not max_lines or len(lines) < max_lines):
        lines.append(current.rstrip())
    if max_lines and len(lines) == max_lines:
        consumed = "".join(lines)
        compact_consumed = re.sub(r"\s+", "", consumed)
        if len(compact_consumed) < len(re.sub(r"\s+", "", value)):
            last = lines[-1]
            while last and draw.textlength(
                last + "…", font=font
            ) > max_width:
                last = last[:-1]
            lines[-1] = last + "…"
    return lines


def _item_body(item: dict[str, Any]) -> str:
    explanation = _clean(
        item.get("explanation") or item.get("key_sentence")
    )
    key_sentence = _clean(item.get("key_sentence"))
    if (
        key_sentence
        and key_sentence not in explanation
        and len(explanation) < 42
    ):
        explanation = (
            f"{explanation}；{key_sentence}"
            if explanation
            else key_sentence
        )
    return explanation or "暂无补充说明"


def _group_items(items: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        category = _clean(item.get("category"))
        section = (
            category.split(">")[0].strip()
            if category
            else ""
        )
        if section in {"核心知识点", "待复核章节", "习题提炼"}:
            section = ""
        section = section or "课程知识清单"
        groups.setdefault(section, []).append(item)
    return list(groups.items())


def build_knowledge_tree_card_png(
    *,
    title: object,
    subject_label: object,
    kind_label: object,
    created_at: object,
    items: list[dict[str, Any]],
) -> bytes:
    """Render a complete tree card as PNG bytes with dynamic height."""
    scratch = Image.new("RGB", (CARD_WIDTH, 10), PALETTE["page"])
    measure = ImageDraw.Draw(scratch)
    title_font = _font(43, True)
    meta_font = _font(22)
    section_font = _font(28, True)
    node_font = _font(25, True)
    body_font = _font(21)

    title_lines = _wrap_text(
        measure,
        f"《{_clean(title) or '未命名资料'}》",
        title_font,
        CONTENT_WIDTH - 78,
        max_lines=3,
    )
    terms = "、".join(
        _clean(item.get("term"))
        for item in items[:8]
        if _clean(item.get("term"))
    )
    summary_lines = _wrap_text(
        measure,
        f"主要内容：{terms or '完整知识树'}",
        body_font,
        CONTENT_WIDTH - 46,
        max_lines=3,
    )
    groups = _group_items(items)

    header_top = 58
    title_top = header_top + 118
    title_height = max(len(title_lines), 1) * 56
    meta_top = title_top + title_height + 8
    summary_top = meta_top + 68
    summary_height = max(len(summary_lines), 1) * 34 + 38
    divider_top = summary_top + summary_height + 28
    cursor = divider_top + 38
    rendered_groups: list[dict[str, Any]] = []
    for section, values in groups:
        cursor += 10
        cursor += 52
        rendered_nodes: list[dict[str, Any]] = []
        for item in values:
            term_lines = _wrap_text(
                measure,
                _clean(item.get("term")) or "知识要点",
                node_font,
                CONTENT_WIDTH - 44,
                max_lines=2,
            )
            body_lines = _wrap_text(
                measure,
                _item_body(item),
                body_font,
                CONTENT_WIDTH - 62,
            )
            cursor += max(len(term_lines), 1) * 37 + 7
            cursor += max(len(body_lines), 1) * 32 + 23
            rendered_nodes.append(
                {
                    "item": item,
                    "term_lines": term_lines,
                    "body_lines": body_lines,
                }
            )
        rendered_groups.append(
            {
                "section": section,
                "nodes": rendered_nodes,
            }
        )
        cursor += 12
    footer_top = cursor + 8
    card_height = footer_top + 72

    image = Image.new(
        "RGB",
        (CARD_WIDTH, card_height),
        PALETTE["page"],
    )
    draw = ImageDraw.Draw(image)

    # Soft decorative backdrop matching the notebook theme.
    draw.ellipse(
        (CARD_WIDTH - 260, -110, CARD_WIDTH + 90, 240),
        fill="#EDF3E7",
    )
    draw.ellipse((40, card_height - 210, 300, card_height + 50), fill="#EFE7D4")
    draw.rounded_rectangle(
        (28, 28, CARD_WIDTH - 28, card_height - 28),
        radius=30,
        fill=PALETTE["paper"],
        outline="#D5DFD2",
        width=2,
    )

    # Notebook icon tile and title.
    draw.rounded_rectangle(
        (INNER_LEFT, header_top, INNER_LEFT + 64, header_top + 64),
        radius=16,
        fill=PALETTE["sage"],
        outline="#C9DAC1",
        width=2,
    )
    draw.rounded_rectangle(
        (INNER_LEFT + 20, header_top + 13, INNER_LEFT + 44, header_top + 51),
        radius=5,
        fill="#F3D768",
        outline="#D3B448",
        width=2,
    )
    draw.line(
        (INNER_LEFT + 27, header_top + 25, INNER_LEFT + 37, header_top + 25),
        fill="#B69A38",
        width=2,
    )
    draw.line(
        (INNER_LEFT + 27, header_top + 34, INNER_LEFT + 37, header_top + 34),
        fill="#B69A38",
        width=2,
    )
    draw.text(
        (INNER_LEFT + 78, header_top + 13),
        "知识树卡片",
        fill=PALETTE["moss"],
        font=section_font,
    )
    draw.text(
        (INNER_LEFT + 78, header_top + 47),
        "ZHIHENG LEARNING WORKBENCH",
        fill=PALETTE["muted"],
        font=_font(15, True),
    )

    y = title_top
    for line in title_lines:
        draw.text(
            (INNER_LEFT, y),
            line,
            fill=PALETTE["moss"],
            font=title_font,
        )
        y += 56
    meta_text = (
        f"{_clean(subject_label) or '未分类'} · "
        f"{_clean(kind_label) or '资料'} · "
        f"保存于 {_clean(created_at) or '—'} · "
        f"{len(items)} 个知识要点"
    )
    draw.text(
        (INNER_LEFT, meta_top),
        meta_text,
        fill=PALETTE["muted"],
        font=meta_font,
    )

    draw.rounded_rectangle(
        (INNER_LEFT, summary_top, INNER_RIGHT, summary_top + summary_height),
        radius=18,
        fill="#F6FAF3",
        outline="#CAD8C7",
        width=2,
    )
    y = summary_top + 18
    for line in summary_lines:
        draw.text(
            (INNER_LEFT + 22, y),
            line,
            fill=PALETTE["text"],
            font=body_font,
        )
        y += 34
    draw.line(
        (INNER_LEFT, divider_top, INNER_RIGHT, divider_top),
        fill=PALETTE["line_soft"],
        width=2,
    )

    y = divider_top + 34
    for group in rendered_groups:
        draw.ellipse(
            (INNER_LEFT, y + 8, INNER_LEFT + 14, y + 22),
            fill=PALETTE["coral"],
        )
        draw.text(
            (INNER_LEFT + 26, y),
            group["section"],
            fill=PALETTE["moss"],
            font=section_font,
        )
        y += 50
        branch_x = INNER_LEFT + 12
        for node_index, node in enumerate(group["nodes"]):
            if node_index < len(group["nodes"]) - 1:
                draw.line(
                    (
                        branch_x,
                        y + 13,
                        branch_x,
                        y + 57 + len(node["body_lines"]) * 32,
                    ),
                    fill=PALETTE["line"],
                    width=2,
                )
            draw.ellipse(
                (branch_x - 5, y + 10, branch_x + 5, y + 20),
                fill=PALETTE["moss"],
            )
            term_x = INNER_LEFT + 36
            for line in node["term_lines"]:
                draw.text(
                    (term_x, y),
                    line,
                    fill=PALETTE["moss"],
                    font=node_font,
                )
                y += 37
            y += 4
            for line in node["body_lines"]:
                draw.text(
                    (term_x + 17, y),
                    line,
                    fill=PALETTE["text"],
                    font=body_font,
                )
                y += 32
            y += 17
        y += 12

    draw.line(
        (INNER_LEFT, footer_top, INNER_RIGHT, footer_top),
        fill=PALETTE["line_soft"],
        width=2,
    )
    draw.text(
        (INNER_LEFT, footer_top + 20),
        "由知衡学习工作台生成",
        fill=PALETTE["muted"],
        font=_font(18),
    )
    count_text = f"{len(items)} 个知识点"
    count_width = draw.textlength(count_text, font=_font(18, True))
    draw.text(
        (INNER_RIGHT - count_width, footer_top + 20),
        count_text,
        fill=PALETTE["moss"],
        font=_font(18, True),
    )

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def safe_card_filename(title: object) -> str:
    value = re.sub(
        r'[<>:"/\\|?*\x00-\x1f]+',
        "_",
        _clean(title),
    ).strip(" ._")
    value = value[:60] or "未命名资料"
    return f"知识树卡片_{value}.png"
