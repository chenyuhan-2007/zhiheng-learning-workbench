# -*- coding: utf-8 -*-
"""按编号整条配对 + 逐小句判定。

为什么需要它：实际笔记和课件常常是「一条一条编号」对应的，而一条 200~300 字，
配对模型训练样本却是 10~90 字的单句。把整条直接丢给模型，等于让它处理没见过的长度，
概率会乱跳（同一条里既有 0.09 也有 0.99），最后只判出一条错。

这里的做法与具体科目无关：
1. 两侧都能解析出编号时，按编号整条配对（笔记第 8 条 ↔ 课件第 8 条）；
2. 配对的两条各自切成小句，每个笔记小句去课件小句里找最像的一句；
3. 小句对逐句判定，任意一句判「不一致」就把整条判成不同，并记下冲突句用于定位。
"""

from __future__ import annotations

import re
from typing import Any, Callable

NUMBERED_LINE_RE = re.compile(r"^(?:\(|（)?(\d{1,2})\s*[.、．)）]\s*(.*)$")
CLAUSE_SPLIT_RE = re.compile(r"。|；|;")
MIN_CLAUSE_CHARS = 6
MIN_ITEM_CHARS = 40
ALIGN_FLOOR = 0.30
# 小句超过这个长度就再按逗号切成几段：配对模型训练样本是 10~90 字的单句，
# 一次塞进 150 字的长句，模型会既漏判又误判。
MAX_CLAUSE_CHARS = 90

JudgeFn = Callable[[str, str], dict[str, Any]]


def numbered_items(text: str) -> dict[int, str]:
    """把「1. 正文… 2. 正文…」解析成 {编号: 整条正文}，续行并回同一条。"""
    items: dict[int, str] = {}
    current: int | None = None
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        match = NUMBERED_LINE_RE.match(line)
        if match:
            number = int(match.group(1))
            body = match.group(2).strip()
            items[number] = body
            current = number
            continue
        if current is not None:
            items[current] = items[current] + line
    return {number: body for number, body in items.items() if len(body) >= MIN_ITEM_CHARS}


def split_clauses(text: str) -> list[str]:
    """按句号/分号切句；超过 MAX_CLAUSE_CHARS 的长句再按逗号并成 40~90 字的语义段。"""
    result: list[str] = []
    for sentence in CLAUSE_SPLIT_RE.split(str(text or "")):
        sentence = sentence.strip("，, ")
        if len(sentence) < MIN_CLAUSE_CHARS:
            continue
        if len(sentence) <= MAX_CLAUSE_CHARS:
            result.append(sentence)
            continue
        buffer = ""
        for part in re.split(r"，|,", sentence):
            part = part.strip()
            if not part:
                continue
            if len(buffer) + len(part) + 1 <= MAX_CLAUSE_CHARS:
                buffer = f"{buffer}，{part}" if buffer else part
            else:
                if len(buffer) >= MIN_CLAUSE_CHARS:
                    result.append(buffer)
                buffer = part
        if len(buffer) >= MIN_CLAUSE_CHARS:
            result.append(buffer)
    return result


def _char_gram_overlap(left: str, right: str) -> float:
    def grams(text: str) -> set[str]:
        clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text)
        return {clean[i: i + 2] for i in range(max(len(clean) - 1, 1))}

    first, second = grams(left), grams(right)
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def _term_cover(note_clause: str, ref_clause: str) -> float:
    """笔记小句的内容词有多大比例在课件小句里也出现（语义配对用，抗改写）。"""
    from .semantic import content_terms

    note_terms = content_terms(note_clause)
    if not note_terms:
        return 0.0
    return len(note_terms & content_terms(ref_clause)) / len(note_terms)


def _pair_score(note_clause: str, ref_clause: str) -> float:
    return max(_char_gram_overlap(note_clause, ref_clause), 0.9 * _term_cover(note_clause, ref_clause))


def align_clauses(ref_item: str, note_item: str) -> list[tuple[str, str]]:
    """每个笔记小句配一句课件小句；配不上（重合太低）就不参与判定。"""
    ref_clauses = split_clauses(ref_item)
    note_clauses = split_clauses(note_item)
    pairs: list[tuple[str, str]] = []
    for clause in note_clauses:
        best = ""
        best_score = 0.0
        for candidate in ref_clauses:
            score = _pair_score(clause, candidate)
            if score > best_score:
                best, best_score = candidate, score
        if best and best_score >= ALIGN_FLOOR:
            pairs.append((best, clause))
    return pairs


def compare_paragraph(ref_text: str, note_text: str, judge: JudgeFn) -> dict[str, Any]:
    """没有编号的一整段 vs 一整段：同样按小句配对逐句判，再聚合成一句结论。

    整段直接丢给模型会因长度超出训练分布而乱判（同一条前半句像、后半句不像），
    拆成小句逐对判能稳住；任一笔记小句在它配到的课件小句上判「不一致」就算整段不同。
    """
    pairs = align_clauses(ref_text, note_text)
    conflicts: list[dict[str, Any]] = []
    confidence = 0.0
    for aligned, clause in pairs:
        outcome = judge(aligned, clause)
        confidence = max(confidence, float(outcome.get("confidence") or 0.0))
        if outcome.get("verdict") == "不一致":
            conflicts.append({"clause": clause, "aligned": aligned, **outcome})
    if not pairs:
        return {"label": -1, "diff_type": "", "confidence": 0.0, "conflicts": [], "pairs": 0}
    if not conflicts:
        return {
            "label": 0,
            "diff_type": "语义相同",
            "confidence": max(confidence, 0.5),
            "conflicts": [],
            "pairs": len(pairs),
        }
    first = conflicts[0]
    return {
        "label": 1,
        "diff_type": str(first.get("diff_type") or "语义不同"),
        "confidence": float(first.get("confidence") or confidence),
        "basis": str(first.get("basis") or ""),
        "aligned_textbook": str(first.get("aligned") or ""),
        "conflicts": conflicts,
        "pairs": len(pairs),
    }


def compare_items(
    ref_items: dict[int, str], note_items: dict[int, str], judge: JudgeFn
) -> list[dict[str, Any]]:
    """按编号逐条判定，返回每条的结论与冲突句。"""
    results: list[dict[str, Any]] = []
    shared = sorted(set(ref_items) & set(note_items))
    for number in shared:
        ref_item, note_item = ref_items[number], note_items[number]
        pairs = align_clauses(ref_item, note_item)
        conflicts: list[dict[str, Any]] = []
        for aligned, clause in pairs:
            outcome = judge(aligned, clause)
            if outcome.get("verdict") == "不一致":
                conflicts.append({"clause": clause, "aligned": aligned, **outcome})
        results.append({
            "number": number,
            "textbook": ref_item,
            "note": note_item,
            "pairs": len(pairs),
            "conflicts": conflicts,
        })
    return results
