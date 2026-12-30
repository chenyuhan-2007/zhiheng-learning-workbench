"""Review-oriented validation pipeline adapted from the teammate project.

It reconstructs complete note units before alignment and filters structural
lines that should not participate in semantic comparison. The actual semantic
prediction remains the current project's BiLSTM + logic features + BGE recall.
"""
from __future__ import annotations

import re
from typing import Any

from . import db
from . import note_quality
from . import services
from .knowledge import split_sentences
from .semantic import best_alignment


ALIGN_MIN_SCORE = 0.45


HEADER_HINTS = (
    "日期：",
    "课程：",
    "课题：",
    "姓名：",
    "学号：",
    "班级：",
    "康奈尔笔记",
    "线索栏",
    "笔记栏",
    "总结栏",
)
CIRCLED = (
    "\u2460\u2461\u2462\u2463\u2464\u2465\u2466\u2467\u2468\u2469"
    "\u246a\u246b\u246c\u246d\u246e\u246f\u2470\u2471\u2472\u2473"
    "\u2776\u2777\u2778\u2779\u277a\u277b\u277c\u277d\u277e\u277f"
)
NUMBERING = re.compile(
    rf"^(?:[{CIRCLED}]+|[0-9０-９]{{1,2}}[.．、)）]"
    rf"|[(（][0-9０-９]{{1,2}}[)）])\s*"
)
SENTENCE_TAILS = ("。", "！", "；", "…", "...", "」", "”")
UNIT_ENDS = ("。", "！", "？", "；", "…", "...")
UNIT_PARTS = re.compile(r"[^。！？；…]+[。！？；…]?")
UNIT_BREAK_LABEL = re.compile(
    r"^(?:线索栏|笔记栏|总结栏|康奈尔笔记|日期|课程|科目|课题|姓名|学号|班级)"
)
FUNCTION_WORDS = re.compile(
    r"(?:的|是|在|了|而|由|为|和|与|或|有|不|负责|包括|表示|"
    r"通过|用于|属于|因为|所以|可以|需要)"
)


def strip_numbering(sentence: str) -> str:
    return NUMBERING.sub("", str(sentence or "").strip())


def visible_len(text: str) -> int:
    return len(
        re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", str(text or ""))
    )


def is_header_line(sentence: str) -> bool:
    text = str(sentence or "").strip()
    if not any(character.isalpha() for character in text):
        return True
    if any(hint in text for hint in HEADER_HINTS):
        return True
    compact = re.sub(r"[\s:：/／.\-]", "", text)
    return compact.isdigit() and len(compact) <= 8


def looks_like_paste(unit: str) -> bool:
    """Detect OCR rows that concatenated short table cells."""
    if re.search(r"[，。；：！？、]", unit):
        return False
    if visible_len(unit) < 12:
        return False
    return FUNCTION_WORDS.search(unit) is None


def note_units(text: str) -> list[str]:
    """Teammate final note segmentation: merge wrapped lines, split by end."""
    blocks: list[str] = []
    buffer: list[str] = []
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        core = strip_numbering(line)
        if is_header_line(line) or UNIT_BREAK_LABEL.match(core):
            if buffer:
                blocks.append("".join(buffer))
                buffer = []
            continue
        heading = bool(NUMBERING.match(line))
        if heading:
            if buffer:
                blocks.append("".join(buffer))
                buffer = []
            # Keep numbered note paragraphs as content, but discard the
            # numbering itself. Pure headings are removed later by unit_role.
            if core:
                buffer.append(core)
            continue
        buffer.append(core)
    if buffer:
        blocks.append("".join(buffer))

    units: list[str] = []
    for block in blocks:
        for part in UNIT_PARTS.findall(block):
            part = part.strip()
            if visible_len(part) >= 6:
                units.append(part)
    return units


def unit_role(unit: str) -> str | None:
    """Teammate final comparison gate before sentence alignment."""
    if is_header_line(unit):
        return "页眉页码"
    core = strip_numbering(unit)
    span = visible_len(core)
    if span < 6:
        return "过短"
    if (
        core.count("（") + core.count("(")
        != core.count("）") + core.count(")")
    ):
        return "残片"
    if (
        not core.rstrip().endswith(UNIT_ENDS)
        and span < 12
    ):
        return "片段"
    if looks_like_paste(core):
        return "表格拼贴"
    if core.rstrip().endswith(("？", "?", "吗")):
        return "提问"
    verdict = note_quality.classify(core)
    if verdict:
        label, probability = verdict
        if str(label) == "问题" and probability >= 0.60:
            return "提问"
        if str(label) == "噪声" and probability >= 0.70:
            return "噪声行"
    return None


def _add_check_from_record(
    result: dict[str, Any],
    *,
    method: str,
    subject_id: int | None,
) -> int:
    aligned = str(
        result.get("aligned_textbook")
        or result.get("textbook")
        or ""
    )
    note_sentence = str(result.get("note") or "")
    rule_details = list(
        (result.get("rule") or {}).get("details") or []
    )
    label = int(result.get("label") or 0)
    status = "待确认" if label == 1 else "确认一致"
    return db.add_check(
        textbook=aligned,
        note=note_sentence,
        aligned_textbook=aligned,
        label=label,
        diff_type=str(result.get("diff_type") or "无"),
        confidence=float(result.get("confidence") or 0.0),
        method=str(result.get("method") or method),
        rule_details=rule_details,
        model_details={
            "logreg": result.get("logreg"),
            "mlp": result.get("mlp"),
            "deep": result.get("deep"),
            "roberta": result.get("roberta"),
            "pair": result.get("pair"),
            "excerpt": result.get("excerpt"),
            "vector": result.get("vector"),
            "concept_swap": result.get("concept_swap"),
            "diff_hint": result.get("diff_hint"),
            "retrieval_score": result.get("retrieval_score"),
            "retrieval_candidates": result.get(
                "retrieval_candidates", []
            ),
            "依据": result.get("basis"),
            "nli_label": result.get("nli_label"),
            "source": "teammate-validation-and-review",
        },
        status=status,
        subject_id=subject_id,
        basis=str(result.get("basis") or ""),
        nli_label=str(result.get("nli_label") or ""),
        similarity=float(result.get("similarity") or 0.0),
    )


def validate_materials_for_review(
    reference_material_id: int,
    note_material_id: int,
    *,
    service,
    method: str = "通用模型",
) -> dict[str, Any]:
    """Run the automatic validation stage before human review."""
    reference = db.get_material(int(reference_material_id))
    note = db.get_material(int(note_material_id))
    if not reference or not note:
        raise ValueError("参考资料或个人笔记不存在。")
    units = note_units(str(note.get("content") or ""))
    filtered: dict[str, int] = {}
    kept_units: list[str] = []
    for unit in units:
        reason = unit_role(unit)
        if reason:
            filtered[reason] = filtered.get(reason, 0) + 1
        else:
            kept_units.append(unit)

    textbook_sentences = split_sentences(
        str(reference.get("content") or "")
    )
    check_ids: list[int] = []
    aligned_count = 0
    skipped_low_alignment = 0
    for unit in kept_units:
        aligned, candidates = best_alignment(
            unit, textbook_sentences
        )
        best_score = candidates[0][1] if candidates else 0.0
        if not aligned or best_score < ALIGN_MIN_SCORE:
            skipped_low_alignment += 1
            continue
        result = service.predict(
            aligned, unit, method=method
        )
        # 语义结论统一由“通用配对模型 + 结构规则 + 公开语义模型”这一条链给出，
        # 原来的融合模型（roberta / 双塔相似度）不再参与判定。
        judged = services._judge_pair(service, str(aligned or ""), unit)
        result["label"] = judged["label"]
        result["diff_type"] = judged["diff_type"]
        result["confidence"] = judged["confidence"]
        result["method"] = "通用模型"
        result["basis"] = judged["basis"]
        result["nli_label"] = judged["nli_label"]
        result["similarity"] = judged["similarity"]
        result["rule"] = {"details": judged["rule_details"]}
        result["textbook"] = aligned
        result["aligned_textbook"] = aligned
        result["note"] = unit
        result["retrieval_score"] = round(
            float(best_score), 4
        )
        result["retrieval_candidates"] = [
            {
                "textbook": candidate,
                "score": round(float(score), 4),
            }
            for candidate, score in candidates
        ]
        check_ids.append(
            _add_check_from_record(
                result,
                method=method,
                subject_id=reference.get("subject_id"),
            )
        )
        aligned_count += 1

    checks = [
        item
        for item in db.list_checks()
        if int(item["id"]) in set(check_ids)
    ]
    suspicious = [
        item for item in checks if int(item.get("label") or 0) == 1
    ]
    return {
        "check_ids": check_ids,
        "note_unit_count": len(units),
        "kept_unit_count": len(kept_units),
        "filtered_reasons": filtered,
        "aligned_count": aligned_count,
        "skipped_low_alignment": skipped_low_alignment,
        "consistent_count": len(checks) - len(suspicious),
        "suspicious_count": len(suspicious),
        "pending_review_count": sum(
            1
            for item in suspicious
            if item.get("status") == "待确认"
        ),
    }


def review_progress(
    validation_stats: dict[str, Any],
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Gate tree generation until every suspicious item is reviewed."""
    expected_checks = int(
        validation_stats.get("aligned_count") or 0
    )
    expected_suspicious = int(
        validation_stats.get("suspicious_count") or 0
    )
    suspicious = [
        item
        for item in checks
        if int(item.get("label") or 0) == 1
    ]
    pending = [
        item
        for item in suspicious
        if item.get("status") == "待确认"
    ]
    integrity_ok = (
        expected_checks > 0
        and len(checks) == expected_checks
        and len(suspicious) == expected_suspicious
    )
    return {
        "integrity_ok": integrity_ok,
        "expected_checks": expected_checks,
        "found_checks": len(checks),
        "expected_suspicious": expected_suspicious,
        "found_suspicious": len(suspicious),
        "reviewed_suspicious": len(suspicious) - len(pending),
        "pending_count": len(pending),
        "complete": (
            integrity_ok
            and len(pending) == 0
        ),
    }
