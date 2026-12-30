from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pandas as pd

from . import db
from .config import MATERIALS_DIR
from .data_io import read_text_file
from .embedding_similarity import (
    organize_knowledge_with_bge,
)
from .exam_summary import (
    is_calculation_question,
    is_valid_question_term,
    normalize_question_term,
    summarize_question,
)
from .knowledge import (
    extract_knowledge,
    extract_knowledge_from_structure,
    split_sentences,
)
from .layout import rebuild_text as rebuild_ocr_layout
from .layout import reflow_ordered_text
from .llm import LLMClient, LLMConfig
from .questions import generate_questions, knowledge_summary, parse_exam_text
from .semantic import (
    SPAN_EVIDENCE_TYPE,
    SemanticService,
    _extract_numbers,
    best_alignment,
    content_terms,
    ngram_jaccard,
    textbook_windows,
)
from .fusion import VERDICT_CONSISTENT, VERDICT_INCONSISTENT, VERDICT_NOT_COVERED, decide
from .item_compare import align_clauses, numbered_items
from .text_units import (
    LONG_UNIT_CHARS,
    WINDOW_MIN_COVERAGE,
    coverage,
    note_units,
    unit_role,
    visible_len,
)
from . import nli_transformer
from . import vector_compare
from .train import ensure_models


# 笔记句子与课本句子的最低对齐分：低于此值说明课本没有对应内容，不参与语义校验。
ALIGN_MIN_SCORE = 0.45


def _judge_pair(
    service: SemanticService,
    aligned: str,
    unit: str,
    nli: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """单句对的判定：配对模型 + 结构规则 + 公开 NLI 融合，返回结论与展示需要的各分量。"""
    result = service.predict(aligned, unit, method="通用模型")
    if nli is None:
        if nli_transformer.available():
            nli = nli_transformer.judge_batch([(aligned, unit)])[0]
        else:
            nli = {"available": False, "label": "", "confidence": 0.0, "probabilities": {}}
    rule_types = {
        str(row.get("type")) for row in (result["rule"]["details"] or []) if row.get("type")
    }
    similarity = 0.0
    try:
        space = vector_compare.get_compare_space()
        if space.ready:
            similarity = float(space.similarity(aligned, unit))
    except Exception:
        similarity = 0.0
    verdict, basis = decide(
        bool(result["label"]),
        nli,
        ngram_jaccard(aligned, unit, 2),
        len(content_terms(aligned) & content_terms(unit)),
        rule_types=rule_types,
        numbers_same=Counter(_extract_numbers(aligned)) == Counter(_extract_numbers(unit)),
        similarity=similarity,
        strong_evidence=(
            SPAN_EVIDENCE_TYPE in str(result.get("diff_type") or "")
            or "位置互换" in str(result.get("diff_type") or "")
        ),
    )
    return {
        "verdict": verdict,
        "basis": basis,
        "label": 1 if verdict == VERDICT_INCONSISTENT else 0,
        "diff_type": (
            (
                result["diff_type"]
                if result["diff_type"] and result["diff_type"] != "无"
                else "语义不同"
            )
            if verdict == VERDICT_INCONSISTENT
            else ("课件未涉及" if verdict == VERDICT_NOT_COVERED else "语义相同")
        ),
        "confidence": float(result["confidence"]),
        "rule_details": result["rule"]["details"],
        "nli_label": (
            f"{nli['label']} {float(nli['confidence']):.2f}" if nli.get("available") else ""
        ),
        "similarity": round(similarity, 4),
        "model_details": {
            "logreg": result["logreg"],
            "mlp": result["mlp"],
            "deep": result.get("deep"),
            "依据": basis,
        },
    }


def _batch_by_numbered_items(
    textbook: dict[str, Any],
    note: dict[str, Any],
    service: SemanticService,
) -> list[int] | None:
    """两侧都能解析出编号条目时，按编号整条配对、逐小句判定；不适用返回 None。

    一条笔记 200~300 字，配对模型训练样本是 10~90 字的单句，整条直接丢进去概率会乱跳。
    这里按编号整条配对后切成小句逐句比，任一句判不一致就把整条判成不同，并把冲突句记进依据。
    """
    ref_items = numbered_items(textbook.get("content") or "")
    note_items = numbered_items(note.get("content") or "")
    shared = sorted(set(ref_items) & set(note_items))
    if len(shared) < 3:
        return None

    plan = [(number, align_clauses(ref_items[number], note_items[number])) for number in shared]
    flat_pairs = [pair for _number, pairs in plan for pair in pairs]
    if flat_pairs and nli_transformer.available():
        nli_results = nli_transformer.judge_batch(flat_pairs)
    else:
        nli_results = [
            {"available": False, "label": "", "confidence": 0.0, "probabilities": {}}
            for _ in flat_pairs
        ]

    created: list[int] = []
    cursor = 0
    for number, pairs in plan:
        conflicts: list[dict[str, Any]] = []
        for aligned, clause in pairs:
            outcome = _judge_pair(service, aligned, clause, nli_results[cursor])
            cursor += 1
            if outcome["verdict"] == VERDICT_INCONSISTENT:
                conflicts.append({"clause": clause, "aligned": aligned, **outcome})

        if conflicts:
            first = max(conflicts, key=lambda item: item["confidence"])
            label, diff_type, confidence = 1, first["diff_type"], first["confidence"]
            basis = f"第{number}条 · 冲突处在：{first['clause'][:40]}"
            rule_details, nli_label = first["rule_details"], first["nli_label"]
            similarity, aligned_textbook = first["similarity"], first["aligned"]
        else:
            label, diff_type, confidence = 0, "语义相同", 1.0
            basis, rule_details, nli_label = f"第{number}条 · 逐句一致", [], ""
            aligned_textbook = ref_items[number]
            # 判相同也要给出词向量相似度：整条笔记 vs 整条课件，供卡片显示真实数值。
            similarity = 0.0
            try:
                space = vector_compare.get_compare_space()
                if space.ready:
                    similarity = float(
                        space.similarity(ref_items[number], note_items[number])
                    )
            except Exception:
                similarity = 0.0

        created.append(
            db.add_check(
                textbook=ref_items[number],
                note=note_items[number],
                aligned_textbook=aligned_textbook,
                label=label,
                diff_type=diff_type,
                confidence=confidence,
                method="通用模型",
                rule_details=rule_details,
                model_details={"依据": basis},
                subject_id=note.get("subject_id") or textbook.get("subject_id"),
                basis=basis,
                nli_label=nli_label,
                similarity=similarity,
            )
        )
    return created


def _clean_answer(text: str) -> str:
    return re.sub(r"[\s，。；：、,.!?！？（）()\"'“”‘’]", "", str(text)).lower()


def _strip_question_markup(text: str) -> str:
    value = str(text or "")
    value = re.sub(r"(?m)^\s*~~[^\n]*$", "", value)
    value = value.replace("^^", "")
    value = re.sub(r"(?m)^\s*[A-D]\s*$", "", value)
    return re.sub(r"[ \t]+", " ", value).strip()


def _option_map(options: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for option in options:
        match = re.match(r"^\s*([A-Da-d])\s*[\.、．:：]\s*(.+)$", option)
        if match:
            mapping[match.group(1).upper()] = match.group(2).strip()
    return mapping


def _derive_exam_statement(question: dict[str, Any]) -> str:
    raw_stem = str(question.get("stem") or "").strip()
    stem = re.sub(r"[ \t\u3000]+", " ", raw_stem)
    answer = str(question.get("answer") or "").strip()
    options = _option_map(question.get("options") or [])
    answer_letter = answer[:1].upper()
    answer_text = options.get(answer_letter, answer)
    negative = bool(
        re.search(r"不是|不属于|不正确|错误|不包括|不需要|不能|除外", stem)
    )
    if negative and options:
        topic = stem
        topic = re.sub(
            r"^(?:下面各项中|下列各项中|下列|以下各项中)[，,、\s]*",
            "",
            topic,
        )
        topic_match = re.search(
            r"(?:关于|对于|对|有关)(.+?)(?:的(?:说法|叙述|描述|操作|工作|"
            r"过程|目的|特点|要求|关系)|中[，,]|[，,]|。|？|\?|$)",
            topic,
        )
        if topic_match:
            topic = topic_match.group(1).strip("，, ")
        else:
            found = re.search(
                r"(?:不是|不属于|不正确|错误|不包括|不需要|不能)(.+?)(?:[。？?]|$)",
                topic,
            )
            if found:
                topic = found.group(1).strip("，, ")
            responsibility = re.match(
                r"由(.+?)(?:完成|负责|处理)",
                topic,
            )
            if responsibility:
                topic = (
                    f"{responsibility.group(1).strip()}的职责"
                )
        true_alternatives = [
            text for letter, text in options.items() if letter != answer_letter
        ]
        if true_alternatives:
            return (
                f"关于“{topic or '该知识点'}”，应了解："
                + "；".join(true_alternatives[:4])
            )
    blank_pattern = re.compile(r"_{2,}|＿{2,}|[ \t\u3000]{3,}")
    if blank_pattern.search(raw_stem):
        statement = blank_pattern.sub(" ____BLANK____ ", raw_stem, count=1)
        statement = re.sub(r"[ \t\u3000]+", " ", statement)
        statement = re.sub(
            r"\s*____BLANK____\s*", answer_text, statement, count=1
        )
        return statement.rstrip("。；") + "。"
    if options and answer_text and answer_text not in stem:
        cleaned = stem.rstrip("。？? ")
        return f"{cleaned}：{answer_text}。"
    if options and answer_text:
        return answer_text.rstrip("。；") + "。"
    return stem


def _answer_option_text(question: dict[str, Any]) -> str:
    answer = str(question.get("answer") or "").strip()
    options = _option_map(question.get("options") or [])
    return options.get(answer[:1].upper(), answer)


EXAM_BLANK_RE = re.compile(
    r"_{2,}|＿{2,}|[（(]\s*[）)]|[ \t\u3000]{3,}"
)


def _answer_anchored_term(
    question: dict[str, Any],
    answer_text: str,
) -> str:
    """Create a short topic by filling the blank with the correct option."""
    raw_stem = str(question.get("stem") or "").replace("^^", "")
    answer_text = _strip_question_markup(answer_text)
    if (
        not raw_stem
        or not answer_text
        or answer_text in {"未提供", "未标注", "未知"}
        or re.search(
            r"不是|不属于|不正确|错误|不包括|不需要|不能|除外",
            raw_stem,
        )
    ):
        return ""
    blank = EXAM_BLANK_RE.search(raw_stem)
    if not blank:
        return ""
    before = raw_stem[: blank.start()].strip(" ，,：:。；;")
    after = raw_stem[blank.end() :].strip(" ，,：:。；;")
    before = re.sub(
        r"(?:是由|由|是|需要|应该|应当|可以|能够|通过|采用)$",
        "",
        before,
    ).strip()
    connector = (
        "与"
        if before.endswith(("与", "和"))
        else ""
    )
    context = re.split(r"[，,。；;]", before)[-1]
    context = re.sub(
        r"^.*?(?:系统在接到用户关于|用户关于|对于|关于|在|对)",
        "",
        context,
    ).strip("的与和把将被")
    if len(context) > 12:
        context = context[-12:]
    suffix = re.split(
        r"(?:后|时|过程中|，|,|。|；|;|就|则|便|可|会|需要|是)",
        after,
        maxsplit=1,
    )[0].strip("的了")
    if len(suffix) > 5:
        suffix = suffix[:5]
    suffix_is_verb = bool(
        re.match(
            r"^(?:确定|完成|进行|采用|实现|密切|共同|"
            r"负责|提供|用于|需要|可以|能够)",
            suffix,
        )
    )
    if context and (
        len(answer_text) >= 3
        or suffix_is_verb
        or (not suffix and len(context) >= 4)
    ):
        if connector:
            candidate = f"{context}{connector}{answer_text}"
        elif len(context) >= 4:
            candidate = f"{context}：{answer_text}"
        else:
            candidate = f"{context}{answer_text}"
    elif context:
        candidate = (
            f"{context}{connector}{answer_text}{suffix}"
        )
    else:
        candidate = f"{answer_text}{suffix}"
    candidate = re.sub(
        r"(?:操作命令|命令后|方法中|方法|过程中)$",
        "",
        candidate,
    ).strip(" ：:，,。；;")
    return candidate[:22]


def _infer_exam_term(
    question: dict[str, Any],
    statement: str,
) -> str:
    explicit = str(question.get("knowledge_point") or "").strip()
    if explicit and explicit not in {"未标注", "未知", "无"}:
        return explicit[:24]
    about = re.search(r"关于“(.+?)”", statement)
    if about:
        return about.group(1).strip()[:24]
    stem = re.sub(
        r"_{2,}|[ \t\u3000]{3,}", "（ ）", str(question.get("stem") or "")
    )
    stem = _strip_question_markup(stem)
    negative = re.search(
        r"(?:不是|不属于|不正确|错误|不包括|不需要|不能)(.+?)(?:[。？?]|$)",
        stem,
    )
    candidate = ""
    if negative:
        candidate = negative.group(1)
    else:
        cleaned = re.sub(
            r"^(?:(?:下列|以下|下面)各项中|下列|以下|下面|"
            r"选项中|选项|关于|对于|对|在|按|若|当)[，,、\s]*",
            "",
            stem,
        ).strip()
        candidate = re.split(
            r"[，,。？?；;]|是|由|采用|属于|包括|用于|需要|应该|可以",
            cleaned,
            maxsplit=1,
        )[0]
        if len(candidate) < 3:
            action = re.search(
                r"(?:关于|对于)?([A-Za-z\u4e00-\u9fff0-9（）()·\-]{2,24})"
                r"(?:的|中|时|与|和)(?:说法|叙述|描述|操作|工作|过程|目的|特点|要求)",
                stem,
            )
            candidate = action.group(1) if action else candidate
    candidate = re.sub(
        r"^(?:(?:下列|以下|下面)各项中|选项中|选项|"
        r"下列|以下|下面|关于|对于|对|在|按|若|当)[，,、\s]*",
        "",
        candidate,
    ).strip(" ：:，,。；;的")
    candidate = re.sub(
        r"(?:通常|一般|主要|可以|需要|采用|使用)$",
        "",
        candidate,
    ).strip()
    if candidate in {"的是", "知识点", "说法", "叙述"}:
        candidate = ""
    if 2 <= len(candidate) <= 24 and not re.fullmatch(
        r"[\d\s.,，%+\-—/]+", candidate
    ):
        if len(candidate) < 4 or re.match(
            r"^(?:要|若|如果|下列|以下|关于|对于)",
            candidate,
        ):
            stem_term = re.sub(
                r"^(?:(?:下列|以下|下面)各项中|选项中|选项|"
                r"下列|以下|下面)[，,、\s]*",
                "",
                stem,
            ).strip(" ，,。；;？?")
            if len(stem_term) >= 4:
                return stem_term[:28]
        return candidate
    stem_term = re.sub(
        r"^(?:(?:下列|以下|下面)各项中|选项中|选项|"
        r"下列|以下|下面)[，,、\s]*",
        "",
        stem,
    ).strip(" ，,。；;？?")
    if len(stem_term) >= 4:
        return stem_term[:28]
    section = str(question.get("section") or "").strip()
    return f"{section}知识点" if section else "习题知识点"


def _looks_like_exam_question(question: dict[str, Any]) -> bool:
    stem = re.sub(r"\s+", " ", str(question.get("stem") or "")).strip()
    options = question.get("options") or []
    answer = str(question.get("answer") or "").strip()
    explanation = str(question.get("explanation") or "").strip()
    if len(stem) < 6:
        return False
    if re.match(r"^(?:19|20)\d{2}[.\-/]", stem):
        return False
    if re.fullmatch(r"[\d\s.,，%+\-—/]+", stem):
        return False
    if len(options) >= 2:
        return True
    if answer and answer not in {"未提供", "未标注", "未知"}:
        return True
    if re.search(
        r"[？?]|_{2,}|（\s*）|简述|说明|解释|判断|选择|计算|写出|列举|为什么|哪一|什么",
        stem,
    ):
        return True
    if explanation and explanation != "请结合教材原文复核。":
        return True
    return False


def _refine_knowledge_with_llm(
    candidates: list[dict[str, Any]],
    material_title: str,
) -> list[dict[str, Any]] | None:
    client = LLMClient(LLMConfig.from_env())
    if not client.configured or not candidates:
        return None
    try:
        result = client.summarize_knowledge_tree(candidates)
    except Exception:
        return None
    topics = result.get("topics") or []
    if not topics:
        return None
    candidate_by_source: dict[str, dict[str, Any]] = {}
    for index, candidate in enumerate(candidates, start=1):
        raw_ids = candidate.get("source_ids") or []
        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        source_id = str(raw_ids[0]) if raw_ids else f"K{index:03d}"
        candidate_by_source[source_id] = candidate
    refined: list[dict[str, Any]] = []
    for topic_index, topic in enumerate(topics, start=1):
        title = str(topic.get("title") or material_title or "知识主题").strip()
        for point in topic.get("points") or []:
            cited = [str(value) for value in point.get("source_ids") or []]
            supporting = [
                candidate_by_source[value]
                for value in cited
                if value in candidate_by_source
            ]
            if not supporting:
                continue
            evidence = "；".join(
                str(item.get("key_sentence") or item.get("explanation") or "")
                .strip("。；; ")
                for item in supporting
                if str(item.get("key_sentence") or item.get("explanation") or "").strip()
            )
            cluster_score = sum(
                float(item.get("cluster_score") or 0.0)
                for item in supporting
            ) / len(supporting)
            source_pages = sorted(
                {
                    int(item.get("source_page") or 0)
                    for item in supporting
                    if int(item.get("source_page") or 0) > 0
                }
            )
            source_block_ids = list(
                dict.fromkeys(
                    block_id
                    for item in supporting
                    for block_id in (item.get("source_block_ids") or [])
                )
            )
            refined.append(
                {
                    "term": str(point.get("term") or title).strip(),
                    "explanation": str(point.get("text") or "").strip(),
                    "key_sentence": evidence or str(point.get("text") or "").strip(),
                    "category": title,
                    "part_of_speech": "知识主题",
                    "example": "",
                    "topic_id": topic_index,
                    "importance": str(
                        point.get("importance")
                        or topic.get("importance")
                        or "一般了解"
                    ),
                    "cluster_score": round(cluster_score, 2),
                    "generation_mode": "规则抽取+BGE句向量聚类+GLM来源校验整理",
                    "source_ids": cited,
                    "source_page": source_pages[0] if source_pages else 0,
                    "source_pages": source_pages,
                    "source_block_ids": source_block_ids,
                    "knowledge_type": (
                        supporting[0].get("knowledge_type") or "待复核"
                    ),
                    "needs_review": True,
                }
            )
    return refined or None


def _material_structured_pages(
    material: dict[str, Any],
) -> list[dict[str, Any]]:
    raw_meta = material.get("ocr_meta")
    if isinstance(raw_meta, str):
        try:
            raw_meta = json.loads(raw_meta or "[]")
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_meta, list):
        return []
    pages = [
        item
        for item in raw_meta
        if isinstance(item, dict) and isinstance(item.get("blocks"), list)
    ]
    return pages


def _content_with_recovered_layout(
    material: dict[str, Any],
) -> str:
    """Recover image/note line order without changing structured PPT/PDF data."""
    content = str(material.get("content") or "").strip()
    raw_meta = material.get("ocr_meta")
    if isinstance(raw_meta, str):
        try:
            raw_meta = json.loads(raw_meta or "[]")
        except json.JSONDecodeError:
            return content
    if not isinstance(raw_meta, list) or not raw_meta:
        return content
    # Structured PDF/PPT metadata has nested blocks. Image OCR metadata is a
    # flat list of text boxes and can be safely reordered by the layout helper.
    if any(
        isinstance(item, dict) and isinstance(item.get("blocks"), list)
        for item in raw_meta
    ):
        return content
    # Image OCR content is already ordered per uploaded page. Re-running the
    # geometric layout on flattened metadata from multiple pages would overlap
    # their coordinate systems and interleave unrelated sections.
    if content:
        return reflow_ordered_text(content)
    rebuilt = rebuild_ocr_layout(raw_meta)
    return rebuilt.strip()


def _filter_auxiliary_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply only high-confidence title/fragment vetoes before BGE clustering."""
    if len(candidates) <= 1:
        return candidates
    try:
        from .auxiliary_quality import is_fragment_term

        kept = [
            item
            for item in candidates
            if not is_fragment_term(str(item.get("term") or ""))
        ]
        # A conservative filter must never silently erase a whole document.
        return kept or candidates
    except Exception:
        return candidates


def _ocr_average_confidence(
    material: dict[str, Any],
) -> float | None:
    raw_meta = material.get("ocr_meta")
    if isinstance(raw_meta, str):
        try:
            raw_meta = json.loads(raw_meta or "[]")
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_meta, list):
        return None
    values: list[float] = []
    stack = list(raw_meta)
    while stack:
        item = stack.pop()
        if not isinstance(item, dict):
            continue
        for key in ("blocks", "lines"):
            nested = item.get(key)
            if isinstance(nested, list):
                stack.extend(nested)
        if item.get("confidence") is not None:
            try:
                values.append(float(item["confidence"]))
            except (TypeError, ValueError):
                pass
    return sum(values) / len(values) if values else None


def extract_material_knowledge(
    material: dict[str, Any],
    *,
    use_llm: bool = False,
) -> list[dict[str, Any]]:
    """Extract knowledge from notes/reference text or question banks."""
    content = _content_with_recovered_layout(material)
    if not content:
        return []
    structured_pages = _material_structured_pages(material)
    structured_candidates = (
        extract_knowledge_from_structure(structured_pages)
        if structured_pages
        else []
    )
    if structured_candidates:
        structured_candidates = _filter_auxiliary_candidates(
            structured_candidates
        )
        organized = organize_knowledge_with_bge(
            structured_candidates
        )
        if use_llm:
            refined = _refine_knowledge_with_llm(
                organized, str(material.get("title") or "")
            )
            if refined:
                return refined
        return organized

    # Preserve the caret structure for parse_exam_text while removing any
    # inline markup from human-readable fields.
    parsed_questions = parse_exam_text(content)
    valid_questions = [
        question
        for question in parsed_questions
        if _looks_like_exam_question(question)
    ]
    strong_question_count = sum(
        bool(question.get("options"))
        or str(question.get("answer") or "")
        not in {"", "未提供", "未标注"}
        for question in valid_questions
    )
    kind = str(material.get("kind") or "")
    explicit_exam_cues = bool(
        re.search(
            r"(?:单项选择题|多项选择题|判断题|填空题|简答题|"
            r"参考答案|答案\s*[:：]|解析\s*[:：]|知识点\s*[:：])",
            content,
        )
        or re.search(
            r"(?m)^\s*(?:~~\d+\||\^\^)",
            content,
        )
    )
    should_use_question_bank = (
        len(valid_questions) >= 2
        and (
            kind in {"试卷", "题库"}
            or (
                explicit_exam_cues
                and strong_question_count >= 2
            )
        )
    )
    if should_use_question_bank:
        candidates: list[dict[str, Any]] = []
        for question_index, question in enumerate(valid_questions, start=1):
            explicit_explanation = str(
                question.get("explanation") or ""
            ).strip()
            if explicit_explanation == "请结合教材原文复核。":
                explicit_explanation = ""
            statement = (
                explicit_explanation
                or _derive_exam_statement(question)
            ).strip()
            statement = _strip_question_markup(statement)
            if not statement:
                continue
            stem = re.sub(
                r"\s+", " ", str(question.get("stem") or "")
            ).strip()
            stem = _strip_question_markup(stem)
            answer_text = _answer_option_text(question)
            if (
                answer_text in {"未提供", "未标注", "未知"}
                and not explicit_explanation
            ):
                continue
            if is_calculation_question(
                question,
                answer_text or explicit_explanation,
            ):
                continue
            summary = summarize_question(
                question,
                answer_text,
            )
            if summary is not None:
                term, statement = summary
            else:
                inferred_term = _strip_question_markup(
                    _infer_exam_term(question, statement)
                )
                anchored_term = _answer_anchored_term(
                    question,
                    answer_text,
                )
                term = (
                    anchored_term
                    if (
                        anchored_term
                        and (
                            not inferred_term
                            or inferred_term in {
                                "的是",
                                "知识点",
                                "说法",
                                "叙述",
                            }
                            or len(inferred_term) > 10
                            or EXAM_BLANK_RE.search(inferred_term)
                        )
                    )
                    else inferred_term
                )
            term = normalize_question_term(term)
            if not is_valid_question_term(term):
                continue
            section = _strip_question_markup(
                str(question.get("section") or "")
            )
            if not re.match(
                r"^(?:第[一二三四五六七八九十0-9]+章|"
                r"\d+(?:\.\d+)*|习题|题库)",
                section,
            ):
                section = "习题提炼"
            candidates.append(
                {
                    "term": term,
                    "explanation": statement.rstrip("。；;") + "。",
                    "key_sentence": (
                        f"原题：{stem}\n答案："
                        f"{answer_text or question.get('answer') or '未提供'}"
                    ),
                    "category": section or "习题提炼",
                    "part_of_speech": "习题知识点",
                    "example": stem,
                    "rule_score": (
                        4.8
                        if question.get("options")
                        else 3.8
                    ),
                    "source_hint": "习题答案解析",
                    "source_ids": [f"Q{question_index:03d}"],
                }
            )
        organized = organize_knowledge_with_bge(candidates)
        for item in organized:
            item["generation_mode"] = "习题解析+BGE句向量聚类"
        if use_llm:
            refined = _refine_knowledge_with_llm(
                organized, str(material.get("title") or "")
            )
            if refined:
                return refined
        return organized
    candidates = structured_candidates
    if not candidates:
        preserve_lines = (
            "图片文字识别"
            in str(material.get("source_type") or "")
            or str(material.get("kind") or "") == "笔记"
        )
        candidates = extract_knowledge(
            content,
            preserve_lines=preserve_lines,
        )
    candidates = _filter_auxiliary_candidates(candidates)
    organized = organize_knowledge_with_bge(candidates)
    if use_llm:
        refined = _refine_knowledge_with_llm(
            organized, str(material.get("title") or "")
        )
        if refined:
            return refined
    return organized


def ensure_material_knowledge(
    material_id: int,
    *,
    force: bool = False,
    use_llm: bool = False,
) -> int:
    """Create or refresh knowledge for a resource-center material."""
    material = db.get_material(material_id)
    if not material:
        return 0
    existing = [
        item
        for item in db.list_knowledge(subject_id=material.get("subject_id"))
        if item.get("material_id") == material_id
    ]
    if existing and not force:
        return len(existing)
    extracted = extract_material_knowledge(
        material, use_llm=use_llm
    )
    if not existing:
        if not extracted:
            return 0
        ids = db.replace_knowledge_for_material(
            material_id, material["title"], material["kind"], extracted
        )
        return len(ids)
    if extracted:
        ids = db.replace_knowledge_for_material(
            material_id, material["title"], material["kind"], extracted
        )
        return len(ids)

    existing_by_key = {
        (
            str(item.get("term") or "").strip().lower(),
            str(item.get("key_sentence") or "").strip(),
        ): item
        for item in existing
    }
    for item in extracted:
        key = (
            str(item.get("term") or "").strip().lower(),
            str(item.get("key_sentence") or "").strip(),
        )
        if key in existing_by_key:
            current = existing_by_key[key]
            db.update_knowledge(
                current["id"],
                explanation=item.get("explanation") or current["explanation"],
                category=item.get("category") or current.get("category") or "",
                part_of_speech=item.get("part_of_speech")
                or current.get("part_of_speech")
                or "",
                collocations=item.get("collocations")
                or current.get("collocations")
                or "",
                example=item.get("example") or current.get("example") or "",
            )
        else:
            initial_status = (
                "已确认"
                if int(material.get("trusted", 1) or 0) == 1
                else "待确认"
            )
            db.add_knowledge(
                material_id=material_id,
                term=item["term"],
                explanation=item["explanation"],
                key_sentence=item["key_sentence"],
                source_title=material["title"],
                source_kind=material["kind"],
                status=initial_status,
                category=item.get("category", ""),
                part_of_speech=item.get("part_of_speech", ""),
                collocations=item.get("collocations", ""),
                example=item.get("example", ""),
                topic_id=int(item.get("topic_id") or 0),
                importance=item.get("importance") or "一般了解",
                cluster_score=float(item.get("cluster_score") or 0),
                generation_mode=item.get("generation_mode") or "规则抽取",
                source_ids=item.get("source_ids") or [],
                source_page=int(item.get("source_page") or 0),
                source_block_ids=item.get("source_block_ids") or [],
                knowledge_type=item.get("knowledge_type") or "待复核",
                needs_review=bool(item.get("needs_review")),
            )
    return len(
        [
            item
            for item in db.list_knowledge(subject_id=material.get("subject_id"))
            if item.get("material_id") == material_id
        ]
    )


def repair_malformed_generated_questions() -> int:
    """Regenerate clearly malformed auto-generated questions in place."""
    repaired = 0
    for question in db.list_questions():
        explanation = str(question.get("explanation") or "")
        answer = str(question.get("answer") or "")
        stem = str(question.get("stem") or "")
        malformed = (
            explanation.count("答案：") >= 2
            or stem.count("________") > 1
            or len(stem) > 300
            or len(answer) > 800
            or "请结合教材原文复核" in stem
            or "的说法并不成立" in stem
            or "习题综合要点" in stem
            or re.fullmatch(r"\s*填空：\s*_+\s*。?\s*", stem) is not None
        )
        knowledge_id = question.get("knowledge_id")
        if not knowledge_id:
            continue
        knowledge = db.get_knowledge(int(knowledge_id))
        if not knowledge:
            db.delete_question(int(question["id"]))
            continue
        if not malformed:
            continue
        generated = generate_questions(
            knowledge, [question["qtype"]], variant=int(question["id"])
        )
        if not generated:
            db.delete_question(int(question["id"]))
            continue
        item = generated[0]
        db.update_question_content(
            int(question["id"]),
            stem=item["stem"],
            options=item.get("options") or [],
            answer=item["answer"],
            explanation=item["explanation"],
            source=item.get("source") or question.get("source") or "",
            difficulty=item.get("difficulty") or question.get("difficulty") or "基础",
        )
        repaired += 1
    return repaired


def grade_answer(question: dict[str, Any], user_answer: str) -> tuple[bool, float, str]:
    qtype = question["qtype"]
    correct = str(question["answer"]).strip()
    user = str(user_answer or "").strip()
    if qtype == "单项选择题":
        normalized_user = user.strip().upper()[:1]
        normalized_correct = correct.strip().upper()[:1]
        return (
            normalized_user == normalized_correct,
            1.0 if normalized_user == normalized_correct else 0.0,
            f"正确答案：{normalized_correct}",
        )
    if qtype == "填空题":
        a, b = _clean_answer(user), _clean_answer(correct)
        is_correct = bool(a) and (a == b or b in a or a in b)
        return (
            is_correct,
            1.0 if is_correct else 0.0,
            f"参考答案：{correct}",
        )
    if qtype == "判断题":
        true_values = {"正确", "对", "是", "true", "t", "√"}
        false_values = {"错误", "错", "否", "false", "f", "×"}
        user_value = user.strip().lower()
        correct_value = correct.strip().lower()
        normalized_user = (
            "正确"
            if user_value in true_values
            else ("错误" if user_value in false_values else user)
        )
        normalized_correct = (
            "正确"
            if correct_value in true_values
            else ("错误" if correct_value in false_values else correct)
        )
        is_correct = normalized_user == normalized_correct
        return (
            is_correct,
            1.0 if is_correct else 0.0,
            f"正确答案：{normalized_correct}",
        )
    if qtype == "计算题":
        correct_numbers = re.findall(r"-?\d+(?:\.\d+)?", correct)
        user_numbers = re.findall(r"-?\d+(?:\.\d+)?", user)
        if correct_numbers and user_numbers:
            is_correct = correct_numbers[-1] in user_numbers
            return (
                is_correct,
                1.0 if is_correct else 0.0,
                f"参考答案：{correct}",
            )
        similarity = ngram_jaccard(user, correct, n=2)
        return (
            similarity >= 0.32,
            round(similarity, 3),
            f"参考过程与答案：{correct}",
        )
    if qtype == "代码题":
        stop = {
            "def", "class", "return", "self", "if", "else", "for", "in",
            "and", "or", "not", "import", "from", "true", "false", "none",
        }
        correct_tokens = {
            token.lower()
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", correct)
            if token.lower() not in stop and len(token) > 1
        }
        user_tokens = {
            token.lower()
            for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", user)
            if token.lower() not in stop and len(token) > 1
        }
        coverage = (
            len(correct_tokens & user_tokens) / len(correct_tokens)
            if correct_tokens
            else 0.0
        )
        similarity = ngram_jaccard(user, correct, n=2)
        score = max(coverage, similarity)
        return (
            score >= 0.5,
            round(min(score, 1.0), 3),
            f"参考代码：\n{correct}",
        )
    if qtype == "流程题":
        similarity = ngram_jaccard(user, correct, n=2)
        return (
            similarity >= 0.35,
            round(similarity, 3),
            f"参考流程：{correct}",
        )
    similarity = ngram_jaccard(user, correct, n=2)
    is_correct = similarity >= 0.28 or (
        _clean_answer(correct) in _clean_answer(user) and len(_clean_answer(user)) >= 4
    )
    return is_correct, round(similarity, 3), f"参考要点：{correct}"


def batch_check_materials(
    textbook_material_id: int,
    note_material_id: int,
    method: str = "混合方案",
    service: SemanticService | None = None,
) -> list[int]:
    textbook = db.get_material(textbook_material_id)
    note = db.get_material(note_material_id)
    if not textbook or not note:
        raise ValueError("教材或笔记资料不存在。")
    service = service or ensure_models()
    # 先试“按编号整条配对 + 逐小句判定”：笔记和课件都是一条一条编号时，
    # 这是最贴近真实对照结构的方式；解析不出编号就走下面的句子级对齐。
    numbered = _batch_by_numbered_items(textbook, note, service)
    if numbered is not None:
        return numbered
    textbook_sentences = split_sentences(textbook["content"])
    # 笔记按“编号大点”整块切：一个大点一条，续行与子要点都并回该点，整点读完再比。
    units = note_units(note["content"])
    # 课件侧准备“相邻几句合并”的候选，只给长单元用；短句仍配课件单句，避免配到整段。
    windows = textbook_windows(textbook_sentences)
    window_only = [item for item in windows if item not in set(textbook_sentences)]
    pending: list[dict[str, Any]] = []
    for unit in units:
        if unit_role(unit):
            continue
        aligned, candidates = best_alignment(unit, textbook_sentences)
        best_score = candidates[0][1] if candidates else 0.0
        if (
            visible_len(unit) >= LONG_UNIT_CHARS
            and window_only
            and (best_score < ALIGN_MIN_SCORE or best_score + 0.05 < 0.75)
        ):
            window_aligned, window_scored = best_alignment(unit, window_only)
            window_score = window_scored[0][1] if window_scored else 0.0
            if (
                window_score >= ALIGN_MIN_SCORE
                and window_score > best_score + 0.03
                and coverage(unit, window_aligned) >= WINDOW_MIN_COVERAGE
            ):
                aligned, best_score = window_aligned, window_score
        if not aligned or best_score < ALIGN_MIN_SCORE:
            # 课本里没有对应句子：这条属于笔记独有内容，不做对错校验。
            continue
        pending.append({"textbook": aligned, "note": unit})

    # 公开中文 NLI 模型一次批量判定；模型缺席时完全退回现有判定。
    if pending and nli_transformer.available():
        nli_results = nli_transformer.judge_batch(
            [(item["textbook"], item["note"]) for item in pending]
        )
    else:
        nli_results = [
            {"available": False, "label": "", "confidence": 0.0, "probabilities": {}}
            for _ in pending
        ]

    created: list[int] = []
    for item, nli in zip(pending, nli_results):
        aligned, unit = item["textbook"], item["note"]
        # 语义判定统一走 D:\finally 那套：通用配对模型 + 结构规则 + 公开 NLI 融合。
        # 老工程自训的 BiLSTM / TF-IDF 模型不再参与判定。
        result = service.predict(aligned, unit, method="通用模型")
        method_used = "通用模型"
        rule_types = {
            str(item.get("type")) for item in (result["rule"]["details"] or []) if item.get("type")
        }
        numbers_same = Counter(_extract_numbers(aligned)) == Counter(_extract_numbers(unit))
        similarity = 0.0
        try:
            space = vector_compare.get_compare_space()
            if space.ready:
                similarity = float(space.similarity(aligned, unit))
        except Exception:
            similarity = 0.0
        verdict, basis = decide(
            bool(result["label"]),
            nli,
            ngram_jaccard(aligned, unit, 2),
            len(content_terms(aligned) & content_terms(unit)),
            rule_types=rule_types,
            numbers_same=numbers_same,
            similarity=similarity,
        )
        # 只记“语义是否相同”：1 = 不同，0 = 相同（含“课件没讲这件事”，不算错）。
        label = 1 if verdict == VERDICT_INCONSISTENT else 0
        if verdict == VERDICT_INCONSISTENT:
            diff_type = result["diff_type"] or "语义不同"
        elif verdict == VERDICT_NOT_COVERED:
            diff_type = "课件未涉及"
        else:
            diff_type = "语义相同"
        check_id = db.add_check(
            textbook=aligned,
            note=unit,
            aligned_textbook=aligned,
            label=label,
            diff_type=diff_type,
            confidence=result["confidence"],
            method=method_used,
            rule_details=result["rule"]["details"],
            model_details={
                "logreg": result["logreg"],
                "mlp": result["mlp"],
                "deep": result.get("deep"),
                "依据": basis,
            },
            subject_id=textbook.get("subject_id"),
            basis=basis,
            nli_label=(
                f"{nli['label']} {float(nli['confidence']):.2f}"
                if nli.get("available")
                else ""
            ),
            similarity=round(similarity, 4),
        )
        created.append(check_id)
    return created


def persist_generated_questions(
    knowledge_id: int,
    qtypes: list[str],
    variant: int = 0,
) -> list[int]:
    knowledge = db.get_knowledge(knowledge_id)
    if not knowledge:
        raise ValueError("知识点不存在。")
    if knowledge["status"] != "已确认":
        raise ValueError("只有“已确认”的知识点才能自动出题。")
    pool = [
        knowledge_summary(item)
        for item in db.list_knowledge(subject_id=knowledge.get("subject_id"))
        if item["id"] != knowledge_id
        and item["key_sentence"] != knowledge["key_sentence"]
        and (
            not knowledge.get("category")
            or item.get("category") == knowledge.get("category")
        )
    ][:12]
    generated = generate_questions(knowledge, qtypes, pool, variant=variant)
    ids: list[int] = []
    for question in generated:
        ids.append(
            db.add_question(
                knowledge_id=question.get("knowledge_id"),
                qtype=question["qtype"],
                stem=question["stem"],
                options=question.get("options") or [],
                answer=question["answer"],
                explanation=question["explanation"],
                source=question.get("source", ""),
                difficulty=question.get("difficulty", "基础"),
            )
        )
    return ids


def import_exam_text(text: str, subject_id: int | None = None) -> list[int]:
    from .cet_import import match_knowledge_id

    parsed = parse_exam_text(text)
    ids: list[int] = []
    for question in parsed:
        stored_stem = question["stem"]
        knowledge_point = question.get("knowledge_point") or ""
        if knowledge_point:
            stored_stem += f"\n【知识点：{knowledge_point}】"
        knowledge_id = match_knowledge_id(knowledge_point, subject_id=subject_id)
        ids.append(
            db.add_question(
                knowledge_id=knowledge_id,
                qtype=question["qtype"],
                stem=stored_stem,
                options=question.get("options") or [],
                answer=question.get("answer") or "未提供",
                explanation=question.get("explanation") or "请补充解析。",
                source=knowledge_point or "试卷导入",
                difficulty=question.get("difficulty") or "基础",
                subject_id=subject_id,
            )
        )
    return ids


def recommend_similar_question(question_id: int) -> int | None:
    question = db.get_question(question_id)
    if not question:
        return None
    knowledge_id = question.get("knowledge_id")
    if knowledge_id:
        knowledge = db.get_knowledge(knowledge_id)
        if knowledge and knowledge["status"] == "已确认":
            similar = generate_questions(
                knowledge,
                [question["qtype"]],
                variant=int(question_id) + 3,
            )
            if similar:
                item = similar[0]
                return db.add_question(
                    knowledge_id=knowledge_id,
                    qtype=item["qtype"],
                    stem=item["stem"],
                    options=item.get("options") or [],
                    answer=item["answer"],
                    explanation=item["explanation"],
                    source=item.get("source", ""),
                    difficulty=item.get("difficulty", "基础"),
                    subject_id=knowledge.get("subject_id"),
                )

    # Fallback for imported exam questions: find a confirmed knowledge point
    # from the same chapter or matching source tag.
    source_tag = re.sub(r"【知识点：|】", "", str(question.get("source") or ""))
    parent_subject = question.get("subject_id")
    candidates = db.list_knowledge("已确认", subject_id=parent_subject)
    chosen = None
    for item in candidates:
        if source_tag and source_tag != "试卷导入" and (
            source_tag in item["term"] or item["term"] in source_tag
        ):
            chosen = item
            break
    if chosen is None and candidates:
        chosen = candidates[0]
    if chosen is None:
        return None
    supported_types = {
        "单项选择题",
        "判断题",
        "填空题",
        "计算题",
        "流程题",
        "代码题",
        "简答题",
    }
    qtype = question["qtype"] if question["qtype"] in supported_types else "单项选择题"
    if qtype not in supported_types:
        qtype = "单项选择题"
    generated = generate_questions(chosen, [qtype], variant=int(question_id) + 5)
    if not generated:
        generated = generate_questions(chosen, ["单项选择题"], variant=int(question_id) + 5)
    item = generated[0]
    return db.add_question(
        knowledge_id=chosen["id"],
        qtype=item["qtype"],
        stem=item["stem"],
        options=item.get("options") or [],
        answer=item["answer"],
        explanation=item["explanation"],
        source=item.get("source", ""),
        difficulty=item.get("difficulty", "基础"),
        subject_id=parent_subject or chosen.get("subject_id"),
    )


def seed_demo_data(force: bool = False) -> dict[str, int]:
    created = {"materials": 0, "knowledge": 0, "questions": 0}
    if db.list_materials() and not force:
        return created

    textbook_path = MATERIALS_DIR / "textbook.txt"
    notes_path = MATERIALS_DIR / "notes.txt"
    exam_path = MATERIALS_DIR / "exam.txt"
    specs = [
        ("综合课程参考资料（示例）", "教材", textbook_path),
        ("个人课堂笔记（示例）", "笔记", notes_path),
    ]
    material_ids: list[int] = []
    for title, kind, path in specs:
        content = read_text_file(path)
        material_id = db.add_material(
            title=title,
            kind=kind,
            content=content,
            source_type="内置示例",
            source_path=str(path),
        )
        material_ids.append(material_id)
        created["materials"] += 1
        items = extract_knowledge(content)
        knowledge_ids = db.replace_knowledge_for_material(
            material_id, title, kind, items
        )
        created["knowledge"] += len(knowledge_ids)

    if exam_path.exists():
        exam_text = read_text_file(exam_path)
        exam_material_id = db.add_material(
            title="综合课程练习卷（示例）",
            kind="试卷",
            content=exam_text,
            source_type="内置示例",
            source_path=str(exam_path),
        )
        material_ids.append(exam_material_id)
        created["materials"] += 1
        question_ids = import_exam_text(exam_text)
        created["questions"] += len(question_ids)
    return created


def knowledge_dataframe() -> pd.DataFrame:
    items = db.list_knowledge()
    if not items:
        return pd.DataFrame()
    return pd.DataFrame(items)


def metric_descriptions() -> dict[str, str]:
    return {
        "accuracy": "预测正确的比例",
        "precision": "标为疑似不一致的内容中，确实不一致的比例",
        "recall": "真正不一致的内容中，被系统发现的 比例".replace("的 比例", "的比例"),
        "f1": "Precision 与 Recall 的调和平均",
        "false_positive_rate": "语义一致却被误报为不一致的比例",
    }
