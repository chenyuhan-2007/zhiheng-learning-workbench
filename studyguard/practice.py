"""Grounded practice generation, grading and learning analytics.

This module is intentionally separate from OCR, validation and knowledge-tree
generation. The online LLM only generates practice items, diagnoses mistakes
and explains already-computed statistics. Local BGE/BiLSTM/pair models remain
the semantic consistency guardrails.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from statistics import mean
from typing import Any, Callable

from .llm import LLMClient, extract_json_object


QUESTION_TYPES = ("选择题", "判断题", "填空题", "简答题")
DIFFICULTIES = ("基础", "中等", "提高")
ERROR_TYPES = (
    "概念混淆",
    "否定条件遗漏",
    "计算错误",
    "审题错误",
    "知识遗漏",
    "表述不完整",
    "未作答",
    "其他",
)
MIN_PROGRESS_SAMPLE = 3

TYPE_ALIASES = {
    "选择": "选择题",
    "单选题": "选择题",
    "多选题": "选择题",
    "判断": "判断题",
    "填空": "填空题",
    "简答": "简答题",
    "问答": "简答题",
    "主观题": "简答题",
}
JUDGEMENT_TRUE = {"正确", "对", "是", "true", "t", "√", "1"}
JUDGEMENT_FALSE = {"错误", "错", "否", "false", "f", "×", "x", "0"}


def compact_text(value: object) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").lower())


def char_bigrams(value: object) -> set[str]:
    text = compact_text(value)
    if len(text) < 2:
        return {text} if text else set()
    return {text[index : index + 2] for index in range(len(text) - 1)}


def source_support(candidate: object, evidence: object) -> float:
    """Character-bigram containment used to reject out-of-scope content."""
    candidate_grams = char_bigrams(candidate)
    evidence_grams = char_bigrams(evidence)
    if not candidate_grams or not evidence_grams:
        return 0.0
    return len(candidate_grams & evidence_grams) / len(candidate_grams)


def node_source_text(node: dict[str, Any]) -> str:
    parts: list[str] = []
    for field in ("key_sentence", "explanation", "example"):
        value = str(node.get(field) or "").strip()
        if value and value not in parts:
            parts.append(value)
    return "；".join(parts)[:1200]


def _canonical_qtype(value: object) -> str:
    text = str(value or "").strip()
    if text in QUESTION_TYPES:
        return text
    for alias, qtype in TYPE_ALIASES.items():
        if alias in text:
            return qtype
    return ""


def _normalise_judgement_answer(value: object) -> str:
    text = compact_text(value)
    if text in {compact_text(item) for item in JUDGEMENT_TRUE}:
        return "正确"
    if text in {compact_text(item) for item in JUDGEMENT_FALSE}:
        return "错误"
    return ""


def _dedupe_strings(values: list[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        key = compact_text(text)
        if not text or not key or key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _normalise_options(value: object) -> list[str]:
    if isinstance(value, list):
        raw = value
    elif isinstance(value, str):
        raw = re.split(r"\n+|[；;]+", value)
    else:
        raw = []
    options = _dedupe_strings(
        [
            re.sub(r"^\s*[A-Fa-f][.、．:：)]\s*", "", str(item))
            for item in raw
            if str(item or "").strip()
        ]
    )
    return options[:6]


def _resolve_choice_answer(answer: object, options: list[str]) -> str:
    raw = str(answer or "").strip()
    letter = re.match(r"^\s*([A-Fa-f])(?:[.、．:：)]|\s|$)", raw)
    if letter:
        index = ord(letter.group(1).upper()) - ord("A")
        if 0 <= index < len(options):
            return options[index]
    target = compact_text(raw)
    for option in options:
        if compact_text(option) == target:
            return option
    # Some models return "A. option text"; match the option body.
    body = re.sub(r"^\s*[A-Fa-f][.、．:：)]\s*", "", raw)
    if target and compact_text(body) == target:
        for option in options:
            if compact_text(option) == target:
                return option
    return ""


def question_canonical_evidence(
    question: dict[str, Any],
    node: dict[str, Any],
) -> str:
    """Prefer the stored knowledge-tree evidence over model-retold evidence."""
    canonical = node_source_text(node)
    generated = str(question.get("source_evidence") or "").strip()
    if not canonical:
        return generated
    return canonical


def validate_generated_question(
    raw: dict[str, Any],
    node: dict[str, Any],
    *,
    allowed_types: list[str] | tuple[str, ...],
    difficulty: str,
) -> tuple[dict[str, Any] | None, str]:
    """Validate fixed JSON fields and enforce that the item stays on-node."""
    if not isinstance(raw, dict):
        return None, "题目不是 JSON 对象"
    node_id = raw.get("knowledge_id", raw.get("node_id"))
    try:
        parsed_node_id = int(node_id)
    except (TypeError, ValueError):
        return None, "缺少合法的 knowledge_id"
    if parsed_node_id != int(node.get("id") or 0):
        return None, "knowledge_id 不属于所选知识节点"

    qtype = _canonical_qtype(raw.get("qtype") or raw.get("question_type"))
    allowed = [_canonical_qtype(item) for item in allowed_types]
    if not qtype or qtype not in allowed:
        return None, f"题型不在本次允许范围：{raw.get('qtype')}"
    stem = str(raw.get("stem") or raw.get("question") or "").strip()
    answer = str(raw.get("answer") or "").strip()
    explanation = str(raw.get("explanation") or "").strip()
    if len(compact_text(stem)) < 4:
        return None, "题干为空或过短"
    if not compact_text(answer):
        return None, "缺少正确答案"
    if len(compact_text(explanation)) < 4:
        return None, "缺少有效解析"

    options: list[str] = []
    if qtype == "选择题":
        options = _normalise_options(raw.get("options"))
        if len(options) < 2:
            return None, "选择题至少需要两个不同选项"
        resolved = _resolve_choice_answer(answer, options)
        if not resolved:
            return None, "选择题答案与选项无法对应"
        answer = resolved
    elif qtype == "判断题":
        options = ["正确", "错误"]
        answer = _normalise_judgement_answer(answer)
        if not answer:
            return None, "判断题答案必须是正确或错误"

    generated_evidence = str(raw.get("source_evidence") or "").strip()
    canonical_evidence = node_source_text(node)
    if not canonical_evidence:
        return None, "所选知识点缺少原文依据"
    if not generated_evidence:
        return None, "模型没有返回原文依据"
    evidence_overlap = source_support(
        generated_evidence, canonical_evidence
    )
    if evidence_overlap < 0.30:
        return None, "模型引用依据超出所选知识节点范围"

    acceptable = _dedupe_strings(
        [answer]
        + list(raw.get("acceptable_answers") or [])
        + [raw.get("answer")]
    )
    return (
        {
            "material_id": int(node.get("material_id") or 0),
            "knowledge_id": int(node["id"]),
            "qtype": qtype,
            "stem": stem,
            "options": options,
            "answer": answer,
            "acceptable_answers": acceptable,
            "explanation": explanation,
            "source_evidence": canonical_evidence,
            "difficulty": (
                str(raw.get("difficulty") or difficulty).strip()
                if str(raw.get("difficulty") or difficulty).strip()
                in DIFFICULTIES
                else difficulty
            ),
            "node_term": str(node.get("term") or ""),
            "evidence_overlap": round(evidence_overlap, 4),
        },
        "",
    )


@lru_cache(maxsize=1)
def _get_pair_classifier():
    try:
        from .pair_model import PairClassifier

        classifier = PairClassifier()
        return classifier if classifier.ready else None
    except Exception:
        return None


@lru_cache(maxsize=1)
def _get_bge_encoder():
    try:
        from .embedding_similarity import get_knowledge_encoder

        return get_knowledge_encoder()
    except Exception:
        return None


def verify_question_semantics(
    node: dict[str, Any],
    question: dict[str, Any],
    *,
    semantic_service=None,
) -> dict[str, Any]:
    """Cross-check generated answer/explanation with local deep models."""
    source = node_source_text(node)
    candidate = (
        f"正确答案：{question.get('answer') or ''}。"
        f"解析：{question.get('explanation') or ''}"
    )
    details: dict[str, Any] = {
        "bge_cosine": None,
        "bilstm": None,
        "pair": None,
        "reasons": [],
    }
    scores: list[float] = []

    encoder = _get_bge_encoder()
    if encoder is not None:
        try:
            vectors = encoder.encode([source, candidate], batch_size=2)
            cosine = float((vectors[0] * vectors[1]).sum())
            details["bge_cosine"] = round(cosine, 4)
            scores.append(max(0.0, min(cosine, 1.0)))
        except Exception as exc:
            details["bge_error"] = str(exc)[:120]

    pair = _get_pair_classifier()
    if pair is not None:
        try:
            pair_result = pair.predict(source, candidate)
            details["pair"] = pair_result
            scores.append(
                max(
                    0.0,
                    min(
                        1.0 - float(
                            pair_result.get(
                                "probability_inconsistent", 0.0
                            )
                        ),
                        1.0,
                    ),
                )
            )
        except Exception as exc:
            details["pair_error"] = str(exc)[:120]

    if semantic_service is not None:
        try:
            deep = semantic_service.predict_model(
                source, candidate, "bilstm"
            )
            details["bilstm"] = deep
            if deep.get("available"):
                scores.append(
                    max(
                        0.0,
                        min(
                            1.0 - float(
                                deep.get(
                                    "probability_inconsistent", 0.0
                                )
                            ),
                            1.0,
                        ),
                    )
                )
        except Exception as exc:
            details["bilstm_error"] = str(exc)[:120]

    bge_cosine = details["bge_cosine"]
    high_conflicts = 0
    for key, minimum in (("pair", 0.88), ("bilstm", 0.88)):
        item = details.get(key)
        if not isinstance(item, dict) or not item:
            continue
        probability = float(item.get("probability_inconsistent") or 0.0)
        if int(item.get("label") or 0) == 1 and probability >= minimum:
            high_conflicts += 1
            details["reasons"].append(
                f"{key} 高置信度检出语义冲突"
            )
    if bge_cosine is not None and bge_cosine < 0.28:
        details["reasons"].append("BGE 与原文依据相似度过低")
    if high_conflicts >= 2 and (
        bge_cosine is None or bge_cosine < 0.66
    ):
        details["reasons"].append("多个语义模型同时检出冲突")
    elif high_conflicts and (
        bge_cosine is None or bge_cosine < 0.46
    ):
        details["reasons"].append("深度模型冲突且 BGE 支撑不足")

    passed = not details["reasons"]
    score = round(mean(scores), 4) if scores else 0.0
    if passed and scores and score < 0.48:
        status = "语义复核通过（建议关注）"
    elif passed:
        status = "语义复核通过"
    else:
        status = "语义复核未通过"
    details["score"] = score
    return {
        "passed": passed,
        "status": status,
        "score": score,
        "details": details,
    }


def _question_messages(
    nodes: list[dict[str, Any]],
    *,
    allowed_types: list[str],
    difficulty: str,
    questions_per_node: int,
    retry_reason: str = "",
) -> list[dict[str, str]]:
    system_prompt = """你是严谨的课程出题助手。你只能依据用户提供的知识节点及其原文依据出题，禁止补充知识节点之外的事实。

硬性要求：
1. 每个指定知识节点生成指定数量的题目。
2. 可使用题型仅为本次允许的题型。
3. 选择题提供2至6个互不重复的选项，answer必须与其中一个选项完全一致。
4. 判断题answer只能是“正确”或“错误”。
5. answer必须是简洁、确定的正确答案；acceptable_answers列出可接受的等价答案。
6. explanation必须依据原文依据，不得编造。
7. source_evidence必须摘录或紧密改写该节点提供的原文依据，不能引用其他知识点。
8. 只返回JSON对象，不要返回Markdown代码块或额外说明。

固定JSON格式：
{"questions":[{"knowledge_id":1,"qtype":"选择题","stem":"题干","options":["选项1","选项2"],"answer":"选项1","acceptable_answers":["选项1"],"explanation":"解析","difficulty":"基础","source_evidence":"原文依据"}]}"""
    node_payload = [
        {
            "knowledge_id": int(node["id"]),
            "term": str(node.get("term") or ""),
            "category": str(node.get("category") or ""),
            "importance": str(node.get("importance") or "一般了解"),
            "source_evidence": node_source_text(node),
            "question_count": int(questions_per_node),
        }
        for node in nodes
    ]
    user_payload = {
        "allowed_question_types": list(allowed_types),
        "difficulty": difficulty,
        "knowledge_nodes": node_payload,
    }
    retry_note = (
        f"\n上一次结果存在以下问题，必须修正：{retry_reason}"
        if retry_reason
        else ""
    )
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                json.dumps(
                    user_payload, ensure_ascii=False, separators=(",", ":")
                )
                + retry_note
            ),
        },
    ]


def _parse_generated_questions(content: str) -> list[dict[str, Any]]:
    parsed = extract_json_object(content)
    value = parsed.get("questions")
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(parsed.get("question"), dict):
        return [parsed["question"]]
    if "stem" in parsed and "answer" in parsed:
        return [parsed]
    return []


def generate_practice_batch(
    nodes: list[dict[str, Any]],
    *,
    question_types: list[str],
    difficulty: str,
    questions_per_node: int,
    llm_client: LLMClient,
    semantic_service=None,
    verifier: Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]
    | None = None,
    max_nodes_per_call: int = 3,
    max_retries: int = 1,
) -> dict[str, Any]:
    """Generate, validate and semantically verify practice items.

    Invalid or out-of-scope items are returned in ``rejected`` and must not be
    persisted by the caller.
    """
    selected_nodes = [
        node
        for node in nodes
        if int(node.get("id") or 0) > 0
    ]
    allowed_types = [
        qtype
        for qtype in QUESTION_TYPES
        if qtype in question_types
    ]
    if not selected_nodes:
        raise ValueError("请至少选择一个知识节点。")
    if not allowed_types:
        raise ValueError("请至少选择一种题型。")
    if not 1 <= int(questions_per_node) <= 3:
        raise ValueError("每个知识点每次可生成 1 至 3 道题。")
    if difficulty not in DIFFICULTIES:
        difficulty = "基础"
    if verifier is None:
        def verifier(node, question):
            return verify_question_semantics(
                node,
                question,
                semantic_service=semantic_service,
            )

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    calls = 0
    errors: list[str] = []
    seen_stems: set[str] = set()
    batch_size = max(1, int(max_nodes_per_call))

    for start in range(0, len(selected_nodes), batch_size):
        group = selected_nodes[start : start + batch_size]
        node_map = {int(node["id"]): node for node in group}
        target_counts = {
            int(node["id"]): int(questions_per_node) for node in group
        }
        retry_reason = ""
        for retry_index in range(max_retries + 1):
            pending = {
                node_id: count
                for node_id, count in target_counts.items()
                if count > 0
            }
            if not pending:
                break
            request_nodes = [node_map[node_id] for node_id in pending]
            # A retry focuses only on missing nodes and uses a distinct prompt.
            effective_per_node = max(pending.values())
            messages = _question_messages(
                request_nodes,
                allowed_types=allowed_types,
                difficulty=difficulty,
                questions_per_node=effective_per_node,
                retry_reason=retry_reason,
            )
            calls += 1
            try:
                content = llm_client.chat(
                    messages,
                    temperature=0.2,
                    max_tokens=min(
                        3200,
                        650 * len(request_nodes) * effective_per_node + 500,
                    ),
                )
            except Exception as exc:
                errors.append(str(exc))
                break
            raw_items = _parse_generated_questions(content)
            if not raw_items:
                errors.append("模型返回内容不是约定的 questions JSON 数组。")
                retry_reason = "必须返回包含 questions 数组的合法JSON对象"
                continue

            for raw_item in raw_items:
                try:
                    raw_node_id = int(
                        raw_item.get(
                            "knowledge_id", raw_item.get("node_id")
                        )
                    )
                except (TypeError, ValueError):
                    rejected.append(
                        {"raw": raw_item, "reason": "缺少合法 knowledge_id"}
                    )
                    continue
                node = node_map.get(raw_node_id)
                if node is None:
                    rejected.append(
                        {
                            "raw": raw_item,
                            "reason": "模型返回了未请求的知识节点",
                        }
                    )
                    continue
                if target_counts.get(raw_node_id, 0) <= 0:
                    rejected.append(
                        {
                            "raw": raw_item,
                            "reason": "该知识点返回题目数超出要求",
                        }
                    )
                    continue
                normalized, reason = validate_generated_question(
                    raw_item,
                    node,
                    allowed_types=allowed_types,
                    difficulty=difficulty,
                )
                if normalized is None:
                    rejected.append({"raw": raw_item, "reason": reason})
                    continue
                stem_key = compact_text(normalized["stem"])
                if stem_key in seen_stems:
                    rejected.append(
                        {"raw": raw_item, "reason": "题干与本次生成重复"}
                    )
                    continue
                verification = verifier(node, normalized)
                if not verification.get("passed"):
                    reasons = (
                        (verification.get("details") or {}).get("reasons")
                        or ["现有语义模型未通过"]
                    )
                    rejected.append(
                        {
                            "raw": raw_item,
                            "reason": "；".join(
                                str(item) for item in reasons
                            ),
                        }
                    )
                    continue
                normalized["semantic_status"] = str(
                    verification.get("status") or "语义复核通过"
                )
                normalized["semantic_score"] = float(
                    verification.get("score") or 0.0
                )
                normalized["semantic_details"] = dict(
                    verification.get("details") or {}
                )
                normalized["model_name"] = str(
                    llm_client.config.model
                    if getattr(llm_client, "config", None)
                    else ""
                )
                normalized["batch_id"] = str(
                    getattr(llm_client, "_practice_batch_id", "")
                    or ""
                )
                seen_stems.add(stem_key)
                accepted.append(normalized)
                target_counts[raw_node_id] -= 1

            missing_reason = []
            for node_id, remaining in target_counts.items():
                if remaining > 0:
                    missing_reason.append(
                        f"知识点{node_id}还缺{remaining}道通过校验的题"
                    )
            retry_reason = "；".join(missing_reason)

    return {
        "questions": accepted,
        "rejected": rejected,
        "calls": calls,
        "errors": errors,
        "model_name": str(
            getattr(getattr(llm_client, "config", None), "model", "") or ""
        ),
    }


def fallback_error_analysis(
    question: dict[str, Any],
    user_answer: str,
) -> dict[str, str]:
    answer = str(user_answer or "").strip()
    if not answer:
        error_type = "未作答"
        root_cause = "没有填写答案"
        feedback = "先根据原文依据写出自己的判断，再对照标准答案解析。"
    elif question.get("qtype") == "判断题":
        error_type = "否定条件遗漏"
        root_cause = "没有准确区分题干中的判断条件或否定关系"
        feedback = "重新标出题干中的限定词、比较方向和否定词。"
    else:
        error_type = "概念混淆"
        root_cause = "答案与当前知识点的核心表述不一致"
        feedback = "回到知识树节点，先复述核心定义，再进行重做。"
    return {
        "error_type": error_type,
        "root_cause": root_cause,
        "feedback": feedback,
        "review_advice": feedback,
    }


def analyze_mistake(
    question: dict[str, Any],
    user_answer: str,
    *,
    llm_client: LLMClient,
) -> dict[str, str]:
    """Use the online model only to diagnose an already-recorded wrong answer."""
    fallback = fallback_error_analysis(question, user_answer)
    if not getattr(llm_client, "configured", True):
        return fallback
    system_prompt = """你是课程错题诊断助手。只能依据提供的题目、标准答案、解析和原文依据分析，不得编造其他知识点。
请从以下错误类型中选择一个：概念混淆、否定条件遗漏、计算错误、审题错误、知识遗漏、表述不完整、未作答、其他。
只返回JSON对象：
{"error_type":"概念混淆","root_cause":"一句话根本原因","feedback":"具体纠正建议","review_advice":"下一次复习动作"}"""
    payload = {
        "qtype": question.get("qtype"),
        "stem": question.get("stem"),
        "options": question.get("options") or [],
        "user_answer": str(user_answer or ""),
        "correct_answer": question.get("answer"),
        "explanation": question.get("explanation"),
        "source_evidence": question.get("source_evidence"),
        "knowledge_node": question.get("node_term")
        or question.get("term")
        or "",
    }
    try:
        content = llm_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            ],
            temperature=0,
            max_tokens=520,
        )
    except Exception:
        return fallback
    parsed = extract_json_object(content)
    error_type = str(parsed.get("error_type") or "").strip()
    if error_type not in ERROR_TYPES:
        error_type = fallback["error_type"]
    return {
        "error_type": error_type,
        "root_cause": str(
            parsed.get("root_cause") or fallback["root_cause"]
        ).strip()[:300],
        "feedback": str(
            parsed.get("feedback") or fallback["feedback"]
        ).strip()[:600],
        "review_advice": str(
            parsed.get("review_advice")
            or parsed.get("feedback")
            or fallback["review_advice"]
        ).strip()[:400],
    }


def _answer_candidates(question: dict[str, Any]) -> list[str]:
    raw_values = [
        question.get("answer"),
        *(question.get("acceptable_answers") or []),
    ]
    return _dedupe_strings(raw_values)


def grade_practice_answer(
    question: dict[str, Any],
    user_answer: str,
    *,
    semantic_service=None,
) -> tuple[bool, float, str]:
    """Deterministic program grading with a conservative deep-model fallback."""
    user = compact_text(user_answer)
    if not user:
        return False, 0.0, "未作答"
    qtype = _canonical_qtype(question.get("qtype"))
    candidates = [
        compact_text(item) for item in _answer_candidates(question)
    ]
    candidates = [item for item in candidates if item]
    if user in candidates:
        return True, 1.0, ""

    if qtype == "判断题":
        normalised_user = _normalise_judgement_answer(user_answer)
        if normalised_user and any(
            normalised_user
            == _normalise_judgement_answer(item)
            for item in _answer_candidates(question)
        ):
            return True, 1.0, ""
        return False, 0.0, "判断结果错误"

    if qtype in {"选择题", "判断题"}:
        return False, 0.0, "选择错误"

    for candidate in candidates:
        if len(candidate) >= 2 and (
            candidate in user or user in candidate
        ):
            return True, 1.0, ""

    best_ratio = max(
        (
            SequenceMatcher(None, user, candidate).ratio()
            for candidate in candidates
        ),
        default=0.0,
    )
    answer_bigrams = char_bigrams(user)
    best_overlap = max(
        (
            len(answer_bigrams & char_bigrams(candidate))
            / max(len(char_bigrams(candidate)), 1)
            for candidate in candidates
        ),
        default=0.0,
    )
    if best_ratio >= 0.82 or best_overlap >= 0.85:
        return True, round(max(best_ratio, best_overlap), 4), ""

    if semantic_service is not None and qtype == "简答题":
        standard = _answer_candidates(question)[0]
        try:
            result = semantic_service.predict_model(
                standard, str(user_answer or ""), "bilstm"
            )
            if (
                result.get("available")
                and int(result.get("label") or 0) == 0
                and float(result.get("confidence") or 0.0) >= 0.88
                and max(best_ratio, best_overlap) >= 0.30
            ):
                return (
                    True,
                    round(float(result.get("confidence") or 0.0), 4),
                    "",
                )
        except Exception:
            pass
    return False, round(max(best_ratio, best_overlap), 4), "与标准答案不一致"


def _safe_datetime(value: object):
    from datetime import datetime

    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            return None


def _node_learning_status(attempts: list[dict[str, Any]]) -> tuple[str, str]:
    total = len(attempts)
    if total == 0:
        return "尚未练习", "尚无有效作答，不能判断掌握程度"
    if total < MIN_PROGRESS_SAMPLE:
        return (
            "样本不足",
            f"仅有 {total} 次作答，至少需要 {MIN_PROGRESS_SAMPLE} 次再判断",
        )
    ordered = sorted(attempts, key=lambda item: int(item.get("id") or 0))
    correct = [int(item.get("is_correct") or 0) for item in ordered]
    recent = correct[-3:]
    recent_accuracy = sum(recent) / len(recent)
    prior = correct[:-3]
    prior_accuracy = (
        sum(prior) / len(prior) if prior else sum(correct) / len(correct)
    )
    if sum(1 for item in recent if item == 0) >= 2:
        return "反复出错", "最近3次中至少错2次"
    if len(correct) >= MIN_PROGRESS_SAMPLE and all(
        item == 1 for item in correct[-2:]
    ) and any(item == 0 for item in correct[:-2]):
        return "新掌握", "曾经出错，最近连续2次正确"
    if all(item == 1 for item in recent):
        return "已掌握", "最近连续3次正确"
    if prior_accuracy >= 0.67 and recent_accuracy <= 0.50:
        return "正在遗忘", "前期较稳，最近3次正确率明显下降"
    return "练习中", "已有足够样本，仍需继续巩固"


def build_practice_analytics(
    nodes: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute all progress metrics in code; the LLM only narrates them."""
    ordered_attempts = sorted(
        attempts, key=lambda item: int(item.get("id") or 0)
    )
    attempts_by_node: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for attempt in ordered_attempts:
        attempts_by_node[int(attempt.get("knowledge_id") or 0)].append(
            attempt
        )

    node_rows: list[dict[str, Any]] = []
    for node in nodes:
        node_id = int(node.get("id") or 0)
        values = attempts_by_node.get(node_id, [])
        total = len(values)
        correct_count = sum(
            1 for item in values if int(item.get("is_correct") or 0)
        )
        accuracy = correct_count / total if total else 0.0
        recent = values[-3:]
        recent_accuracy = (
            sum(
                1
                for item in recent
                if int(item.get("is_correct") or 0)
            )
            / len(recent)
            if recent
            else 0.0
        )
        status, reason = _node_learning_status(values)
        recent_wrong = sum(
            1
            for item in recent
            if not int(item.get("is_correct") or 0)
        )
        if total == 0:
            weak_score = (
                0.72
                + (
                    0.12
                    if str(node.get("importance") or "") == "重点掌握"
                    else 0.0
                )
            )
            weak_reason = "尚未练习，属于覆盖缺口"
        elif total < MIN_PROGRESS_SAMPLE:
            weak_score = 0.50 * (1.0 - accuracy) + 0.20
            weak_reason = f"样本仅 {total} 次，需先补足练习"
        else:
            weak_score = (
                0.50 * (1.0 - recent_accuracy)
                + 0.25 * (1.0 - accuracy)
                + 0.15 * min(recent_wrong / 3.0, 1.0)
                + (0.10 if status == "反复出错" else 0.0)
            )
            weak_reason = reason
        prior_attempts = values[: max(len(values) // 2, 1)]
        later_attempts = values[len(prior_attempts) :]
        delta = None
        if len(values) >= 6 and later_attempts:
            prior_acc = sum(
                1
                for item in prior_attempts
                if int(item.get("is_correct") or 0)
            ) / len(prior_attempts)
            later_acc = sum(
                1
                for item in later_attempts
                if int(item.get("is_correct") or 0)
            ) / len(later_attempts)
            delta = round(later_acc - prior_acc, 4)
        durations = [
            float(item.get("duration_seconds") or 0.0)
            for item in values
            if float(item.get("duration_seconds") or 0.0) > 0
        ]
        mastery_score = (
            round(0.65 * recent_accuracy + 0.35 * accuracy, 4)
            if total
            else 0.0
        )
        node_rows.append(
            {
                "knowledge_id": node_id,
                "term": str(node.get("term") or "未命名知识点"),
                "category": str(node.get("category") or ""),
                "importance": str(
                    node.get("importance") or "一般了解"
                ),
                "attempts": total,
                "correct_count": correct_count,
                "accuracy": round(accuracy, 4),
                "recent_accuracy": round(recent_accuracy, 4),
                "mastery_score": mastery_score,
                "status": status,
                "status_reason": reason,
                "wrong_count": total - correct_count,
                "recent_wrong_count": recent_wrong,
                "average_duration_seconds": round(
                    mean(durations), 2
                )
                if durations
                else 0.0,
                "last_attempt_at": values[-1].get("created_at")
                if values
                else "",
                "accuracy_change": delta,
                "weak_score": round(weak_score, 4),
                "weak_reason": weak_reason,
            }
        )

    weak_ranking = sorted(
        node_rows,
        key=lambda item: (
            -float(item["weak_score"]),
            int(item["attempts"]),
            -len(str(item["term"])),
        ),
    )

    total_attempts = len(ordered_attempts)
    correct_total = sum(
        1
        for item in ordered_attempts
        if int(item.get("is_correct") or 0)
    )
    overall_accuracy = (
        correct_total / total_attempts if total_attempts else 0.0
    )
    covered_nodes = sum(
        1 for item in node_rows if int(item["attempts"]) >= 1
    )
    enough_nodes = sum(
        1
        for item in node_rows
        if int(item["attempts"]) >= MIN_PROGRESS_SAMPLE
    )

    latest_by_question: dict[int, dict[str, Any]] = {}
    attempts_by_question: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for attempt in ordered_attempts:
        question_id = int(attempt.get("question_id") or 0)
        latest_by_question[question_id] = attempt
        attempts_by_question[question_id].append(attempt)
    unresolved_wrong = sum(
        1
        for item in latest_by_question.values()
        if not int(item.get("is_correct") or 0)
    )
    review_results: list[int] = []
    for values in attempts_by_question.values():
        had_wrong = False
        for item in values:
            if had_wrong:
                review_results.append(int(item.get("is_correct") or 0))
            if not int(item.get("is_correct") or 0):
                had_wrong = True
    review_accuracy = (
        sum(review_results) / len(review_results)
        if review_results
        else None
    )

    curve_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for attempt in ordered_attempts:
        day = str(attempt.get("created_at") or "")[:10]
        if day:
            curve_map[day].append(attempt)
    error_rate_curve: list[dict[str, Any]] = []
    duration_curve: list[dict[str, Any]] = []
    for day in sorted(curve_map):
        values = curve_map[day]
        correct = sum(
            1 for item in values if int(item.get("is_correct") or 0)
        )
        durations = [
            float(item.get("duration_seconds") or 0.0)
            for item in values
            if float(item.get("duration_seconds") or 0.0) > 0
        ]
        error_rate_curve.append(
            {
                "date": day,
                "attempts": len(values),
                "error_rate": round(
                    1.0 - correct / max(len(values), 1), 4
                ),
            }
        )
        if durations:
            duration_curve.append(
                {
                    "date": day,
                    "average_seconds": round(mean(durations), 2),
                }
            )

    error_attempts = [
        item for item in ordered_attempts if item.get("error_type")
    ]
    split = len(error_attempts) // 2
    early = Counter(
        str(item.get("error_type"))
        for item in error_attempts[:split]
    )
    recent = Counter(
        str(item.get("error_type"))
        for item in error_attempts[split:]
    )
    error_type_changes = []
    for error_type in ERROR_TYPES:
        if not early[error_type] and not recent[error_type]:
            continue
        error_type_changes.append(
            {
                "error_type": error_type,
                "early_count": int(early[error_type]),
                "recent_count": int(recent[error_type]),
                "change": int(
                    recent[error_type] - early[error_type]
                ),
            }
        )

    summary = {
        "total_nodes": len(nodes),
        "total_questions": len(questions),
        "total_attempts": total_attempts,
        "overall_accuracy": round(overall_accuracy, 4),
        "covered_nodes": covered_nodes,
        "nodes_with_enough_samples": enough_nodes,
        "minimum_sample_for_progress": MIN_PROGRESS_SAMPLE,
        "coverage_rate": round(
            covered_nodes / max(len(nodes), 1), 4
        ),
        "unresolved_wrong_questions": unresolved_wrong,
        "review_accuracy": (
            round(review_accuracy, 4)
            if review_accuracy is not None
            else None
        ),
        "review_sample_count": len(review_results),
        "error_type_changes": error_type_changes,
        "weak_nodes": weak_ranking[:5],
        "nodes": node_rows,
        "error_rate_curve": error_rate_curve,
        "duration_curve": duration_curve,
    }
    return {
        "summary": summary,
        "node_rows": node_rows,
        "weak_ranking": weak_ranking,
        "error_rate_curve": error_rate_curve,
        "duration_curve": duration_curve,
        "error_type_changes": error_type_changes,
        "latest_by_question": latest_by_question,
    }


def generate_progress_report(
    analytics: dict[str, Any],
    *,
    llm_client: LLMClient,
) -> str:
    """Generate a narrative only from deterministic statistics."""
    summary = analytics.get("summary") or analytics
    if int(summary.get("total_attempts") or 0) < MIN_PROGRESS_SAMPLE:
        return (
            f"当前样本不足：仅有 "
            f"{int(summary.get('total_attempts') or 0)} 次有效作答。"
            f"每个知识点至少需要 {MIN_PROGRESS_SAMPLE} 次作答后才能判断"
            "学习进步，暂不生成夸大趋势的结论。"
        )
    system_prompt = """你是严谨的学习数据分析助手。下面的统计结果由程序计算，你只能解释这些数据，不能自行修改数字，也不能把少量样本说成稳定进步。
请输出一段中文阶段报告，包含：
1. 总体学习概况；
2. 有足够样本支持的进步或退步趋势；
3. 最需要巩固的知识点和共同错误原因；
4. 下一轮具体复习与练习建议。
必须指出样本量；没有足够样本时必须明确写“样本不足”，不得编造数据。只输出正文。"""
    compact_summary = {
        key: summary.get(key)
        for key in (
            "total_nodes",
            "total_questions",
            "total_attempts",
            "overall_accuracy",
            "covered_nodes",
            "nodes_with_enough_samples",
            "minimum_sample_for_progress",
            "coverage_rate",
            "unresolved_wrong_questions",
            "review_accuracy",
            "review_sample_count",
            "error_type_changes",
            "weak_nodes",
            "error_rate_curve",
            "duration_curve",
            "nodes",
        )
    }
    content = llm_client.chat(
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    compact_summary,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            },
        ],
        temperature=0.1,
        max_tokens=1000,
    )
    return str(content or "").strip()
