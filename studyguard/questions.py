from __future__ import annotations

import random
import re
from typing import Any

from .semantic import RuleBasedComparator


GENERIC_KNOWLEDGE_FRAGMENTS = {
    "请结合教材原文复核",
    "请结合教材原文复核。",
    "以上说法均不正确",
    "题目信息不足，无法确定",
    "该结论只适用于特殊设备",
}

BASIC_QUESTION_TYPES = [
    "单项选择题",
    "判断题",
    "填空题",
    "简答题",
]
ADVANCED_QUESTION_TYPES = [
    "计算题",
    "流程题",
    "代码题",
]
ALL_QUESTION_TYPES = BASIC_QUESTION_TYPES + ADVANCED_QUESTION_TYPES


def _is_generic_fragment(text: str) -> bool:
    value = str(text or "").strip(" 。；;")
    if not value or value in GENERIC_KNOWLEDGE_FRAGMENTS:
        return True
    return any(
        value.startswith(prefix)
        for prefix in (
            "关于该知识点",
            "教材表明上述结论",
            "该概念的定义与该陈述无关",
            "教材中没有给出",
        )
    )


def _clean_question_text(text: str) -> str:
    return re.sub(r"^\s*\d+[\.、．]\s*", "", text.strip())


CATEGORY_LABELS = {
    "词汇": "词汇",
    "搭配": "固定搭配",
    "语法": "语法",
    "句型": "句型",
    "易混词": "易混词",
    "写作表达": "写作表达",
}


def knowledge_summary(knowledge: dict[str, Any]) -> str:
    """Create a concise readable summary for CET vocabulary cards."""
    category = str(knowledge.get("category") or "")
    explanation = str(knowledge.get("explanation") or "").strip()
    pos = str(knowledge.get("part_of_speech") or "").strip()
    if category == "词汇":
        return f"{pos} {explanation}".strip()
    collocations = str(knowledge.get("collocations") or "").strip()
    if category == "搭配" and collocations:
        return f"{explanation}；{collocations}"
    if category in {"语法", "句型"}:
        return explanation
    return explanation or str(knowledge.get("term") or "")


def _perturb_pos(pos: str) -> str:
    replacements = {
        "v.": "adj.",
        "adj.": "adv.",
        "adv.": "n.",
        "n.": "v.",
        "phrase": "grammar",
        "grammar": "phrase",
        "sentence pattern": "grammar",
    }
    return replacements.get(pos, "adj." if pos else "v.")


def _perturb_explanation(explanation: str) -> str:
    replacements = [
        ("单数", "复数"),
        ("复数", "单数"),
        ("不使用倒装", "使用倒装"),
        ("使用倒装", "不使用倒装"),
        ("部分倒装", "不倒装"),
        ("后接名词性成分", "后接完整句子"),
        ("后接完整句子", "后接名词性成分"),
        ("表示“尽管”", "表示“因为”"),
        ("表示“一……就……”", "表示“直到……才……”"),
        ("表示“不仅……而且……”", "表示“既不……也不……”"),
    ]
    for source, target in replacements:
        if source in explanation:
            return explanation.replace(source, target, 1)
    return f"{explanation}，但适用范围完全相反"


def perturb_statement(text: str, variant: int = 0) -> str:
    """Create a deterministic semantic distractor from a knowledge sentence."""
    variants: list[str] = []

    negation_substitutions = [
        ("主要包括", "不包括"),
        ("包括", "不包括"),
        ("采用", "不采用"),
        ("通过", "不通过"),
        ("用于", "不用于"),
        ("负责", "不负责"),
        ("分为", "不分为"),
        ("正确的是", "不正确的是"),
        ("主要", "并非主要"),
        ("一定是", "不一定是"),
        ("必须", "不一定必须"),
        ("具有", "不具有"),
        ("属于", "不属于"),
        ("可以", "不可以"),
        ("是", "不是"),
        ("能", "不能"),
    ]
    for source, target in negation_substitutions:
        if source in text:
            variants.append(text.replace(source, target, 1))

    replacements = [
        ("大于等于", "大于"),
        ("小于等于", "小于"),
        ("≥", ">"),
        ("≤", "<"),
        ("大于", "小于"),
        ("小于", "大于"),
        ("先进先出", "后进先出"),
        ("后进先出", "先进先出"),
        ("递增", "递减"),
        ("增大而增大", "增大而减小"),
        ("可变", "不可变"),
        ("不可变", "可变"),
        ("左子树", "右子树"),
        ("右子树", "左子树"),
        ("半保留", "全保留"),
        ("高效性", "低效性"),
    ]
    for source, target in replacements:
        if source in text:
            variants.append(text.replace(source, target, 1))

    number_match = re.search(r"\d+(?:\.\d+)?", text)
    if number_match:
        value = number_match.group(0)
        try:
            if "." in value:
                changed = str(float(value) + 1.0)
            else:
                changed = str(int(value) + 1)
        except ValueError:
            changed = value + "0"
        variants.append(text[: number_match.start()] + changed + text[number_match.end() :])

    if "若" in text and "则" in text:
        left, right = text.split("若", 1)[1].split("则", 1)
        variants.append(f"若{right}则{left}")
    elif "如果" in text and "那么" in text:
        left, right = text.split("如果", 1)[1].split("那么", 1)
        variants.append(f"如果{right}那么{left}")

    rule = RuleBasedComparator()
    invalid: list[str] = []
    for candidate in variants:
        candidate = candidate.strip()
        if candidate and candidate != text and candidate not in invalid:
            invalid.append(candidate)

    # Prefer candidates that the symbolic checker also regards as inconsistent.
    flagged = [candidate for candidate in invalid if rule.compare(text, candidate)["label"] == 1]
    pool = flagged or invalid
    if pool:
        return pool[variant % len(pool)]

    fallback = [
        f"关于该知识点，下列说法与教材相反：{text}",
        f"教材表明上述结论在所有特殊条件下均不成立：{text}",
        f"该概念的定义与该陈述无关：{text}",
    ]
    return fallback[variant % len(fallback)]


def _atomic_facts(knowledge: dict[str, Any]) -> list[str]:
    raw = str(
        knowledge.get("explanation") or knowledge.get("key_sentence") or ""
    ).strip()
    parts = re.split(r"[；;\n]+|(?<=。)", raw)
    facts: list[str] = []
    for part in parts:
        fact = re.sub(r"\s+", " ", part).strip(" 。；;")
        about_match = re.match(
            r"^关于[“\"](.+?)[”\"][，,]?\s*应了解[：:]\s*(.+)$",
            fact,
        )
        if about_match:
            fact = f"{about_match.group(1)}包括{about_match.group(2)}"
        if (
            len(fact) >= 6
            and not _is_generic_fragment(fact)
            and fact not in facts
        ):
            facts.append(fact)
    return facts


def _select_atomic_fact(
    knowledge: dict[str, Any], variant: int = 0
) -> str:
    facts = _atomic_facts(knowledge)
    if not facts:
        fallback = str(
            knowledge.get("key_sentence") or knowledge.get("term") or ""
        ).strip()
        return "" if _is_generic_fragment(fallback) else fallback
    preferred = [
        fact
        for fact in facts
        if not re.match(r"^(?:在)?(?:下列|下述|以下)|^关于", fact)
    ]
    if preferred:
        facts = preferred

    def score(fact: str) -> float:
        value = min(len(fact), 60) / 30
        if re.search(
            r"是|指|称为|采用|包括|属于|用于|表示|分为|构成|负责|完成|主要",
            fact,
        ):
            value += 3
        if re.search(r"\d|%|[A-Za-z]{2,}", fact):
            value += 2
        if re.search(r"不是|不属于|不能|不包括|不需要", fact):
            value -= 1
        if re.match(r"^(?:下列|下述|以下|关于)", fact):
            value -= 2.5
        if 12 <= len(fact) <= 55:
            value += 1
        if len(fact) < 10 or len(fact) > 70:
            value -= 1
        return value

    ordered = sorted(facts, key=score, reverse=True)
    return ordered[variant % len(ordered)]


def _complete_fact(knowledge: dict[str, Any], fact: str) -> str:
    term = str(knowledge.get("term") or "").strip()
    base_term = re.sub(r"[（(][^）)]*[）)]", "", term).strip()
    value = str(fact or "").strip(" 。；;")
    if not value:
        return value
    if term and term in value:
        return value
    if base_term and base_term in value:
        return value
    subject = base_term or "该知识点"
    if re.match(r"^(?:由|不可逆|一场|一种|一种|系统)", value):
        return f"{subject}是{value}"
    if re.match(r"^(?:分析|多维|提供|负责|用于|基于|通过)", value):
        return f"{subject}是指{value}"
    return f"{subject}：{value}"


def _fact_distractors(fact: str) -> list[str]:
    candidates: list[str] = []
    substitutions = [
        ("正确的是", "不正确的是"),
        ("主要包括", "不包括"),
        ("包括", "不包括"),
        ("是", "不是"),
        ("采用", "不采用"),
        ("具有", "不具有"),
        ("属于", "不属于"),
        ("可以", "不可以"),
        ("能够", "不能够"),
        ("允许", "不允许"),
        ("用于", "不用于"),
        ("负责", "不负责"),
        ("完成", "不能完成"),
        ("提高", "降低"),
        ("增加", "减少"),
        ("减少", "增加"),
        ("线性表", "非线性结构"),
        ("后进先出", "随机存取"),
        ("先进先出", "随机存取"),
        ("只能在管态", "只能在用户态"),
        ("只能在用户态", "只能在管态"),
        ("多道程序设计", "单道程序设计"),
        ("分时系统", "实时系统"),
        ("实时系统", "分时系统"),
        ("系统软件", "应用软件"),
        ("应用软件", "系统软件"),
        ("利用率", "响应时间"),
        ("可靠性", "随机性"),
        ("暂停", "继续"),
        ("正确", "不正确"),
        ("用户程序", "系统程序"),
        ("操作系统", "应用软件"),
        ("计算机", "移动电话"),
        ("硬件", "软件"),
        ("软件", "硬件"),
        ("共享", "独占"),
        ("同时", "不同时"),
        ("多个", "单个"),
        ("执行", "终止"),
        ("提供", "禁止"),
        ("管理", "禁止"),
        ("接口", "命令"),
        ("与硬件相关和应用无关", "与硬件无关和应用相关"),
    ]
    for source, target in substitutions:
        if source in fact:
            candidate = fact.replace(source, target, 1)
            if candidate != fact and candidate not in candidates:
                candidates.append(candidate)
    number = re.search(r"\d+(?:\.\d+)?%?", fact)
    if number:
        raw = number.group(0)
        try:
            replacement = (
                f"{float(raw.rstrip('%')) + 1:g}%"
                if raw.endswith("%")
                else str(int(raw) + 1)
            )
        except ValueError:
            replacement = raw + "0"
        candidate = fact[: number.start()] + replacement + fact[number.end() :]
        if candidate not in candidates:
            candidates.insert(0, candidate)
    return candidates


def _make_cloze_from_fact(fact: str) -> tuple[str, str]:
    value = fact.strip().rstrip("。；;")
    target = ""
    number = re.search(r"\d+(?:\.\d+)?%?", value)
    if number:
        target = number.group(0)
    elif "：" in value or ":" in value:
        tail = re.split(r"[：:]", value, maxsplit=1)[1].strip()
        if 2 <= len(tail) <= 28:
            target = tail
    if not target:
        match = re.search(
            r"(?:是指|指|是|称为|采用|使用|包括|属于|用于|表示|分为|构成|负责|完成)"
            r"([^，。；\n]{2,60})",
            value,
        )
        if match:
            tail = match.group(1)
            shortened = re.split(
                r"(?=为用户|用来|提高|降低|减少|增加|以便|从而|并且|并进行|进行|的软件|的管理|的方法)",
                tail,
                maxsplit=1,
            )[0]
            if 2 <= len(shortened) <= 24:
                target = shortened
    if not target:
        phrases = re.findall(
            r"[\u4e00-\u9fff]{3,10}|[A-Za-z0-9%]{2,12}", value
        )
        stop = {"关于", "应了解", "主要目的", "下列", "知识点"}
        candidates = [phrase for phrase in phrases if phrase not in stop]
        target = max(candidates, key=len) if candidates else value[:6]
    stem = "填空：" + value.replace(target, "________", 1) + "。"
    return stem, target


def _should_use_atomic_facts(knowledge: dict[str, Any]) -> bool:
    category = str(knowledge.get("category") or "")
    explanation = str(knowledge.get("explanation") or "")
    return (
        category == "习题提炼"
        or len(explanation) > 140
        or explanation.count("；") >= 2
        or explanation.count("。") >= 3
    )


def generate_mcq(
    knowledge: dict[str, Any],
    distractor_pool: list[str] | None = None,
    variant: int = 0,
) -> dict[str, Any] | None:
    term = str(knowledge.get("term") or "该知识点")
    category = str(knowledge.get("category") or "")
    correct = str(knowledge["key_sentence"]).strip()

    # CET vocabulary, collocation and grammar cards have a dedicated option
    # format so the generated question reads like an English-study exercise.
    if category in CATEGORY_LABELS:
        correct_option = knowledge_summary(knowledge)
        category_label = CATEGORY_LABELS[category]
        pos = str(knowledge.get("part_of_speech") or "")
        explanation = str(knowledge.get("explanation") or "")
        distractors: list[str] = []
        if category == "词汇":
            altered = f"{_perturb_pos(pos)} {explanation}".strip()
            if altered != correct_option:
                distractors.append(altered)
            if "放弃" in explanation:
                distractors.append(f"{pos} 保留；坚持".strip())
            elif "影响" in explanation:
                distractors.append(f"{pos} 效果；结果".strip())
            elif "经济的" in explanation:
                distractors.append(f"{pos} 节约的；经济实惠的".strip())
            elif "相当大的" in explanation:
                distractors.append(f"{pos} 体贴的；考虑周到的".strip())
            elif "提高" in explanation:
                distractors.append(f"{pos} 下降；减少".strip())
        elif category == "搭配":
            raw = str(knowledge.get("collocations") or "")
            if "V-ing" in raw:
                distractors.append(
                    explanation.replace("习惯于做某事", "习惯于做某事，后接动词原形")
                )
            if "to doing" in term.lower():
                distractors.append(f"{explanation}；结构：{term.replace('doing', 'do')}")
            if "worth" in term.lower():
                distractors.append(f"{explanation}；结构：be worth + to do")
        else:
            altered = _perturb_explanation(explanation)
            if altered != correct_option:
                distractors.append(altered)

        for candidate in distractor_pool or []:
            candidate = str(candidate).strip()
            if candidate and candidate != correct_option and candidate not in distractors:
                distractors.append(candidate)
            if len(distractors) >= 3:
                break
        while len(distractors) < 3:
            distractors.append("以上描述均不符合该知识点的标准用法。")

        options = [correct_option] + distractors[:3]
        rng = random.Random(int(knowledge.get("id") or 0) * 97 + variant)
        rng.shuffle(options)
        answer_index = options.index(correct_option)
        answer_letter = "ABCD"[answer_index]
        labeled_options = [f"{letter}. {option}" for letter, option in zip("ABCD", options)]
        return {
            "knowledge_id": knowledge.get("id"),
            "qtype": "单项选择题",
            "stem": f"关于{category_label}“{term}”，下列描述正确的是？",
            "options": labeled_options,
            "answer": answer_letter,
            "answer_text": correct_option,
            "explanation": f"知识卡片：{correct_option}。原文：{correct}",
            "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
            "difficulty": "基础",
        }

    if _should_use_atomic_facts(knowledge):
        correct = _complete_fact(
            knowledge, _select_atomic_fact(knowledge, variant)
        )
        distractors = [
            candidate
            for candidate in _fact_distractors(correct)
            if not _is_generic_fragment(candidate)
        ]
        if len(distractors) < 3:
            for index in range(6):
                candidate = perturb_statement(correct, index + variant)
                if (
                    candidate != correct
                    and candidate not in distractors
                    and not _is_generic_fragment(candidate)
                ):
                    distractors.append(candidate)
                if len(distractors) >= 3:
                    break
        for sentence in distractor_pool or []:
            candidate = str(sentence or "").strip(" 。；;")
            if (
                candidate
                and candidate != correct
                and candidate not in distractors
                and not _is_generic_fragment(candidate)
            ):
                distractors.append(candidate)
            if len(distractors) >= 3:
                break
        if len(distractors) < 3:
            return None
        options = [correct] + distractors[:3]
        rng = random.Random(int(knowledge.get("id") or 0) * 97 + variant)
        rng.shuffle(options)
        answer_index = options.index(correct)
        answer_letter = "ABCD"[answer_index]
        return {
            "knowledge_id": knowledge.get("id"),
            "qtype": "单项选择题",
            "stem": "根据资料，下列说法正确的是？",
            "options": [
                f"{letter}. {option}"
                for letter, option in zip("ABCD", options)
            ],
            "answer": answer_letter,
            "answer_text": correct,
            "explanation": f"正确表述：{correct}。",
            "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
            "difficulty": "基础",
        }

    correct = _complete_fact(
        knowledge,
        str(
            knowledge.get("key_sentence")
            or knowledge.get("explanation")
            or knowledge.get("term")
            or ""
        ).strip(" 。；;"),
    )
    distractors: list[str] = [
        candidate
        for candidate in _fact_distractors(correct)
        if not _is_generic_fragment(candidate)
    ]
    for idx in range(5):
        candidate = perturb_statement(correct, idx + variant)
        if (
            candidate not in distractors
            and candidate != correct
            and not _is_generic_fragment(candidate)
        ):
            distractors.append(candidate)
        if len(distractors) >= 3:
            break
    if distractor_pool:
        for sentence in distractor_pool:
            sentence = str(sentence).strip()
            if (
                sentence
                and sentence != correct
                and sentence not in distractors
                and term not in sentence[:8]
                and not _is_generic_fragment(sentence)
            ):
                distractors.append(sentence)
            if len(distractors) >= 3:
                break
    if len(distractors) < 3:
        return None

    options = [correct] + distractors[:3]
    rng = random.Random(int(knowledge.get("id") or 0) * 97 + variant)
    rng.shuffle(options)
    answer_index = options.index(correct)
    answer_letter = "ABCD"[answer_index]
    labeled_options = [f"{letter}. {option}" for letter, option in zip("ABCD", options)]
    return {
        "knowledge_id": knowledge.get("id"),
        "qtype": "单项选择题",
        "stem": f"关于“{term}”，下列说法正确的是？",
        "options": labeled_options,
        "answer": answer_letter,
        "answer_text": correct,
        "explanation": f"教材原句：{correct}",
        "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
        "difficulty": "基础",
    }


def generate_fill_blank(
    knowledge: dict[str, Any], variant: int = 0
) -> dict[str, Any]:
    term = str(knowledge.get("term") or "").strip()
    sentence = str(knowledge["key_sentence"]).strip()
    category = str(knowledge.get("category") or "")
    example = str(knowledge.get("example") or "").strip()
    collocations = str(knowledge.get("collocations") or "").strip()
    stem = ""
    answer = term

    if _should_use_atomic_facts(knowledge):
        fact = _select_atomic_fact(knowledge, variant)
        stem, answer = _make_cloze_from_fact(fact)
        return {
            "knowledge_id": knowledge.get("id"),
            "qtype": "填空题",
            "stem": stem,
            "options": [],
            "answer": answer,
            "explanation": f"完整表述：{fact}。",
            "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
            "difficulty": "基础",
        }

    if example and term and re.search(rf"\b{re.escape(term)}\b", example, re.IGNORECASE):
        stem = re.sub(
            rf"\b{re.escape(term)}\b",
            "________",
            example,
            count=1,
            flags=re.IGNORECASE,
        )
        stem = f"请补全例句中的单词：{stem}"
        answer = term
    elif example and category == "搭配":
        gerund = re.search(r"\b([a-z]+ing)\b", example, re.IGNORECASE)
        if gerund:
            answer = gerund.group(1)
            stem = (
                example[: gerund.start(1)]
                + "________"
                + example[gerund.end(1) :]
            )
            stem = f"请用括号中动词的适当形式填空：{stem}（提示：{term}）"
        else:
            answer = str(knowledge.get("explanation") or term)
            stem = f"请补全固定搭配：{term.replace('sth.', '________', 1)}"
    elif example and category in {"语法", "句型"}:
        grammar_word = re.search(
            r"\b(is|are|was|were|has|have|had|did|does)\b", example, re.IGNORECASE
        )
        if grammar_word:
            answer = grammar_word.group(1)
            stem = (
                example[: grammar_word.start(1)]
                + "________"
                + example[grammar_word.end(1) :]
            )
            stem = f"请补全例句中的语法形式：{stem}"
        else:
            answer = str(knowledge.get("explanation") or term)
            stem = f"请补全或说明：{term.replace('sth.', '________', 1)}"
    elif category != "词汇" and term and term in sentence:
        stem = sentence.replace(term, "________", 1) + f"（请填写“{term}”对应的概念）"
    elif category == "词汇":
        phonetic = str(knowledge.get("phonetic") or "").strip()
        pos = str(knowledge.get("part_of_speech") or "").strip()
        explanation = str(knowledge.get("explanation") or "").strip()
        hint = "，".join(part for part in (phonetic, pos, explanation) if part)
        stem = f"请根据音标、词性和释义写出对应单词：{hint}。\n答案：________"
        answer = term
    else:
        explanation = str(knowledge.get("explanation") or sentence)
        words = [word for word in re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,8}", explanation)]
        target = max(words, key=len) if words else explanation[:4]
        term = target
        stem = explanation.replace(target, "________", 1)
    return {
        "knowledge_id": knowledge.get("id"),
        "qtype": "填空题",
        "stem": stem,
        "options": [],
        "answer": answer,
        "explanation": (
            f"标准答案：{answer}。知识卡片：{knowledge_summary(knowledge)}。"
            + (f"例句：{example}。" if example else f"原文：{sentence}")
        ),
        "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
        "difficulty": "基础",
    }


def generate_short_answer(
    knowledge: dict[str, Any], variant: int = 0
) -> dict[str, Any]:
    term = str(knowledge.get("term") or "该知识点")
    if _should_use_atomic_facts(knowledge):
        facts = _atomic_facts(knowledge)
        start = variant % max(len(facts), 1)
        selected = (facts[start:] + facts[:start])[:5]
        answer = "；".join(selected) + (
            "。" if selected else ""
        )
        stem = f"请简要概括“{term}”中的主要知识点。"
        explanation = "参考答案要点：" + "；".join(selected) + "。"
    else:
        answer = knowledge_summary(knowledge)
        if knowledge.get("example"):
            answer += f"。例句：{knowledge['example']}"
        stem = f"请简要说明“{term}”的含义或用法。"
        explanation = f"可结合教材原句回答：{knowledge['key_sentence']}"
    return {
        "knowledge_id": knowledge.get("id"),
        "qtype": "简答题",
        "stem": stem,
        "options": [],
        "answer": answer,
        "explanation": explanation,
        "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
        "difficulty": "基础",
    }


def generate_judgment(
    knowledge: dict[str, Any], variant: int = 0
) -> dict[str, Any]:
    term = str(knowledge.get("term") or "该知识点")
    fact = (
        _select_atomic_fact(knowledge, variant)
        if _should_use_atomic_facts(knowledge)
        else str(
            knowledge.get("explanation")
            or knowledge.get("key_sentence")
            or term
        ).strip(" 。；;")
    )
    fact = _complete_fact(knowledge, fact)
    if len(fact) > 120:
        fact = re.split(r"[。；]", fact, maxsplit=1)[0]
    if variant % 2 == 0:
        statement = fact.rstrip("。；;！？?! ")
        answer = "正确"
        explanation = f"资料原意：{fact}。"
    else:
        alternatives = [
            candidate
            for candidate in _fact_distractors(fact)
            if not _is_generic_fragment(candidate)
        ]
        if not alternatives:
            alternatives = [
                candidate
                for candidate in (
                    perturb_statement(fact, variant + index)
                    for index in range(4)
                )
                if not _is_generic_fragment(candidate)
            ]
        statement = (
            alternatives[0] if alternatives else fact
        ).rstrip("。；;！？?! ")
        if alternatives:
            answer = "错误"
            explanation = f"正确表述应为：{fact}。"
        else:
            answer = "正确"
            explanation = f"资料原意：{fact}。"
    return {
        "knowledge_id": knowledge.get("id"),
        "qtype": "判断题",
        "stem": f"判断正误：{statement}。",
        "options": ["正确", "错误"],
        "answer": answer,
        "explanation": explanation,
        "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
        "difficulty": "基础",
    }


def generate_calculation(
    knowledge: dict[str, Any], variant: int = 0
) -> dict[str, Any] | None:
    term = str(knowledge.get("term") or "该知识点")
    full_text = " ".join(
        str(knowledge.get(key) or "")
        for key in ("explanation", "key_sentence", "collocations", "example")
    )
    fact = (
        _select_atomic_fact(knowledge, variant)
        if _should_use_atomic_facts(knowledge)
        else str(knowledge.get("explanation") or knowledge.get("key_sentence") or term)
    )
    kb_match = re.search(r"1\s*KB.{0,16}?(\d+)\s*字节", full_text, re.IGNORECASE)
    if kb_match:
        per_kb = int(kb_match.group(1))
        multiplier = 2 + variant % 4
        answer_value = per_kb * multiplier
        stem = f"计算题：按照资料中的换算关系，{multiplier}KB等于多少字节？"
        answer = f"{answer_value}字节"
        explanation = f"资料给出1KB={per_kb}字节，所以{multiplier}×{per_kb}={answer_value}字节。"
    elif re.search(r"n\s*[-−]\s*1|n减1", full_text, re.IGNORECASE):
        n_value = 8 + 2 * (variant % 4)
        stem = f"计算题：样本方差分母使用n-1。当样本量n={n_value}时，分母应取多少？"
        answer = str(n_value - 1)
        explanation = f"将n={n_value}代入n-1，得到{n_value - 1}。"
    elif re.search(r"n\s*\+\s*1", full_text, re.IGNORECASE):
        n_value = 8 + 2 * (variant % 4)
        stem = f"计算题：相关公式分母使用n+1。当n={n_value}时，分母应取多少？"
        answer = str(n_value + 1)
        explanation = f"将n={n_value}代入n+1，得到{n_value + 1}。"
    elif re.search(r"(\d+)\s*[×*]\s*(\d+)", full_text):
        match = re.search(r"(\d+)\s*[×*]\s*(\d+)", full_text)
        left, right = int(match.group(1)), int(match.group(2))
        stem = f"计算题：请计算{left}×{right}，并结合“{term}”说明该数量关系。"
        answer = str(left * right)
        explanation = f"根据资料中的数量关系，{left}×{right}={left * right}。"
    else:
        # Do not manufacture a calculation question when the confirmed
        # knowledge point has no number, formula, or measurable relationship.
        return None
    return {
        "knowledge_id": knowledge.get("id"),
        "qtype": "计算题",
        "stem": stem,
        "options": [],
        "answer": answer,
        "explanation": explanation,
        "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
        "difficulty": "中等",
    }


def generate_flow(
    knowledge: dict[str, Any], variant: int = 0
) -> dict[str, Any] | None:
    term = str(knowledge.get("term") or "该知识点")
    facts = _atomic_facts(knowledge)
    combined = " ".join(
        [
            str(knowledge.get("term") or ""),
            str(knowledge.get("explanation") or ""),
            str(knowledge.get("key_sentence") or ""),
        ]
    )
    has_sequence = bool(
        re.search(
            r"步骤|阶段|顺序|先.+再|→|->|工作流程|执行流程|"
            r"处理流程|操作流程|流程包括|主要流程",
            combined,
        )
    )
    if len(facts) >= 2 and has_sequence:
        start = variant % len(facts)
        ordered = (facts[start:] + facts[:start])[:5]
        answer = " → ".join(ordered)
    elif has_sequence:
        answer = str(
            knowledge.get("explanation")
            or knowledge.get("key_sentence")
            or term
        )
    else:
        return None
    return {
        "knowledge_id": knowledge.get("id"),
        "qtype": "流程题",
        "stem": f"流程题：请按照正确顺序写出“{term}”的主要步骤或流程。",
        "options": [],
        "answer": answer,
        "explanation": f"流程要点：{answer}",
        "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
        "difficulty": "中等",
    }


def generate_code_question(
    knowledge: dict[str, Any], variant: int = 0
) -> dict[str, Any] | None:
    term = str(knowledge.get("term") or "")
    explanation = str(knowledge.get("explanation") or "")
    key_sentence = str(knowledge.get("key_sentence") or "")
    combined = " ".join((term, explanation, key_sentence))
    if not re.search(
        r"Python|SQL|代码|函数|循环|列表|元组|字典|栈|队列|树|排序|查找|"
        r"算法|数据库|主键|类|对象|程序|字符串|数组",
        combined,
        re.IGNORECASE,
    ):
        return None
    if "栈" in combined:
        answer = (
            "class Stack:\n"
            "    def __init__(self):\n"
            "        self.items = []\n\n"
            "    def push(self, value):\n"
            "        self.items.append(value)\n\n"
            "    def pop(self):\n"
            "        return self.items.pop()\n\n"
            "    def peek(self):\n"
            "        return self.items[-1]"
        )
    elif "队列" in combined:
        answer = (
            "from collections import deque\n\n"
            "class Queue:\n"
            "    def __init__(self):\n"
            "        self.items = deque()\n\n"
            "    def enqueue(self, value):\n"
            "        self.items.append(value)\n\n"
            "    def dequeue(self):\n"
            "        return self.items.popleft()"
        )
    elif re.search(r"SQL|主键|数据库", combined, re.IGNORECASE):
        answer = (
            "CREATE TABLE students (\n"
            "    student_id INT PRIMARY KEY,\n"
            "    student_name VARCHAR(50) NOT NULL\n"
            ");"
        )
    elif "列表" in combined and "元组" in combined:
        answer = (
            "numbers = [1, 2, 3]\n"
            "numbers.append(4)       # 列表可变\n"
            "point = (1, 2)          # 元组不可变\n"
            "# point[0] = 10         # 会报错"
        )
    else:
        answer = (
            "# 参考实现\n"
            f"# 需要体现的核心规则：{explanation or term}\n"
            "def solve(data):\n"
            "    # 在此实现资料中的规则\n"
            "    return data"
        )
    return {
        "knowledge_id": knowledge.get("id"),
        "qtype": "代码题",
        "stem": f"代码题：请使用Python或SQL编写示例，体现“{term}”的核心规则。",
        "options": [],
        "answer": answer,
        "explanation": f"代码实现应满足：{explanation or key_sentence}",
        "source": f"{knowledge.get('source_title', '')} {knowledge.get('source_kind', '')}".strip(),
        "difficulty": "中等",
    }


def generate_questions(
    knowledge: dict[str, Any],
    qtypes: list[str],
    distractor_pool: list[str] | None = None,
    variant: int = 0,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for qtype in qtypes:
        if qtype == "单项选择题":
            item = generate_mcq(knowledge, distractor_pool, variant)
            if item is not None:
                results.append(item)
        elif qtype == "填空题":
            results.append(generate_fill_blank(knowledge, variant))
        elif qtype == "简答题":
            results.append(generate_short_answer(knowledge, variant))
        elif qtype == "判断题":
            results.append(generate_judgment(knowledge, variant))
        elif qtype == "计算题":
            item = generate_calculation(knowledge, variant)
            if item is not None:
                results.append(item)
        elif qtype == "流程题":
            item = generate_flow(knowledge, variant)
            if item is not None:
                results.append(item)
        elif qtype == "代码题":
            item = generate_code_question(knowledge, variant)
            if item is not None:
                results.append(item)
    return results


def _parse_caret_exam(text: str) -> list[dict[str, Any]]:
    """Parse question banks exported with ~~ metadata / ^^ stem / ^^ answer."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw_line in text.replace("\r\n", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("~~"):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(current)

    parsed: list[dict[str, Any]] = []
    for block in blocks:
        metadata = block[0].lstrip("~").strip()
        meta_parts = [part.strip() for part in metadata.split("|") if part.strip()]
        section = meta_parts[1] if len(meta_parts) > 1 else ""
        stem_lines: list[str] = []
        option_texts: list[str] = []
        answer = ""
        for line in block[1:]:
            if line.startswith("^^"):
                value = line.lstrip("^").strip()
                if re.fullmatch(r"[A-Da-d]", value):
                    answer = value.upper()
                elif value:
                    stem_lines.append(value)
                continue
            if re.search(r"[A-Da-d]\s*[、，,\.．]", line):
                option_texts.append(line)
            elif stem_lines:
                stem_lines.append(line)

        options: list[str] = []
        for line in option_texts:
            matches = list(
                re.finditer(r"(?<![A-Za-z])([A-Da-d])\s*[、，,\.．]\s*", line)
            )
            for index, match in enumerate(matches):
                end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
                text_value = line[match.end() : end].strip()
                if text_value:
                    options.append(
                        f"{match.group(1).upper()}. {text_value}"
                    )
        stem = " ".join(stem_lines).strip()
        if stem:
            parsed.append(
                {
                    "qtype": "单项选择题" if options else "填空题",
                    "stem": stem,
                    "options": options,
                    "answer": answer or "未提供",
                    "explanation": "",
                    "knowledge_point": "",
                    "section": section,
                    "difficulty": "基础",
                }
            )
    return parsed


def parse_exam_text(text: str) -> list[dict[str, Any]]:
    """Parse numbered exam questions with optional A-D options and metadata."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    caret_questions = _parse_caret_exam(text)
    if caret_questions:
        return caret_questions
    marker = re.compile(r"(?m)^\s*(\d+)\s*[\.、．]\s*")
    matches = list(marker.finditer(text))
    if not matches:
        blocks = [text]
    else:
        blocks = []
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            blocks.append(text[match.end() : end].strip())

    questions: list[dict[str, Any]] = []
    for block in blocks:
        answer_match = re.search(r"(?m)^\s*答案\s*[：:]\s*(.+?)\s*$", block)
        explanation_match = re.search(
            r"(?m)^\s*(?:解析|说明)\s*[：:]\s*(.+?)\s*$", block
        )
        knowledge_match = re.search(
            r"(?m)^\s*(?:知识点|考点)\s*[：:]\s*(.+?)\s*$", block
        )
        answer = answer_match.group(1).strip() if answer_match else ""
        explanation = (
            explanation_match.group(1).strip()
            if explanation_match
            else ""
        )
        knowledge_point = (
            knowledge_match.group(1).strip() if knowledge_match else "未标注"
        )

        stem_end = len(block)
        for match in (answer_match, explanation_match, knowledge_match):
            if match:
                stem_end = min(stem_end, match.start())
        stem_block = block[:stem_end].strip()
        option_matches = list(
            re.finditer(r"(?m)^\s*([A-Da-d])\s*[\.、．:：]\s*(.+?)\s*$", stem_block)
        )
        options: list[str] = []
        if option_matches:
            stem = stem_block[: option_matches[0].start()].strip()
            for match in option_matches:
                options.append(f"{match.group(1).upper()}. {match.group(2).strip()}")
            qtype = "单项选择题"
        else:
            stem = stem_block
            if "____" in stem or "______" in stem:
                qtype = "填空题"
            elif re.search(r"简述|解释|说明|论述|为什么", stem):
                qtype = "简答题"
            else:
                qtype = "单项选择题" if answer.upper() in {"A", "B", "C", "D"} else "简答题"

        if stem:
            questions.append(
                {
                    "qtype": qtype,
                    "stem": stem,
                    "options": options,
                    "answer": answer,
                    "explanation": explanation,
                    "knowledge_point": knowledge_point,
                    "difficulty": "基础",
                }
            )
    return questions
