"""Turn raw exam questions into natural knowledge points.

The title is inferred from the question intent and the correct answer, not by
blindly slicing the stem. The full conclusion remains under the title as the
specific content branch.
"""
from __future__ import annotations

import re
from typing import Any


BLANK_RE = re.compile(
    r"_{2,}|＿{2,}|[（(]\s*[）)]|[ \t\u3000]{3,}"
)
NEGATIVE_RE = re.compile(
    r"不是|不属于|不正确|错误|不包括|不需要|不能|除外|不是由"
)
CONCEPT_SUFFIXES = (
    "方式",
    "方法",
    "技术",
    "算法",
    "结构",
    "程序",
    "处理器",
    "设备",
    "管理",
    "机制",
    "策略",
    "协议",
    "系统",
    "模型",
    "接口",
    "文件",
    "中断",
    "名",
)

CALCULATION_CUES_RE = re.compile(
    r"计算|求出?|算出|等于多少|为多少|是多少|有多少|多少个|多少位|"
    r"至少需要|至多可|最少需|最大(?:长度|容量|数量|位数|值)|"
    r"最小(?:长度|容量|数量|位数|值)|利用率|磁道数|总时间|"
    r"移动时间|访问序列|访存次数|平均访问时间"
)
UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:位|字节|[KMGT]?B|页|块|个|条|次|分钟|"
    r"小时|秒|ms|%|％|MHz|GHz)",
    re.IGNORECASE,
)
BAD_TERM_VALUES = {
    "的",
    "是",
    "的是",
    "了",
    "着",
    "过",
    "吗",
    "呢",
    "啊",
    "吧",
    "其",
    "这",
    "那",
    "这个",
    "那个",
    "问题",
    "题目",
    "选项",
    "说法",
    "叙述",
    "知识点",
    "知识要点",
    "习题知识点",
    "习题提炼",
    "分类要点",
    "主要目的",
    "主要原因",
}


def _clean(value: str) -> str:
    value = str(value or "").replace("^^", "")
    return re.sub(r"\s+", " ", value).strip(" ，,。；;：:？?")


def is_calculation_question(
    question: dict[str, Any],
    answer_text: str = "",
) -> bool:
    """Return True for numeric calculation exercises that should not become cards."""
    stem = _clean(question.get("stem") or "")
    answer = _clean(answer_text or question.get("answer") or "")
    if not stem:
        return False
    if CALCULATION_CUES_RE.search(stem):
        return True
    combined = f"{stem} {answer}"
    if UNIT_RE.search(combined) and re.search(
        r"(?:若|设|已知).{0,60}(?:则|那么|求|为|是|等于)|"
        r"(?:则|那么).{0,30}(?:为|是|等于|多少|几)",
        stem,
    ):
        return True
    return False


def normalize_question_term(term: str) -> str:
    """Normalize topic wording without changing its core concept."""
    value = _clean(term)
    value = re.sub(
        r"^(?:请问|下列|以下|下述|下面|关于|对于|有关|若|如果|当|设|已知|"
        r"一个|一种|某个?)",
        "",
        value,
    ).strip(" 的")
    value = re.sub(
        r"(?:的)?(?:系统|过程|情况)?(?:中|时)$",
        "",
        value,
    ) if len(value) >= 4 else value
    value = re.sub(r"^(?:在|对|把|将)", "", value).strip()
    return value.strip(" ，,。；;：:？?的")


def is_valid_question_term(term: str) -> bool:
    """Reject particles, fragments and questions that cannot be card titles."""
    value = normalize_question_term(term)
    if not value or value in BAD_TERM_VALUES:
        return False
    if len(value) < 2:
        # Keep one-character subject terms such as “栈 / 树 / 图 / 表”.
        return bool(
            re.fullmatch(r"[\u4e00-\u9fff]", value)
            and not re.fullmatch(
                r"[的是了着过吗呢啊吧其这那和与及或在为对把将被]",
                value,
            )
        )
    if re.fullmatch(r"[的是了着过吗呢啊吧其这那和与及或在为对把将被]+", value):
        return False
    if re.fullmatch(r"[\d\s.,，%+\-—/]+", value):
        return False
    if re.search(r"多少|什么|哪一|是否|[（(]\s*[）)]|_{2,}", value):
        return False
    if re.match(r"^(?:的|是|了|着|过|吗|呢|啊|吧)", value):
        return False
    return True


def _resolved_stem(stem: str, answer: str) -> tuple[str, bool]:
    blank = BLANK_RE.search(stem)
    if not blank:
        return _clean(stem), False
    return _clean(stem[: blank.start()] + answer + stem[blank.end() :]), True


def _extract_topic(stem: str, answer: str) -> str:
    text = _clean(stem)
    calculation_target = re.search(
        r"([^，。；;]{2,18}(?:利用率|磁道数|总时间|移动时间|访问序列))",
        text,
    )
    if calculation_target:
        target = _clean(calculation_target.group(1))
        target = re.sub(
            r"^(?:则|求|计算|系统的|该|其)",
            "",
            target,
        )
        if len(target) >= 3:
            return target[:20]
    explicit = re.search(
        r"(?:关于|对于|有关)(.+?)的(?:说法|叙述|描述|叙述中|理解)",
        text,
    )
    if explicit:
        return _clean(explicit.group(1))[:20]
    in_context = re.search(
        r"(?:(?:在|针对)(.+?)|^(.+?))"
        r"(?:过程中|情况下|中(?=[，,的\s]))",
        text,
    )
    if in_context:
        topic = _clean(
            in_context.group(1) or in_context.group(2)
        )
        topic = re.sub(
            r"^(?:下列|以下|下述|下面)",
            "",
            topic,
        )
        if len(topic) >= 2:
            return topic[:20]
    for pattern in (
        r"^(.{1,20}?)(?:的主要(?:特点|作用|目的|方法|内容|性质)|"
        r"的叙述|的说法|的作用|的特点|的目的)",
        r"^(.{2,20}?)(?:通常|一般|主要|可以|不能|需要|由|分为|采用|是一种|是指)",
    ):
        match = re.search(pattern, text)
        if match:
            topic = _clean(match.group(1))
            topic = re.sub(
                r"^(?:下列|以下|下述|下面|有关|关于|对于)",
                "",
                topic,
            ).rstrip("的")
            if len(topic) >= 1:
                return topic[:20]
    return ""


def _intent(stem: str, answer: str) -> str:
    if is_calculation_question({"stem": stem}, answer):
        return "计算"
    if re.search(r"\d+(?:\.\d+)?", answer) and re.search(
        r"计算|利用率|磁道数|时间|访问序列|多少|几", stem
    ):
        return "计算"
    if re.search(r"层次|结构", stem):
        return "结构"
    if re.search(r"分类|分为|组成|构成", stem):
        return "分类"
    if re.search(
        r"目的|作用|作用是什么|为了|推动因素|主要因素|原因",
        stem,
    ):
        return "目的"
    if re.search(r"流程|顺序|次序|排列|首先|然后|先后", stem):
        return "流程"
    if re.search(r"算法|调度", stem):
        return "算法"
    if re.search(r"采用了.+技术", stem):
        return "一般"
    if re.search(r"并行|串行|互斥", stem):
        return "特征"
    if re.search(r"称为|叫做|是指|是一种|是", stem):
        return "定义"
    if NEGATIVE_RE.search(stem):
        return "辨析"
    return "一般"


def _short_answer(answer: str) -> bool:
    compact = _clean(answer)
    return (
        1 <= len(compact) <= 12
        and not re.search(
            r"可以|能够|减少|提高|完成|处理|进行|使用|需要|"
            r"因为|所以|如果|当|最多|至少|不限",
            compact,
        )
    )


def summarize_question(
    question: dict[str, Any],
    answer_text: str,
) -> tuple[str, str] | None:
    stem = str(question.get("stem") or "")
    answer = _clean(answer_text)
    if (
        not _clean(stem)
        or not answer
        or answer in {"未提供", "未标注", "未知"}
    ):
        return None
    if is_calculation_question(question, answer):
        return None
    if NEGATIVE_RE.search(stem):
        # Negative questions are summarized from the true alternatives by the
        # existing answer-derivation path.
        return None
    resolved, has_blank = _resolved_stem(stem, answer)
    topic = _extract_topic(stem, answer)
    intent = _intent(stem, answer)

    # Explicit classification wording: "按 ___ 分类可将设备分为..."
    classify = re.search(
        r"按\s*(.+)|\b按.*分类",
        _clean(stem),
    )
    if "分类" in stem and has_blank:
        blank = BLANK_RE.search(stem)
        before = _clean(stem[: blank.start()])
        after = _clean(stem[blank.end() :])
        subject_match = re.search(
            r"(?:分类|划分).*?(?:将|把)?"
            r"([\u4e00-\u9fffA-Za-z0-9/]{1,12}?)(?:分为|划分为)",
            after,
        )
        before_subject = re.sub(
            r"^(?:按|根据)|(?:按|根据)$",
            "",
            before,
        ).strip()
        subject = (
            _clean(subject_match.group(1))
            if subject_match
            else (before_subject or topic)
        )
        subject = re.sub(
            r"^(?:可将|将|把)",
            "",
            subject,
        ).strip()
        term = (
            f"{subject}按{answer}分类"
            if subject
            else f"{answer}分类"
        )
    elif re.search(r"这种.+?(?:称为|叫做)", stem):
        tail = _clean(
            stem[BLANK_RE.search(stem).end() :]
            if BLANK_RE.search(stem)
            else ""
        )
        term = f"{answer}{tail[:4]}" if tail else answer
    elif re.search(r"(?:方式是|目的是|因素是|原因是|程序是|算法是)\s*$", _clean(stem)):
        if intent in {"目的", "一般"} and not _short_answer(answer):
            base = topic or _clean(stem)
            if "目的" in stem:
                term = f"{base.rstrip('的')}的主要目的"
            elif "推动因素" in stem:
                term = f"{base.rstrip('的')}推动因素"
            else:
                term = f"{base.rstrip('的')}的结论"
        else:
            term = answer if _short_answer(answer) else (topic or answer)
    elif re.search(r"(?:一种|称为|称为\s+)\s*$", _clean(stem)):
        term = answer
    elif intent == "计算":
        base = topic or answer or "题目"
        term = f"{base.rstrip('的')}计算"
    elif intent == "流程":
        flow_target = re.search(
            r"发出(.+?)(?:后|时)",
            _clean(stem),
        )
        base = (
            _clean(flow_target.group(1))
            if flow_target
            else (topic or answer or "处理")
        )
        term = f"{base}流程"
    elif intent == "算法":
        base = topic or answer or "调度"
        term = base if base.endswith("算法") else f"{base}算法"
    elif intent == "特征":
        base = topic or "系统"
        term = f"{base}的并行特征"
    elif intent == "分类":
        term = f"{topic}分类" if topic else (answer if _short_answer(answer) else "分类要点")
    elif intent == "结构":
        term = (
            f"{topic.rstrip('的')}层次结构"
            if topic
            else "层次结构"
        )
    elif intent == "目的":
        if "推动因素" in stem or "主要因素" in stem:
            term = (
                f"{topic.rstrip('的')}推动因素"
                if topic
                else "主要推动因素"
            )
        elif "原因" in stem:
            term = f"{topic}的原因" if topic else "主要原因"
        else:
            term = (
                f"{topic.rstrip('的')}的主要目的"
                if topic
                else "主要目的"
            )
    elif has_blank and re.search(
        r"(?:采用|使用|通过)(.+?)[，,]",
        _clean(stem),
    ):
        technique = re.search(
            r"(?:采用|使用|通过)(.+?)[，,]",
            _clean(stem),
        )
        term = re.sub(
            r"^了",
            "",
            _clean(technique.group(1)),
        )
    elif (
        has_blank
        and _short_answer(answer)
        and (
            not any(
                answer.endswith(suffix)
                for suffix in CONCEPT_SUFFIXES
            )
            or bool(
                re.search(
                    r"[与和]\s*$",
                    stem[: BLANK_RE.search(stem).start()],
                )
            )
        )
        and not (intent == "定义" and topic)
    ):
        blank = BLANK_RE.search(stem)
        before = _clean(stem[: blank.start()])
        connector = (
            "与"
            if before.endswith(("与", "和"))
            else ""
        )
        context = re.sub(
            r"^(?:.*?(?:系统在接到用户关于|用户关于|对于|关于|在|对))",
            "",
            before,
        ).strip("的与和把将被")
        if re.search(r"(?:称为|是一种|叫做|是)$", before):
            after_tail = _clean(
                stem[blank.end() :]
                if blank
                else ""
            )
            noun_tail = re.match(
                r"(时间|设备|方式|技术|方法|结构|程序|中断)",
                after_tail,
            )
            term = (
                f"{answer}{noun_tail.group(1)}"
                if noun_tail
                else answer
            )
        elif context:
            term = f"{context}{connector}{answer}"
        else:
            term = answer
    elif re.match(
        r"^(.{2,16}?)是(.{2,12}?)[，,].*(?:每一时刻|最多|至少|只能)",
        _clean(stem),
    ):
        property_match = re.match(
            r"^(.{2,16}?)是(.{2,12}?)[，,]",
            _clean(stem),
        )
        if property_match:
            subject = _clean(property_match.group(1))
            feature = _clean(property_match.group(2))
            feature = re.sub(r"(?:设备|系统|对象)$", "", feature)
            term = f"{subject}的{feature}特征"
        else:
            term = topic or answer
    elif _short_answer(answer) and any(
        answer.endswith(suffix)
        for suffix in CONCEPT_SUFFIXES
    ) and not (intent == "定义" and topic):
        term = answer
    else:
        topic_term = topic or re.sub(
            r"^(?:下列|以下|下述|下面|关于|对于|有关)",
            "",
            _clean(stem),
        )
        if re.search(
            r"^(?:叙述|选项|说法|各项)",
            topic_term,
        ):
            answer_topic = _extract_topic(answer, "")
            if not answer_topic:
                answer_topic = re.split(
                    r"[，,。；;]|也|可能|可以|通常|一般",
                    _clean(answer),
                    maxsplit=1,
                )[0]
            topic_term = answer_topic or topic_term
        term = topic_term[:20] if len(topic_term) >= 3 else (topic or "知识要点")

    term = re.sub(
        r"(?:操作命令|命令后|方法中|方式中)$",
        "",
        _clean(term),
    )
    term = normalize_question_term(term)
    if not is_valid_question_term(term):
        return None

    about_correct = re.search(
        r"(?:关于|对于|有关).+?的(?:说法|叙述|描述).*?"
        r"(?:正确|错误)的是",
        _clean(stem),
    )
    if about_correct and len(answer) >= 6:
        detail = answer.rstrip("。") + "。"
    elif intent == "计算":
        detail = f"按题目条件计算，结果为：{answer}。"
    elif intent == "流程" and re.search(
        r"→|->|次序|顺序", answer
    ):
        detail = f"正确顺序为：{answer}。"
    elif intent == "目的":
        detail = (
            f"答案是：{answer}。"
            if not has_blank
            else resolved.rstrip("。") + "。"
        )
    elif _short_answer(answer) and term == answer:
        detail = resolved.rstrip("。") + "。"
    else:
        detail = resolved.rstrip("。") + "。"
        if not has_blank and answer and answer not in detail:
            detail = f"{detail.rstrip('。')}：{answer}。"
    return term[:24], detail
