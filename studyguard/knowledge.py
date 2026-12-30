from __future__ import annotations

import re
from collections import Counter
from typing import Any


SENTENCE_RE = re.compile(r"[^。！？；\n]+[。！？；]?")
SEMANTIC_FRAGMENT_MAX_CHARS = 180
DEFINITION_RE = re.compile(
    r"^\s*(?:\d+[\.、．]\s*)?"
    r"(?P<term>[A-Za-z\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff（）()·\- ]{0,19}?)"
    r"(?:是指|被称为|称为|定义为|叫做|是|记作|[:：]\s*(?:指|表示)?)"
    r"(?P<definition>[^。；\n]{2,180})[。；]?\s*$"
)
CET_CARD_RE = re.compile(
    r"^\s*\[(?P<category>词汇|搭配|语法|句型|易混词|写作表达)\]\s*(?P<body>.+?)\s*$"
)

NOISE_LINE_RE = re.compile(
    r"(?:个人简历|硕士生导师|点击查看源网页|百度提醒您|"
    r"意见建议|返回旧版|反馈|版权所有|"
    r"\b\d{11}\b|@[A-Za-z0-9._-]+|https?://|www\.)"
    r"|\b(?:19|20)\d{2}\s*[.\-/年]\s*\d{1,2}"
    r"|(?:博士|硕士|学士|本科|研究生)\s*$",
    flags=re.IGNORECASE,
)

KNOWLEDGE_PREDICATE_RE = re.compile(
    r"是|指|称为|叫做|包括|包含|分为|组成|构成|属于|用于|"
    r"解决|具有|特点|特征|核心|主要|可以|需要|通过|采用|"
    r"支持|实现|提供|负责|提高|降低|增长|发展|表示|"
    r"分析|提升|助力|帮助|挖掘|预测|推动|改变"
)


def _is_noise_line(line: str) -> bool:
    value = re.sub(r"\s+", " ", str(line or "")).strip()
    if not value:
        return True
    if re.fullmatch(
        r"[\d\s.．、，,()（）\[\]【】]+",
        value,
    ):
        return True
    if NOISE_LINE_RE.search(value):
        return True
    if re.search(
        r"高速公路|红绿灯|打车约|方案[一二三123]|"
        r"公里|途径\s*[:：]",
        value,
    ):
        return True
    if re.fullmatch(r"[\d\s.,，%+\-—_/]+", value):
        return True
    if len(value) <= 3 and value in {"个人简历", "定义", "特征", "概述"}:
        return False
    return False


def _merge_wrapped_knowledge_lines(text: str) -> list[str]:
    """Merge OCR/PPT wrapped lines while keeping headings separate."""
    raw_lines = [line.strip() for line in normalize_space(text).splitlines()]
    units: list[str] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        value = re.sub(r"\s+", " ", buffer).strip()
        if value:
            units.append(value)
        buffer = ""

    for line in raw_lines:
        if not line:
            flush()
            continue
        if line in {"l", "n", "p", "•", "·"}:
            flush()
            continue
        line = re.sub(r"^[npl](?=[\u4e00-\u9fff])", "", line).strip()
        if not line:
            continue
        if CET_CARD_RE.match(line) and "|" in line:
            flush()
            units.append(line)
            continue
        if _is_noise_line(line):
            flush()
            continue
        is_heading = _is_section_heading(line) and not buffer
        if is_heading:
            flush()
            units.append(line)
            continue
        bullet_match = re.match(
            r"^(?:[•·\-–]|[npl]\s+)\s*(.+)$", line
        )
        if bullet_match:
            flush()
            buffer = bullet_match.group(1).strip()
            if re.search(r"[。！？；;]$", buffer):
                flush()
            continue
        if (
            buffer
            and not re.search(r"[。！？；;]$", buffer)
            and len(buffer) + len(line) <= 280
        ):
            separator = (
                " "
                if re.search(r"[A-Za-z0-9]$", buffer)
                and re.match(r"^[A-Za-z0-9]", line)
                else ""
            )
            buffer = buffer + separator + line
            if re.search(r"[。！？；;]$", line):
                flush()
            continue
        flush()
        buffer = line
        if re.search(r"[。！？；;]$", line):
            flush()
    flush()
    return units


def _parse_note_heading(
    line: str,
) -> tuple[int, str] | None:
    """Recognise OCR headings even when punctuation was lost.

    Image notes frequently produce headings such as ``一随机事件及其运算`` or
    ``二概率的定义`` without the usual comma/顿号. They are still structural
    boundaries and must not be merged into a previous definition.
    """
    value = re.sub(r"\s+", " ", str(line or "")).strip("·•-– ")
    if not value or len(value) > 40:
        return None
    if re.match(r"^\d{1,2}:\d{2}", value):
        return None
    chapter = re.match(
        r"^(第[一二三四五六七八九十0-9]+[章节部分])\s*(.*)$",
        value,
    )
    if chapter:
        title = chapter.group(2).strip(" ：:、-")
        return (
            1,
            (
                f"{chapter.group(1)} {title}"
                if title
                else chapter.group(1)
            ),
        )
    chinese_section = re.match(
        r"^([一二三四五六七八九十]+)\s*[,，、.．]?\s*(.+)$",
        value,
    )
    if (
        chinese_section
        and 2 <= len(chinese_section.group(2).strip()) <= 28
        and not re.search(
            r"是指|称为|表示为|包括|包含|同时发生|不可能发生|"
            r"可能出现|用于计算",
            chinese_section.group(2),
        )
    ):
        return 2, chinese_section.group(2).strip(" ：:、-")
    numeric = re.match(
        r"^(\d{1,2})\s*[.、．]\s*(.+)$", value
    ) or re.match(
        r"^(\d{1,2})(?=(?:基本|概念|事件间|概率|运算|定义|"
        r"性质|方法|原理|分类|特点|步骤|条件|公式))(.+)$",
        value,
    )
    if numeric:
        title = numeric.group(2).strip(" ：:、-")
        if (
            2 <= len(title) <= 24
            and not re.search(
                r"[。！？；;]|发生|表示|等于|大于|小于|"
                r"不可能|同时",
                title,
            )
        ):
            return 3, title
    return None


def _extract_structured_notes(
    text: str,
) -> list[dict[str, Any]]:
    """Build chapter/section/topic candidates from line-structured notes."""
    lines = [
        re.sub(r"^[npl](?=[\u4e00-\u9fff])", "", line.strip()).strip()
        for line in normalize_space(text).splitlines()
    ]
    chapter = ""
    section = ""
    topic = ""
    buckets: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def new_bucket() -> dict[str, Any]:
        nonlocal current
        current = {
            "chapter": chapter,
            "section": section,
            "topic": topic,
            "lines": [],
        }
        buckets.append(current)
        return current

    for raw_line in lines:
        line = raw_line.strip()
        if not line or _is_noise_line(line):
            continue
        heading = _parse_note_heading(line)
        if heading:
            level, title = heading
            if level == 1:
                chapter = title
                section = ""
                topic = ""
            elif level == 2:
                section = title
                topic = ""
            else:
                topic = title
            new_bucket()
            continue
        if not (chapter or section or topic):
            continue
        # Clearly formula-only short rows belong to the preceding topic.
        if current is None:
            new_bucket()
        normalized = line.strip("；; ")
        if normalized and normalized not in current["lines"]:
            current["lines"].append(normalized)

    items: list[dict[str, Any]] = []
    for bucket in buckets:
        details = [
            value
            for value in bucket["lines"]
            if len(re.sub(r"[\W_]+", "", value)) >= 2
        ]
        if not details:
            continue
        chapter_name = str(bucket["chapter"] or "OCR笔记")
        section_name = str(bucket["section"] or "")
        topic_name = str(bucket["topic"] or "")
        if section_name and topic_name:
            term = f"{section_name} · {topic_name}"
        else:
            term = topic_name or section_name or chapter_name
        explanation = "；".join(
            piece.rstrip("；;。") for piece in details[:20]
        )
        if len(explanation) > 1200:
            explanation = explanation[:1197].rstrip("；;，, ") + "…"
        category = chapter_name
        if section_name and section_name not in category:
            category = f"{category} > {section_name}"
        key_sentence = explanation
        rule_score = min(
            5.2,
            3.0
            + min(len(details), 8) * 0.18
            + min(len(explanation), 160) / 160,
        )
        items.append(
            {
                "term": term,
                "explanation": explanation + (
                    "" if explanation.endswith(("。", "！", "？", "…")) else "。"
                ),
                "key_sentence": key_sentence,
                "category": category,
                "knowledge_type": "章节笔记",
                "rule_score": round(rule_score, 4),
                "source_hint": "笔记标题层级抽取",
            }
        )
    return items


def _is_meaningful_knowledge_sentence(sentence: str) -> bool:
    value = str(sentence or "").strip()
    chinese_count = len(re.findall(r"[\u4e00-\u9fff]", value))
    if chinese_count < 4 or _is_noise_line(value):
        return False
    definition_match = DEFINITION_RE.match(value)
    if definition_match and KNOWLEDGE_PREDICATE_RE.search(
        definition_match.group("definition")
    ):
        return True
    if not KNOWLEDGE_PREDICATE_RE.search(value):
        return False
    ascii_count = len(re.findall(r"[A-Za-z0-9]", value))
    if ascii_count > chinese_count * 1.8 and not re.search(
        r"数据|系统|文件|计算|框架|协议|模型", value
    ):
        return False
    return True


def normalize_space(text: str) -> str:
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences_with_metadata(
    text: str,
    *,
    max_chars: int = SEMANTIC_FRAGMENT_MAX_CHARS,
) -> list[dict[str, Any]]:
    """Split on sentence punctuation first, then safe clause boundaries.

    Fragments that still exceed max_chars are explicitly marked and must not
    be sent directly to the short-sentence BiLSTM/RoBERTa classifiers.
    """
    text = normalize_space(text)
    raw_sentences: list[str] = []
    for raw in text.splitlines():
        raw = raw.strip(" \t-•·")
        if not raw:
            continue
        # Structured CET knowledge cards use “|” as a field separator and may
        # contain Chinese semicolons inside a field. Keep the complete card as
        # one semantic unit instead of splitting it into fragments.
        if CET_CARD_RE.match(raw) and "|" in raw:
            raw_sentences.append(raw)
            continue
        for match in SENTENCE_RE.findall(raw):
            sentence = match.strip()
            if len(re.sub(r"\W", "", sentence)) >= 4:
                raw_sentences.append(sentence)

    sentences: list[dict[str, Any]] = []
    for sentence in raw_sentences:
        compact_length = len(re.sub(r"\s+", "", sentence))
        if compact_length <= max_chars:
            sentences.append(
                {
                    "text": sentence,
                    "length": compact_length,
                    "too_long": False,
                    "reason": "",
                }
            )
            continue
        # Prefer comma/colon boundaries instead of blindly cutting a semantic
        # sentence in the middle.
        clauses = [
            part.strip()
            for part in re.split(r"(?<=[，,：:])", sentence)
            if part.strip()
        ]
        buffer = ""
        pieces: list[str] = []
        for clause in clauses:
            if buffer and len(re.sub(r"\s+", "", buffer + clause)) > max_chars:
                pieces.append(buffer.strip())
                buffer = clause
            else:
                buffer += clause
        if buffer.strip():
            pieces.append(buffer.strip())
        for piece in pieces:
            piece_length = len(re.sub(r"\s+", "", piece))
            too_long = piece_length > max_chars
            sentences.append(
                {
                    "text": piece,
                    "length": piece_length,
                    "too_long": too_long,
                    "reason": (
                        f"超过{max_chars}字且无法在安全标点处继续切分"
                        if too_long
                        else ""
                    ),
                }
            )

    # Keep order and remove exact duplicates.
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for sentence in sentences:
        key = re.sub(r"\s+", "", sentence["text"])
        if key not in seen:
            seen.add(key)
            result.append(sentence)
    return result


def split_sentences(
    text: str,
    *,
    max_chars: int = SEMANTIC_FRAGMENT_MAX_CHARS,
    mark_long: bool = False,
) -> list[str]:
    items = split_sentences_with_metadata(text, max_chars=max_chars)
    if not mark_long:
        return [item["text"] for item in items]
    return [
        (
            f"[过长片段·未送入深度模型] {item['text']}"
            if item["too_long"]
            else item["text"]
        )
        for item in items
    ]


def _sentence_score(sentence: str) -> float:
    score = 0.0
    if re.search(r"是指|定义为|称为|叫做|记作|是一种|是一个", sentence):
        score += 5.0
    if re.search(r"定理|定律|公式|定义|性质|原理|结论|规则", sentence):
        score += 3.0
    if re.search(r"若|如果|则|那么|当.+时|仅当|必须|一定", sentence):
        score += 2.5
    if re.search(r"大于|小于|等于|不小于|不大于|属于|表示|包含", sentence):
        score += 2.0
    if re.search(r"不|非|无|未|没有", sentence):
        score += 0.8
    if re.search(
        r"文件|数据|节点|系统|组成|包括|作用|特点|过程|步骤|用于|实现|分为|原理|关系|技术|方法|解决",
        sentence,
    ):
        score += 1.8
    if re.search(r"技术|方法|解决", sentence):
        score += 1.2
    if re.search(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b", sentence):
        score += 1.1
    if re.search(r"[：:]", sentence):
        score += 0.8
    digit_bonus = min(len(re.findall(r"\d+(?:\.\d+)?", sentence)), 3) * 0.4
    length_bonus = min(len(sentence), 80) / 80
    return score + digit_bonus + length_bonus


def _is_section_heading(line: str) -> bool:
    value = re.sub(r"\s+", " ", line.strip())
    if not value or len(value) > 32:
        return False
    if re.search(r"(?:日期|课程|课题|笔记栏|线索栏|总结栏)\s*[:：]", value):
        return False
    if re.search(r"[。！？；;]", value):
        return False
    if re.match(
        r"^(?:第[一二三四五六七八九十0-9]+[章节部分]|"
        r"[一二三四五六七八九十]+[、.．]|\d+(?:\.\d+)*[、.．]?)",
        value,
    ):
        return True
    base = re.sub(
        r"[（(](?:课堂)?(?:教材节选|示例|课堂笔记)[）)]$", "", value
    ).strip()
    if re.search(r"(?:笔记|教材|讲义|总结|概述|原理|结构|基础|目录|导论)$", base):
        return True
    if re.fullmatch(r"[A-Z][A-Za-z0-9 _-]{2,28}", value):
        return True
    # In Cornell notes and lecture slides, standalone short lines are usually
    # section titles. Do not treat definition-like sentences as headings.
    if (
        2 <= len(base) <= 26
        and not re.search(r"[，,：:。！？?!；;]", base)
        and not re.search(r"是|指|表示|包括|属于|采用|等于|大于|小于|称为", base)
    ):
        return True
    return False


def _clean_heading(line: str) -> str:
    value = re.sub(r"^\s*(?:第[一二三四五六七八九十0-9]+[章节部分]|"
                   r"[一二三四五六七八九十]+[、.．]|\d+(?:\.\d+)*[、.．]?)\s*",
                   "", line.strip())
    value = re.sub(r"^[npl]\s+", "", value).strip()
    value = re.sub(
        r"[（(](?:课堂)?(?:教材节选|示例|课堂笔记)[）)]$", "", value
    ).strip(" ：:、-")
    return value[:28] or "核心知识点"


def _section_lookup(text: str) -> dict[str, str]:
    lookup: dict[str, str] = {}
    current = "核心知识点"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        is_bullet = bool(
            re.match(
                r"^(?:[•·\-–]|[npl](?:\s+|(?=[\u4e00-\u9fff])))",
                line,
            )
        )
        if (
            len(line) < 3
            or _is_noise_line(line)
            or re.search(r"(?:日期|课程|课题|笔记栏|线索栏)\s*[:：]", line)
            or re.match(r"^\d{1,2}:\d{2}", line)
        ):
            continue
        if not is_bullet and _is_section_heading(line) and "|" not in line:
            current = _clean_heading(line)
            continue
        for sentence in re.findall(r"[^。！？；\n]+[。！？；]?", line):
            sentence = sentence.strip()
            if sentence:
                lookup[re.sub(r"\s+", "", sentence)] = current
    return lookup


def _clean_term(term: str) -> str:
    term = re.sub(r"^\s*\d+[\.、．]\s*", "", term).strip(" ：:，,")
    term = re.sub(r"^[npl]\s+", "", term).strip()
    term = re.sub(r"^(?:在|对|对于|关于|由|把|将)", "", term).strip()
    term = re.sub(r"[就并而且]+$", "", term).strip()
    if term.endswith("来说"):
        return ""
    return term[:24]


def _is_valid_term(term: str) -> bool:
    value = str(term or "").strip()
    if not value or len(value) > 24:
        return False
    if len(value) == 1 and not re.match(r"^[\u4e00-\u9fff]$", value):
        return False
    if value in {
        "这",
        "其",
        "它",
        "此",
        "该",
        "也",
        "而",
        "并",
        "就",
        "可",
        "但",
        "则",
        "和",
        "与",
        "及",
        "或",
        "在",
        "对",
        "为",
        "是",
        "有",
        "无",
        "不",
        "非",
        "本文",
        "我们",
        "大家",
    }:
        return False
    if value.startswith(
        (
            "这就",
            "这些",
            "那些",
            "这里",
            "这样",
            "这种",
            "其中",
            "如果",
            "如图",
            "如下",
            "具体步骤",
            "需要详细",
            "例如",
            "比如",
            "举例",
            "需要注意",
            "需要指出",
            "一个典型",
            "以下",
            "下面",
            "实际上",
        )
    ):
        return False
    if value.startswith(("一个时代", "自古不变")):
        return False
    if re.search(r"[，,。！？?!；;]", value):
        return False
    if re.fullmatch(r"(?:19|20)\d{2}年?", value):
        return True
    return True


def _extract_fallback_term(sentence: str) -> str:
    cleaned = re.sub(r"^\s*\d+[\.、．]\s*", "", sentence).strip()
    acronym = re.match(
        r"^([A-Za-z][A-Za-z0-9_-]{1,15})[（(]", cleaned
    )
    if acronym:
        return acronym.group(1)
    parenthetical = re.findall(r"[（(]([^）)]{2,20})[）)]", cleaned)
    for candidate in parenthetical:
        if (
            len(re.findall(r"[\u4e00-\u9fff]", candidate)) >= 2
            and _is_valid_term(_clean_term(candidate))
        ):
            return _clean_term(candidate)
    if re.match(r"^(?:19|20)\d{2}年", cleaned) and re.search(
        r"数据量|数据规模", cleaned
    ):
        return "全球数据量规模"
    for marker in ("是指", "定义为", "称为", "叫做", "表示", "指", "是"):
        if marker in cleaned:
            candidate = cleaned.split(marker, 1)[0].strip()
            candidate = re.sub(r"[就并而且]+$", "", candidate).strip()
            if 2 <= len(candidate) <= 20 and _is_valid_term(candidate):
                return _clean_term(candidate)
    action_prefix = re.split(
        r"主要|用于|通过|可以|需要|采用", cleaned, maxsplit=1
    )[0]
    if action_prefix and action_prefix != cleaned and len(action_prefix) <= 20:
        value = _clean_term(action_prefix)[:16]
        if _is_valid_term(value):
            return value
    candidate = re.split(
        r"[，,：:；;。]|并|也|仍|不能|没有|由|属于|包括",
        cleaned,
        maxsplit=1,
    )[0].strip()
    candidate = _clean_term(candidate)[:16]
    return candidate if _is_valid_term(candidate) else ""


def _parse_cet_card(line: str) -> dict[str, Any] | None:
    outer = CET_CARD_RE.match(line)
    if not outer:
        return None
    category = outer.group("category")
    parts = [part.strip() for part in outer.group("body").split("|")]
    if not parts:
        return None
    term = parts[0].strip()
    if not term:
        return None
    phonetic = parts[1].strip() if len(parts) > 1 else ""
    part_of_speech = parts[2].strip() if len(parts) > 2 else ""
    explanation = parts[3].strip() if len(parts) > 3 else ""
    collocations: list[str] = []
    example = ""
    for extra in parts[4:]:
        if not extra:
            continue
        normalized = extra.replace(":", "：")
        if "：" in normalized:
            label, value = normalized.split("：", 1)
            label = label.strip()
            value = value.strip()
        else:
            label, value = "补充", normalized.strip()
        if label in {"搭配", "结构", "规则", "用法"}:
            collocations.append(f"{label}：{value}")
        elif label in {"例句", "示例"}:
            example = value
        elif value:
            collocations.append(f"{label}：{value}")
    if phonetic in {"-", "—"}:
        phonetic = ""
    if part_of_speech in {"-", "—"}:
        part_of_speech = ""
    if not explanation:
        explanation = term
    return {
        "term": term,
        "explanation": explanation,
        "key_sentence": line.strip(),
        "category": category,
        "phonetic": phonetic,
        "part_of_speech": part_of_speech,
        "collocations": "；".join(collocations),
        "example": example,
    }


def _extract_numbered_list_facts(text: str) -> list[dict[str, Any]]:
    """Turn a heading followed by a numbered list into one structured point."""
    lines = [line.strip() for line in normalize_space(text).splitlines()]
    facts: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        if not line or _is_noise_line(line) or not _is_section_heading(line):
            continue
        if re.search(r"成绩|课程|简历|目录", line):
            continue
        entries: list[str] = []
        cursor = index + 1
        while cursor < len(lines) and cursor <= index + 12:
            candidate = lines[cursor].strip("•·- ")
            if not candidate:
                if entries:
                    break
                cursor += 1
                continue
            numbered = re.match(r"^(\d{1,2})\s*[.、．]\s*(.+)$", candidate)
            if not numbered:
                break
            entry = numbered.group(2).strip("。；; ")
            chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", entry))
            if (
                len(entry) >= 3
                and chinese_chars >= 2
                and not re.fullmatch(r"[\d\s.,，%+\-—/]+", entry)
                and entry not in entries
            ):
                entries.append(entry)
            cursor += 1
        if len(entries) < 2:
            continue
        heading = _clean_heading(line)
        key_sentence = f"{heading}：{'；'.join(entries)}"
        facts.append(
            {
                "term": heading,
                "explanation": f"{heading}包括：{'；'.join(entries[:8])}。",
                "key_sentence": key_sentence,
                "category": heading,
                "rule_score": min(5.0, 3.2 + 0.25 * len(entries)),
                "source_hint": "列表结构化抽取",
            }
        )
    return facts


def _extract_4v_fact(text: str) -> dict[str, Any] | None:
    lowered = text.lower()
    dimensions = [
        ("Volume", ("大量化", "数据体量巨大", "数据量大")),
        ("Velocity", ("快速化", "速度要求快", "处理速度快")),
        ("Variety", ("多样化", "数据类型多样", "数据类型繁多")),
        ("Value", ("低价值密度", "价值密度低")),
    ]
    matched: list[str] = []
    for english, aliases in dimensions:
        if english.lower() in lowered and any(alias in text for alias in aliases):
            matched.append(f"{english}（{aliases[0]}）")
    if len(matched) < 4:
        return None
    source_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not (3 <= len(line) <= 48):
            continue
        if re.search(
            r"(?:Volume|Velocity|Variety|Value)\s*[（(]",
            line,
            flags=re.IGNORECASE,
        ):
            if line not in source_lines:
                source_lines.append(line)
    return {
        "term": "大数据4V特征",
        "explanation": (
            "大数据通常具有四个V特征："
            + "、".join(matched)
            + "。"
        ),
        "key_sentence": "；".join(source_lines[:8])
        or "；".join(matched),
        "category": "大数据特点",
        "rule_score": 5.0,
        "source_hint": "特征关系抽取",
    }


GENERIC_SLIDE_TITLES = {
    "主要内容",
    "目录",
    "概述",
    "总结",
    "本章总结",
    "谢谢",
    "思考",
    "练习",
    "习题",
    "运行示例",
    "运行结果",
    "示例",
    "示例演示",
    "代码演示",
    "代码示例",
    "课堂练习",
    "小结",
    "contents",
    "outline",
    "summary",
}

SLIDE_NAVIGATION_TITLES = {
    "主要内容",
    "课程目录",
    "本章目录",
    "目录",
    "contents",
    "outline",
}

GENERIC_TERM_PREFIXES = (
    "这个类",
    "该类",
    "这一类",
    "这个方法",
    "该方法",
    "这种方法",
    "最简单的方法",
    "运行示例",
    "运行结果",
    "代码如下",
    "结果如下",
    "说明如下",
    "例如",
    "其中",
    "此外",
    "另外",
    "主要解决",
    "学习和模仿",
    "在负载",
    "如果",
    "当",
    "通过",
)

GENERIC_TERM_VALUES = {
    "通常",
    "一般",
    "首先",
    "其次",
    "最后",
    "然后",
    "因此",
    "所以",
    "但是",
    "此外",
    "另外",
    "其中",
    "说明",
    "结果",
    "示例",
    "例如",
    "注意",
}

STRUCTURED_BULLET_RE = re.compile(
    r"^\s*(?:[l•·\-–]|[np](?:\s+|(?=[\u4e00-\u9fff]))|[Øø○●▪▫]|"
    r"[（(\[]\d{1,2}[)）\]]|"
    r"(?:\d{1,2}|[一二三四五六七八九十]+)[、.．)，,）)])\s*"
)


def _clean_structured_line(line: str) -> str:
    value = STRUCTURED_BULLET_RE.sub("", str(line or "")).strip()
    value = re.sub(
        r"^\s*(?:\d{1,2}\s*[)）]|[（(]\d{1,2}[)）]|"
        r"[①②③④⑤⑥⑦⑧⑨⑩])\s*",
        "",
        value,
    ).strip()
    value = re.sub(r"^[npl](?=[\u4e00-\u9fff])", "", value).strip()
    return value


def _is_generic_knowledge_term(term: str) -> bool:
    value = re.sub(r"\s+", "", str(term or "")).strip(
        " ：:，,。；;"
    )
    if not value:
        return True
    if re.fullmatch(
        r"[\d\s.．、，,()（）\[\]【】]+",
        value,
    ):
        return True
    if (
        value.startswith(("（", "("))
        and "）" not in value
        and ")" not in value
    ):
        return True
    if re.search(r"\d{1,2}\s*[)）]\s*\d", value):
        return True
    if value in GENERIC_TERM_VALUES:
        return True
    if (
        len(value) >= 18
        and re.search(
            r"这是|因为|所以|因此|通常|可以|需要|"
            r"表示|提供|返回|调用|例如|如果|当.+时",
            value,
        )
    ):
        return True
    return any(
        value.startswith(prefix)
        for prefix in GENERIC_TERM_PREFIXES
    )


def _is_generic_slide_title(title: str) -> bool:
    value = re.sub(r"\s+", "", str(title or "")).strip(" ：:？?")
    if not value or len(value) < 2:
        return True
    if _is_section_number_text(value):
        return True
    if re.search(r"(?:主要内容|课程目录|本章目录|个人简历)", value):
        return True
    return value.lower() in GENERIC_SLIDE_TITLES or value in GENERIC_SLIDE_TITLES


def _is_section_number_text(text: str) -> bool:
    value = re.sub(r"\s+", " ", str(text or "")).strip(" ：:、,，")
    if not value:
        return False
    number = (
        r"(?:第[一二三四五六七八九十0-9]+[章节部分]|"
        r"\d+(?:[.．](?:\d+|[xX]))*(?:章|节)?|"
        r"[一二三四五六七八九十]+(?:章|节)?)"
    )
    return bool(
        re.fullmatch(
            rf"{number}(?:[\s、,，/]+{number})*",
            value,
        )
    )


def _normalize_slide_topic(title: str) -> str:
    value = re.sub(r"\s+", " ", str(title or "")).strip(" ：:？?")
    value = re.sub(
        r"^(?:第[一二三四五六七八九十0-9]+[章节部分]|"
        r"\d+(?:[.．](?:\d+|[xX]))*\s*(?:章|节)?)\s*",
        "",
        value,
    )
    value = re.sub(
        r"^[（(\[]?\d{1,2}[)）\]]\s*", "", value
    )
    value = re.sub(r"^\d{1,2}\s*[，,、]\s*", "", value)
    question = re.match(r"^(?:什么是|何为|如何理解)(.+)$", value)
    if question:
        value = question.group(1).strip("？? ")
    if len(value) > 18:
        embedded_topic = re.split(
            r"\s+\d{1,2}\s+(?=[A-Za-z\u4e00-\u9fff])",
            value,
            maxsplit=1,
        )[0].strip()
        if embedded_topic:
            value = embedded_topic
    return value[:36]


def _infer_knowledge_type(
    term: str,
    explanation: str,
    block_kind: str = "",
) -> str:
    text = f"{term} {explanation}"
    if re.search(r"公式|等式|方程|=|等于.+倍|计算", text):
        return "公式"
    if re.search(r"步骤|流程|先.+再|然后|最后|第一步|第二步|→|->", text):
        return "操作步骤"
    if re.search(r"优点|缺点|优势|不足|局限", text):
        return "优缺点"
    if block_kind == "bullet" or re.search(
        r"包括|包含|分为|分类|组成|构成|主要有.部分", text
    ):
        return "分类与组成"
    if re.search(r"是指|定义为|称为|叫做|是一种|是一个|属于", text):
        return "定义"
    if re.search(r"如果|若|仅当|只有|前提|条件|约束", text):
        return "条件与约束"
    if re.search(r"应用|案例|例如|场景|用于", text):
        return "案例和应用"
    if re.search(r"区别|易混|不要混淆|不同于", text):
        return "易混淆知识点"
    if re.search(r"算法|策略|方法", text):
        return "算法"
    if re.search(r"原理|机制|如何工作|工作过程", text):
        return "原理"
    if re.search(r"结论|表明|说明|因此", text):
        return "重要结论"
    return "待复核"


def _structured_unit_blocks(
    blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge broken body fragments while retaining list and table boundaries."""
    result: list[dict[str, Any]] = []
    pending: dict[str, Any] | None = None
    for block in blocks:
        kind = str(block.get("kind") or "body")
        if kind not in {"body", "image_ocr"}:
            if pending is not None:
                result.append(pending)
                pending = None
            result.append(block)
            continue
        text = str(block.get("text") or "").strip()
        if not text:
            continue
        starts_new_bullet = bool(STRUCTURED_BULLET_RE.match(text))
        pending_length = len(
            re.sub(
                r"\s+",
                "",
                str(pending.get("text") or "")
                if pending is not None
                else "",
            )
        )
        continuation_punctuation = bool(
            re.match(r"^[，,。；;、）)]", text)
        )
        if (
            pending is not None
            and not re.search(r"[。！？；;.!?]$", str(pending.get("text") or ""))
            and not starts_new_bullet
            and (
                pending_length >= 18
                or continuation_punctuation
            )
            and len(str(pending.get("text") or "")) + len(text) <= 420
        ):
            pending = dict(pending)
            pending["text"] = str(pending.get("text") or "") + text
            pending["id"] = str(pending.get("id") or block.get("id") or "")
            pending["source_block_ids"] = list(
                dict.fromkeys(
                    list(pending.get("source_block_ids") or [])
                    + list(block.get("source_block_ids") or [block.get("id")])
                )
            )
            pending["needs_review"] = bool(
                pending.get("needs_review") or block.get("needs_review")
            )
            continue
        if pending is not None:
            result.append(pending)
        pending = dict(block)
        pending["source_block_ids"] = list(
            dict.fromkeys(
                list(block.get("source_block_ids") or [])
                + ([block.get("id")] if block.get("id") else [])
            )
        )
    if pending is not None:
        result.append(pending)
    return result


def _split_structured_block_units(block: dict[str, Any]) -> list[str]:
    kind = str(block.get("kind") or "body")
    items = block.get("items") or []
    if kind == "bullet" and items:
        return [
            _clean_structured_line(str(item.get("text") or ""))
            for item in items
            if _clean_structured_line(str(item.get("text") or ""))
        ]
    text = str(block.get("text") or "").replace("\r\n", "\n")
    raw_lines = [_clean_structured_line(line) for line in text.splitlines()]
    raw_lines = [
        line
        for line in raw_lines
        if line
        and re.sub(r"[\s：:]", "", line)
        not in {"定义", "特征", "概述", "主要内容", "核心内容"}
    ]
    raw_lines = [line for line in raw_lines if line]
    if not raw_lines:
        return []
    merged = _merge_wrapped_knowledge_lines("\n".join(raw_lines))
    units: list[str] = []
    for unit in merged:
        for sentence in split_sentences(unit):
            value = sentence.strip(" 。；;")
            if len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", value)) >= 4:
                units.append(sentence)
    return units


def _structured_block_items(block: dict[str, Any]) -> list[str]:
    """Return explicit list items for PDF blocks that contain multiple bullets."""
    if str(block.get("kind") or "") == "bullet" and block.get("items"):
        return _split_structured_block_units(block)
    lines = str(block.get("text") or "").replace("\r\n", "\n").splitlines()
    marked = [
        _clean_structured_line(line)
        for line in lines
        if STRUCTURED_BULLET_RE.match(line)
    ]
    marked = [value for value in marked if value]
    return marked if len(marked) >= 2 else []


def _is_decorative_slide_text(text: str) -> bool:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if not value:
        return True
    if _is_section_number_text(value):
        return True
    if re.fullmatch(
        r"(?:第\s*\d+\s*页|[-—]?\s*\d{1,3}\s*[-—]?)",
        value,
    ):
        return True
    return bool(
        re.search(
            r"有你的参与|更加?精彩|"
            r"感谢.{0,4}(?:聆听|观看|支持|陪伴)|"
            r"谢谢.{0,4}(?:聆听|观看|支持|大家)|"
            r"欢迎.{0,8}(?:交流|指导|观看)|"
            r"扫码|扫一扫|关注(?:公众号|我们)|"
            r"QQ群|微信群|联系方式|主讲人\s*[:：]|"
            r"仅供学习|禁止传播|版权所有",
            value,
            flags=re.IGNORECASE,
        )
    )


def _repeated_slide_boilerplate(
    pages: list[dict[str, Any]],
) -> set[str]:
    """Find short template lines repeated across a large share of slides."""
    if len(pages) < 5:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        if not isinstance(page, dict):
            continue
        page_values: set[str] = set()
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            if str(block.get("kind") or "") == "title":
                continue
            for line in str(block.get("text") or "").splitlines():
                normalized = re.sub(r"\s+", "", line).strip(
                    " ：:。；;，,"
                )
                if (
                    4 <= len(normalized) <= 50
                    and not _is_decorative_slide_text(normalized)
                    and not KNOWLEDGE_PREDICATE_RE.search(normalized)
                ):
                    page_values.add(normalized)
        counts.update(page_values)
    threshold = max(4, int(len(pages) * 0.25 + 0.999))
    return {
        value
        for value, count in counts.items()
        if count >= threshold
    }


def _clean_structured_blocks(
    blocks: list[dict[str, Any]],
    boilerplate: set[str],
) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        item = dict(block)
        text = str(item.get("text") or "")
        kept_lines = []
        for line in text.splitlines():
            normalized = re.sub(r"\s+", "", line).strip(
                " ：:。；;，,"
            )
            if (
                _is_decorative_slide_text(line)
                or normalized in boilerplate
            ):
                continue
            if line.strip():
                kept_lines.append(line.strip())
        items = item.get("items")
        if isinstance(items, list):
            filtered_items = []
            for entry in items:
                entry_text = (
                    str(entry.get("text") or "")
                    if isinstance(entry, dict)
                    else str(entry or "")
                )
                normalized = re.sub(
                    r"\s+", "", entry_text
                ).strip(" ：:。；;，,")
                if (
                    _is_decorative_slide_text(entry_text)
                    or normalized in boilerplate
                ):
                    continue
                filtered_items.append(entry)
            item["items"] = filtered_items
        if kept_lines:
            item["text"] = "\n".join(kept_lines)
        elif text.strip() and str(item.get("kind") or "") not in {
            "table",
            "chart",
            "notes",
        }:
            item["text"] = ""
        if (
            not str(item.get("text") or "").strip()
            and not item.get("items")
            and str(item.get("kind") or "") not in {
                "table",
                "chart",
            }
        ):
            continue
        cleaned.append(item)
    return cleaned


def _noise_structured_page(page: dict[str, Any]) -> bool:
    combined = "\n".join(
        [str(page.get("title") or "")]
        + [
            str(block.get("text") or "")
            for block in page.get("blocks") or []
            if isinstance(block, dict)
        ]
    )
    if re.search(r"个人简历|\b1[3-9]\d{9}\b|硕士生导师", combined):
        return True
    page_title = re.sub(
        r"\s+", "", str(page.get("title") or "")
    ).strip(" ：:？?")
    unreadable_block = any(
        isinstance(block, dict)
        and (
            bool(block.get("needs_review"))
            or (
                block.get("confidence") is not None
                and float(block.get("confidence") or 0.0) < 0.72
            )
        )
        for block in page.get("blocks") or []
    )
    if page_title in {"谢谢", "谢谢观看", "感谢聆听"}:
        return True
    is_navigation_title = (
        page_title.lower() in SLIDE_NAVIGATION_TITLES
        or page_title in SLIDE_NAVIGATION_TITLES
        or _is_section_number_text(page_title)
    )
    if is_navigation_title:
        meaningful_lines = []
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            if str(block.get("kind") or "") == "title":
                continue
            for line in str(block.get("text") or "").splitlines():
                cleaned = _clean_structured_line(line)
                if (
                    cleaned
                    and not _is_decorative_slide_text(cleaned)
                ):
                    meaningful_lines.append(cleaned)
        agenda_like = (
            len(meaningful_lines) >= 2
            and all(len(line) <= 40 for line in meaningful_lines)
        )
        if agenda_like:
            return True
        return not unreadable_block
    return False


def _structured_candidate(
    *,
    term: str,
    explanation: str,
    key_sentence: str,
    page: dict[str, Any],
    block: dict[str, Any],
    category: str,
    source_hint: str,
    needs_review: bool,
    rule_score: float,
) -> dict[str, Any]:
    clean_term = _clean_term(term)
    if not _is_valid_term(clean_term) or clean_term in {
        "核心",
        "主要",
        "特点",
        "意义",
        "定义",
        "内容",
        "概述",
    } or _is_generic_knowledge_term(clean_term):
        fallback_title = _normalize_slide_topic(
            str(page.get("title") or "")
        )
        if (
            fallback_title
            and not _is_generic_slide_title(fallback_title)
            and not _is_generic_knowledge_term(fallback_title)
        ):
            clean_term = fallback_title
        else:
            clean_term = f"第{int(page.get('page') or 0)}页原文要点"
            needs_review = True
    knowledge_type = _infer_knowledge_type(
        clean_term,
        explanation,
        str(block.get("kind") or ""),
    )
    if knowledge_type == "待复核":
        needs_review = True
    return {
        "term": clean_term,
        "explanation": explanation.strip(" 。；;") + "。",
        "key_sentence": key_sentence.strip(),
        "category": category or "未分类章节",
        "part_of_speech": knowledge_type,
        "knowledge_type": knowledge_type,
        "example": "",
        "rule_score": round(float(rule_score), 4),
        "source_hint": source_hint,
        "source_page": int(page.get("page") or 0),
        "source_block_ids": list(
            dict.fromkeys(
                list(block.get("source_block_ids") or [])
                + ([block.get("id")] if block.get("id") else [])
            )
        ),
        "needs_review": bool(
            needs_review
            or block.get("needs_review")
            or page.get("needs_review")
        ),
    }


def extract_knowledge_from_structure(
    pages: list[dict[str, Any]],
    *,
    max_items: int = 80,
) -> list[dict[str, Any]]:
    """Extract knowledge candidates from page/block structure.

    Chapter titles, slide topics, list levels, tables, notes and image OCR are
    retained as context instead of flattening a slide into one text blob.
    """
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    chapter = ""
    last_topic = ""
    boilerplate = _repeated_slide_boilerplate(pages)
    for page in pages:
        if not isinstance(page, dict) or not isinstance(page.get("blocks"), list):
            continue
        if _noise_structured_page(page):
            continue
        cleaned_blocks = _clean_structured_blocks(
            page.get("blocks") or [],
            boilerplate,
        )
        page = {
            **page,
            "blocks": cleaned_blocks,
        }
        page_number = int(page.get("page") or 0)
        page_candidate_start = len(candidates)
        page_title = str(page.get("title") or "").strip()
        title_blocks = [
            block
            for block in page.get("blocks") or []
            if str(block.get("kind") or "") == "title"
        ]
        if page_title:
            title_blocks = [
                {
                    "id": "page_title",
                    "kind": "title",
                    "text": page_title,
                    "source": page.get("source") or "资料页面标题",
                    "confidence": page.get("confidence", 1.0),
                    "needs_review": page.get("needs_review", False),
                }
            ] + title_blocks

        chapter_like = bool(
            re.search(r"第[一二三四五六七八九十0-9]+章|chapter\s*\d+", page_title, re.I)
        )
        if chapter_like:
            chapter = page_title
        elif not chapter and page_number == 1 and page_title and not _is_generic_slide_title(page_title):
            chapter = page_title

        slide_topic = ""
        if page_title and not _is_generic_slide_title(page_title) and not chapter_like:
            slide_topic = _normalize_slide_topic(page_title)
        if not slide_topic:
            for block in title_blocks:
                value = str(block.get("text") or "").strip()
                if value and not _is_generic_slide_title(value):
                    slide_topic = _normalize_slide_topic(value)
                    break
        if slide_topic:
            last_topic = slide_topic
        topic = slide_topic or last_topic
        category = " > ".join(
            part for part in (chapter, topic) if part
        ) or "待复核章节"

        page_text_for_special = "\n".join(
            str(block.get("text") or "")
            for block in page.get("blocks") or []
            if isinstance(block, dict)
        )
        special_4v = _extract_4v_fact(page_text_for_special)
        if special_4v:
            pseudo_block = {
                "id": f"p{page_number}_4v",
                "kind": "image_ocr",
                "source": page.get("source") or "页面结构化文本",
                "needs_review": bool(page.get("needs_review")),
            }
            item = _structured_candidate(
                term=special_4v["term"],
                explanation=special_4v["explanation"],
                key_sentence=special_4v["key_sentence"],
                page=page,
                block=pseudo_block,
                category=category,
                source_hint="页面特征关系抽取",
                needs_review=bool(page.get("needs_review")),
                rule_score=5.0,
            )
            key = (item["term"], item["explanation"])
            if key not in seen:
                seen.add(key)
                candidates.append(item)

        blocks = _structured_unit_blocks(page.get("blocks") or [])
        for block_index, block in enumerate(blocks):
            kind = str(block.get("kind") or "body")
            if kind == "title":
                continue
            block_source = str(block.get("source") or "结构化文本")
            source_hint = (
                "PPT结构化抽取"
                if "PPT" in block_source
                else "页面结构化抽取"
            )
            needs_review = bool(block.get("needs_review"))
            if kind == "notes":
                notes_text = str(block.get("text") or "").strip()
                if notes_text and topic:
                    item = _structured_candidate(
                        term=f"{topic}（备注）",
                        explanation=notes_text,
                        key_sentence=f"第{page_number}页 演讲者备注：{notes_text}",
                        page=page,
                        block=block,
                        category=category,
                        source_hint=source_hint + "·备注",
                        needs_review=needs_review,
                        rule_score=3.0,
                    )
                    key = (item["term"], item["explanation"])
                    if key not in seen:
                        seen.add(key)
                        candidates.append(item)
                continue
            if kind == "table":
                rows = block.get("rows") or []
                if not rows:
                    rows = [
                        [cell.strip() for cell in line.split("|")]
                        for line in str(block.get("text") or "").splitlines()
                        if line.strip()
                    ]
                table_text = "；".join(
                    " | ".join(str(cell) for cell in row) for row in rows
                )
                if not table_text:
                    continue
                term = f"{topic}（表格）" if topic else "表格要点"
                if not topic and rows and rows[0]:
                    term = str(rows[0][0]).strip() or term
                item = _structured_candidate(
                    term=term,
                    explanation=table_text,
                    key_sentence=f"第{page_number}页 表格：{table_text}",
                    page=page,
                    block=block,
                    category=category,
                    source_hint=source_hint + "·表格",
                    needs_review=needs_review or not bool(topic),
                    rule_score=4.0,
                )
                key = (item["term"], item["explanation"])
                if key not in seen:
                    seen.add(key)
                    candidates.append(item)
                continue
            if kind == "chart":
                chart_text = str(block.get("text") or "").strip()
                if chart_text:
                    item = _structured_candidate(
                        term=topic or "图表要点",
                        explanation=chart_text,
                        key_sentence=f"第{page_number}页 图表：{chart_text}",
                        page=page,
                        block=block,
                        category=category,
                        source_hint=source_hint + "·图表",
                        needs_review=True,
                        rule_score=2.7,
                    )
                    key = (item["term"], item["explanation"])
                    if key not in seen:
                        seen.add(key)
                        candidates.append(item)
                continue

            explicit_items = _structured_block_items(block)
            effective_kind = "bullet" if explicit_items else kind
            units = explicit_items or _split_structured_block_units(block)
            if not units:
                # Never discard unreadable but potentially useful OCR text.
                raw = str(block.get("text") or "").strip()
                if raw and kind == "image_ocr":
                    units = [raw]
                else:
                    continue

            # Group short parallel bullet items as one structured knowledge
            # unit (e.g. components, features, steps) when a slide topic exists.
            if (
                effective_kind == "bullet"
                and topic
                and len(units) >= 2
                and all(len(unit) <= 120 for unit in units)
                and not any(
                    DEFINITION_RE.match(unit)
                    and _clean_term(DEFINITION_RE.match(unit).group("term"))
                    not in {topic, ""}
                    for unit in units
                )
            ):
                explanation = "；".join(unit.strip("。；; ") for unit in units)
                item = _structured_candidate(
                    term=topic,
                    explanation=explanation,
                    key_sentence=str(block.get("text") or explanation),
                    page=page,
                    block=block,
                    category=category,
                    source_hint=source_hint + "·列表",
                    needs_review=needs_review,
                    rule_score=4.2,
                )
                key = (item["term"], item["explanation"])
                if key not in seen:
                    seen.add(key)
                    candidates.append(item)
                continue

            for sentence in units:
                sentence_chinese = len(re.findall(r"[\u4e00-\u9fff]", sentence))
                sentence_ascii = len(re.findall(r"[A-Za-z0-9]", sentence))
                command_like = bool(
                    re.match(
                        r"^(?:ls|lSR|lsr|mkdir|put|get|cat|rm|help|"
                        r"copyFromLocal|moveFromLocal|hadoop)\b",
                        sentence,
                        flags=re.IGNORECASE,
                    )
                )
                looks_like_noise = (
                    sentence_chinese < 3
                    or (
                        sentence_ascii > sentence_chinese * 1.6
                        and not re.search(
                            r"数据|系统|文件|计算|接口|算法|模型",
                            sentence,
                        )
                    )
                    or bool(
                        re.search(
                            r"有你的参与|感谢聆听|谢谢观看|扫码|关注公众号",
                            sentence,
                        )
                    )
                )
                if looks_like_noise and not (
                    DEFINITION_RE.match(sentence) or command_like
                ):
                    continue
                if not (
                    _is_meaningful_knowledge_sentence(sentence)
                    or effective_kind == "bullet"
                    or command_like
                ):
                    continue
                definition_match = DEFINITION_RE.match(sentence)
                fallback_term = ""
                explanation = sentence.rstrip("。；; ")
                score = _sentence_score(sentence)
                if definition_match:
                    fallback_term = _clean_term(
                        definition_match.group("term")
                    )
                    score += 1.5
                if not fallback_term or not _is_valid_term(fallback_term):
                    fallback_term = _extract_fallback_term(sentence)
                if command_like:
                    command = re.match(r"([A-Za-z][A-Za-z0-9_-]*)", sentence)
                    if command:
                        fallback_term = f"HDFS命令 {command.group(1)}"
                if (
                    not fallback_term
                    or not _is_valid_term(fallback_term)
                    or _is_generic_knowledge_term(fallback_term)
                    or fallback_term in {"核心", "主要", "特点", "意义"}
                    or (
                        len(fallback_term) >= 10
                        and re.search(
                            r"有|提供|使用|可以|需要|表示|说明|采用|"
                            r"读取|写入|打开|下载|上传|调用|创建|设置|删除",
                            fallback_term,
                        )
                    )
                ):
                    if topic:
                        fallback_term = topic
                    else:
                        fallback_term = f"第{page_number}页原文要点"
                        needs_review = True
                if len(sentence) < 12:
                    needs_review = True
                item = _structured_candidate(
                    term=fallback_term,
                    explanation=explanation,
                    key_sentence=sentence,
                    page=page,
                    block=block,
                    category=category,
                    source_hint=source_hint,
                    needs_review=needs_review,
                    rule_score=max(score, 2.0),
                )
                key = (item["term"], item["explanation"])
                if key not in seen:
                    seen.add(key)
                    candidates.append(item)
                if len(candidates) >= max_items:
                    return candidates
        if (
            len(candidates) == page_candidate_start
            and page_text_for_special.strip()
            and (
                sum(
                    len(
                        re.sub(
                            r"\s+",
                            "",
                            str(block.get("text") or ""),
                        )
                    )
                    for block in page.get("blocks") or []
                    if isinstance(block, dict)
                    and str(block.get("kind") or "") != "title"
                )
                >= 20
                or any(
                    isinstance(block, dict)
                    and (
                        bool(block.get("needs_review"))
                        or (
                            block.get("confidence") is not None
                            and float(block.get("confidence") or 0.0)
                            < 0.72
                        )
                    )
                    for block in page.get("blocks") or []
                )
            )
            and not re.search(
                r"有你的参与更精彩|感谢聆听|谢谢观看",
                page_text_for_special,
            )
        ):
            fallback_block = {
                "id": f"p{page_number}_fallback",
                "kind": "image_ocr",
                "source": page.get("source") or "页面结构化文本",
                "needs_review": True,
            }
            raw_text = re.sub(r"\s+", " ", page_text_for_special).strip()
            page_unreadable = bool(
                page.get("needs_review")
            ) or any(
                isinstance(block, dict)
                and bool(block.get("needs_review"))
                for block in page.get("blocks") or []
            )
            item = _structured_candidate(
                term=(
                    f"第{page_number}页内容（待复核）"
                    if (
                        _is_generic_slide_title(page_title)
                        and page_unreadable
                    )
                    else (
                        topic
                        or page_title
                        or f"第{page_number}页内容（待复核）"
                    )
                ),
                explanation=raw_text[:260],
                key_sentence=f"第{page_number}页原文：{raw_text[:600]}",
                page=page,
                block=fallback_block,
                category=category,
                source_hint="页面原文保留（无法可靠拆分）",
                needs_review=not bool(topic),
                rule_score=1.0,
            )
            candidates.append(item)
    return candidates[:max_items]


def extract_knowledge(
    text: str,
    max_items: int = 80,
    *,
    preserve_lines: bool = False,
) -> list[dict[str, Any]]:
    if preserve_lines:
        merged_units = [
            line.strip()
            for line in normalize_space(text).splitlines()
            if line.strip()
        ]
    else:
        merged_units = _merge_wrapped_knowledge_lines(text)
    sentences = split_sentences("\n".join(merged_units))
    cet_cards = [
        card
        for sentence in sentences
        if (card := _parse_cet_card(sentence)) is not None
    ]
    if cet_cards:
        return cet_cards[:max_items]

    if preserve_lines:
        structured_notes = _extract_structured_notes(text)
        if structured_notes:
            return structured_notes[:max_items]

    section_by_sentence = _section_lookup(text)
    structured_preview = _extract_numbered_list_facts(text)
    special_4v = _extract_4v_fact(text)
    if special_4v:
        structured_preview.insert(0, special_4v)
    structured_keys = {
        re.sub(r"\s+", "", item["key_sentence"])
        for item in structured_preview
    }
    sentences = [
        sentence
        for sentence in sentences
        if not (
            _is_section_heading(sentence) and "|" not in sentence
        )
        and _is_meaningful_knowledge_sentence(sentence)
    ]
    # Auxiliary high-confidence noise veto (page furniture, OCR scraps and
    # truncated rows). Uncertain text remains for extraction/BGE/review.
    try:
        from .auxiliary_quality import is_noise_sentence

        sentences = [
            sentence
            for sentence in sentences
            if not is_noise_sentence(sentence)
        ]
    except Exception:
        pass
    used_sentences: set[str] = set(structured_keys)
    items: list[dict[str, Any]] = [
        {
            "term": item["term"],
            "explanation": item["explanation"],
            "key_sentence": item["key_sentence"],
            "category": item.get("category", ""),
            "rule_score": float(item.get("rule_score", 3.5)),
            "source_hint": item.get("source_hint", "规则抽取"),
        }
        for item in structured_preview
    ]

    for sentence in sentences:
        match = DEFINITION_RE.match(sentence)
        if not match:
            continue
        term = _clean_term(match.group("term"))
        definition = match.group("definition").strip("。； ")
        if not _is_valid_term(term) or len(definition) < 3:
            continue
        items.append(
            {
                "term": term,
                "explanation": definition,
                "key_sentence": sentence,
                "score": _sentence_score(sentence) + 1.5,
                "rule_score": _sentence_score(sentence) + 1.5,
                "source_hint": "定义规则抽取",
            }
        )
        used_sentences.add(re.sub(r"\s+", "", sentence))

    # Add high-value theorem/rule sentences without a standard definition pattern.
    remaining = [
        sentence
        for sentence in sentences
        if re.sub(r"\s+", "", sentence) not in used_sentences
    ]
    remaining.sort(key=_sentence_score, reverse=True)
    for sentence in remaining:
        if len(items) >= max_items:
            break
        if _sentence_score(sentence) < 3.0:
            continue
        if len(sentence) > 120:
            continue
        fallback_term = _extract_fallback_term(sentence)
        if not fallback_term:
            continue
        items.append(
            {
                "term": fallback_term,
                "explanation": sentence.rstrip("。；"),
                "key_sentence": sentence,
                "score": _sentence_score(sentence),
                "rule_score": _sentence_score(sentence),
                "source_hint": "重点句规则抽取",
            }
        )
    if not items:
        # OCR notes and free-form classroom notes may not contain standard
        # definition sentences. Keep the longest meaningful lines as pending
        # knowledge fragments instead of silently returning zero items.
        fallback_candidates = [
            sentence
            for sentence in remaining
            if 8
            <= len(re.sub(r"[\W_]+", "", sentence))
            <= 180
            and re.search(r"[\u4e00-\u9fffA-Za-z]", sentence)
        ]
        fallback_candidates.sort(key=_sentence_score, reverse=True)
        for sentence in fallback_candidates[: min(8, max_items)]:
            fallback_term = _extract_fallback_term(sentence)
            if not fallback_term:
                continue
            items.append(
                {
                    "term": fallback_term,
                    "explanation": sentence.rstrip("。；"),
                    "key_sentence": sentence,
                    "score": _sentence_score(sentence),
                    "rule_score": _sentence_score(sentence),
                    "source_hint": "自由文本规则抽取",
                }
            )

    # Stable ordering by original appearance for UI readability.
    position = {sentence: idx for idx, sentence in enumerate(sentences)}
    items.sort(key=lambda item: position.get(item["key_sentence"], 9999))
    for item in items:
        item.pop("score", None)
        item["rule_score"] = round(
            float(item.get("rule_score") or 0.0), 4
        )
        if not item.get("category"):
            key = re.sub(r"\s+", "", item["key_sentence"])
            item["category"] = section_by_sentence.get(key, "核心知识点")
    return items[:max_items]


def frequent_terms(text: str, top_k: int = 12) -> list[tuple[str, int]]:
    """Small dictionary-free term frequency helper useful for diagnostics."""
    stop = set("的是在了和有和与或及就都而也不很到说时要可以这那一个我们你们他们")
    chunks = re.findall(r"[\u4e00-\u9fff]{2,8}", text)
    counter: Counter[str] = Counter()
    for chunk in chunks:
        for size in range(2, min(5, len(chunk)) + 1):
            for index in range(len(chunk) - size + 1):
                token = chunk[index : index + size]
                if any(char in stop for char in token):
                    continue
                counter[token] += 1
    # Prefer phrases that occur more than once and are not strict substrings
    # of an equally frequent longer phrase.
    candidates = [(term, count) for term, count in counter.items() if count >= 2]
    candidates.sort(key=lambda item: (item[1] * len(item[0]), len(item[0])), reverse=True)
    selected: list[tuple[str, int]] = []
    for term, count in candidates:
        if any(term in other and count <= other_count for other, other_count in selected):
            continue
        selected.append((term, count))
        if len(selected) >= top_k:
            break
    return selected
