from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np

# 混合方案里本地模型翻转规则判定的最低置信度（500 条语义区分样本上标定）
HYBRID_MODEL_THRESHOLD = 0.70
# “笔记只是课件摘录”的改判上限：模型比这更确信时，不用启发式覆盖它
EXCERPT_MAX_CONFIDENCE = 0.95

# 这些差异是“摘录”不会造成的：步骤先后、比较方向、数字、范围、概念替换。
# 一旦规则给出这类证据，就不能用“笔记只是抄短了”放行。
EXCERPT_BLOCK_TYPES = {
    "顺序反转",
    "比较关系变化",
    "数字或单位变化",
    "概念或关键词变化",
    "结论方向变化",
    "范围变化",
    "语义冲突（差异处判为矛盾）",
}

# 整句模型判“一致”后，再把“差异那一小段 + 上下文”单独送去语义判别。
# 只在这段上问“这是不是相反/不同的意思”，长句里只改一处才不会被共有的那一大段稀释。
SPAN_NLI_CONFIDENCE = 0.65
SPAN_EVIDENCE_TYPE = "语义冲突（差异处判为矛盾）"
SWAP_EVIDENCE_TYPE = "两个术语位置互换"
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ARTIFACTS_DIR, ensure_directories
from .diff_align import span_pair, swapped_blocks
from . import nli_transformer


DIFF_TYPES = [
    "否定词变化",
    "比较符号变化",
    "数字或单位变化",
    "前提条件变化",
    "结论方向变化",
    "词性变化",
    "搭配或介词变化",
    "语法形式变化",
    "概念或关键词变化",
    "信息遗漏",
]

COMPARATOR_ALIASES = [
    (r"大于等于|不小于|不少于|>=|≥", "≥"),
    (r"小于等于|不大于|不多于|<=|≤", "≤"),
    (r"不等于|!=|≠", "≠"),
    (r"严格大于|大于|>", ">"),
    (r"严格小于|小于|<", "<"),
    (r"=(?!=)", "="),
]

CONDITION_GROUPS = {
    "IF": r"如果|假如|假设|倘若|若|\bif\b|\bprovided\b|\bas long as\b",
    "UNLESS": r"除非|\bunless\b",
    # “必须关掉 Dropout”是义务语气，不是必要条件关系；只有“必须…才/方可/才能”
    # 这种“前件—后件”结构才算 ONLY_IF，否则“必须”与“需要/关闭”的换说法会凭空造条件差异。
    "ONLY_IF": r"仅当|只有当|只有|必须(?=[^，。；！？]{0,20}(?:才|方可|才能))|\bonly if\b",
    "ALL": (
        r"任意|所有|全部|全都|每一个|每个|任何|一切"
        r"|均(?=小于|大于|等于|为|是|可|应|具有|满足|使用|保持|出现|相等|为空)"
        r"|都(?=小于|大于|等于|为|是|可|应|具有|满足|使用|保持|出现|相等|为空|有)"
        r"|\ball\b|\bevery\b|\beach\b|\bany\b|\bboth\b"
    ),
    "EXISTS": r"存在|有些|某些|\bsome\b|\bexists?\b",
    "ALWAYS": r"一定|必然|总是|恒|\balways\b|\bmust\b|\bnever fail\b",
    "POSSIBLE": r"可能|也许|\bpossible\b|\bmay\b|\bmight\b",
    "SUFFICIENT": r"只要|充分|\bas long as\b|\bsufficient\b",
    "CONCESSION": r"尽管|虽然|即使|\balthough\b|\bthough\b|\bdespite\b|\bin spite of\b",
}

NEGATION_RE = re.compile(
    r"并非|不是|不能|不可以|不会|不一定|不属于|不存在|不具有|无法|没有|未能|未|无|非|不"
    r"|\bnot\b|\bnever\b|\bno\b|\bhardly\b|\bseldom\b|\bneither\b|\bnor\b|\bwithout\b"
    r"|\bfar from\b|\bunless\b",
    flags=re.IGNORECASE,
)

# “不然/否则/要不然/反之”是连词，不是对命题的否定，直接剔除，避免它们被当成“否定词变化”。
NEGATION_FALSE_POSITIVES = r"非常|无论|不论|不管|不同|不断|不仅|不但|不然|要不然|否则|反之"
NUMBER_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:×10\^?-?\d+)?%?")
POS_RE = re.compile(
    r"(?<![A-Za-z])(n\.|v\.|adj\.|adv\.|prep\.|conj\.|pron\.|num\.|"
    r"noun|verb|phrase|grammar|sentence pattern|形容词|动词|名词|副词|介词|连词|语法|搭配|句型)"
    r"(?![A-Za-z])",
    flags=re.IGNORECASE,
)
POS_ALIASES = {
    "n.": "n.",
    "noun": "n.",
    "名词": "n.",
    "v.": "v.",
    "verb": "v.",
    "动词": "v.",
    "adj.": "adj.",
    "形容词": "adj.",
    "adv.": "adv.",
    "副词": "adv.",
    "prep.": "prep.",
    "介词": "prep.",
    "conj.": "conj.",
    "连词": "conj.",
    "pron.": "pron.",
    "num.": "num.",
    "phrase": "phrase",
    "搭配": "phrase",
    "grammar": "grammar",
    "语法": "grammar",
    "sentence pattern": "sentence pattern",
    "句型": "sentence pattern",
}

OPPOSITE_PAIRS = [
    ("先进先出", "后进先出"),
    ("递增", "递减"),
    ("增大", "减小"),
    ("正相关", "负相关"),
    ("内部", "外部"),
    ("串行", "并行"),
    ("静态", "动态"),
    ("有界", "无界"),
    ("充分", "必要"),
    ("可变", "不可变"),
    ("高效", "低效"),
    ("加速", "减速"),
    ("高于", "低于"),
    ("包含", "不包含"),
    # 网络分层：把“应用层”记成“网络层/传输层”是最常见的一类抄错。
    ("应用层", "网络层"),
    ("应用层", "传输层"),
    ("传输层", "网络层"),
    ("数据链路层", "物理层"),
    ("increase", "decrease"),
    ("positive", "negative"),
    ("more", "less"),
    ("economic", "economical"),
    ("considerable", "considerate"),
    ("affect", "effect"),
    ("raise", "rise"),
    ("lie", "lay"),
]


def _canonicalize(text: str) -> str:
    text = text.lower().replace("＝", "=").replace("＞", ">").replace("＜", "<")
    for pattern, replacement in COMPARATOR_ALIASES:
        text = re.sub(pattern, replacement, text)
    synonyms = [
        (r"如果|假如|假设|倘若|若", "若"),
        (r"那么|则", "则"),
        (r"每一个|每个|任意|所有|一切", "所有"),
        (r"能够|可以", "可以"),
    ]
    for pattern, replacement in synonyms:
        text = re.sub(pattern, replacement, text)
    return re.sub(r"\s+", "", text)


def char_similarity(a: str, b: str) -> float:
    a = _canonicalize(a)
    b = _canonicalize(b)
    if not a or not b:
        return 0.0
    matcher = difflib.SequenceMatcher(None, a, b)
    return float(matcher.ratio())


def char_ngrams(text: str, n: int = 2) -> set[str]:
    text = _canonicalize(text)
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def ngram_jaccard(a: str, b: str, n: int = 2) -> float:
    left = char_ngrams(a, n)
    right = char_ngrams(b, n)
    if not left and not right:
        return 1.0
    return len(left & right) / max(len(left | right), 1)


def _extract_negations(text: str) -> list[str]:
    cleaned = re.sub(NEGATION_FALSE_POSITIVES, "", text)
    # Canonicalize common logically-equivalent constraint phrasings so the
    # baseline does not flag paraphrases such as “不能重复” and “必须唯一”.
    equivalent_phrases = [
        (r"不能重复|不可重复|不得重复|必须唯一|只能出现一次|保持唯一|同一个键只能出现一次", "UNIQUE_ONLY"),
        (r"不能为空|不可为空|不允许为NULL|不允许为空|必须非空|要求非空", "NON_NULL"),
        (r"不可变|不能修改|不能改变|创建后不能修改", "IMMUTABLE_VALUE"),
        (r"不能同时发生", "MUTUALLY_EXCLUSIVE"),
        (r"不必可哈希", "NOT_HASHABLE"),
        # 下限/上限的两种说法是一回事：不低于=至少，不超过=至多。
        # 不归一化的话，“不低于两倍”和“至少两倍”会被当成否定数量不同而误报。
        (r"不低于|不少于|不小于", "至少"),
        (r"不超过|不多于|不大于|至多", "最多"),
    ]
    for pattern, replacement in equivalent_phrases:
        cleaned = re.sub(pattern, replacement, cleaned, flags=re.IGNORECASE)
    return NEGATION_RE.findall(cleaned)


# “必须非空”和“可以为空”是两句都带否定/情态的约束，靠否定词个数比不出来：
# 前者会被前面归一化成 NON_NULL 标记，后者根本没有否定词。这里单列一条
# 通用可空性规则，任何“不可为空/必须非空”与“可以为空/允许为空”的组合都能命中。
NON_NULL_RE = re.compile(
    r"不能为空|不可为空|不允许为空|不允许为NULL|必须非空|要求非空|非空约束|不可为空值",
    flags=re.IGNORECASE,
)
NULLABLE_RE = re.compile(
    r"可以为空|允许为空|可为空|可以是空|可以为NULL|允许为NULL|可以为空值",
    flags=re.IGNORECASE,
)


def _nullability_flag(text: str) -> str:
    if NON_NULL_RE.search(text):
        return "NON_NULL"
    if NULLABLE_RE.search(text):
        return "NULLABLE"
    return ""


def _extract_pos(text: str) -> list[str]:
    if "|" in text:
        parts = [part.strip() for part in text.split("|")]
        if len(parts) >= 3:
            text = parts[2]
    values: list[str] = []
    for raw in POS_RE.findall(text):
        key = raw.strip().lower()
        values.append(POS_ALIASES.get(key, key))
    return values


def _collocation_tags(text: str) -> Counter[str]:
    value = text.lower()
    patterns = {
        "TO_ING": r"\bto\s+[a-z]+ing\b",
        "TO_BASE": r"\bto\s+(?:do|take|get|see|hear|visit|finish|review|learn|make|go|come|be|have)\b",
        "TO_ING_STRUCTURE": r"to\s*\+\s*(?:v-ing|动词-?ing|动名词)",
        "TO_BASE_STRUCTURE": r"to\s*\+\s*(?:动词原形|v\b|do\b)",
        "ACCUSTOMED_TO": r"\baccustomed\s+to\b",
        "ACCUSTOMED_WITH": r"\baccustomed\s+with\b",
        "LOOK_FORWARD_TO": r"\blook\s+forward\s+to\b",
        "LOOK_FORWARD_FOR": r"\blook\s+forward\s+for\b",
        "IMPORTANT_FOR": r"\bimportant\s+for\b",
        "IMPORTANT_OF": r"\bimportant\s+of\b",
        "PROVIDE_WITH": r"\bprovid(?:e|es|ed|ing)\b.{0,40}\bwith\b",
        "PROVIDE_FOR": r"\bprovid(?:e|es|ed|ing)\b.{0,40}\bfor\b",
        "PROVIDE_TO": r"\bprovid(?:e|es|ed|ing)\b.{0,40}\bto\b",
        "DESPITE_OF": r"\bdespite\s+of\b",
        "DESPITE": r"\bdespite\b(?!\s+of\b)",
        "WORTH_DOING": r"\bworth\s+[a-z]+ing\b",
        "WORTH_TO_DO": r"\bworth\s+to\s+[a-z]+\b",
        "NO_SOONER_THAN": r"\bno\s+sooner\b.{0,80}\bthan\b",
        "NO_SOONER_WHEN": r"\bno\s+sooner\b.{0,80}\bwhen\b",
        "HARDLY_WHEN": r"\bhardly\b.{0,80}\bwhen\b",
        "HARDLY_THAN": r"\bhardly\b.{0,80}\bthan\b",
    }
    counter: Counter[str] = Counter()
    for label, pattern in patterns.items():
        counter[label] += len(re.findall(pattern, value, flags=re.IGNORECASE))
    return counter


def _grammar_form_counter(text: str) -> Counter[str]:
    value = text.lower()
    counter: Counter[str] = Counter()
    for token in re.findall(r"\b(am|is|are|was|were|has|have|does|do)\b", value):
        counter[token] += 1
    if re.search(r"\bno\s+sooner\s+(?:had|did|was|were|is|are)\b", value):
        counter["NO_SOONER_INVERSION"] += 1
    if re.search(r"\bhardly\s+(?:had|did|was|were|is|are)\b", value):
        counter["HARDLY_INVERSION"] += 1
    if re.search(r"\bnot\s+only\s+(?:did|do|does|had|have|is|are|was|were)\b", value):
        counter["NOT_ONLY_INVERSION"] += 1
    if re.search(r"\bsuggest(?:ed|s)?\s+that\s+\w+\s+(?:should\s+)?(?:do|be|go|take|review|finish|make|study)\b", value):
        counter["SUGGEST_BASE_FORM"] += 1
    if re.search(r"\bsuggest(?:ed|s)?\s+that\s+\w+\s+(?:to\s+\w+|(?:reviewed|took|went|finished|made|studied))\b", value):
        counter["SUGGEST_INCORRECT_FORM"] += 1
    return counter


def _extract_comparators(text: str) -> list[str]:
    canonical = _canonicalize(text)
    return re.findall(r"≥|≤|≠|>|<|=", canonical)


CN_DIGITS = {"零": "0", "一": "1", "二": "2", "三": "3", "四": "4",
             "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "两": "2"}
CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_CN_NUM_RE = re.compile(r"[" + "".join(CN_DIGITS) + "十百千万]+(?:点[" + "".join(CN_DIGITS) + "]+)?")


def _cn_int(token: str) -> int | None:
    total = section = number = 0
    for char in token:
        if char in CN_DIGITS:
            number = int(CN_DIGITS[char])
        elif char in CN_UNITS:
            unit = CN_UNITS[char]
            if unit == 10000:
                section = (section + number) * unit
                total += section
                section = number = 0
            else:
                section += (number or 1) * unit
                number = 0
        else:
            return None
    return total + section + number


def _cn_numbers_to_arabic(text: str) -> str:
    """把“三十七点三”“一千零二十四”这类中文数字换成阿拉伯写法，否则和课件里的 37.3、1024 比不了。"""

    def repl(match: re.Match) -> str:
        token = match.group(0)
        if "点" in token:
            left, right = token.split("点", 1)
            int_value = _cn_int(left) if left else 0
            decimals = "".join(CN_DIGITS.get(char, "") for char in right)
            if int_value is None or not decimals:
                return token
            return f"{int_value}.{decimals}"
        # 单个“一”“三”多半是量词（一个、三次），不转。
        if len(token) == 1 and token not in CN_UNITS:
            return token
        value = _cn_int(token)
        return token if value is None else str(value)

    return _CN_NUM_RE.sub(repl, text)


def _extract_numbers(text: str) -> list[str]:
    normalized = text.replace(" ", "")
    normalized = _cn_numbers_to_arabic(normalized)
    normalized = re.sub(r"(?<=[A-Za-z])减(?=\d)", "-", normalized)
    normalized = re.sub(r"(?<=[A-Za-z])加(?=\d)", "+", normalized)
    return re.findall(NUMBER_RE, normalized)


def _condition_counter(text: str) -> Counter[str]:
    counter: Counter[str] = Counter()
    for label, pattern in CONDITION_GROUPS.items():
        counter[label] += len(re.findall(pattern, text))
    return counter


def _extract_conditional_parts(text: str) -> tuple[str, str] | None:
    canonical = _canonicalize(text)
    match = re.search(r"若(.+?)则(.+)", canonical)
    if not match:
        return None
    return match.group(1), match.group(2)


def _conclusion_reversed(a: str, b: str) -> tuple[bool, float]:
    parts_a = _extract_conditional_parts(a)
    parts_b = _extract_conditional_parts(b)
    if not parts_a or not parts_b:
        return False, 0.0
    direct = char_similarity(parts_a[0], parts_b[0]) + char_similarity(
        parts_a[1], parts_b[1]
    )
    crossed = char_similarity(parts_a[0], parts_b[1]) + char_similarity(
        parts_a[1], parts_b[0]
    )
    score = crossed / 2
    return crossed > direct + 0.18 and score >= 0.46, score


def _opposite_changes(textbook: str, note: str) -> list[str]:
    changes: list[str] = []
    for left, right in OPPOSITE_PAIRS:
        a_left, a_right = left in textbook, right in textbook
        b_left, b_right = left in note, right in note
        if (a_left and b_right and not a_right and not b_left) or (
            a_right and b_left and not a_left and not b_right
        ):
            changes.append(f"{left} ↔ {right}")
    return changes


# 「先做 A 再做 B」这类顺序结构：抄错顺序时词完全一样，只有先后颠倒，
# 词向量看到的相似度是 1.0，只能靠结构规则抓。
ORDER_RE = re.compile(
    r"先(?:做|进行|执行|要)?(.{2,16}?)(?:然后|再|接着|之后|后)(?:做|进行|执行|要)?(.{2,24})"
)

# 方向对：快慢、升降、增减这类“一步之差”的反义，词形不同但语义正好相反。
DIRECTION_PAIRS = [
    ("快", "慢"),
    ("上升", "下降"),
    ("增加", "减少"),
    ("提升", "降低"),
    ("增大", "减小"),
    ("升高", "降低"),
    ("优于", "劣于"),
    ("更长", "更短"),
    ("提前", "滞后"),
]


def _order_parts(text: str) -> tuple[str, str] | None:
    cleaned = re.sub(r"[，。；：、\s]", "", text or "")
    match = ORDER_RE.search(cleaned)
    if not match:
        return None
    head = re.sub(r"^(?:做|进行|执行|要)", "", match.group(1))
    tail = re.sub(r"^(?:做|进行|执行|要)", "", match.group(2))
    if len(head) < 2 or len(tail) < 2:
        return None
    return head, tail


# 「从输出层往输入层」「从输入层往输出层」：反向传播、遍历方向这类起止互换，
# 字面差异很小但结论相反，现有的“先 A 再 B”检测覆盖不到。
PATH_RE = re.compile(
    r"从([^，。；：、\s]{1,8}?)(?:开始)?(?:往|向|到|至)"
    r"([^，。；：、\s]{1,8}?(?:层|端|侧|方向|面|半轴|阶段|部分))"
)


def _path_flip(textbook: str, note: str) -> tuple[bool, str]:
    """「从 A 到 B」被抄成「从 B 到 A」。"""
    a = PATH_RE.search(re.sub(r"\s+", "", textbook or ""))
    b = PATH_RE.search(re.sub(r"\s+", "", note or ""))
    if not a or not b:
        return False, ""
    a1, a2 = a.group(1), a.group(2)
    b1, b2 = b.group(1), b.group(2)

    def alike(x: str, y: str) -> bool:
        if x == y or x in y or y in x:
            return True
        # 「输出层」和「输入层」只差一个字，字符相似度有 0.67，短词不能用相似度判等。
        if min(len(x), len(y)) <= 4:
            return False
        return char_similarity(x, y) >= 0.7

    if alike(a1, b1) or alike(a2, b2):
        return False, ""  # 方向一致
    if not (alike(a1, b2) and alike(a2, b1)):
        return False, ""
    if len(content_terms(textbook) & content_terms(note)) < 3:
        return False, ""
    return True, f"课件「{a1}→{a2}」→ 笔记「{b1}→{b2}」"


def _order_flip(textbook: str, note: str) -> tuple[bool, str]:
    """笔记把“先 A 再 B”抄成“先 B 再 A”。"""
    parts_a = _order_parts(textbook)
    parts_b = _order_parts(note)
    if not parts_a or not parts_b:
        return False, ""
    direct = (
        char_similarity(parts_a[0], parts_b[0]) + char_similarity(parts_a[1], parts_b[1])
    ) / 2
    crossed = (
        char_similarity(parts_a[0], parts_b[1]) + char_similarity(parts_a[1], parts_b[0])
    ) / 2
    if crossed >= 0.7 and crossed > direct + 0.2:
        return True, f"课件「{parts_a[0]}→{parts_a[1]}」→ 笔记「{parts_b[0]}→{parts_b[1]}」"
    return False, ""


def _direction_flip(textbook: str, note: str) -> tuple[bool, str]:
    """快慢、升降、增减被写反；只在两句整体结构相近时才判，避免误伤。"""
    if char_similarity(textbook, note) < 0.5:
        return False, ""
    for left, right in DIRECTION_PAIRS:
        a_left, a_right = left in textbook, right in textbook
        b_left, b_right = left in note, right in note
        if (a_left and b_right and not a_right and not b_left) or (
            a_right and b_left and not a_left and not b_right
        ):
            return True, f"{left} ↔ {right}"
    return False, ""


RANGE_NARROW = re.compile(r"只适用|只对|只能|只支持|只适合|只限|仅适用|仅限|仅限于|局限于|唯一")
RANGE_WIDE = re.compile(r"所有|全部|任何|一律|都能|均可|都适用|都有效")

# 比较方向成对对调：「在输入大于 0 的区间输出输入值」被抄成「在输入小于 0 的区间输出输入值」。
# 长句里只改这一处时字面几乎全同、词向量相似度仍是 1.00，只能靠结构规则抓。
# 长词必须排在短词前面，否则「不低于」会被「低于」先匹配走。
COMPARE_RE = re.compile(
    r"大于等于|小于等于|不低于|不超过|不少于|不多于|大于|小于|高于|低于|超过|不足|多于|少于|至少|最多|[>≥≤<]"
)
COMPARE_HIGH = ("大于等于", "不低于", "不少于", "大于", "高于", "超过", "多于", "至少", ">", "≥")
COMPARE_LOW = ("小于等于", "不超过", "不多于", "小于", "低于", "不足", "少于", "最多", "<", "≤")


# 「用得最多」「最常用的」里的“最多”是程度副词，不是数值上界；只有紧跟数字/量词的
# 才算比较标记，否则 ReLU 这类句子会因为多出一个“最多”让两侧序列长度不等、对调检测失效。
_AFTER_COMPARE = re.compile(
    r"^(?:了|的)?(?:[0-9０-９]|百分之|[-+−]?[0-9.０-９]|零|一|二|三|四|五|六|七|八|九|十|百|千|万|%|％)"
)


def _comparator_marks(text: str) -> list[tuple[str, int]]:
    """返回比较标记及其在压缩文本里的位置，只保留紧跟在数字/量词后面的那些。"""
    cleaned = re.sub(r"\s+", "", text or "")
    marks: list[tuple[str, int]] = []
    for match in COMPARE_RE.finditer(cleaned):
        tail = cleaned[match.end() :]
        if _AFTER_COMPARE.match(tail):
            marks.append((match.group(), match.start()))
    return marks


def _comparator_sequence(text: str) -> list[str]:
    """把文中出现的比较标记按顺序压成「高 / 低」序列。"""
    sequence: list[str] = []
    for mark, _ in _comparator_marks(text):
        if mark in COMPARE_HIGH:
            sequence.append("高")
        elif mark in COMPARE_LOW:
            sequence.append("低")
    return sequence


def _comparator_flip(textbook: str, note: str) -> tuple[bool, str]:
    """两句的比较方向整体对调（大于↔小于、不低于↔不超过），逐个标记相反才算。"""
    seq_a = _comparator_sequence(textbook)
    seq_b = _comparator_sequence(note)
    if not seq_a or len(seq_a) != len(seq_b):
        return False, ""
    if not all(x != y for x, y in zip(seq_a, seq_b)):
        return False, ""
    # 两侧共有内容词太少说明根本不是同一句话，不能按“对调”定罪。
    if len(content_terms(textbook) & content_terms(note)) < 3:
        return False, ""
    marks_a = [mark for mark, _ in _comparator_marks(textbook)]
    marks_b = [mark for mark, _ in _comparator_marks(note)]
    return True, f"课件「{'/'.join(marks_a)}」→ 笔记「{'/'.join(marks_b)}」"



def _range_expanded(textbook: str, note: str) -> tuple[bool, str]:
    """课件限定了适用范围（只/仅/唯一），笔记写成全称（所有/全部/任何）。"""
    if char_similarity(textbook, note) < 0.45:
        return False, ""
    if RANGE_NARROW.search(textbook) and RANGE_WIDE.search(note) and not RANGE_WIDE.search(textbook):
        return True, f"课件限定范围「{RANGE_NARROW.search(textbook).group()}」→ 笔记全称「{RANGE_WIDE.search(note).group()}」"
    return False, ""


# 结构类证据：这些差异是“抄错”才会出现的，摘录或改写不会产生，
# 所以即使模型概率不高，规则也可以直接判不一致。
# 数字与“概念替换”故意不列进来：O(n^2)、K8s 这类数字误抓太多，
# 词向量视角的“新词”在正常改写里也常见，两者只做定位，不做翻案。
STRUCT_EVIDENCE_TYPES = {"顺序反转", "比较关系变化", "范围变化", "比较符号变化", "约束反转"}

# 词向量“换概念”闸门：整句逐词对齐分低于 0.80 且存在课件外词，才认为换了概念。
# 定在 0.80 是因为正常改写（换同义词、换语序）通常还能对上 0.85 以上。
CONCEPT_SWAP_MAX_ALIGNED = 0.80


def concept_swap(note: str, textbook: str) -> list[str]:
    """词向量视角的“换概念”：大部分词对不上，且冒出课件里没有的词。"""
    return foreign_terms(note, textbook, max_aligned=CONCEPT_SWAP_MAX_ALIGNED)


def foreign_terms(note: str, textbook: str, min_score: float = 0.50, max_aligned: float = 0.85) -> list[str]:
    """笔记里“课件没有、词向量也找不到近邻”的词：多半是换了概念或扩大了范围。

    例：课件“该索引结构是 B+ 树”，笔记写成“哈希表”，哈希↔索引只有 0.39；
    课件“只适用于等值查询”，笔记写成“对所有查询都有效”，所有↔优化 0.33。
    这类信号由词向量提供，规则只看词表，做不到。

    两道闸：整体对齐分 ≥0.85（句子里绝大多数词都能对上）时不判，
    那是正常改写而不是换概念；单个词最近邻 ≥0.50 时也不算外来词。
    """
    try:
        from .vector_compare import align_words, content_tokens
    except Exception:
        return []
    aligned = align_words(textbook, note)
    if not aligned.get("available") or aligned.get("aligned_score", 0.0) >= max_aligned:
        return []
    text_words = set(content_tokens(textbook))
    note_words = set(content_tokens(note))
    hits = [
        f"{note_word}↔{text_word}({score:.2f})"
        for note_word, text_word, score in aligned["pairs"]
        if note_word in note_words and note_word not in text_words and score < min_score
    ]
    return hits


class RuleBasedComparator:
    """Explainable baseline using negation, comparator, number and condition cues."""

    def compare(self, textbook: str, note: str) -> dict[str, Any]:
        # 课件常常一行一句、带“1.”“6.”这类序号；序号会被当成数字，凭空多出“数字变化”。
        textbook = strip_seq_prefix(textbook)
        note = strip_seq_prefix(note)
        details: list[dict[str, Any]] = []

        pos_a = Counter(_extract_pos(textbook))
        pos_b = Counter(_extract_pos(note))
        if pos_a and pos_b and pos_a != pos_b:
            details.append(
                {
                    "type": "词性变化",
                    "message": "单词、搭配或语法点的词性标记不一致。",
                    "textbook_evidence": "、".join(sorted(pos_a.elements())) or "无",
                    "note_evidence": "、".join(sorted(pos_b.elements())) or "无",
                }
            )

        collocation_a = _collocation_tags(textbook)
        collocation_b = _collocation_tags(note)
        if collocation_a != collocation_b:
            diff_keys = sorted(set(collocation_a) | set(collocation_b))
            diff_text = [
                f"{key}:{collocation_a[key]}→{collocation_b[key]}"
                for key in diff_keys
                if collocation_a[key] != collocation_b[key]
            ]
            details.append(
                {
                    "type": "搭配或介词变化",
                    "message": "固定搭配、介词或结构形式可能发生了变化。",
                    "textbook_evidence": "，".join(diff_text) or "无",
                    "note_evidence": "需核对搭配和介词结构",
                }
            )

        grammar_a = _grammar_form_counter(textbook)
        grammar_b = _grammar_form_counter(note)
        if grammar_a != grammar_b:
            diff_keys = sorted(set(grammar_a) | set(grammar_b))
            diff_text = [
                f"{key}:{grammar_a[key]}→{grammar_b[key]}"
                for key in diff_keys
                if grammar_a[key] != grammar_b[key]
            ]
            details.append(
                {
                    "type": "语法形式变化",
                    "message": "主谓一致、时态、倒装或从句谓语形式可能发生了变化。",
                    "textbook_evidence": "，".join(diff_text) or "无",
                    "note_evidence": "需核对语法形式",
                }
            )

        neg_a = _extract_negations(textbook)
        neg_b = _extract_negations(note)
        # 只比否定的“数量”，不比词形：“无状态”和“不记录上一次请求”是一回事，
        # 按词形比会把等价改写误判成矛盾。
        if len(neg_a) != len(neg_b):
            details.append(
                {
                    "type": "否定词变化",
                    "message": "两句话的否定数量不一致，可能漏写或写反了否定。",
                    "textbook_evidence": "、".join(neg_a) or "无",
                    "note_evidence": "、".join(neg_b) or "无",
                }
            )

        cmp_a = _extract_comparators(textbook)
        cmp_b = _extract_comparators(note)
        # 两侧都写了比较词、只是符号不同（小于 → 小于等于）才是“符号写错”；
        # 一侧改成“正区间/负区间”这种口语说法时不算，否则会把等价改写判成错。
        if cmp_a and cmp_b and Counter(cmp_a) != Counter(cmp_b):
            details.append(
                {
                    "type": "比较符号变化",
                    "message": "大于、小于、等于及其等号关系发生了变化。",
                    "textbook_evidence": "、".join(cmp_a) or "无",
                    "note_evidence": "、".join(cmp_b) or "无",
                }
            )

        null_a = _nullability_flag(textbook)
        null_b = _nullability_flag(note)
        if null_a and null_b and null_a != null_b:
            hit_a = NON_NULL_RE.search(textbook) or NULLABLE_RE.search(textbook)
            hit_b = NON_NULL_RE.search(note) or NULLABLE_RE.search(note)
            details.append(
                {
                    "type": "约束反转",
                    "message": "“必须非空/不可为空”和“可以为空/允许为空”是相反的约束，笔记可能写反了。",
                    "textbook_evidence": hit_a.group(0) if hit_a else "必须非空",
                    "note_evidence": hit_b.group(0) if hit_b else "可以为空",
                }
            )

        num_a = _extract_numbers(textbook)
        num_b = _extract_numbers(note)
        # 只比“出现过哪些数字”，且只看笔记有没有冒出课件里没有的数值：
        # 笔记写得比课件少（摘录、概括）不算错；同一个数字出现次数不同（L1 被提了两遍）也不算错。
        if set(num_b) - set(num_a):
            details.append(
                {
                    "type": "数字或单位变化",
                    "message": "数字、数值或带单位的数量不一致。",
                    "textbook_evidence": "、".join(num_a) or "无",
                    "note_evidence": "、".join(num_b) or "无",
                }
            )

        cond_a = _condition_counter(textbook)
        cond_b = _condition_counter(note)
        # 只有双方都写了条件/范围词、且取值不同，才算“前提条件变化”。
        # 一侧完全没写（把“若…则”写成陈述句、把默认全称写成“任意”，或只摘录结论）属等价改写与概括，不按错记。
        if sum(cond_a.values()) and sum(cond_b.values()) and cond_a != cond_b:
            diff_keys = sorted(set(cond_a) | set(cond_b))
            diff_text = [
                f"{key}:{cond_a[key]}→{cond_b[key]}"
                for key in diff_keys
                if cond_a[key] != cond_b[key]
            ]
            details.append(
                {
                    "type": "前提条件变化",
                    "message": "条件、范围或确定性表达发生了变化。",
                    "textbook_evidence": "，".join(diff_text) or "无",
                    "note_evidence": "需结合原文核对",
                }
            )

        reversed_flag, reverse_score = _conclusion_reversed(textbook, note)
        if reversed_flag:
            details.append(
                {
                    "type": "结论方向变化",
                    "message": f"条件与结论的位置可能发生反转（交叉相似度 {reverse_score:.2f}）。",
                    "textbook_evidence": "若……则……",
                    "note_evidence": "条件与结论疑似互换",
                }
            )

        opposites = _opposite_changes(textbook, note)
        if opposites:
            details.append(
                {
                    "type": "概念或关键词变化",
                    "message": "出现了方向相反或含义不同的关键概念。",
                    "textbook_evidence": "；".join(opposites),
                    "note_evidence": "与教材用词方向相反",
                }
            )

        order_flag, order_evidence = _order_flip(textbook, note)
        if order_flag:
            details.append(
                {
                    "type": "顺序反转",
                    "message": "步骤或先后关系被写反了。",
                    "textbook_evidence": order_evidence.split("→ 笔记")[0].replace("课件", "").strip("「」"),
                    "note_evidence": order_evidence.split("→ 笔记")[-1].strip("「」） "),
                }
            )

        # 起止互换（从输出层往输入层 → 从输入层往输出层）：反向传播、遍历方向这类。
        path_flag, path_evidence = _path_flip(textbook, note)
        if path_flag:
            details.append(
                {
                    "type": "顺序反转",
                    "message": "起止方向被写反了（从 A 到 B 抄成从 B 到 A）。",
                    "textbook_evidence": path_evidence.split("→ 笔记")[0].replace("课件", "").strip("「」"),
                    "note_evidence": path_evidence.split("→ 笔记")[-1].strip("「」） "),
                }
            )

        direction_flag, direction_evidence = _direction_flip(textbook, note)
        if direction_flag:
            details.append(
                {
                    "type": "比较关系变化",
                    "message": "比较方向（快慢、升降、增减）被写反了。",
                    "textbook_evidence": direction_evidence,
                    "note_evidence": "笔记用了相反方向的说法",
                }
            )

        compare_flag, compare_evidence = _comparator_flip(textbook, note)
        if compare_flag:
            details.append(
                {
                    "type": "比较关系变化",
                    "message": "比较方向被写反了（大于↔小于、不低于↔不超过）。",
                    "textbook_evidence": compare_evidence.split("→ 笔记")[0].replace("课件", "").strip("「」 "),
                    "note_evidence": compare_evidence.split("→ 笔记")[-1].strip("「」） "),
                }
            )

        # 词向量兜底只用于“定位与展示”，不参与判定翻案：
        # 正确改写句里也常出现课件没有的近义词，让词向量单独定罪会误伤。

        # 范围扩写：课件说“只适用于 A”，笔记写成“对所有 B 都有效”。
        range_flag, range_evidence = _range_expanded(textbook, note)
        if range_flag:
            details.append(
                {
                    "type": "范围变化",
                    "message": "适用范围被放大了（只/仅 → 所有/都）。",
                    "textbook_evidence": range_evidence,
                    "note_evidence": "笔记用了全称说法",
                }
            )

        # Conservative length-based warning for possible omissions. This is only
        # emitted when the note is much shorter and no already-detected high
        # precision conflict explains the difference.
        if not details:
            clean_a = re.sub(r"\W", "", textbook)
            clean_b = re.sub(r"\W", "", note)
            if len(clean_a) >= 28 and len(clean_b) <= len(clean_a) * 0.55:
                details.append(
                    {
                        "type": "信息遗漏",
                        "message": "笔记明显短于教材对应内容，可能省略了条件或关键词，请人工核对。",
                        "textbook_evidence": f"{len(clean_a)}个有效字符",
                        "note_evidence": f"{len(clean_b)}个有效字符",
                    }
                )

        label = 1 if details else 0
        confidence = min(0.98, 0.72 + 0.07 * len(details)) if details else 0.78
        return {
            "label": label,
            "diff_types": list(dict.fromkeys(item["type"] for item in details)),
            "confidence": round(confidence, 4),
            "details": details,
        }


def pair_numeric_features(textbook: str, note: str) -> list[float]:
    rule = RuleBasedComparator().compare(textbook, note)
    types = {item["type"] for item in rule["details"]}
    clean_a = re.sub(r"\W", "", textbook)
    clean_b = re.sub(r"\W", "", note)
    length_ratio = len(clean_b) / max(len(clean_a), 1)
    return [
        difflib.SequenceMatcher(None, clean_a, clean_b).ratio(),
        ngram_jaccard(textbook, note),
        length_ratio,
        abs(1.0 - length_ratio),
        float("否定词变化" in types),
        float("比较符号变化" in types),
        float("数字或单位变化" in types),
        float("前提条件变化" in types),
        float("结论方向变化" in types),
        float("词性变化" in types),
        float("搭配或介词变化" in types),
        float("语法形式变化" in types),
        float("概念或关键词变化" in types),
        float("信息遗漏" in types),
        float(len(types)),
    ]


class PairFeaturizer(BaseEstimator, TransformerMixin):
    """Combine character n-grams with explicit difference features."""

    def __init__(self, max_features: int = 18000, ngram_max: int = 5):
        self.max_features = max_features
        self.ngram_max = ngram_max

    def fit(self, X: Iterable[tuple[str, str]], y=None):
        pairs = list(X)
        texts = [f"教材：{a} [SEP] 笔记：{b}" for a, b in pairs]
        self.vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, self.ngram_max),
            max_features=self.max_features,
            min_df=1,
            sublinear_tf=True,
        )
        self.vectorizer_.fit(texts)
        numeric = np.asarray(
            [pair_numeric_features(a, b) for a, b in pairs], dtype=float
        )
        self.scaler_mean_ = numeric.mean(axis=0)
        self.scaler_std_ = numeric.std(axis=0)
        self.scaler_std_[self.scaler_std_ == 0] = 1.0
        return self

    def transform(self, X: Iterable[tuple[str, str]]):
        pairs = list(X)
        texts = [f"教材：{a} [SEP] 笔记：{b}" for a, b in pairs]
        tfidf = self.vectorizer_.transform(texts)
        numeric = np.asarray(
            [pair_numeric_features(a, b) for a, b in pairs], dtype=float
        )
        numeric = (numeric - self.scaler_mean_) / self.scaler_std_
        return sparse.hstack([tfidf, sparse.csr_matrix(numeric)], format="csr")


def textbook_windows(sentences: list[str], max_chars: int = 240) -> list[str]:
    """课件候选：原句 + 相邻 2/3 句合并窗口。

    笔记按“一个大点”整段送去比对时，它常常跨课件好几行；只拿课件单句去对齐，
    长点会找不到对应句，或者只对上其中一句。合并窗口让整点和课件段落能对上。
    """
    cleaned = list(dict.fromkeys(s.strip() for s in sentences if s and s.strip()))
    out = list(cleaned)
    for size in (2, 3):
        for index in range(len(cleaned) - size + 1):
            merged = "".join(cleaned[index : index + size])
            if len(re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", merged)) <= max_chars:
                out.append(merged)
    return out


def best_alignment(
    note_sentence: str, textbook_sentences: list[str]
) -> tuple[str, list[tuple[str, float]]]:
    """在课本句里找与笔记句最接近的一条。

    打分 = 字面重合（bigram Jaccard）+ 序列相似 + 自训练词向量余弦。
    词向量那一项让“同一意思换了说法”也能对齐，不再只认字面。
    """
    if not textbook_sentences:
        return "", []
    vector_space = None
    try:
        from .wordvec import available, get_word_vector_space

        if available():
            vector_space = get_word_vector_space()
    except Exception:
        vector_space = None
    note_ngrams = char_ngrams(note_sentence, 2)
    scored: list[tuple[str, float]] = []
    for sentence in textbook_sentences:
        sent_ngrams = char_ngrams(sentence, 2)
        jaccard = len(note_ngrams & sent_ngrams) / max(len(note_ngrams | sent_ngrams), 1)
        seq = difflib.SequenceMatcher(None, _canonicalize(sentence), _canonicalize(note_sentence)).ratio()
        if vector_space is not None:
            cosine = max(vector_space.similarity(sentence, note_sentence), 0.0)
            score = 0.42 * jaccard + 0.24 * seq + 0.34 * cosine
        else:
            score = 0.62 * jaccard + 0.38 * seq
        scored.append((sentence, score))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[0][0], scored[:3]


def char_bigrams(text: str) -> set[str]:
    stripped = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "")
    return {stripped[index : index + 2] for index in range(len(stripped) - 1)}


EXCERPT_STOPWORDS = {
    "这个", "那个", "这样", "那样", "可以", "能够", "我们", "他们", "自己",
    "进行", "使用", "以及", "就是", "从而", "因此", "所以", "但是", "并且",
    "如果", "那么", "随着", "通过", "方面", "情况", "问题", "相关", "一般",
}


def content_terms(text: str) -> frozenset[str]:
    """内容词：≥2 字的中文/英文词，去掉高频虚词与纯数字。"""
    import jieba

    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", " ", text or "")
    terms = {
        word
        for word in jieba.cut(cleaned)
        if len(word) >= 2
        and not word.isdigit()
        and word not in EXCERPT_STOPWORDS
    }
    return frozenset(terms)


def _word_coverage(note: str, textbook: str) -> float:
    note_terms = content_terms(note)
    if not note_terms:
        return 0.0
    text_terms = content_terms(textbook)
    if not text_terms:
        return 0.0
    return len(note_terms & text_terms) / len(note_terms)


def _has_short_replacement(note: str, textbook: str) -> bool:
    """笔记是否把课件里的某个短词换成了另一个短词（α 细胞→β 细胞、快→慢）。

    这类“只改一个关键字”的句子，字组覆盖率会高到 0.95 以上，
    但它恰恰是最典型的抄错，不能当成摘录放行。
    判定刻意保守：只认“两侧都很短（合计 ≤4 字）且不发生在别处”的替换。
    """
    matcher = difflib.SequenceMatcher(None, textbook, note, autojunk=False)
    for opcode, i1, i2, j1, j2 in matcher.get_opcodes():
        if opcode != "replace":
            continue
        left_part = textbook[i1:i2]
        right_part = note[j1:j2]
        if not left_part or not right_part:
            continue
        if len(left_part) + len(right_part) > 4:
            continue
        # 缩写与符号不算“短替换”：K8s↔Kubernetes、O(n²)↔O(n^2)、α/β 之外的
        # ASCII 片段都是等价写法，不能当成抄错。
        if re.search(r"[A-Za-z0-9]", left_part) or re.search(r"[A-Za-z0-9]", right_part):
            continue
        if left_part in note or right_part in textbook:
            continue
        return True
    return False


SEQ_PREFIX_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百0-9]{1,3}[章节条讲篇部]"
    r"|[\u2460-\u2473\u2776-\u277f]"
    r"|[0-9０-９]{1,2}(?:[.．][0-9０-９]{1,2}){0,2}[.．、)）]"
    r"|[(（][0-9０-９一二三四五六七八九十]{1,2}[)）])\s*"
)


def strip_seq_prefix(text: str) -> str:
    """去掉行首的条目序号（`1.`、`6.`、`（3）`、`①`、`第三章`）。

    序号留在句子里会被数字规则当成数值差异，把抄对的笔记判成“数字或单位变化”。
    """
    return SEQ_PREFIX_RE.sub("", (text or "").strip(), count=1)


def _normalized_text(text: str) -> str:
    """只留有意义的字符，用来判断“两句话是不是同一句”。"""
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", text or "")


def is_excerpt(note: str, textbook: str, min_coverage: float = 0.55) -> bool:
    """笔记是不是课件的“摘录 / 概括”：用词与字组几乎都能在课件里找到。

    课件讲了一整句“激活函数引入非线性，如果没有激活函数多层网络等价于单层”，
    笔记只写前半句“神经网络依靠激活函数带来非线性”，这不算把意思写反。
    判据刻意保守：笔记必须更短、没新添否定、没冒出课件里没有的数字，
    且内容词或字组覆盖率达到阈值。
    """
    note_clean = re.sub(r"\s+", "", note or "")
    text_clean = re.sub(r"\s+", "", textbook or "")
    if not note_clean or not text_clean:
        return False
    if len(note_clean) > 0.85 * len(text_clean):
        return False
    if len(_extract_negations(note_clean)) > len(_extract_negations(text_clean)):
        return False
    if not _negations_correspond(note_clean, text_clean):
        return False
    if set(_extract_numbers(note_clean)) - set(_extract_numbers(text_clean)):
        return False
    note_pairs = char_bigrams(note_clean)
    if len(note_pairs) < 6:
        return False
    text_pairs = char_bigrams(text_clean)
    if not text_pairs:
        return False
    if _polarity_flip(note_clean, text_clean):
        return False
    pair_coverage = len(note_pairs & text_pairs) / len(note_pairs)
    return max(pair_coverage, _word_coverage(note_clean, text_clean)) >= min_coverage


NON_NEGATIVE_TERMS = (
    "非线性", "非空", "非零", "非法", "非对称", "非负", "非常", "非确定",
    "非阻塞", "非原地", "非平稳", "非平衡", "不可避免", "不同", "不断", "不仅",
)


def _negation_offsets(text: str) -> list[int]:
    """否定词位置；“非线性 / 非空 / 不同”这类术语里的字不算否定。"""
    masked = text
    for term in NON_NEGATIVE_TERMS:
        masked = masked.replace(term, "\u3000" * len(term))
    return [match.start() for match in re.finditer(r"(?:不|无|非|没|未|禁)", masked)]


def _negations_correspond(note: str, textbook: str) -> bool:
    """笔记里的每个否定，都能在课件的否定附近找到相似上下文。

    “如果没有激活函数，多层网络等价于单层”里，“没有”说的是激活函数；
    笔记写成“激活函数对神经网络没有作用”，这个“没有”是新的语义，
    不能当成摘录，必须保留“写错了”的判定。
    """
    note_offsets = _negation_offsets(note)
    if not note_offsets:
        return True
    text_offsets = _negation_offsets(textbook)
    if not text_offsets:
        return False
    for offset in note_offsets:
        window = note[max(offset - 3, 0) : offset + 5]
        matched = any(
            difflib.SequenceMatcher(
                None, window, textbook[max(other - 3, 0) : other + 5]
            ).ratio()
            >= 0.6
            for other in text_offsets
        )
        if not matched:
            return False
    return True


def _polarity_flip(note: str, textbook: str) -> bool:
    """笔记把课件的“非线性”写成“线性”这类极性翻转，不能算摘录。

    只在“课件根本没有正面提过这个词、只有它的否定形式”时判定，
    避免把“激活函数”这种课件正面讲过、同时又出现在“没有激活函数”里的词误伤。
    """
    note_terms = content_terms(note)
    text_terms = content_terms(textbook)
    for term in note_terms:
        if term[0] in "非不无没未":
            continue
        if term in text_terms:
            continue
        for prefix in ("非", "不", "无", "没有"):
            if f"{prefix}{term}" in textbook:
                return True
    return False


def diff_hint(textbook: str, note: str, width: int = 18) -> str:
    """指出两侧最不一样的一小段，让“错在哪”一眼看见。"""
    left_text = re.sub(r"\s+", "", textbook or "")
    right_text = re.sub(r"\s+", "", note or "")
    if not left_text or not right_text:
        return ""
    matcher = difflib.SequenceMatcher(None, left_text, right_text, autojunk=False)
    diffs = [
        opcode for opcode in matcher.get_opcodes() if opcode[0] != "equal"
    ]
    if not diffs:
        return ""
    opcode, i1, i2, j1, j2 = max(
        diffs, key=lambda item: (item[2] - item[1]) + (item[4] - item[3])
    )
    left_part = left_text[max(i1 - 3, 0) : i2 + 3][: width + 6]
    right_part = right_text[max(j1 - 3, 0) : j2 + 3][: width + 6]
    return f"课件「{left_part or '（无）'}」→ 笔记「{right_part or '（无）'}」"


def suggest_correction(textbook: str, note: str) -> dict[str, Any]:
    """Suggest replacing a suspicious note with the aligned reference card."""
    textbook = textbook.strip()
    note = note.strip()
    changed_fields: list[str] = []
    if "|" in textbook and "|" in note:
        labels = ["单词或知识点", "音标", "词性", "释义", "搭配或结构", "例句"]
        left = [part.strip() for part in textbook.split("|")]
        right = [part.strip() for part in note.split("|")]
        for index in range(max(len(left), len(right))):
            a = left[index] if index < len(left) else ""
            b = right[index] if index < len(right) else ""
            if a != b:
                label = labels[index] if index < len(labels) else f"第{index + 1}字段"
                changed_fields.append(label)
    return {
        "suggested_text": textbook,
        "changed_fields": changed_fields,
        "message": (
            "建议按参考资料修改：" + "、".join(changed_fields)
            if changed_fields
            else "建议采用参考资料中的表述。"
        ),
    }


class SemanticService:
    """Loads trained local models and exposes rule/model/hybrid predictions."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.artifacts_dir = Path(artifacts_dir)
        self.rule = RuleBasedComparator()
        self.models: dict[str, Any] = {}
        self.deep = None
        self.pair = None
        self.reload()

    def reload(self) -> None:
        self.models = {}
        for key, filename in (
            ("tfidf_logreg", "tfidf_logreg.joblib"),
            ("tfidf_mlp", "tfidf_mlp.joblib"),
        ):
            path = self.artifacts_dir / filename
            if path.exists():
                self.models[key] = joblib.load(path)
        # Import lazily because deep_semantic imports metric helpers defined in
        # this module. The local model remains optional if Torch is unavailable.
        try:
            from .deep_semantic import DeepSemanticService

            self.deep = DeepSemanticService(
                self.artifacts_dir / "bilstm_semantic.pt"
            )
        except Exception:
            self.deep = None
        # 通用配对模型：只看两句话，换任何课件都能用；规则退为“差异定位”。
        try:
            from .pair_model import PairClassifier

            self.pair = PairClassifier(self.artifacts_dir / "pair_clf.joblib")
        except Exception:
            self.pair = None

    @property
    def ready(self) -> bool:
        return bool(self.models) and bool(self.deep and self.deep.ready)

    def _model_predict(self, key: str, textbook: str, note: str) -> dict[str, Any]:
        model = self.models[key]
        pair = [(textbook, note)]
        label = int(model.predict(pair)[0])
        probabilities = model.predict_proba(pair)[0]
        return {
            "label": label,
            "confidence": round(float(probabilities[label]), 4),
            "probability_inconsistent": round(float(probabilities[1]), 4),
        }

    def predict_model(
        self, textbook: str, note: str, key: str = "tfidf_logreg"
    ) -> dict[str, Any]:
        if key == "bilstm":
            if self.deep is None:
                return {
                    "label": 0,
                    "confidence": 0.0,
                    "probability_inconsistent": 0.0,
                    "available": False,
                }
            return self.deep.predict(textbook, note)
        if key not in self.models:
            return {"label": 0, "confidence": 0.0, "probability_inconsistent": 0.0}
        return self._model_predict(key, textbook, note)

    def predict(
        self, textbook: str, note: str, method: str = "BiLSTM+Attention"
    ) -> dict[str, Any]:
        textbook = strip_seq_prefix(textbook)
        note = strip_seq_prefix(note)
        rule_result = self.rule.compare(textbook, note)
        swap_evidence: list[str] = []
        pair: dict[str, Any] = {"available": False, "label": 0, "confidence": 0.0}
        logreg = self.predict_model(textbook, note, "tfidf_logreg")
        mlp = self.predict_model(textbook, note, "tfidf_mlp")
        deep = self.predict_model(textbook, note, "bilstm")
        preferred_model = logreg if logreg["probability_inconsistent"] >= mlp["probability_inconsistent"] else mlp

        if method == "BiLSTM+Attention":
            if deep["available"]:
                label = int(deep["label"])
                confidence = float(deep["confidence"])
            else:
                # Defensive fallback for a partially installed environment.
                label = preferred_model["label"]
                confidence = preferred_model["confidence"]
            diff_types = rule_result["diff_types"] if label else []
            if label and not diff_types:
                diff_types = ["语义冲突（模型检出，规则未定位）"]
        elif method == "纯规则":
            label = rule_result["label"]
            confidence = rule_result["confidence"]
            diff_types = rule_result["diff_types"]
        elif method == "TF-IDF+逻辑回归":
            label = logreg["label"]
            confidence = logreg["confidence"]
            diff_types = rule_result["diff_types"] if label else []
        elif method == "TF-IDF+MLP":
            label = mlp["label"]
            confidence = mlp["confidence"]
            diff_types = rule_result["diff_types"] if label else []
        elif method == "通用模型":
            pair = (
                self.pair.predict(textbook, note)
                if self.pair is not None and self.pair.ready
                else {"available": False, "label": 0, "confidence": 0.0}
            )
            if pair.get("available"):
                label = int(pair["label"])
                confidence = float(pair["confidence"])
            else:
                label = int(rule_result["label"])
                confidence = float(rule_result["confidence"])
            # 顺序反转、方向写反、范围放大、数字改动这几类，是“抄错”才会有的，
            # 摘录和同义改写不会产生。模型看不出来时，让这些结构证据直接翻案。
            struct_types = STRUCT_EVIDENCE_TYPES & set(rule_result["diff_types"])
            if not label and struct_types:
                label = 1
                confidence = max(float(confidence), 0.75)
            # 只改一个关键字的“短替换”（细胞类型 α→β、方向 5'→3' 写成 3'→5'、
            # 相同→相反）：模型概率常常卡在 0.45–0.55 之间，单独看不敢判，
            # 但字面上确实换了一个词，这时允许用更低的门槛确认。
            # 只改一个关键字的“短替换”单独试过：换语域只多对 1 条，却多出 4 条误报，
            # 所以不参与判定，只在定位里显示（见 _has_short_replacement）。
            swap_evidence = concept_swap(note, textbook)
            # 整句判“一致”，但把“不同那一小段连同上下文”单独看时意思是相反的：
            # 这是“长句只改一处”最典型的漏判来源，靠整句相似度永远救不回来，
            # 所以单独把差异段送去语义判别，命中才翻案。
            span_check = {"hit": False, "confidence": 0.0}
            if nli_transformer.available():
                span = span_pair(textbook, note)
                if span is not None:
                    # 两侧数字完全一致、差异那一段又只是把数字写法换了（"0≤P≤1"对"0到1"），
                    # 这是同一句话的不同写法；数字类的真错由数字规则负责，不在这里翻案。
                    numbers_same = Counter(_extract_numbers(textbook)) == Counter(_extract_numbers(note))
                    span_has_digit = any(re.search(r"\d", piece or "") for piece in span)
                    span_nli = nli_transformer.judge_batch([span])[0]
                    if (
                        not (numbers_same and span_has_digit)
                        and span_nli.get("label") == "不一致"
                        and float(span_nli.get("confidence", 0.0)) >= SPAN_NLI_CONFIDENCE
                    ):
                        label = 1
                        confidence = max(float(confidence), float(span_nli["confidence"]))
                        span_check = {"hit": True, "confidence": float(span_nli["confidence"])}
            # 两个术语各自站到了对方的位置（借贷写反、叶子节点与内部节点互换、
            # 交界与内部互换）：两个词都还在，只是归属换了，这一定是抄错而不是改写。
            # 即使模型已经判了“不一致”，也把证据类型换成互换，展示层才能标出是哪两个词换了。
            swap_terms = swapped_blocks(textbook, note)
            if swap_terms:
                swap_hit = True
                if not label:
                    label = 1
                confidence = max(float(confidence), 0.85)
            else:
                swap_hit = False
            diff_types = rule_result["diff_types"] if label else []
            if label and span_check["hit"]:
                diff_types = [SPAN_EVIDENCE_TYPE]
            # 互换只是“规则没给出类型时”的兜底证据：规则已经定位到比较符号/前提条件
            # 这类具体类型时，保留规则类型，展示层才能把每一处错都标出来。
            if label and swap_hit and not diff_types:
                diff_types = [SWAP_EVIDENCE_TYPE]
            if label and not diff_types:
                diff_types = ["语义冲突（模型检出，规则未定位）"]
        else:
            # 规则优先、模型兜底：出现可解释的强差异线索直接判不一致；
            # 没有强线索时，只有本地模型非常确信（≥0.70）才翻转，
            # 避免模型把“同义改写”误判成笔记写错。
            strong_rules = {
                "否定词变化",
                "比较符号变化",
                "数字或单位变化",
                "前提条件变化",
                "结论方向变化",
                "词性变化",
                "搭配或介词变化",
                "语法形式变化",
                "概念或关键词变化",
            }
            rule_types = set(rule_result["diff_types"])
            model_sure = preferred_model["probability_inconsistent"] >= HYBRID_MODEL_THRESHOLD
            if strong_rules & rule_types:
                label = 1
                confidence = max(
                    preferred_model["confidence"],
                    rule_result["confidence"],
                )
            elif model_sure:
                label = 1
                confidence = preferred_model["confidence"]
            else:
                label = 0
                confidence = max(
                    1.0 - preferred_model["probability_inconsistent"],
                    rule_result["confidence"],
                )
            diff_types = rule_result["diff_types"] if label else []
            if label and not diff_types:
                diff_types = ["语义冲突（模型检出，规则未定位）"]

        # 去掉标点、空白后完全一致，就是同一句话：把课件原话抄进笔记不可能算“写错”。
        # 自训配对模型对这类完全重合的样本反而给 0.5～0.7 的“不一致”，必须先用这个
        # 确定事实兜住，否则上传文档后满屏都是“语义冲突（模型检出，规则未定位）”。
        if _normalized_text(textbook) == _normalized_text(note) != "":
            label = 0
            diff_types = []
            confidence = 1.0

        # 摘录/概括不该被判成“写错”：课件多讲一句条件，笔记只抄前半句时，
        # 模型会因为“课件有否定、笔记没有”而误报，这里按覆盖度改判一致。
        # 但模型极确信（≥0.9）时不让启发式覆盖它，避免把“线性 / 非线性”这类
        # 真的写反也一起放过。
        excerpt = (
            bool(label)
            and float(confidence) < EXCERPT_MAX_CONFIDENCE
            and not (set(rule_result["diff_types"]) & EXCERPT_BLOCK_TYPES)
            and not diff_types == [SPAN_EVIDENCE_TYPE]
            and is_excerpt(note, textbook)
        )
        if excerpt:
            label = 0
            diff_types = []
            confidence = max(float(confidence), 0.6)

        diff_type_text = "、".join(diff_types) if diff_types else "无"
        try:
            from .vector_compare import align_words

            vector = align_words(textbook, note)
        except Exception:
            vector = {
                "available": False,
                "similarity": 0.0,
                "aligned_score": 0.0,
                "pairs": [],
                "worst_pairs": [],
            }
        correction = (
            suggest_correction(textbook, note)
            if label
            else {
                "suggested_text": note,
                "changed_fields": [],
                "message": "未发现需要修改的字段。",
            }
        )
        return {
            "label": int(label),
            "diff_type": diff_type_text,
            "diff_types": diff_types,
            "confidence": round(float(confidence), 4),
            "method": method,
            "rule": rule_result,
            "pair": pair,
            "logreg": logreg,
            "mlp": mlp,
            "deep": deep,
            "excerpt": excerpt,
            "vector": vector,
            "concept_swap": swap_evidence,
            "suggestion": correction,
        }


def binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(y_true, y_pred) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(len(y_true), 1)
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }

