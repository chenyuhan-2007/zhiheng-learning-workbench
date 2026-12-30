"""语义校验的展示层：判定结论怎么变成卡片、标在哪一处、提示什么。

从知衡的语义校验实现里抽出来的一整组（定位、标红、复判、卡片）。
只负责“把结论讲清楚”，判定本身在 studyguard.semantic / services / fusion 里。
"""

from __future__ import annotations

import difflib
import re
from typing import Any

import jieba
import streamlit as st

from studyguard import nli_transformer, services
from studyguard.diff_align import char_diff_blocks, swapped_blocks
from studyguard.fusion import (
    VERDICT_CONSISTENT,
    VERDICT_INCONSISTENT,
    VERDICT_NOT_COVERED,
    decide,
)
from studyguard.semantic import content_terms, ngram_jaccard
from studyguard.vector_compare import align_words


def esc(text: object) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )


def get_semantic_service():
    return services.ensure_models()


def diff_highlight_html(reference: str, note: str) -> tuple[str, str]:
    """Return reference and note HTML with differing spans highlighted."""
    reference = str(reference or "")
    note = str(note or "")
    matcher = difflib.SequenceMatcher(None, reference, note, autojunk=False)
    ref_parts: list[str] = []
    note_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        ref_segment = reference[i1:i2]
        note_segment = note[j1:j2]
        if tag == "equal":
            ref_parts.append(esc(ref_segment))
            note_parts.append(esc(note_segment))
        else:
            if ref_segment:
                ref_parts.append(
                    f'<span class="diff-correct">{esc(ref_segment)}</span>'
                )
            if note_segment:
                note_parts.append(
                    f'<span class="diff-wrong">{esc(note_segment)}</span>'
                )
    return "".join(ref_parts), "".join(note_parts)


# 只标“真出问题的地方”：词性、搭配、语法形式这类纯措辞差异不算知识点错误，
# 用户明确说“个别无关紧要的词语有问题没关系”，这类不标红、只给一句说明。
WORDING_ONLY_TYPES = {"词性变化", "搭配或介词变化", "语法形式变化"}

# 定位到的片段在原文里的字符位置：同一个词在句子里出现多次时（TCP 与 UDP 都说“面向连接”），
# 只标真正出问题的那一处，而不是全文第一处。
_SPAN_POSITIONS: dict[str, dict[str, int]] = {"note": {}, "ref": {}}


def reset_span_positions() -> None:
    _SPAN_POSITIONS["note"].clear()
    _SPAN_POSITIONS["ref"].clear()

EVIDENCE_SKIP = {
    "无",
    "需核对语法形式",
    "需核对搭配和介词结构",
    "笔记用了全称说法",
}
# 这些词本身不承载知识点，标红只会让人误以为整句有问题。
FILLER_PIECES = {
    "不", "无", "没有", "什么", "时候", "每个", "一些", "这种", "那种", "这些", "那些",
    "的", "了", "是", "在", "和", "与", "都", "也", "就", "而", "并", "但", "且",
    "则", "其", "该", "这", "那", "个", "些", "有", "被", "把", "给", "对", "从",
    "向", "为", "以", "及", "等", "之", "者", "所", "可以", "能够", "已经", "注意",
    "阶段", "数据", "情况", "问题", "方面",
}
STEM_TRIM = "　 ，。、；：（）()「」“”\"'…·-"


KEYWORD_HINTS = (
    "小于", "大于", "等于", "不超过", "不低于", "不少于", "大于等于", "小于等于",
    "为空", "非空", "必须", "唯一", "范围", "顺序", "方向", "单位", "比例", "倍",
    "恒为", "恒等", "一半", "减半", "翻倍", "趋近", "为零", "非零", "饱和", "梯度",
)
MATH_SYMBOL_RE = re.compile(r"[<>≤≥=±×÷∑√∞°%]")


def _is_problem_piece(piece: str, max_len: int = 6) -> bool:
    """一个差异片段值不值得标红：必须是“改了就是错”的那一小处。

    只保留数字、比较/方向/可空这类关键词，或者带数学符号的短片段；
    “好处”“维度”“避免”“不容易形成”这种改写痕迹一律不标——它们不是知识点错误，
    标出来只会让人以为整句都有问题。
    """
    if not piece or piece in EVIDENCE_SKIP or piece in FILLER_PIECES:
        return False
    if len(piece) < 2 or len(piece) > max_len:
        return False
    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", piece):
        return False
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", piece):
        return True
    if MATH_SYMBOL_RE.search(piece):
        return True
    return any(hint in piece for hint in KEYWORD_HINTS)


def _rule_detail_list(item: dict) -> list[dict]:
    details = item.get("rule_details")
    if isinstance(details, str) and details.strip():
        try:
            details = json.loads(details)
        except Exception:
            details = []
    return [row for row in (details or []) if isinstance(row, dict)]


NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
# 方向/程度/否定这类词改了就是语义变了，是“哪一处不对”最可靠的锚点。
DIRECTION_WORDS = (
    "越高", "越低", "越大", "越小", "越长", "越短", "越多", "越少",
    "越均匀", "越挤", "越密", "越疏", "上升", "下降", "增加", "减少",
    "增大", "减小", "变长", "变短", "变高", "变低", "变快", "变慢",
    "翻倍", "加倍", "一半", "减半", "递增", "递减",
    "最长", "最短", "最多", "最少", "最久", "最近", "刚刚", "始终",
    "没有", "不会", "不能", "不再", "不支持", "同义", "相反",
    "正方向", "反方向", "正向", "反向", "先进先出", "后进先出",
    "队头", "队尾", "栈顶", "栈底", "顺时针", "逆时针",
)

# 方向词对：一侧往前/往上，另一侧往后/往下；同一句里各出现一侧才算“说反了”。
DIRECTION_PAIRS = (
    ("前方", "后方"), ("前移", "后移"), ("提前", "推后"), ("靠前", "靠后"),
    ("上移", "下移"), ("升高", "降低"), ("高温", "低温"), ("加速", "减速"),
    ("左移", "右移"), ("上调", "下调"),
)
_FRONT_BACK_WORDS = {word for pair in DIRECTION_PAIRS for word in pair}


def _numbers_in(text: str) -> list[str]:
    return NUMBER_TOKEN_RE.findall(str(text or ""))


def _is_ordinal_number(text: str, value: str) -> bool:
    """课件里“5.”“8、”“(3)”这种序号不是数据，不能当成数字写错标红。"""
    for match in re.finditer(rf"(?<![0-9]){re.escape(value)}(?![0-9])", str(text or "")):
        before = str(text)[max(0, match.start() - 2): match.start()]
        after = str(text)[match.end(): match.end() + 1]
        if after in "、." and (not before or before.strip() in {"", "。", "（", "(", "；", ";"}):
            return True
    return False


STRUCT_REL_OPS = (
    "大于等于", "小于等于", "不小于", "不大于", "大于", "小于",
    "≥", "≤", "＞", "＜", ">", "<",
)
_REL_OP_PATTERN = "|".join(sorted(map(re.escape, STRUCT_REL_OPS), key=len, reverse=True))
_REL_OP_RE = re.compile(
    "(?P<obj>[^，。；、（）()]{0,10}?)"
    + "(?P<op>" + _REL_OP_PATTERN + ")"
    + "(?P<val>[0-9零一二三四五六七八九十百千万亿点]{0,4})"
)
# 两个比较词互为“写反”：大于↔小于、大于等于↔小于等于、大于↔小于等于（漏了等号也算错）。
REL_OPPOSITES = {
    ("大于", "小于"), ("小于", "大于"),
    ("大于等于", "小于等于"), ("小于等于", "大于等于"),
    ("大于", "小于等于"), ("小于", "大于等于"),
    ("大于等于", "小于"), ("小于等于", "大于"),
    (">", "<"), ("<", ">"), ("≥", "≤"), ("≤", "≥"),
    ("不小于", "小于"), ("小于", "不小于"),
    ("不大于", "大于"), ("大于", "不大于"),
}
# 一边说正、一边说负这类极性词，讲的是同一件事时必须一致，对调就是写错。
POLAR_PAIRS = (
    ("正区间", "负区间"), ("正半轴", "负半轴"), ("递增", "递减"), ("上升", "下降"),
    ("正数", "负数"), ("增函数", "减函数"), ("极大值", "极小值"), ("正值", "负值"),
)
_POLAR_VALUE_RE = re.compile(r"[零一二三四五六七八九十百千万亿0-9]")
_VIRTUAL_TAIL = "也就在都的地而其该并为是把被将"


def _object_key(raw: str) -> str:
    """把“规则是输入”“左侧所有节点的值都”这类原始前缀削成对象名，用于两侧对齐。"""
    cleaned = str(raw or "").strip(STEM_TRIM)
    for _ in range(5):
        cleaned = cleaned.strip(STEM_TRIM)
        if cleaned and cleaned[-1] in _VIRTUAL_TAIL:
            cleaned = cleaned[:-1]
        else:
            break
    cleaned = re.sub(r"[的了地得]", "", cleaned)
    return cleaned[-4:]


def _same_object(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    return len(shorter) >= 2 and longer.endswith(shorter)


def _relation_triples(text: str) -> list[tuple[str, str, str]]:
    triples: list[tuple[str, str, str]] = []
    for match in _REL_OP_RE.finditer(str(text or "")):
        triples.append((_object_key(match.group("obj")), match.group("op"), match.group("val")))
    return triples


def _polar_value(text: str, word: str) -> str:
    """极性词后最近的一个取值（一/零/0/1…），用来判断两侧的极性-取值配对是否被交换。"""
    position = str(text or "").find(word)
    if position < 0:
        return ""
    window = str(text)[position + len(word): position + len(word) + 14]
    match = _POLAR_VALUE_RE.search(window)
    return match.group(0) if match else ""


def _clause_units(text: str) -> list[str]:
    """按句号/分号切出小句，用于“同一主体挂相反属性”的定位。"""
    return [piece.strip() for piece in re.split(r"。|；|;", str(text or "")) if piece.strip()]


def _shared_terms(left: str, right: str, min_len: int = 2) -> set[str]:
    return {term for term in content_terms(left) & content_terms(right) if len(term) >= min_len}


# 同一主体在两侧挂了互为相反的属性：栈“先进先出” ↔ 课件“后进先出”、
# “沿梯度正方向” ↔ “沿梯度反方向”、“两把不同的密钥” ↔ “同一个密钥”、“面向连接” ↔ “不建立连接”。
# 这些都是“改了就是错”的对立词，与学科无关。
BIND_PAIRS = (
    ("先进先出", "后进先出"),
    ("正方向", "反方向"),
    ("正向", "反向"),
    ("顺时针", "逆时针"),
    ("队头", "队尾"),
    ("栈顶", "栈底"),
    ("不同", "同一个"),
    ("不同", "相同"),
    ("面向连接", "不建立连接"),
    ("可靠", "不可靠"),
    ("递增", "递减"),
    ("升序", "降序"),
)
BIND_WORDS = {word for pair in BIND_PAIRS for word in pair}


def locate_attribute_flip(note: str, textbook: str) -> tuple[list[str], list[str], str]:
    """定位“同一个主体、两侧挂了相反属性”的真错（属性被对调，而不是措辞不同）。

    判据：同一组小句里各自出现一对互为相反的属性词，且两句共享至少两个内容词
    （说明讲的是同一件事、同一个对象），笔记那句里有 a 没有 b、课件那句里有 b 没有 a。
    """
    note_spans: list[str] = []
    ref_spans: list[str] = []
    hints: list[str] = []
    ref_units = _clause_units(textbook)
    best_note_pos: tuple[int, int] | None = None
    best_ref_pos: tuple[int, int] | None = None
    for note_unit in _clause_units(note):
        for ref_unit in ref_units:
            shared = len(_shared_terms(note_unit, ref_unit))
            if shared < 2:
                continue
            for left, right in BIND_PAIRS:
                if left not in note_unit or right not in ref_unit:
                    continue
                if right in note_unit or left in ref_unit:
                    continue
                if left not in note_spans:
                    note_spans.append(left)
                if right not in ref_spans:
                    ref_spans.append(right)
                hint = f"“{left}”和课件里的“{right}”正好相反"
                if hint not in hints:
                    hints.append(hint)
                # 同一个词在一句里可能出现多次（TCP 与 UDP 都写“面向连接”）：
                # 取“和课件那一句共享词最多”的那句，标真正说反的那一处。
                base = note.find(note_unit)
                note_pos = (base if base >= 0 else 0) + max(note_unit.find(left), 0)
                if best_note_pos is None or shared > best_note_pos[0]:
                    best_note_pos = (shared, note_pos)
                base = textbook.find(ref_unit)
                ref_pos = (base if base >= 0 else 0) + max(ref_unit.find(right), 0)
                if best_ref_pos is None or shared > best_ref_pos[0]:
                    best_ref_pos = (shared, ref_pos)
                break
    if note_spans and best_note_pos is not None:
        _SPAN_POSITIONS["note"].setdefault(note_spans[0], best_note_pos[1])
    if ref_spans and best_ref_pos is not None:
        _SPAN_POSITIONS["ref"].setdefault(ref_spans[0], best_ref_pos[1])
    return note_spans, ref_spans, "；".join(hints)


def locate_structural_flip(note: str, textbook: str) -> tuple[list[str], list[str], str]:
    """定位“条件/比较/正负被对调”这类真错，而不是靠哪个词在一侧出现。

    两种判据，命中哪个就标哪个：
    1. 同一对象在两侧挂了相反的比较词（输入“小于零” ↔ 输入“大于零”、
       “小于” ↔ “小于等于”漏等号）；
    2. 一组极性词（正区间/负区间）在两侧的取值正好互换
       （笔记：负区间→一、正区间→零；课件：正区间→一、负区间→零）。
    """
    note_spans: list[str] = []
    ref_spans: list[str] = []
    hints: list[str] = []
    if str(note or "").strip() == str(textbook or "").strip():
        return [], [], ""

    note_triples = _relation_triples(note)
    ref_triples = _relation_triples(textbook)
    for note_obj, note_op, note_val in note_triples:
        for ref_obj, ref_op, ref_val in ref_triples:
            if (note_op, ref_op) not in REL_OPPOSITES:
                continue
            if not _same_object(note_obj, ref_obj):
                continue
            note_piece = f"{note_op}{note_val}"
            ref_piece = f"{ref_op}{ref_val}"
            if note_piece in note and ref_piece in textbook:
                if note_piece not in note_spans:
                    note_spans.append(note_piece)
                if ref_piece not in ref_spans:
                    ref_spans.append(ref_piece)
                if "条件和比较方向被写反" not in hints:
                    hints.append("条件和比较方向被写反")

    for pos_word, neg_word in POLAR_PAIRS:
        if pos_word not in note or neg_word not in note:
            continue
        if pos_word not in textbook or neg_word not in textbook:
            continue
        note_pos, note_neg = _polar_value(note, pos_word), _polar_value(note, neg_word)
        ref_pos, ref_neg = _polar_value(textbook, pos_word), _polar_value(textbook, neg_word)
        if not (note_pos and note_neg and ref_pos and ref_neg):
            continue
        if note_pos == note_neg or ref_pos == ref_neg:
            continue
        # 笔记把两个极性项的取值交换了，课件那边正好相反。
        if note_pos == ref_neg and note_neg == ref_pos:
            for word in (neg_word, pos_word):
                if word not in note_spans:
                    note_spans.append(word)
            for word in (pos_word, neg_word):
                if word not in ref_spans:
                    ref_spans.append(word)
            if "正负区间对应的取值正好相反" not in hints:
                hints.append("正负区间对应的取值正好相反")

    if not note_spans and not ref_spans:
        return [], [], ""
    return note_spans, ref_spans, "；".join(hints)


def _trim_piece(piece: str) -> str:
    """去掉片段首尾的虚词（“的执行者而”→“执行者”），避免标红带一堆助词。"""
    edge = set("的了地得而和与及并是在就都也其之等这那个一于为")
    text = (piece or "").strip(STEM_TRIM)
    while text and text[0] in edge:
        text = text[1:]
    while text and text[-1] in edge:
        text = text[:-1]
    return text


def _word_bounds(text: str) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    pos = 0
    for token in jieba.cut(text or ""):
        bounds.append((pos, pos + len(token)))
        pos += len(token)
    return bounds


def _word_expand(text: str, start: int, end: int, extra: int = 0) -> tuple[int, int]:
    """把字符区间扩到“包含它的完整词”的首尾，并可按词再多扩 extra 个词。

    避免把词切成“压差很大 / 电压差很大”“现在 / 现在分词”这种半截。
    """
    if not text:
        return start, end
    bounds = _word_bounds(text)
    if not bounds:
        return start, end
    left, right = max(0, start), min(len(text), end)
    for bs, be in bounds:
        if bs < end and be > start:
            left = min(left, bs)
            right = max(right, be)
    if extra:
        index: dict[int, int] = {}
        for k, (bs, be) in enumerate(bounds):
            for pos in range(bs, be):
                index[pos] = k
        li = index.get(left, index.get(max(min(left, len(text) - 1), 0), 0))
        ri = index.get(max(right - 1, 0), li)
        li = max(0, li - extra)
        ri = min(len(bounds) - 1, ri + extra)
        left, right = bounds[li][0], bounds[ri][1]
    return max(0, left), min(len(text), right)


_NUMBER_LIKE = re.compile(r"^[\d\s\.\-—%]+$")
_ORDINAL_HEAD = re.compile(r"^\d+\s*[\.、．]\s*")


_PIECE_EDGE_PUNCT = "，。、；：,.;:（）()《》\"'“”‘’ \t"
_ADVERB_PREFIX = ("适度", "较为", "比较", "非常", "更加", "大概", "大约", "基本", "稍稍")


def _clean_piece(piece: str) -> str:
    """去掉片段首尾标点和“适度/较为”这类副词前缀，留干净的词。"""
    text = str(piece or "").strip(_PIECE_EDGE_PUNCT)
    # 片段里跨了逗号/句号时，只取前半截（那是差异所在的那个词），别把下一句也带进来。
    for mark in "，。；：,.;:":
        if mark in text:
            text = text.split(mark, 1)[0]
    text = _trim_piece(text)
    for prefix in _ADVERB_PREFIX:
        if text.startswith(prefix) and len(text) > len(prefix) + 1:
            text = text[len(prefix):]
            break
    text = _trim_piece(text)
    return text.strip(_PIECE_EDGE_PUNCT)


def _bad_piece(piece: str, max_chars: int = 8) -> bool:
    """编号、纯数字、纯虚词这种片段不当作“要标的那个词”。"""
    piece = (piece or "").strip()
    if not piece or len(piece) > max_chars:
        return True
    if _NUMBER_LIKE.fullmatch(piece) or _ORDINAL_HEAD.match(piece):
        return True
    return not content_terms(piece)


def _piece_ladder(
    text: str, start: int, end: int, max_extra: int = 2, max_chars: int = 8
) -> list[tuple[int, int, str, int]]:
    """从“覆盖差异位置的那个词”起步，逐步向左右各扩 0~max_extra 个词，
    给出所有可用片段候选（含左右扩词数不同、用来对齐两侧词组的组合）。
    第 4 个元素是左右扩词总数，越小越贴近“就这个词”。"""
    bounds = _word_bounds(text)
    if not bounds:
        return []
    first = last = None
    for index, (left, right) in enumerate(bounds):
        if left < end and right > start:
            if first is None:
                first = index
            last = index
    if first is None:
        return []
    out: list[tuple[int, int, str, int]] = []
    for left_extra in range(max_extra + 1):
        for right_extra in range(max_extra + 1):
            a = max(0, first - left_extra)
            b = min(len(bounds) - 1, last + right_extra)
            left, right = bounds[a][0], bounds[b][1]
            if right - left > max_chars:
                continue
            piece = _clean_piece(text[left:right])
            if _bad_piece(piece, max_chars):
                continue
            out.append((left, right, piece, left_extra + right_extra))
    return out


_NEGATION_WORDS = ("不", "没", "无", "非", "未", "否")


def _has_opposite_evidence(ref_piece: str, note_piece: str) -> bool:
    """两块文字是不是“真说反了”，而不是换了同义的说法。

    只有否定词一头有一头没有、对立词表两端各占一个、方向词对分属两侧、数字对不上，
    这四种情况才算对立；“流程↔计算”“好处是让↔这样做的效果”这种同义措辞一律不算。
    """
    ref = str(ref_piece or "")
    note = str(note_piece or "")
    if not ref or not note:
        return False
    neg_ref = any(word in ref for word in _NEGATION_WORDS)
    neg_note = any(word in note for word in _NEGATION_WORDS)
    if neg_ref != neg_note and len(_shared_terms(ref, note)) >= 2:
        # “无法”↔“能逐轮”这种一头有否定、说的却不是同一件事的，不算说反了。
        return True
    for left, right in BIND_PAIRS:
        if (left in ref and right in note) or (right in ref and left in note):
            return True
    for left, right in DIRECTION_PAIRS:
        if (left in ref and right in note) or (right in ref and left in note):
            return True
    for pos_word, neg_word in POLAR_PAIRS:
        if (pos_word in ref and neg_word in note) or (neg_word in ref and pos_word in note):
            return True
    ref_dir = {word for word in DIRECTION_WORDS if word in ref}
    note_dir = {word for word in DIRECTION_WORDS if word in note}
    if ref_dir and note_dir and not (ref_dir & note_dir):
        return True
    numbers_ref = set(_numbers_in(ref))
    numbers_note = set(_numbers_in(note))
    if numbers_ref and numbers_note and numbers_ref != numbers_note:
        return True
    return False


def locate_opposed_terms(
    textbook: str, note: str, max_pairs: int = 3, max_chars: int = 6
) -> tuple[list[str], list[str], str]:
    """找“同一处只差一个词、两边说法相反”的对立词对，红绿一一对应。

    只认 replace 块（两侧都有字），单侧插入的“者/12. ”不算；每处片段按完整词取，
    长度差不超过 1 个字，纯虚词差异跳过。这样“视网膜前方↔视网膜后方”“凹透镜↔凸透镜”
    “推后↔提前”各成一处，而不是把整段话铺红。
    """
    tb, nt = str(textbook or ""), str(note or "")
    if not tb or not nt:
        return [], [], ""
    matcher = difflib.SequenceMatcher(None, tb, nt, autojunk=False)
    candidates: list[tuple[tuple[float, int, int], str, str, int, int]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace":
            continue
        ref_options = _piece_ladder(tb, i1, i2, 2, max_chars)
        note_options = _piece_ladder(nt, j1, j2, 2, max_chars)
        if not ref_options or not note_options:
            continue
        best: tuple[tuple[int, int, int], str, str, int, int] | None = None
        for rl, _rr, ref_piece, ref_extra in ref_options:
            for nl, _nr, note_piece, note_extra in note_options:
                if ref_piece == note_piece:
                    continue
                if abs(len(ref_piece) - len(note_piece)) > 1:
                    continue
                if sorted(content_terms(ref_piece)) == sorted(content_terms(note_piece)):
                    continue
                # 同义措辞不算对立：流程↔计算、好处是让↔这样做的效果、因为↔由于。
                if not _has_opposite_evidence(ref_piece, note_piece):
                    continue
                # 先要“就这个词、别带前后缀”，再要两侧等长，最后才比信息量。
                key = (
                    -(ref_extra + note_extra),
                    -abs(len(ref_piece) - len(note_piece)),
                    len(content_terms(ref_piece)) + len(content_terms(note_piece)),
                )
                if best is None or key > best[0]:
                    best = (key, ref_piece, note_piece, rl, nl)
        if best is not None:
            candidates.append(best)

    # 按差异在句子里出现的先后取前几处，读起来就是“第 1 处错、第 2 处错”，
    # 不按片段长度重排（那样会把句子后半段的次要差异提到前面）。
    note_spans: list[str] = []
    ref_spans: list[str] = []
    for _key, ref_piece, note_piece, ref_left, note_left in candidates:
        if len(ref_spans) >= max_pairs:
            break
        if any(ref_piece in other or other in ref_piece for other in ref_spans):
            continue
        if any(note_piece in other or other in note_piece for other in note_spans):
            continue
        ref_spans.append(ref_piece)
        note_spans.append(note_piece)
        _SPAN_POSITIONS["ref"].setdefault(ref_piece, ref_left)
        _SPAN_POSITIONS["note"].setdefault(note_piece, note_left)
    if not ref_spans:
        return [], [], ""
    return note_spans, ref_spans, "每一处红字在课件里都有对应的绿字，说法正好相反"


def _stance_spans(
    textbook: str, note: str, max_spans: int = 3, extra: int = 2, max_chars: int = 12
) -> tuple[list[str], list[str], str]:
    """把每一处差异按完整词取出来（左右各多带几个词），最多 max_spans 处；
    相邻或重叠的几处合并成一段，纯虚词块不取。每处不超过 max_chars 字，避免整句泛红。"""
    rows: list[tuple[int, int, int]] = []
    tb_text, nt_text = textbook or "", note or ""
    matcher = difflib.SequenceMatcher(None, tb_text, nt_text, autojunk=False)
    ops = [o for o in matcher.get_opcodes() if o[0] != "equal"]
    # 整段改写（差异块又碎又多）不适合逐词标红：标出来只会满屏，宁可只给“整体改写”的结论。
    changed = sum((i2 - i1) + (j2 - j1) for _tag, i1, i2, j1, j2 in ops)
    total = max(len(tb_text), len(nt_text), 1)
    if len(ops) > 8 or changed / total > 0.75:
        return [], [], ""
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        for side, text, start, end, other in (
            (0, tb_text, i1, i2, nt_text),
            (1, nt_text, j1, j2, tb_text),
        ):
            left, right = _word_expand(text, start, end, extra)
            piece = _trim_piece(text[left:right])
            if not piece or len(content_terms(piece)) == 0:
                continue
            # 这一块里的实词在对侧整句里都有，说明只是换了说法（流程↔计算、因为↔由于），
            # 不是“说反了”，标出来会指到措辞差异上。
            terms = content_terms(piece)
            if terms and all(term in other for term in terms):
                continue
            if len(piece) > max_chars:
                # 带上下文太长就退回“只扩到完整词”，仍太长就不标这一块。
                left, right = _word_expand(text, start, end, 0)
                piece = _trim_piece(text[left:right])
                if not piece or len(piece) > max_chars:
                    continue
            score = len(content_terms(piece)) * 3 + len(piece)
            rows.append((side, left, right, score))

    def _merge(
        side_rows: list[tuple[int, int, int]], text: str, positions: dict[str, int]
    ) -> list[str]:
        spans: list[str] = []
        ordered = sorted((left, right, score) for _s, left, right, score in side_rows)
        cursor_end = -1
        current: tuple[int, int] | None = None
        groups: list[tuple[int, int, int]] = []
        for left, right, score in ordered:
            if current is None:
                current = (left, right)
                continue
            if left <= cursor_end + 1 and right - current[0] <= max_chars:
                current = (current[0], max(current[1], right))
            else:
                groups.append((current[0], current[1], score))
                current = (left, right)
            cursor_end = max(cursor_end, right)
        if current is not None:
            groups.append((current[0], current[1], 0))
        groups.sort(key=lambda row: row[2], reverse=True)
        for left, right, _score in groups[:max_spans]:
            piece = text[left:right].strip(STEM_TRIM)
            if not piece or len(content_terms(piece)) == 0:
                continue
            if any(piece in other or other in piece for other in spans):
                continue
            spans.append(piece)
            positions.setdefault(piece, left)
        return spans

    picked_ref = _merge([row for row in rows if row[0] == 0], tb_text, _SPAN_POSITIONS["ref"])
    picked_note = _merge([row for row in rows if row[0] == 1], nt_text, _SPAN_POSITIONS["note"])
    hint = "这几处差异就出现在标出来的词上" if (picked_note or picked_ref) else ""
    return picked_note, picked_ref, hint


def semantic_problem_spans(
    item: dict, textbook: str, note: str
) -> tuple[list[str], list[str], str]:
    """只挑出“这句话里到底哪一处不对”的片段，用于局部标红。

    定位优先级：
    1. 条件/比较/正负对调（同一对象挂相反比较词、极性词取值互换）；
    2. 数字：只有一侧有的数字；两侧数字一样但顺序被写反（HTTP 80 / HTTPS 443）；
    3. 方向/程度/否定词：越大/越低/上升/下降/翻倍/没有 这类只在一边出现的词；
    4. 以上都定位不到时，才退回字面差异短块与规则证据。
    两侧都有的词（比如共同的“25 摄氏度”）一律不标；纯措辞差异也不标。
    """
    types = {
        str(part).strip()
        for part in re.split(r"[、,，]", str(item.get("diff_type") or ""))
    }
    if types and types <= WORDING_ONLY_TYPES:
        return [], [], ""

    textbook = str(textbook or "")
    note = str(note or "")
    reset_span_positions()
    note_cand: list[tuple[str, int]] = []
    ref_cand: list[tuple[str, int]] = []
    hint = ""

    num_ref = _numbers_in(textbook)
    num_note = _numbers_in(note)
    shared_numbers = set(num_ref) & set(num_note)
    only_note_numbers = [
        n for n in num_note
        if n not in shared_numbers and not _is_ordinal_number(note, n)
    ]
    only_ref_numbers = [
        n for n in num_ref
        if n not in shared_numbers and not _is_ordinal_number(textbook, n)
    ]
    if only_note_numbers or only_ref_numbers:
        note_cand += [(n, 100 + len(n)) for n in only_note_numbers]
        ref_cand += [(n, 100 + len(n)) for n in only_ref_numbers]
    elif num_ref and num_note:
        # 只有“同样的数字、顺序被写反”才标：HTTP 默认 80 与 HTTPS 默认 443 对调。
        # 重复次数不同（课件把 L1 提了两遍、笔记只提一遍）不是顺序问题，不标也不提示。
        uniq_ref = list(dict.fromkeys(num_ref))
        uniq_note = list(dict.fromkeys(num_note))
        if set(uniq_ref) == set(uniq_note) and uniq_ref != uniq_note:
            note_cand += [(n, 100 + len(n)) for n in num_note]
            ref_cand += [(n, 100 + len(n)) for n in num_ref]
            hint = "这几个数字和课件里的顺序正好相反"

    flip_note, flip_ref, flip_hint = locate_structural_flip(note, textbook)
    if flip_note or flip_ref:
        return _pick_top(flip_note, 4), _pick_top(flip_ref, 4), flip_hint

    # 判定层用“两个术语互换位置”定的错：这里直接把互换的那两个词标出来，
    # 比再去猜字面差异更准（借贷写反、叶子节点与内部节点互换、交界与内部互换）。
    if "位置互换" in str(item.get("diff_type") or ""):
        swap_pairs = swapped_blocks(textbook, note, 12)
        swap_note: list[str] = []
        swap_ref: list[str] = []
        for ref_word, note_word in swap_pairs[:2]:
            for word, bucket, text_, other_word in (
                (ref_word, swap_ref, textbook, note_word),
                (note_word, swap_note, note, ref_word),
            ):
                if not word:
                    continue
                at = -1
                cursor = 0
                while True:
                    at = text_.find(word, cursor)
                    if at < 0:
                        break
                    # “借贷记账法”里的“借”和“贷”是同一个词内部，不是被换位的那一处。
                    around = text_[max(0, at - 2):at] + text_[at + len(word):at + len(word) + 2]
                    if other_word and other_word in around:
                        cursor = at + 1
                        continue
                    break
                if at < 0:
                    continue
                left, right = _word_expand(text_, at, at + len(word), 1)
                piece = _trim_piece(text_[left:right])
                if piece:
                    bucket.append(piece)
        if swap_note or swap_ref:
            return _pick_top(swap_note, 3), _pick_top(swap_ref, 3), "这两个说法各自换到了对方的位置"

    bind_note, bind_ref, bind_hint = locate_attribute_flip(note, textbook)
    if bind_note or bind_ref:
        return _pick_top(bind_note, 4), _pick_top(bind_ref, 4), bind_hint

    # 判定层是“把差异那一小段单独送去语义判别”抓到的错：就把这几小段标出来。
    # 片段按完整词切开，最多标 3 处，避免整句泛红。
    if "差异处判为矛盾" in str(item.get("diff_type") or ""):
        stance_note, stance_ref, stance_hint = _stance_spans(textbook, note)
        # 字面块给的结果一旦“把差异区整段铺出来”（片段里夹着逗号/句号，或只剩单个字，
        # 比如“在视网膜前方，需要”“或”），就不算定位到词，改用“只差一个词的对立词对”
        # 标（凹透镜↔凸透镜、前方↔后方）。
        wide = any(
            len(piece) == 1 or any(mark in piece for mark in "，。；：,.;:")
            for piece in (list(stance_note) + list(stance_ref))
        )
        if (stance_note or stance_ref) and not wide:
            return stance_note, stance_ref, stance_hint
        opposed_note, opposed_ref, opposed_hint = locate_opposed_terms(textbook, note)
        if opposed_note or opposed_ref:
            return opposed_note, opposed_ref, opposed_hint
        if stance_note or stance_ref:
            return stance_note, stance_ref, stance_hint

    dir_ref = [w for w in DIRECTION_WORDS if w in textbook]
    dir_note = [w for w in DIRECTION_WORDS if w in note]
    note_cand += [(w, 60 + len(w)) for w in dir_note if w not in dir_ref]
    ref_cand += [(w, 60 + len(w)) for w in dir_ref if w not in dir_note]

    if not note_cand and not ref_cand:
        matcher = difflib.SequenceMatcher(None, textbook, note, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            for piece, bucket, other in (
                (textbook[i1:i2], ref_cand, note),
                (note[j1:j2], note_cand, textbook),
            ):
                piece = piece.strip(STEM_TRIM)
                if not _is_problem_piece(piece, max_len=6):
                    continue
                if piece and piece in other:
                    continue
                bucket.append((piece, len(content_terms(piece)) * 3 + len(piece)))

        for row in _rule_detail_list(item):
            for key, bucket, other in (
                ("textbook_evidence", ref_cand, note),
                ("note_evidence", note_cand, textbook),
            ):
                value = str(row.get(key) or "")
                for piece in re.split(r"[、，,；;]", value):
                    piece = piece.strip(STEM_TRIM)
                    if not _is_problem_piece(piece):
                        continue
                    if piece and piece in other:
                        continue
                    bucket.append((piece, len(content_terms(piece)) * 3 + len(piece)))

    def _pick(values: list[tuple[str, int]]) -> list[str]:
        picked: list[str] = []
        for piece, _score in sorted(values, key=lambda row: row[1], reverse=True):
            if piece in picked:
                continue
            # 短片段已经被更长的片段包含时（“不能”之于“不能为空”）不再重复标。
            if any(piece != other and piece in other for other, _ in values):
                continue
            picked.append(piece)
            if len(picked) >= 2:
                break
        return picked

    # 字面块也给不出可用片段时（“模型检出，规则未定位”这类常只剩单字差异
    # “凸/凹”），最后用“只差一个词的对立词对”兜底，比标单个字更像人话。
    if (
        not note_cand
        and not ref_cand
        and "规则未定位" in str(item.get("diff_type") or "")
    ):
        opposed_note, opposed_ref, opposed_hint = locate_opposed_terms(textbook, note)
        if opposed_note or opposed_ref:
            return opposed_note, opposed_ref, opposed_hint

    picked_note, picked_ref = _pick(note_cand), _pick(ref_cand)
    # 只有一侧挑到片段时红绿就对不上（笔记标不出来、课件却标绿），宁可只说“没定位到具体词”。
    if not picked_note or not picked_ref:
        return [], [], ""
    return picked_note, picked_ref, hint


def _pick_top(pieces: list[str], limit: int = 4) -> list[str]:
    """按给定顺序取前几个片段；被更长片段包含的短片段不再重复标。"""
    picked: list[str] = []
    for piece in pieces:
        if not piece or piece in picked:
            continue
        if any(piece != other and piece in other for other in pieces):
            continue
        picked.append(piece)
        if len(picked) >= limit:
            break
    return picked


def mark_spans_html(
    text: str, spans: list[str], css: str, positions: dict[str, int] | None = None
) -> str:
    """只给命中的片段加底色，其余文字保持原样。

    同一个词在句子里出现多次时（笔记里 TCP 与 UDP 都写了“面向连接”），按定位时记下的
    字符位置标真正出问题的那一处，而不是全文第一处。
    """
    text = str(text or "")
    spans = [span for span in spans if span]
    if not spans:
        return esc(text)
    positions = positions or {}
    picks: list[tuple[int, int]] = []
    for span in sorted(set(spans), key=len, reverse=True):
        starts = [m.start() for m in re.finditer(re.escape(span), text)]
        if not starts:
            continue
        want = positions.get(span)
        if want is None:
            start = starts[0]
        else:
            start = min(starts, key=lambda item: (abs(item - want), -item))
        picks.append((start, start + len(span)))
    if not picks:
        return esc(text)
    picks.sort()
    merged: list[tuple[int, int]] = []
    for start, end in picks:
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    parts: list[str] = []
    last = 0
    for start, end in merged:
        parts.append(esc(text[last:start]))
        parts.append(f'<span class="{css}">{esc(text[start:end])}</span>')
        last = end
    parts.append(esc(text[last:]))
    return "".join(parts)


@st.cache_data(show_spinner=False, max_entries=4096)
def semantic_similarity(textbook: str, note: str) -> float:
    """两句的词向量句向量余弦（IDF 加权），用于卡片上给“整体像不像”一个数。"""
    try:
        result = align_words(textbook, note)
        return float(result.get("similarity") or 0.0)
    except Exception:
        return 0.0


@st.cache_data(show_spinner=False, max_entries=1024)
def rejudge_with_new_pipeline(textbook: str, note: str) -> tuple[int, str, float]:
    """旧口径记录（没有 basis、method 还写着 BiLSTM）按现在的新判定重算一遍。

    整段直接判会让模型处理没见过的长度、概率乱跳，所以这里也走“小句配对逐句判 + 聚合”，
    跟批量校验用的是同一条链；只用于展示层，不改数据库。
    """
    try:
        service = get_semantic_service()
        pairs = align_clauses(str(textbook or ""), str(note or ""))
        if not pairs:
            result = apply_semantic_same(
                service.predict(textbook, note, method="通用模型"), textbook, note
            )
            return int(result["label"]), str(result["diff_type"]), float(result["confidence"])
        if nli_transformer.available():
            nli_list = nli_transformer.judge_batch(pairs)
        else:
            nli_list = [None] * len(pairs)
        conflicts = []
        for (ref_clause, note_clause), nli in zip(pairs, nli_list):
            outcome = _judge_pair(service, ref_clause, note_clause, nli)
            if outcome["verdict"] == VERDICT_INCONSISTENT:
                conflicts.append(outcome)
        if not conflicts:
            return 0, "语义相同", 0.9
        return 1, str(conflicts[0]["diff_type"] or "语义不同"), float(conflicts[0]["confidence"])
    except Exception:
        return -1, "", 0.0


def _span_type_label(note_spans: list[str], ref_spans: list[str], diff_type: str) -> str:
    """按实际定位到的片段给一句人话结论，别再用“否定词变化”去说数字写反。"""
    spans = [span for span in (note_spans + ref_spans) if span]
    if not spans:
        return diff_type
    # 只有“笔记侧确实写出了数字”才算数字写错；课件侧的 5、8 多半是条目序号。
    if any(re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?", span) for span in note_spans):
        return "数字写错"
    polar_words = {word for pair in POLAR_PAIRS for word in pair}
    if any(span in polar_words or span in BIND_WORDS for span in spans):
        return "属性和方向被写反"
    if any(
        re.fullmatch(r"(?:大于等于|小于等于|不小于|不大于|大于|小于)(?:[0-9零一二三四五六七八九十百千万亿点]{0,4})", span)
        or span in polar_words
        for span in spans
    ):
        return "条件和比较方向写反"
    if any(
        any(span == word or word in span for word in DIRECTION_WORDS) for span in spans
    ):
        return "方向或程度写反"
    if any(any(hint in span for hint in KEYWORD_HINTS) for span in spans):
        return "关键字写错"
    return diff_type


def diff_panel_html(item: dict) -> str:
    """语义级对照卡片：先给“意思是否相同”的结论，判不同时才标出差异处。

    - 判“语义不同”的：笔记侧差异片段标红、教材侧标准表述标绿（标红是定位用，不是逐字比对结论）；
    - 判“语义相同 / 课件未涉及”的：两栏只放原文，不标红，避免“一样的东西满屏红”。
    """
    textbook = str(item.get("textbook") or "")
    note = str(item.get("note") or "")
    label = int(item.get("label") or 0)
    diff_type = str(item.get("diff_type") or "")
    similarity = semantic_similarity(textbook, note)
    try:
        confidence = float(item.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    note_spans: list[str] = []
    ref_spans: list[str] = []
    wording_only = False
    stale_rejudged = False
    method_text = str(item.get("method") or "")
    status_text = str(item.get("status") or "")
    if not str(item.get("basis") or ""):
        # 判定链升级后，旧的“待确认”记录也跟着重判一次，避免还按老结论标红。
        new_label, new_diff, new_conf = rejudge_with_new_pipeline(textbook, note)
        if new_label >= 0:
            label, diff_type, confidence = new_label, new_diff, new_conf
            stale_rejudged = True
    if label == 1:
        note_spans, ref_spans, span_hint = semantic_problem_spans(item, textbook, note)
        diff_kinds = {
            part.strip() for part in re.split(r"[、,，]", diff_type) if part.strip()
        }
        wording_only = (
            not note_spans
            and not ref_spans
            and bool(diff_kinds)
            and diff_kinds <= WORDING_ONLY_TYPES
        )
        rewritten_only = (
            not note_spans and not ref_spans and not wording_only and similarity >= 0.95
            and "冲突处在" not in str(item.get("basis") or "")
        )
        tag_text = f"语义不同{' · ' + diff_type if diff_type else ''}"
        if wording_only:
            tag_text = "语义不同 · 仅措辞差异（可忽略）"
        elif rewritten_only:
            tag_text = "语义不同 · 整体改写（可忽略）"
        elif note_spans or ref_spans:
            span_type = _span_type_label(note_spans, ref_spans, diff_type)
            if span_type != diff_type:
                tag_text = f"语义不同 · {span_type}"
        tag_html = f'<span class="tag tag-red">{esc(tag_text)}</span>'
        note_html = mark_spans_html(note, note_spans, "diff-wrong", _SPAN_POSITIONS["note"])
        reference_html = mark_spans_html(
            textbook, ref_spans, "diff-correct", _SPAN_POSITIONS["ref"]
        )
        if note_spans:
            note_label = "个人笔记 · 问题处标红"
        else:
            note_label = "个人笔记"
        if ref_spans:
            reference_label = "教材原文 · 问题处标绿"
        else:
            reference_label = "教材原文"
        if wording_only or rewritten_only:
            note_label, reference_label = "个人笔记", "教材原文"
    else:
        if "未涉及" in diff_type:
            tag_html = '<span class="tag tag-amber">课件未涉及 · 属笔记补充内容</span>'
        else:
            tag_html = '<span class="tag tag-green">语义相同</span>'
        note_html = esc(note)
        reference_html = esc(textbook)
        note_label, reference_label = "个人笔记", "教材原文"
    suggestion = str(item.get("aligned_textbook") or item.get("textbook") or "")
    suggest_html = (
        f'<div class="diff-suggest"><b>教材对应表述：</b>{esc(suggestion)}</div>'
        if label == 1
        else ""
    )
    basis = str(item.get("basis") or item.get("结论来源") or "")
    if stale_rejudged:
        # 结论已经按新判定重算过，旧记录里那句“冲突处在…”不再适用于当前结论。
        basis = "逐句比对后意思一致" if label == 0 else ""
    nli_label = str(item.get("nli_label") or "")
    meta = f"词向量相似度 {similarity:.2f}　·　综合置信度 {confidence:.1%}"
    if nli_label:
        meta += f"　·　公开模型 {nli_label}"
    if basis:
        meta += f"　·　依据：{basis}"
    method_text = str(item.get("method") or "")
    if stale_rejudged:
        meta += "　·　旧记录，已按新判定重算"
    elif label == 0 and "BiLSTM" in method_text:
        meta += "　·　旧口径记录，重新批量检查会按新判定重算"
    problem_html = ""
    if label == 1 and (note_spans or ref_spans):
        mark_left = "、".join(esc(span) for span in note_spans)
        mark_right = "、".join(esc(span) for span in ref_spans)
        if mark_left and mark_right:
            text_line = f"问题位置　笔记：{mark_left}　课件：{mark_right}"
        elif mark_left:
            text_line = f"问题位置　笔记：{mark_left}"
        else:
            text_line = f"问题位置　课件：{mark_right}"
        if span_hint:
            text_line += f"（{span_hint}）"
        problem_html = f'<div class="small-muted">{text_line}</div>'
    elif label == 1:
        if wording_only:
            problem_html = (
                '<div class="small-muted">只是个别无关紧要的词不一样，'
                "不涉及知识点，可以忽略。</div>"
            )
        elif rewritten_only:
            problem_html = (
                '<div class="small-muted">这段内容和课件基本一致，只是换了说法、'
                "没有知识点写错，可以忽略。</div>"
            )
        else:
            problem_html = (
                '<div class="small-muted">这一条被判为意思不同，但没定位到具体是哪个词；'
                "请对照下面的教材对应表述核对这一处。</div>"
            )
    return (
        '<div class="diff-card">'
        f"{tag_html}"
        f'<div class="small-muted">{meta}</div>'
        f"{problem_html}"
        '<div class="diff-compare-grid">'
        f'<div class="diff-column"><div class="diff-column-label">{note_label}</div>{note_html}</div>'
        f'<div class="diff-column"><div class="diff-column-label">{reference_label}</div>{reference_html}</div>'
        "</div>"
        f"{suggest_html}"
        "</div>"
    )


def apply_semantic_same(result: dict, textbook: str, note: str) -> dict:
    """判定层补丁：把单条结论换成“语义是否相同”（现有模型 + 公开中文 NLI 融合）。

    只改判定结果（label / diff_type），不动任何界面元素。
    """
    try:
        nli = (
            nli_transformer.judge_batch([(textbook, note)])[0]
            if nli_transformer.available()
            else None
        )
    except Exception:
        nli = None
    verdict, basis = decide(
        bool(result.get("label")),
        nli,
        ngram_jaccard(textbook, note, 2),
        len(content_terms(textbook) & content_terms(note)),
        similarity=semantic_similarity(textbook, note),
    )
    result["label"] = 1 if verdict == VERDICT_INCONSISTENT else 0
    result["nli"] = nli or {}
    result["basis"] = basis
    if result["label"]:
        result["diff_type"] = result.get("diff_type") or "语义不同"
    elif verdict == VERDICT_NOT_COVERED:
        result["diff_type"] = "课件未涉及"
    else:
        result["diff_type"] = "语义相同"
    return result
