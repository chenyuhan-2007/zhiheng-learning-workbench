"""笔记切分与单元过滤（语义校验模块的笔记切分实现）。

用途：把笔记按“编号大点”整块切成语义单元，再交给语义比对；课件的相邻句合并
窗口由 semantic.textbook_windows 提供。这里只做文本结构判断，不含任何模型。
"""

from __future__ import annotations

import re

from . import note_quality
from .semantic import content_terms

HEADER_HINTS = (
    "日期：", "课程：", "课题：", "姓名：", "学号：", "班级：", "康奈尔笔记",
    "线索栏", "笔记栏", "总结栏",
)
CIRCLED = "\u2460\u2461\u2462\u2463\u2464\u2465\u2466\u2467\u2468\u2469\u246a\u246b\u246c\u246d\u246e\u246f\u2470\u2471\u2472\u2473\u2776\u2777\u2778\u2779\u277a\u277b\u277c\u277d\u277e\u277f"
NUMBERING = re.compile(
    rf"^(?:[{CIRCLED}]+|[0-9０-９]{{1,2}}(?:[.．][0-9０-９]{{1,2}}){{0,2}}[.．、)）]|[(（][0-9０-９]{{1,2}}[)）])\s*"
)
CN_NUM_CHARS = "一二三四五六七八九十百"
CN_HEADING = re.compile(
    rf"^(?:第[{CN_NUM_CHARS}0-9]{{1,3}}[章节讲篇部]|[{CN_NUM_CHARS}]{{1,3}}[、．.）)]|[(（][{CN_NUM_CHARS}]{{1,3}}[)）])\s*"
)
HEADING_MAX_LEN = 24
POINT_MAX_CHARS = 240
LONG_UNIT_CHARS = 40
WINDOW_MIN_COVERAGE = 0.50
SENTENCE_TAILS = ("。", "！", "；", "…", "...", "」", "”")
FIELD_HINTS = (
    "样本（", "样本(", "表述）", "表述)", "标准表述", "字段", "列名", "原文依据",
    "改写样本", "正确与错误",
)
CONTINUATION_START = ("是", "指", "即", "由", "而", "并且", "以及", "包括", "例如", "也就是", "即指", "就是")

UNIT_BREAK_LABEL = re.compile(
    r"^(?:线索栏|笔记栏|总结栏|康奈尔笔记|日期|课程|科目|课题|姓名|学号|班级)"
)
UNIT_PARTS = re.compile(r"[^。！？；…]+[。！？；…]?")
UNIT_ENDS = ("。", "！", "？", "；", "…", "。", "...")
FUNCTION_WORDS = re.compile(
    r"(?:的|是|在|了|而|由|为|和|与|或|有|不|负责|包括|表示|通过|用于|属于|因为|所以|可以|需要)"
)


def strip_numbering(sentence: str) -> str:
    return NUMBERING.sub("", sentence.strip())


def is_header_line(sentence: str) -> bool:
    """页眉、页码、纯时间这类行不参与比对。"""
    text = sentence.strip()
    if not any(ch.isalpha() for ch in text):
        return True
    if any(hint in text for hint in HEADER_HINTS):
        return True
    compact = re.sub(r"[\s:：/／.\-]", "", text)
    if compact.isdigit() and len(compact) <= 8:
        return True
    return False


def visible_len(text: str) -> int:
    """只数有意义的字符，用于判断单元是否太短。"""
    return len(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text))


def looks_like_paste(unit: str) -> bool:
    """表格/图片文字被 OCR 拼成一串短词（“灵活传输方式明文传输加密传输”）。"""
    if re.search(r"[，。；：！？、]", unit):
        return False
    if visible_len(unit) < 12:
        return False
    return FUNCTION_WORDS.search(unit) is None


def pack_long_text(text: str, limit: int = POINT_MAX_CHARS) -> list[str]:
    """一个大点太长时按句打包，每包尽量不超过 limit（公开 NLI 只吃 256 token）。"""
    if visible_len(text) <= limit:
        return [text]
    pieces: list[str] = []
    buf = ""
    for part in UNIT_PARTS.findall(text):
        if buf and visible_len(buf + part) > limit:
            pieces.append(buf)
            buf = ""
        buf += part
    if buf:
        pieces.append(buf)
    return [piece for piece in pieces if visible_len(piece) >= 6]


def note_units(text: str) -> list[str]:
    """按语义单元切笔记：折行先拼回整段，再按句末标点切句。

    编号有两种用法：`1. 什么是 HTTP` 是小节标题，`2. HTTP 是无状态协议…`
    是编号正文；按“去掉编号后的长度 + 有没有句末标点”区分，编号正文保留。

    分点笔记（有两个以上编号正文）走“一个大点一条”：编号下面的续行、子要点、
    同一点里的多句话都并回该点，整点读完再和课件比；整点过长才按句打包。
    """
    blocks: list[str] = []
    points: list[str] = []
    buf: list[str] = []
    point_open = False

    def flush_block() -> None:
        nonlocal point_open
        if buf:
            blocks.append("".join(buf))
            buf.clear()
        point_open = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        stripped = strip_numbering(line)
        if is_header_line(line) or UNIT_BREAK_LABEL.match(stripped):
            flush_block()
            continue
        numbered = stripped != line
        cn = CN_HEADING.match(stripped)
        if cn:
            stripped = stripped[cn.end():]
            numbered = True
        if numbered:
            flush_block()
            if visible_len(stripped) <= HEADING_MAX_LEN and not stripped.rstrip().endswith(UNIT_ENDS):
                continue
            points.append(stripped)
            point_open = True
            continue
        if point_open:
            points[-1] = points[-1] + stripped
            continue
        buf.append(stripped)
    flush_block()

    if len(points) >= 2:
        units: list[str] = []
        for block in blocks:
            for part in UNIT_PARTS.findall(block):
                part = part.strip()
                if visible_len(part) >= 6:
                    units.append(part)
        for point in points:
            units.extend(pack_long_text(point))
        return units

    bodies = blocks + points
    units = []
    for block in bodies:
        for part in UNIT_PARTS.findall(block):
            part = part.strip()
            if visible_len(part) >= 6:
                units.append(part)
    return units


def unit_role(unit: str) -> str | None:
    """语义单元要不要进比对：只排页眉、残片、拼贴、纯提问和明显噪声。"""
    if is_header_line(unit):
        return "页眉页码"
    core = strip_numbering(unit)
    span = visible_len(core)
    if span < 6:
        return "过短"
    if span <= 30 and not core.rstrip().endswith(UNIT_ENDS):
        if any(hint in core for hint in FIELD_HINTS):
            return "字段行"
    if core.count("（") + core.count("(") != core.count("）") + core.count(")"):
        return "残片"
    if not core.rstrip().endswith(UNIT_ENDS) and span < 12:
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


def coverage(note: str, candidate: str) -> float:
    """笔记与候选段的内容词双向覆盖率，取小的那个：两边都覆盖到了才算同一段落。"""
    note_terms = content_terms(note)
    cand_terms = content_terms(candidate)
    if not note_terms or not cand_terms:
        return 0.0
    shared = len(note_terms & cand_terms)
    return min(shared / len(note_terms), shared / len(cand_terms))
