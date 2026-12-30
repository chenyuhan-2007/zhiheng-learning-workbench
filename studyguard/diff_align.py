"""差异段证据：把两句的“不同那一小段”切出来，判断这段替换是不是“对立/反转”。

为什么需要：整句比对时，一句 100 字的笔记只有 2 个字被换成反义词，
字符相似度和句向量余弦都在 0.98 以上，模型和公开语料模型都会被“共有的那一大段”稀释掉。
把差异段单独切出来，证据就只有那 2 个字，信号不再被稀释。

这里的词对是通用语言对立关系（方位、程度、位置、极性、正反、增减、开关、序、首尾），
不针对任何课程；它们只用于“造训练数据”和“判断差异段是否对立”，不是逐份样本的三板斧。
"""

from __future__ import annotations

import difflib
import re
from collections import Counter

# 通用对立词对：写反了就是错，换了说法就对不上。
OPPOSITE_PAIRS = [
    ("增加", "减少"), ("提高", "降低"), ("升高", "降低"), ("上升", "下降"),
    ("增大", "减小"), ("变多", "变少"), ("增多", "减少"), ("提升", "下降"),
    ("大于", "小于"), ("大于等于", "小于等于"), ("以上", "以下"), ("不超过", "不低于"),
    ("正方向", "反方向"), ("正相关", "负相关"), ("正向", "反向"),
    ("正数", "负数"), ("正区间", "负区间"), ("正值", "负值"), ("极大", "极小"),
    ("内部", "外部"), ("界面", "内核"), ("内侧", "外侧"),
    ("南", "北"), ("东", "西"), ("偏南", "偏北"), ("偏东", "偏西"), ("东南", "西北"),
    ("集中", "分散"), ("陡", "缓"), ("密", "疏"), ("大", "小"), ("高", "低"),
    ("多", "少"), ("长", "短"), ("快", "慢"), ("深", "浅"), ("强", "弱"), ("粗", "细"),
    ("有效", "无效"), ("有效", "没有效"), ("起作用", "不起作用"),
    ("允许", "禁止"), ("可以", "不能"), ("支持", "不支持"), ("包含", "不包含"),
    ("需要", "不需要"), ("必须", "不必"), ("有", "没有"), ("是", "不是"),
    ("启用", "禁用"), ("开启", "关闭"), ("同步", "异步"), ("串行", "并行"),
    ("静态", "动态"), ("绝对", "相对"), ("离散", "连续"), ("主动", "被动"),
    ("显式", "隐式"), ("全局", "局部"), ("最大", "最小"), ("最优", "最差"),
    ("升序", "降序"), ("递增", "递减"), ("先进先出", "后进先出"),
    ("队头", "队尾"), ("栈顶", "栈底"), ("首", "尾"), ("前", "后"),
    ("有序", "无序"), ("有界", "无界"), ("有限", "无限"),
    ("稳定", "不稳定"), ("收敛", "发散"), ("真", "假"),
    ("充分", "必要"), ("必要", "充分"), ("同一", "不同"), ("一个", "两个"),
    ("借方", "贷方"), ("借", "贷"), ("收入", "支出"), ("应收", "应付"),
]

# 单字也能当术语的对立字（借/贷、大/小、南/北…）；其余单字一律不算术语。
OPPOSITE_CHARS = {pair[0] for pair in OPPOSITE_PAIRS if len(pair[0]) == 1} | {
    pair[1] for pair in OPPOSITE_PAIRS if len(pair[1]) == 1
}

OP_CHARS = set("+-*/×÷±")
_OP_WORD_RE = re.compile(r"加|减|乘|除|正比|反比")
# 只比“运算/逻辑”结构，术语里的减号（如 L2-范数）由字符级差异兜住。
_VIRTUAL = "的地得了"


def char_diff_blocks(left: str, right: str) -> list[tuple[str, str]]:
    """字符级差异块：返回 [(课件侧片段, 笔记侧片段)]，每块都很短。"""
    a = re.sub(r"\s+", "", str(left or ""))
    b = re.sub(r"\s+", "", str(right or ""))
    blocks: list[tuple[str, str]] = []
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        blocks.append((a[i1:i2], b[j1:j2]))
    return blocks


def opposite_blocks(left: str, right: str) -> list[tuple[str, str, str, str]]:
    """差异段里出现“一侧这个词、另一侧它的反义”的块。

    返回 [(课件片段, 笔记片段, 课件侧词, 笔记侧词)]。
    """
    hits: list[tuple[str, str, str, str]] = []
    for ref_piece, note_piece in char_diff_blocks(left, right):
        if not ref_piece and not note_piece:
            continue
        for first, second in OPPOSITE_PAIRS:
            ref_first = first in ref_piece
            ref_second = second in ref_piece
            note_first = first in note_piece
            note_second = second in note_piece
            if ref_first and note_second and not ref_second and not note_first:
                hits.append((ref_piece, note_piece, first, second))
            elif ref_second and note_first and not ref_first and not note_second:
                hits.append((ref_piece, note_piece, second, first))
    return hits


def operator_diff(left: str, right: str) -> bool:
    """两侧的运算/逻辑符号序列不一致（公式里多加或少了一项）。"""
    def ops(text: str) -> tuple[Counter, Counter]:
        clean = re.sub(r"\s+", "", str(text or ""))
        symbols = Counter(char for char in clean if char in OP_CHARS)
        words = Counter(_OP_WORD_RE.findall(clean))
        return symbols, words

    symbols_a, words_a = ops(left)
    symbols_b, words_b = ops(right)
    return symbols_a != symbols_b or words_a != words_b


def diff_stats(left: str, right: str, space=None) -> dict[str, float]:
    """差异段层面的 8 个通用特征，喂给判别模型。"""
    a = re.sub(r"\s+", "", str(left or ""))
    b = re.sub(r"\s+", "", str(right or ""))
    blocks = char_diff_blocks(a, b)
    total_changed = sum(len(ref) + len(note) for ref, note in blocks)
    longest_ref, longest_note = "", ""
    for ref_piece, note_piece in blocks:
        if len(ref_piece.strip(_VIRTUAL)) + len(note_piece.strip(_VIRTUAL)) > len(
            longest_ref.strip(_VIRTUAL)
        ) + len(longest_note.strip(_VIRTUAL)):
            longest_ref, longest_note = ref_piece, note_piece
    hits = opposite_blocks(a, b)
    longest_len = len(longest_ref.strip(_VIRTUAL)) + len(longest_note.strip(_VIRTUAL))
    similarity = 0.0
    if space is not None and longest_ref and longest_note:
        try:
            similarity = float(space.similarity(longest_ref, longest_note))
        except Exception:
            similarity = 0.0
    return {
        "diff_ratio": min(total_changed / max(len(a), len(b), 1), 1.0),
        "block_count": min(len(blocks) / 6.0, 1.0),
        "longest_diff": min(longest_len / 10.0, 1.0),
        "opposite_hits": min(len(hits) / 2.0, 1.0),
        "diff_sim": similarity,
        "op_flip": 1.0 if operator_diff(a, b) else 0.0,
        "short_diff": 1.0 if longest_len <= 4 else 0.0,
        "diff_is_small": 1.0 if total_changed / max(len(a), 1) <= 0.12 else 0.0,
    }


DIFF_FEATURE_NAMES = (
    "diff_ratio", "block_count", "longest_diff", "opposite_hits",
    "diff_sim", "op_flip", "short_diff", "diff_is_small",
)


def diff_vector(left: str, right: str, space=None) -> list[float]:
    stats = diff_stats(left, right, space)
    return [float(stats[name]) for name in DIFF_FEATURE_NAMES]


# 差异段判别器的取窗宽度：训练与推理必须用同一个值。
DIFF_CONTEXT = 6

SPAN_CONTEXT = 10
SPAN_LIMIT = 110

PUNCT_RE = re.compile(r"[\s，,。；;：:、（）()“”\"'《》<>！!？?…\-—_=+\-*/×÷^<>≤≥|]")

# 判据二（两个共有词先后顺序倒置）只在短句里启用，并限定两词相邻距离。
SWAP_ORDER_MAX_CHARS = 60
SWAP_ORDER_LOCAL = 20

# “互换”的必须是术语，不能是“的、时、和、也、就”这类虚词或单字：
# 长段落同义改写里这类小词一旦交叉出现，就会被误读成“两个术语各换了位置”。
SWAP_STOP_CHARS = set(
    "的了和与及并且也都把被为在则而或就还又更很是其之等这那些个一下时候样种"
    "地得之乎者也因为所以但是如果然后因此由于其中可以需要必须进行通过对于关于"
)
SWAP_STOP_TERMS = {
    "时候", "时间", "这样", "那样", "什么", "怎么", "因为", "所以", "但是", "然后",
    "如果", "以及", "并且", "或者", "而且", "因此", "由于", "其中", "这些", "那些",
    "这样", "一次", "一个", "一种", "可以", "需要", "必须", "进行", "通过", "对于",
    "关于", "之后", "之前", "以后", "以前", "同时", "另外", "此外", "本身", "自己",
}


def term_like(text: str) -> bool:
    """判断某个差异块是否像一个“术语”（名词性实词 / 英文词 / 数字），而不是虚词碎片。"""
    piece = (text or "").strip()
    if not piece:
        return False
    if len(piece) == 1:
        # 单字只在它本身就是对立字时才算术语（借/贷、大/小、真/假…）。
        return piece in OPPOSITE_CHARS
    if piece in SWAP_STOP_TERMS:
        return False
    content_chars = [ch for ch in piece if ch not in SWAP_STOP_CHARS]
    if not content_chars:
        return False
    # 实词占比过半才算术语，避免“时和”“的和”这类拼接碎片。
    return len(content_chars) * 2 >= len(piece)



def swapped_blocks(left: str, right: str, max_term_chars: int = 6) -> list[tuple[str, str]]:
    """两侧把两个术语互相换了位置（A 在前、B 在后 → B 在前、A 在后）。

    这是“借贷写反、叶子节点与内部节点互换、交界与内部互换”这类错的结构特征：
    两个词都还在，只是各自站到了对方的位置上。返回 [(课件侧词, 笔记侧词)]。
    """
    a = PUNCT_RE.sub("", str(left or ""))
    b = PUNCT_RE.sub("", str(right or ""))
    cleaned: list[tuple[str, str]] = []
    for ref_piece, note_piece in char_diff_blocks(left, right):
        ref_clean = PUNCT_RE.sub("", ref_piece)
        note_clean = PUNCT_RE.sub("", note_piece)
        if not ref_clean and not note_clean:
            continue
        cleaned.append((ref_clean, note_clean))

    hits: list[tuple[str, str]] = []
    # 判据一（最硬）：两块互为镜像——课件这块换成 B，另一块换成 A。
    # 借贷写反、叶子节点与内部节点互换、交界与内部互换都是这个形状，
    # 而且不依赖“某个字第一次出现在哪里”，不会被“借贷记账法”这种词误导。
    for index, (ref_first, note_first) in enumerate(cleaned):
        for other in cleaned[index + 1:]:
            ref_second, note_second = other
            if not ref_first or not ref_second or not note_first or not note_second:
                continue
            # 两边换的都得是术语，不能是“的/时/和”这类虚词碎片。
            if not (term_like(ref_first) and term_like(ref_second)):
                continue
            if not (term_like(note_first) or term_like(note_second)):
                continue
            if (ref_first == note_second and ref_second == note_first) or (
                len(ref_first) <= max_term_chars
                and len(ref_second) <= max_term_chars
                and ref_first in note_second
                and ref_second in note_first
            ):
                if (ref_first, note_first) not in hits:
                    hits.append((ref_first, note_first))
                if len(hits) >= 2:
                    return hits[:3]

    # 判据二：单块之内，两个词前后顺序反过来。
    # 只在短句里启用：长段落中任意两个共有词的先后交叉都可能只是改写留下的痕迹，
    # 不是“术语换位”（实测 6 条长段落同义改写全被它误命中）。
    if max(len(a), len(b)) > SWAP_ORDER_MAX_CHARS:
        return hits[:3]
    terms: list[str] = []
    for ref_piece, note_piece in cleaned:
        for piece in (ref_piece, note_piece):
            if (
                1 <= len(piece) <= max_term_chars
                and piece not in terms
                and term_like(piece)
            ):
                terms.append(piece)
    for first in terms:
        for second in terms:
            if first == second or first in second or second in first:
                continue
            positions = (a.find(first), a.find(second), b.find(first), b.find(second))
            if min(positions) < 0:
                continue
            if a.find(first) < a.find(second) and b.find(first) > b.find(second):
                # 首现位置受“借贷记账法”这类词影响时，再确认一次交叉出现，
                # 避免两个词各只出现一次的顺序误读。
                if b.count(first) == 1 and b.count(second) == 1 and a.count(first) == 1 and a.count(second) == 1:
                    continue
                # 两个词必须挨得近才算换位，隔了半段的两词交叉不算。
                if (
                    abs(a.find(second) - a.find(first)) > SWAP_ORDER_LOCAL
                    or abs(b.find(second) - b.find(first)) > SWAP_ORDER_LOCAL
                ):
                    continue
                hits.append((first, second))
    return hits[:3]



def span_pair(left: str, right: str, context: int = SPAN_CONTEXT, limit: int = SPAN_LIMIT) -> tuple[str, str] | None:
    """把“所有不同的小段”连起来，各带前后 context 字上下文，拼成两段短文本。

    与 diff_window 的区别：diff_window 只取最长一块（用于小模型打分），
    span_pair 覆盖全部差异块（用于语义判别），且按 opcode 的真实位置取窗口，
    不会因为某个字在别处先出现而取错位置。
    """
    a = re.sub(r"\s+", "", str(left or ""))
    b = re.sub(r"\s+", "", str(right or ""))
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    ref_parts: list[str] = []
    note_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        ref_parts.append(a[max(i1 - context, 0):min(i2 + context, len(a))])
        note_parts.append(b[max(j1 - context, 0):min(j2 + context, len(b))])
    if not ref_parts:
        return None
    return "…".join(ref_parts)[:limit], "…".join(note_parts)[:limit]



def diff_window(left: str, right: str, context: int = DIFF_CONTEXT) -> tuple[str, str] | None:
    """取最长的那一处差异，左右各带 context 个字上下文。

    两句完全相同（没有任何差异块）时返回 None。
    """
    blocks = char_diff_blocks(left, right)
    if not blocks:
        return None
    a = re.sub(r"\s+", "", str(left or ""))
    b = re.sub(r"\s+", "", str(right or ""))
    ref_best, note_best = "", ""
    for ref_piece, note_piece in blocks:
        if len(ref_piece) + len(note_piece) > len(ref_best) + len(note_best):
            ref_best, note_best = ref_piece, note_piece
    ref_pos = a.find(ref_best) if ref_best else 0
    note_pos = b.find(note_best) if note_best else 0
    ref_left = max(ref_pos - context, 0)
    note_left = max(note_pos - context, 0)
    return (
        a[ref_left:ref_pos + len(ref_best) + context],
        b[note_left:note_pos + len(note_best) + context],
    )

