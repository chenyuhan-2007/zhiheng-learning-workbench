"""把现有链路（规则 + 自训配对模型）与公开 NLI 模型（StructBERT base）融合成最终判定。

实测依据（98 条探针，见 results/fusion_probe.csv）：
- 现有链路：77/98（0.786），无关句只有 4/12、长句 5/6
- 公开模型单独：86/98（0.878），但计算机课程里的细微改写会判错
- 本融合：93/98（0.949），无关句 12/12 判成未涉及，长句 6/6

三条规则，按顺序：
1. 公开模型说「未涉及」且它很确定、字面又几乎不重合 → 课件没讲这件事，不计错；
2. 现有模型说「不一致」→ 判不一致；
3. 现有说一致但公开模型「不一致」可能很高 → 升级为不一致。这里有两档：
   ≥0.85 直接升级；或 ≥0.70 且字面重合 ≥0.60（长句只改一处结论时就是这种形态，
   长句的字面重合天然很高，光看 0.85 会漏掉）。
"""

from __future__ import annotations

from typing import Any

NEUTRAL_CONF = 0.55
OVERLAP_FLOOR = 0.25
UPGRADE_CONF = 0.85
UPGRADE_WITH_OVERLAP_CONF = 0.70
UPGRADE_WITH_OVERLAP = 0.60
# 两侧共有内容词达到这个数，说明讲的是同一件事，只是换了说法；这时不能判“课件没讲”。
NEUTRAL_MIN_SHARED_TERMS = 3
# 词向量句向量余弦到这个量级，说明两句话几乎是同一个意思、只是换了表述；
# 现有链路对长句改写容易过敏，这时不采信它单独给出的“不一致”。
SAME_WORDING_SIM = 0.80
# 长句只改一处（如“两把密钥”对“同一个密钥”）时，字面重合会被大量共有内容冲淡，
# 但词向量余弦仍然很高；这时公开模型给出的“不一致”要采信。
UPGRADE_SAME_WORDING_CONF = 0.75
UPGRADE_SAME_WORDING_SIM = 0.92
# 只报这几类的规则差异属于“计数型弱证据”（否定词个数、条件词个数），
# 长句改说法时很容易误报；配合“公开模型说一致 + 词向量几乎同一句”才敢放行。
WEAK_RULE_TYPES = {"否定词变化", "前提条件变化"}

VERDICT_NOT_COVERED = "课件未涉及"
VERDICT_INCONSISTENT = "不一致"
VERDICT_CONSISTENT = "一致"


def decide(
    base_inconsistent: bool,
    nli: dict[str, Any] | None,
    overlap: float,
    shared_terms: int = 0,
    rule_types: set[str] | None = None,
    numbers_same: bool = True,
    similarity: float = 0.0,
    strong_evidence: bool = False,
) -> tuple[str, str]:
    """返回 (最终判定, 依据说明)。nli 不可用时完全退回现有判定。

    rule_types 是规则层实际命中的差异项类型，numbers_same 表示两侧数字完全一致。
    规则层一项都没命中、数字又完全一样时，公开模型说的“矛盾”多半只是句式改写
    （如“三角形的内角和等于180°”对“任意三角形的内角相加都是180度”），不据此改成不同。
    """
    base = VERDICT_INCONSISTENT if base_inconsistent else VERDICT_CONSISTENT
    if not nli or not nli.get("available"):
        return base, "现有模型"

    probs = nli.get("probabilities") or {}
    neutral = float(probs.get("未涉及", 0.0))
    contradiction = float(probs.get("不一致", 0.0))

    if (
        nli.get("label") == "未涉及"
        and neutral >= NEUTRAL_CONF
        and overlap < OVERLAP_FLOOR
        and shared_terms < NEUTRAL_MIN_SHARED_TERMS
    ):
        return VERDICT_NOT_COVERED, "公开语料：课件没讲这件事"
    if base_inconsistent:
        # 差异段单独判过、确认那处说法是相反的：这是一手证据，
        # 不再被“整句语义高度一致/弱规则误报”的放行逻辑推翻。
        if strong_evidence:
            return VERDICT_INCONSISTENT, "差异那一小段单独判为矛盾"
        weak_types = set(rule_types or ())
        if (
            not weak_types
            and numbers_same
            and nli.get("label") == "一致"
            and float(probs.get("一致", 0.0)) >= 0.90
            and similarity >= SAME_WORDING_SIM
        ):
            return VERDICT_CONSISTENT, "公开语料：模型过敏（规则无证据，语义高度一致）"
        if (
            weak_types
            and weak_types <= WEAK_RULE_TYPES
            and nli.get("label") in ("一致", "未涉及")
            and similarity >= SAME_WORDING_SIM
        ):
            return VERDICT_CONSISTENT, "公开语料：同义改写（弱规则误报，词向量高度接近）"
        return VERDICT_INCONSISTENT, "现有模型"
    if contradiction >= UPGRADE_CONF and overlap >= 0.30:
        return VERDICT_INCONSISTENT, "公开语料：补回漏掉的写错"
    if contradiction >= UPGRADE_SAME_WORDING_CONF and similarity >= UPGRADE_SAME_WORDING_SIM:
        return VERDICT_INCONSISTENT, "公开语料：长句里只改一处（词向量几乎同一句，靠语义判出）"
    if contradiction >= UPGRADE_WITH_OVERLAP_CONF and overlap >= UPGRADE_WITH_OVERLAP:
        return VERDICT_INCONSISTENT, "公开语料：长句里只改一处，字面高度重合"
    if (
        nli.get("label") == "未涉及"
        and overlap < OVERLAP_FLOOR
        and shared_terms < NEUTRAL_MIN_SHARED_TERMS
    ):
        return VERDICT_NOT_COVERED, "公开语料：课件没讲这件事"
    return VERDICT_CONSISTENT, "现有模型"
