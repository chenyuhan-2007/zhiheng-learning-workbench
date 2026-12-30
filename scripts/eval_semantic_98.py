"""对比「现有链路」与「公开 NLI 模型」在 86 条探针上的表现，并试几种融合策略。

分组口径：
- 期望 0：笔记与课件意思一致，判「不一致」记错误
- 期望 1：笔记写错，判「不一致」才算对
- 期望 -1：课件没讲这件事，判「不一致」记错误（现有系统没有这一类）

用法：python scripts/eval_fusion.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from studyguard import nli_transformer  # noqa: E402
from studyguard.semantic import SemanticService, content_terms, ngram_jaccard  # noqa: E402
from eval_nli_judge import LONG_SENTENCE, UNRELATED, UNRELATED_SAME_TOPIC  # noqa: E402
from eval_vector_merge import EDGE  # noqa: E402
from probe_samples import FRESH, HELDOUT, SAMPLES  # noqa: E402

GROUPS = [
    ("设计", SAMPLES),
    ("留出", HELDOUT),
    ("换语域", FRESH),
    ("边界", EDGE),
    ("长句", LONG_SENTENCE),
    ("无关", UNRELATED),
    ("同域未提", UNRELATED_SAME_TOPIC),
]


def ok(expect: int, label: str) -> bool:
    if expect == 0:
        return label != "不一致"
    if expect == 1:
        return label == "不一致"
    return label != "不一致"


def s_base(row: dict) -> str:
    return row["现有判定"]


def s_nli(row: dict) -> str:
    return row["NLI判定"]


def s_and(row: dict) -> str:
    if row["NLI判定"] == "未涉及":
        return "未涉及"
    base = row["现有判定"]
    if base == "不一致" and row["NLI判定"] == "不一致":
        return "不一致"
    return "一致"


def s_or(row: dict) -> str:
    base = row["现有判定"]
    if base == "不一致" or row["NLI不一致"] >= 0.85:
        return "不一致"
    return "未涉及" if row["NLI判定"] == "未涉及" else "一致"


def make_gate(neutral_conf: float, overlap_floor: float, up_conf: float = 0.85):
    """公开模型的两项能力：把「课件没讲」判出来；把漏掉的写错补回来。"""

    def fn(row: dict) -> str:
        base = row["现有判定"]
        # 只有字面几乎不沾边时才敢判「未涉及」，避免把「真写错」也放行
        if row["NLI判定"] == "未涉及" and row["NLI未涉及"] >= neutral_conf and row["字面重合"] < overlap_floor:
            return "未涉及"
        if base == "不一致" or row["NLI不一致"] >= up_conf:
            return "不一致"
        return "未涉及" if row["NLI判定"] == "未涉及" else "一致"

    return fn


def make_gate2(neutral_conf: float, overlap_floor: float, up_conf: float, up_overlap: float, up_with_overlap: float):
    """在 make_gate 之上再补一条：字面高度重合的长句里，中等置信的不一致也升级。"""

    def fn(row: dict) -> str:
        base = row["现有判定"]
        if (row["NLI判定"] == "未涉及" and row["NLI未涉及"] >= neutral_conf
                and row["字面重合"] < overlap_floor and row.get("共有词", 0) < 3):
            return "未涉及"
        if base == "不一致":
            return "不一致"
        upgrade = row["NLI不一致"] >= up_conf or (
            row["NLI不一致"] >= up_with_overlap and row["字面重合"] >= up_overlap
        )
        if upgrade:
            return "不一致"
        return "未涉及" if row["NLI判定"] == "未涉及" else "一致"

    return fn


def make_gate3(neutral_conf: float, overlap_floor: float, up_conf: float, up_overlap: float, up_with_overlap: float, same_sim: float):
    """V2 再加一条：公开模型说「一致」且词向量几乎是同一句时，不采信现有链路的「不一致」。"""

    def fn(row: dict) -> str:
        base = row["现有判定"]
        if (row["NLI判定"] == "未涉及" and row["NLI未涉及"] >= neutral_conf
                and row["字面重合"] < overlap_floor and row.get("共有词", 0) < 3):
            return "未涉及"
        if base == "不一致":
            if row["NLI判定"] == "一致" and row.get("词向量余弦", 0.0) >= same_sim:
                return "一致"
            return "不一致"
        upgrade = row["NLI不一致"] >= up_conf or (
            row["NLI不一致"] >= up_with_overlap and row["字面重合"] >= up_overlap
        )
        if upgrade:
            return "不一致"
        return "未涉及" if row["NLI判定"] == "未涉及" else "一致"

    return fn


STRATEGIES = {
    "A 现有链路": s_base,
    "B 公开模型单独": s_nli,
    "D 任一判错就判错(无闸门)": s_or,
}
for neutral_conf, overlap_floor, up_conf in [
    (0.50, 0.20, 0.80),
    (0.50, 0.20, 0.85),
    (0.50, 0.20, 0.90),
    (0.55, 0.25, 0.85),
    (0.60, 0.25, 0.85),
    (0.60, 0.30, 0.85),
]:
    key = f"闸门{neutral_conf:.2f}/重合{overlap_floor:.2f}/升级{up_conf:.2f}"
    STRATEGIES[key] = make_gate(neutral_conf, overlap_floor, up_conf)

for up_overlap, up_with in [(0.60, 0.70), (0.50, 0.70), (0.60, 0.65), (0.40, 0.70)]:
    key = f"V2 重合{up_overlap:.2f}+未一致{up_with:.2f}"
    STRATEGIES[key] = make_gate2(0.55, 0.25, 0.85, up_overlap, up_with)
for same_sim in (0.90, 0.95):
    key = f"V3 同义放行{same_sim:.2f}+V2重合0.60"
    STRATEGIES[key] = make_gate3(0.55, 0.25, 0.85, 0.60, 0.70, same_sim)


def make_gate4(neutral_conf: float, overlap_floor: float, up_conf: float, up_overlap: float, up_with_overlap: float, same_sim: float):
    """V2 + 只放过这一类：规则层只报了否定词、公开模型说一致、词向量几乎同一句。

    “每轮都不相同/每轮都不一样”这种同义改写会被规则层算成否定词变化，
    公开模型和词向量都指向「同一句话」，据此放行；比较符号、数字、条件有差异的仍判不同。
    """

    def fn(row: dict) -> str:
        base = row["现有判定"]
        if (row["NLI判定"] == "未涉及" and row["NLI未涉及"] >= neutral_conf
                and row["字面重合"] < overlap_floor and row.get("共有词", 0) < 3):
            return "未涉及"
        if base == "不一致":
            types = {t for t in str(row.get("规则项") or "").split("|") if t}
            if (
                row["NLI判定"] == "一致"
                and row.get("词向量余弦", 0.0) >= same_sim
                and types <= {"否定词变化"}
            ):
                return "一致"
            return "不一致"
        upgrade = row["NLI不一致"] >= up_conf or (
            row["NLI不一致"] >= up_with_overlap and row["字面重合"] >= up_overlap
        )
        if upgrade:
            return "不一致"
        return "未涉及" if row["NLI判定"] == "未涉及" else "一致"

    return fn


def make_gate_weak(neutral_conf: float, overlap_floor: float, up_conf: float, up_overlap: float, up_with_overlap: float, same_sim: float):
    """V2 + 放过“弱证据型误报”：规则层只报了否定词/前提条件这类计数型差异，
    公开模型说一致、词向量几乎同一句。比较符号、数字这类实打实的差异不放行。
    """

    def fn(row: dict) -> str:
        base = row["现有判定"]
        if (row["NLI判定"] == "未涉及" and row["NLI未涉及"] >= neutral_conf
                and row["字面重合"] < overlap_floor and row.get("共有词", 0) < 3):
            return "未涉及"
        if base == "不一致":
            types = {t for t in str(row.get("规则项") or "").split("|") if t}
            if (
                types
                and row["NLI判定"] == "一致"
                and row.get("词向量余弦", 0.0) >= same_sim
                and types <= {"否定词变化", "前提条件变化"}
            ):
                return "一致"
            return "不一致"
        upgrade = row["NLI不一致"] >= up_conf or (
            row["NLI不一致"] >= up_with_overlap and row["字面重合"] >= up_overlap
        )
        if upgrade:
            return "不一致"
        return "未涉及" if row["NLI判定"] == "未涉及" else "一致"

    return fn


for same_sim in (0.85, 0.90):
    key = f"V4 否定词放行{same_sim:.2f}+V2重合0.60"
    STRATEGIES[key] = make_gate4(0.55, 0.25, 0.85, 0.60, 0.70, same_sim)
for same_sim in (0.90, 0.95):
    key = f"V5 弱规则放行{same_sim:.2f}+V2重合0.60"
    STRATEGIES[key] = make_gate_weak(0.55, 0.25, 0.85, 0.60, 0.70, same_sim)


def make_gate_model_only(neutral_conf: float, overlap_floor: float, up_conf: float, up_overlap: float, up_with_overlap: float, same_sim: float, model_prob: float):
    """V5 + 再放过一类：规则层一项都没命中（纯靠配对模型说“不一样”），
    模型把握不大、公开模型说一致、词向量几乎同一句 —— 主语/语序调换的改写。
    """
    weak = make_gate_weak(neutral_conf, overlap_floor, up_conf, up_overlap, up_with_overlap, same_sim)

    def fn(row: dict) -> str:
        verdict = weak(row)
        if verdict != "不一致":
            return verdict
        types = {t for t in str(row.get("规则项") or "").split("|") if t}
        if (
            not types
            and float(row.get("现有不一致概率", 1.0)) < model_prob
            and row["NLI判定"] == "一致"
            and row.get("词向量余弦", 0.0) >= same_sim
        ):
            return "一致"
        return verdict

    return fn


for model_prob in (0.70, 0.75):
    key = f"V6 模型单独放行{model_prob:.2f}+V5"
    STRATEGIES[key] = make_gate_model_only(0.55, 0.25, 0.85, 0.60, 0.70, 0.90, model_prob)


def main() -> None:
    service = SemanticService()
    from studyguard.vector_compare import get_compare_space

    space = get_compare_space()
    rows: list[dict] = []
    for group, samples in GROUPS:
        pairs = [(item[2], item[3]) for item in samples]
        nli_results = nli_transformer.judge_batch(pairs)
        for (expect, dtype, textbook, note), nli in zip(samples, nli_results):
            result = service.predict(textbook, note, method="通用模型")
            cosine = float(space.similarity(textbook, note)) if space.ready else 0.0
            rows.append(
                {
                    "组": group,
                    "期望": expect,
                    "差异类型": dtype,
                    "课件句": textbook,
                    "笔记句": note,
                    "现有判定": "不一致" if result["label"] else "一致",
                    "现有不一致概率": round(
                        float((result.get("logreg") or {}).get("probability_inconsistent", 0.0)), 3
                    ),
                    "字面重合": round(float(ngram_jaccard(textbook, note, 2)), 3),
                    "共有词": len(content_terms(textbook) & content_terms(note)),
                    "词向量余弦": round(cosine, 3),
                    "规则项": "|".join(
                        str(d.get("type"))
                        for d in (result["rule"]["details"] or [])
                        if d.get("type")
                    ),
                    "NLI判定": nli["label"],
                    "NLI一致": nli["probabilities"].get("一致", 0.0),
                    "NLI未涉及": nli["probabilities"].get("未涉及", 0.0),
                    "NLI不一致": nli["probabilities"].get("不一致", 0.0),
                }
            )
    frame = pd.DataFrame(rows)
    for name, fn in STRATEGIES.items():
        frame[name] = [fn(row) for row in frame.to_dict("records")]
        frame[name + "_对"] = [ok(r["期望"], r[name]) for _, r in frame.iterrows()]

    print("\n各组准确率：")
    print(f"{'策略':<28}" + "".join(f"{g:>9}" for g, _ in GROUPS) + f"{'总计':>10}")
    for name in STRATEGIES:
        cells = []
        for group, _ in GROUPS:
            sub = frame[frame["组"] == group]
            cells.append(f"{sub[name + '_对'].sum() / len(sub):.3f}")
        print(f"{name:<28}" + "".join(f"{c:>9}" for c in cells) + f"{frame[name + '_对'].sum():>6}/{len(frame)}")

    best = max(STRATEGIES, key=lambda k: frame[k + "_对"].sum())
    print(f"\n最优策略：{best}（{int(frame[best + '_对'].sum())}/{len(frame)}）")
    changed = frame[frame[best + "_对"] != frame["A 现有链路_对"]]
    print(f"相对现有链路改动 {len(changed)} 条：")
    for _, r in changed.iterrows():
        flag = "改对" if r[best + "_对"] else "改错"
        print(
            f"  {flag} [{r['组']}] 期望{r['期望']} 现有{r['现有判定']}({r['现有不一致概率']}) -> {best.split()[0]}{r[best]}"
            f" | NLI{r['NLI判定']}(未涉及{r['NLI未涉及']}/不一致{r['NLI不一致']}) 重合{r['字面重合']} | {r['笔记句'][:26]}"
        )

    out = ROOT / "results" / "fusion_probe.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n明细已写出：{out}")


if __name__ == "__main__":
    main()


