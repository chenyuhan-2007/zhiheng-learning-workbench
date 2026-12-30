"""评估：真实调用 SemanticService.predict（通用模型），统计 60 条探针的命中与误判。

S0  只用模型（阈值 0.55）
S1  现在的线上口径：通用模型 + 摘录放行（不加结构规则）
S2  本轮改造后：通用模型 + 顺序/方向/外来概念规则 + 摘录白名单（真实 predict 结果）
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from studyguard.semantic import SemanticService, is_excerpt  # noqa: E402
from probe_samples import HELDOUT, SAMPLES  # noqa: E402

TEXTBOOK = "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。"
EDGE: list[tuple[int, str, str, str]] = [
    (0, "摘录", TEXTBOOK, "神经网络依靠激活函数带来非线性；"),
    (1, "回归-否定", TEXTBOOK, "激活函数对神经网络没有作用。"),
    (0, "摘录", TEXTBOOK, "如果没有激活函数，多层网络等价于单层线性变换。"),
    (1, "回归-极性", TEXTBOOK, "激活函数引入的是线性变换。"),
    (1, "回归-条件", TEXTBOOK, "神经网络可以不依靠激活函数获得非线性。"),
    (0, "同义改写", TEXTBOOK, "激活函数的目标是让网络具备非线性表达能力。"),
]


def main() -> None:
    service = SemanticService()
    data = (
        [("设计", *item) for item in SAMPLES]
        + [("留出", *item) for item in HELDOUT]
        + [("边界", *item) for item in EDGE]
    )

    hit = fp = fn = 0
    failures: list[str] = []
    for group, expect, dtype, textbook, note in data:
        result = service.predict(textbook, note, method="通用模型")
        label = int(result["label"])
        prob = float(result["pair"].get("confidence", 0.0)) if result.get("pair") else 0.0
        p = float(result["rule"]["confidence"])
        if label == expect:
            hit += 1
        elif expect == 0:
            fp += 1
            failures.append(
                f"误报 [{group}/{dtype}] 类型={result['diff_type']} rule_conf={p:.3f} → {note[:30]}"
            )
        else:
            fn += 1
            failures.append(
                f"漏报 [{group}/{dtype}] 类型={result['diff_type']} excerpt={result['excerpt']} → {note[:30]}"
            )

    print(f"合计 {len(data)} 条：命中 {hit} = {hit / len(data):.4f}，误报 {fp}，漏报 {fn}")
    for line in failures:
        print(" ", line)

    groups: dict[str, list[tuple[int, int]]] = {}
    for group, expect, _dtype, textbook, note in data:
        result = service.predict(textbook, note, method="通用模型")
        groups.setdefault(group, []).append((expect, int(result["label"])))
    for group, items in groups.items():
        ok = sum(1 for expect, label in items if expect == label)
        print(f"  {group}：{ok}/{len(items)}")


if __name__ == "__main__":
    main()

