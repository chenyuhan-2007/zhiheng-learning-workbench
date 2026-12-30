# -*- coding: utf-8 -*-
"""第三批训练数据：概念/术语替换难例 + 条件句语序改写正例。

动机（上次训练的分层准确率）：概念或关键词变化只有 0.2857（7 条对 2 条），
语义一致 0.7391。这两类是失败最多的方向，本脚本用两份已有语料里的
textbook 句子做「通用变换」批量造样本：

- 替换实例：把句中一个术语换成同层不同概念的术语（语义分析→词法分析、
  栈→队列、原子性→隔离性…），命题因此改变 → label 1；
- 改写实例：把「若 X，则 Y」改成「Y 成立，只要 X」，只调整条件句语序 →
  label 0。

全部是按规则批量生成的，没有一句是手写单样本；输出 hard_cases_v3.csv。
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "build_pair" / "hard_cases_v3.csv"

CONCEPT_PAIRS: list[tuple[str, str]] = [
    ("语义分析", "词法分析"), ("语法分析", "语义分析"), ("TCP", "UDP"), ("HTTP", "FTP"),
    ("栈", "队列"), ("先进先出", "后进先出"), ("进程", "线程"), ("主键", "外键"),
    ("视图", "索引"), ("内连接", "外连接"), ("原子性", "隔离性"), ("一致性", "原子性"),
    ("深度优先", "广度优先"), ("前序遍历", "后序遍历"), ("最小堆", "最大堆"),
    ("哈希表", "红黑树"), ("B+树", "B树"), ("归并排序", "快速排序"),
    ("监督学习", "无监督学习"), ("过拟合", "欠拟合"), ("梯度下降", "牛顿法"),
    ("卷积", "池化"), ("Dropout", "批量归一化"), ("精度", "召回率"),
    ("准确率", "召回率"), ("氢离子", "氢氧根"), ("酸性", "碱性"), ("氧化", "还原"),
    ("胰岛素", "胰高血糖素"), ("DNA", "RNA"), ("转录", "翻译"), ("需求", "供给"),
    ("资产", "负债"), ("原告", "被告"), ("权利", "义务"), ("正数", "负数"),
    ("开区间", "闭区间"), ("单调递增", "单调递减"), ("极大值", "极小值"),
    ("充分条件", "必要条件"), ("必要条件", "充分条件"), ("期望", "方差"),
    ("独立", "互斥"), ("互斥", "独立"), ("收敛", "发散"), ("连续", "可导"),
    ("可导", "连续"), ("虚拟地址", "物理地址"), ("内模式", "外模式"),
    ("中断", "异常"), ("分页", "分段"), ("信噪比", "分辨率"),
]

CONDITION_MARKERS = [("若", "，则"), ("如果", "，那么"), ("若", "，那么")]

ORDER_PATTERNS: list[tuple[re.Pattern[str], object]] = [
    # 被动化：A 用于 B → B 采用 A
    (re.compile(r"^(.{2,20})(?<!作)用于(.{2,20})。$"), lambda a, b: f"{b}采用{a}。"),
    # 目的倒装：通过 X 实现 Y → Y 通过 X 实现
    (re.compile(r"^通过(.{2,20})实现(.{2,20})。$"), lambda a, b: f"{b}通过{a}实现。"),
    # 条件句式：若 X，则 Y → 只要 X，Y 就成立
    (re.compile(r"^若(.{2,30})，则(.{2,30})。$"), lambda a, b: f"只要{a}，{b}就成立。"),
    (re.compile(r"^如果(.{2,30})，那么(.{2,30})。$"), lambda a, b: f"只要{a}，{b}就成立。"),
]


def safe_rewrite(text: str) -> str:
    """只接受不会走样的改写：含“适用”歧义、“不”字折叠的句子一律跳过。"""
    if "适用于" in text or "不适用" in text or "不适" in text or "工作/" in text or "作用于" in text:
        return ""
    for pattern, builder in ORDER_PATTERNS:
        match = pattern.match(text)
        if match:
            variant = builder(*match.groups())
            if "不适" in variant or len(variant) > len(text) * 2:
                return ""
            return variant
    return ""

sources: list[str] = []
for path in (ROOT / "data" / "build_500" / "pair_500.csv", ROOT / "data" / "build_pair" / "pair_extra.csv"):
    frame = pd.read_csv(path)
    for text in frame["textbook"].astype(str):
        text = text.strip()
        if 10 <= len(text) <= 90 and text not in sources:
            sources.append(text)

random.seed(20261229)
random.shuffle(sources)

rows: list[dict[str, str]] = []
seen_negative: set[str] = set()
seen_positive: set[str] = set()

for text in sources:
    if len(seen_negative) >= 340 and len(seen_positive) >= 240:
        break
    group = f"hc3_{len(rows) + 1:04d}"

    # 负例：术语替换
    if len(seen_negative) < 340:
        for left, right in CONCEPT_PAIRS:
            if left in text and right not in text:
                variant = text.replace(left, right, 1)
                key = left + "|" + variant
                if variant in seen_negative:
                    break
                seen_negative.add(variant)
                rows.append({"group_id": group, "textbook": text, "note": variant,
                             "label": "1", "diff_type": "概念或关键词变化",
                             "split": "train", "augmentation": "术语替换"})
                break

    # 正例：语序/句式改写（定义倒装、被动化、条件句式），只换说法不改命题
    if len(seen_positive) < 240:
        variant = safe_rewrite(text)
        if variant and variant != text and variant not in seen_positive:
            seen_positive.add(variant)
            rows.append({"group_id": group, "textbook": text, "note": variant,
                         "label": "0", "diff_type": "语义一致",
                         "split": "train", "augmentation": "语序改写"})

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=["group_id", "textbook", "note", "label",
                                                "diff_type", "split", "augmentation"])
    writer.writeheader()
    writer.writerows(rows)

print("写出", len(rows), "条 →", OUT)
print("负例（术语替换）", sum(1 for r in rows if r["label"] == "1"),
      "正例（条件句语序）", sum(1 for r in rows if r["label"] == "0"))
