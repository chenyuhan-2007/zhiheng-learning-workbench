"""评估公开语料训练的三分类语义判定器。

三件事：
1. 在 CMNLI / OCNLI 自己的 validation 上看三分类准确率（域内水平）。
2. 在学生课件式探针（设计 24 / 留出 30 / 边界 6）上看它会不会照旧判错。
3. 在「笔记与课件无关」的 12 条上看它能不能给出「未涉及」——这是学生最想要的出口。

用法：python scripts/eval_nli_judge.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from studyguard.nli_judge import NliJudge  # noqa: E402
from probe_samples import FRESH, HELDOUT, SAMPLES  # noqa: E402
from eval_vector_merge import EDGE  # noqa: E402

# 期望 = 0 表示「笔记与课件意思一致」，期望 = 1 表示「笔记写错了」
# 第三组期望 = -1，表示「课件根本没讲这件事」，判成一致或未涉及都不算错，判「不一致」才是错。
UNRELATED: list[tuple[int, str, str, str]] = [
    (-1, "无关", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "食堂今天的菜特别咸。"),
    (-1, "无关", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "我明天要去图书馆还两本书。"),
    (-1, "无关", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "这部电影的导演拿过金狮奖。"),
    (-1, "无关", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "C 语言里的指针使用前必须初始化。"),
    (-1, "无关", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "高铁票已经买好了，周六早上八点出发。"),
    (-1, "无关", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "这周的作业要在周五晚上十二点前交。"),
    (-1, "无关", "TCP 是面向连接的可靠传输协议，UDP 是无连接的。", "他的吉他弹得比我还好。"),
    (-1, "无关", "TCP 是面向连接的可靠传输协议，UDP 是无连接的。", "宿舍的空调坏了，报修了三天没人来。"),
    (-1, "无关", "事务的 ACID 特性包括原子性、一致性、隔离性和持久性。", "妈妈让我周末回家吃饭。"),
    (-1, "无关", "事务的 ACID 特性包括原子性、一致性、隔离性和持久性。", "食堂二楼新开了一家麻辣烫。"),
    (-1, "无关", "快速排序的平均时间复杂度为 O(n log n)，最坏为 O(n²)。", "我最近在追一部悬疑剧。"),
    (-1, "无关", "Hive 将 SQL 语句转换为 MapReduce 任务在 Hadoop 上执行。", "这场比赛最后是加时赛决出胜负的。"),
]

# 更难的「同领域但课件没讲」：与课件同属一个话题，但课件里没有这句话的内容，
# 正确行为是「未涉及」，不是「写错」。这一组专门防融合策略只会识别「异主题」。
UNRELATED_SAME_TOPIC: list[tuple[int, str, str, str]] = [
    (-1, "同域未提及", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "ReLU 在负半轴的导数恒为 0。"),
    (-1, "同域未提及", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "Sigmoid 把输出压缩到 0 到 1 之间。"),
    (-1, "同域未提及", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "反向传播用链式法则逐层求梯度。"),
    (-1, "同域未提及", "激活函数给神经网络引入非线性变换，如果没有激活函数，多层网络等价于单层线性变换。", "权重初始化过大会导致梯度爆炸。"),
    (-1, "同域未提及", "TCP 是面向连接的可靠传输协议，UDP 是无连接的。", "三次握手需要交换 SYN 和 ACK 报文。"),
    (-1, "同域未提及", "事务的 ACID 特性包括原子性、一致性、隔离性和持久性。", "InnoDB 用 undo log 实现回滚。"),
]

# 长句专项：字数多、字面几乎全同，只改一处比较方向或结论。
# 这类样本是学生截图里暴露的真实短板——短句能抓，长句靠整体相似度会漏。
LONG_SENTENCE: list[tuple[int, str, str, str]] = [
    (
        1,
        "长句-比较方向对调",
        "ReLU 激活函数在输入大于 0 的区间直接输出输入值，当输入小于 0 时输出固定为 0。",
        "ReLU 激活函数在输入小于 0 的区间直接输出输入值，当输入大于 0 时输出固定为 0。",
    ),
    (
        1,
        "长句-数值门槛对调",
        "学习率大于 0.1 时训练容易发散，小于 0.1 时收敛缓慢。",
        "学习率小于 0.1 时训练容易发散，大于 0.1 时收敛缓慢。",
    ),
    (
        0,
        "长句-等价改写",
        "ReLU 激活函数在输入大于 0 的区间直接输出输入值，当输入小于 0 时输出固定为 0。",
        "ReLU 在正区间原样输出，在负区间一律输出 0。",
    ),
    (
        1,
        "长句-结论写反",
        "ReLU 激活函数在输入大于 0 的区间直接输出输入值，当输入小于 0 时输出固定为 0。",
        "ReLU 激活函数在输入大于 0 的区间直接输出输入值，当输入小于 0 时输出输入值的一半。",
    ),
    (
        0,
        "长句-等价改写2",
        "缓存命中率越高，平均访存时间越短。",
        "命中率提升会让平均访存时间变短，这一点在各级缓存上都成立。",
    ),
    (
        1,
        "长句-范围放大",
        "该索引结构只适用于等值查询，不支持范围扫描。",
        "该索引结构对所有查询都适用，包括范围扫描。",
    ),
]


def run_group(name: str, samples: list[tuple[int, str, str, str]], judge: NliJudge, rows: list[dict]) -> dict:
    hit = wrong = 0
    detail: list[str] = []
    for expect, dtype, textbook, note in samples:
        result = judge.predict(textbook, note)
        label = result["label"]
        if expect == 0:
            ok = label != "不一致"
        elif expect == 1:
            ok = label == "不一致"
        else:
            ok = label != "不一致"
        hit += int(ok)
        wrong += int(not ok)
        detail.append(
            f"{'OK ' if ok else 'XX '}[{dtype}] 期望{expect} 判{label}({result['confidence']}) {note[:28]}"
        )
        rows.append(
            {
                "组": name,
                "期望": expect,
                "差异类型": dtype,
                "笔记句": note,
                "判定": label,
                "置信度": result["confidence"],
                "判对": ok,
            }
        )
    total = len(samples)
    print(f"\n=== {name}：{hit}/{total} = {hit / total:.4f}")
    for line in detail:
        if line.startswith("XX"):
            print("  " + line)
    return {"total": total, "hit": hit, "wrong": wrong, "rate": round(hit / total, 4)}


def main() -> None:
    judge = NliJudge()
    if not judge.ready:
        raise SystemExit("缺少 artifacts/nli_judge.joblib，请先运行 scripts/train_nli_judge.py")
    print("模型指标：", judge.metrics.get("validation"))

    rows: list[dict] = []
    summary = {}
    summary["设计"] = run_group("设计探针", SAMPLES, judge, rows)
    summary["留出"] = run_group("留出探针", HELDOUT, judge, rows)
    summary["换语域"] = run_group("换语域探针", FRESH, judge, rows)
    summary["边界"] = run_group("边界 6 条", EDGE, judge, rows)
    summary["无关"] = run_group("无关句 12 条（判不一致才算错）", UNRELATED, judge, rows)
    print("\n汇总：", summary)

    out = ROOT / "results" / "nli_judge_probe.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"明细已写出：{out}")


if __name__ == "__main__":
    main()

