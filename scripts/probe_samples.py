"""通用配对模型的抽样探针：跨学科、正确与错误样本都要有。

用法：
    python scripts\probe_samples.py

输出：屏幕表格 + results\probe_samples.csv
样本人工编写，刻意跨 HTTP/操作系统/数据库/数据结构/Hive/概率论/计组/机器学习/K8s 九个学科，
与 data\build_500\pair_500.csv 的训练句不重复，用来检验“换课件还能不能用”。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studyguard.pair_model import PairClassifier  # noqa: E402
from studyguard.semantic import RuleBasedComparator, SemanticService  # noqa: E402


def training_corpus() -> list[str]:
    """把训练用到的全部句子读进来，用来查探针是否被训练集“背过”。"""
    corpus: list[str] = []
    for path in (ROOT / "data" / "build_500" / "pair_500.csv",
                 ROOT / "data" / "build_pair" / "pair_extra.csv"):
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            corpus.append(row["textbook"])
            corpus.append(row["note"])
    return corpus


def max_similarity(sentence: str, corpus: list[str]) -> float:
    from difflib import SequenceMatcher

    best = 0.0
    for other in corpus:
        ratio = SequenceMatcher(None, sentence, other).ratio()
        if ratio > best:
            best = ratio
            if best >= 0.95:
                break
    return best

# (期望, 差异类型, 课件句, 笔记句)
SAMPLES: list[tuple[int, str, str, str]] = [
    (0, "语义一致", "HTTP 工作在应用层，由下层 TCP 提供可靠传输。",
     "HTTP 属于应用层协议，靠 TCP 保证可靠传输。"),
    (0, "语义一致", "进程是资源分配的基本单位，线程是 CPU 调度的基本单位。",
     "进程负责资源分配，线程负责 CPU 调度。"),
    (0, "语义一致", "事务的 ACID 特性包括原子性、一致性、隔离性和持久性。",
     "事务具备原子性、一致性、隔离性与持久性四个特性。"),
    (0, "语义一致", "快速排序的平均时间复杂度为 O(n log n)，最坏为 O(n²)。",
     "快排平均 O(n log n)，最坏 O(n^2)。"),
    (0, "语义一致", "Hive 将 SQL 语句转换为 MapReduce 任务在 Hadoop 上执行。",
     "Hive 把 SQL 翻译成 MapReduce 作业交给 Hadoop 跑。"),
    (0, "语义一致", "若 X 服从正态分布，则其期望等于均值 μ。",
     "正态分布的期望就是均值 μ。"),
    (0, "语义一致", "TCP 是面向连接的可靠传输协议，UDP 是无连接的。",
     "TCP 面向连接且可靠，UDP 不面向连接。"),
    (0, "语义一致", "Cache 的命中率越高，平均访存时间越短。",
     "Cache 命中率提升会缩短平均访存时间。"),
    (0, "语义一致", "梯度下降沿负梯度方向更新参数，学习率控制步长。",
     "梯度下降按负梯度方向更新，学习率决定步长大小。"),
    (0, "语义一致", "MapReduce 的 Shuffle 阶段完成按键的分组与排序。",
     "Shuffle 阶段负责把相同 key 的数据分组排序。"),
    (0, "语义一致", "Pod 是 Kubernetes 中最小的调度单元。",
     "K8s 里最小的调度单位是 Pod。"),
    (0, "语义一致", "分页存储中，页表实现页号到物理块号的映射。",
     "页表的作用是把页号映射到物理块号。"),
    (1, "否定词变化", "HTTP 是无状态协议，不保存上一次请求的信息。",
     "HTTP 是有状态协议，会保存上一次请求的信息。"),
    (1, "数字或单位变化", "HTTP 默认端口是 80，HTTPS 默认端口是 443。",
     "HTTP 默认端口是 8080，HTTPS 默认端口是 443。"),
    (1, "概念或关键词变化", "HTTP 工作在应用层。",
     "HTTP 工作在网络层。"),
    (1, "比较符号变化", "当缓存命中率大于 90% 时，平均访问时间显著下降。",
     "当缓存命中率小于 90% 时，平均访问时间显著下降。"),
    (1, "前提条件变化", "只有当页表项存在位为 1 时，才能直接访问物理内存。",
     "页表项存在位为 0 时也能直接访问物理内存。"),
    (1, "结论方向变化", "学习率过大时，损失函数可能震荡甚至发散。",
     "学习率过大时，损失函数一定单调下降。"),
    (1, "范围变化", "TCP 只对应用层数据提供可靠传输，不保证实时性。",
     "TCP 对所有网络层数据提供可靠传输并保证实时性。"),
    (1, "顺序反转", "MapReduce 先执行 Shuffle 再执行 Reduce。",
     "MapReduce 先执行 Reduce 再执行 Shuffle。"),
    (0, "语义一致", "主键的值在表中必须唯一，且不能为空。",
     "主键在表中必须唯一，不允许为空值。"),  # 干扰项：换了说法，实质一致
    (0, "语义一致", "索引可以加速查询，但会增加写入开销。",
     "索引能加快查询速度，代价是写入更慢。"),  # 干扰项
    (1, "必要条件变化", "只有获得互斥锁后才能进入临界区。",
     "没有互斥锁也能进入临界区。"),
    (1, "性质反转", "归并排序是稳定排序。",
     "归并排序是不稳定排序。"),
]

# 留出探针：刻意避开训练模板的措辞（换语域与句式），用来验证“不是背下来的”。
HELDOUT: list[tuple[int, str, str, str]] = [
    (0, "语义一致", "在自变量趋于零时，正弦函数与自变量之比的极限为一。",
     "sin x 除以 x 在 x 趋于 0 时的极限等于 1。"),
    (0, "语义一致", "哈希表的平均查找代价接近常数级别。",
     "哈希表查找的平均开销是常数级。"),
    (0, "语义一致", "死锁的产生需要同时满足四个条件。",
     "死锁需要四个条件同时成立才会出现。"),
    (0, "语义一致", "编译器在语义分析阶段进行类型检查。",
     "类型检查发生在这个阶段：语义分析。"),
    (0, "语义一致", "稀疏矩阵用三元组表存储可以节省空间。",
     "三元组表能压缩稀疏矩阵的存储占用。"),
    (0, "语义一致", "二分图的最大匹配可以用匈牙利算法求解。",
     "求二分图最大匹配常用匈牙利算法。"),
    (0, "语义一致", "公钥加密由接收方公开公钥，私钥自己保管。",
     "接收方公开公钥，私钥由自己保存。"),
    (0, "语义一致", "流水线技术通过重叠执行提高吞吐率。",
     "流水线让多条指令重叠执行，从而提升吞吐。"),
    (0, "语义一致", "差分隐私通过加入噪声保护个体记录。",
     "差分隐私给结果加噪，从而保护单条记录。"),
    (0, "语义一致", "BFS 用队列实现，DFS 用栈或递归实现。",
     "广度优先用队列，深度优先靠栈或递归。"),
    (0, "语义一致", "主从复制中从库可能存在复制延迟。",
     "读写分离时从库会滞后，可能读到旧数据。"),
    (0, "语义一致", "采样定理要求采样频率不低于信号最高频率的两倍。",
     "奈奎斯特定理要求采样率至少是最高频率的两倍。"),
    (0, "语义一致", "朴素矩阵乘法的时间复杂度为 O(n^3)。",
     "朴素矩阵乘法复杂度是 O(n^3)。"),
    (0, "语义一致", "TCP 的滑动窗口用于流量控制。",
     "滑动窗口承担流量控制的作用。"),
    (0, "语义一致", "LSM 树把随机写转成顺序写。",
     "LSM 树将随机写变为顺序写。"),
    (1, "性质反转", "该算法是确定性算法，每次运行结果一致。",
     "该算法每次运行结果都不相同。"),
    (1, "数字或单位变化", "该哈希表初始桶数为 16。",
     "该哈希表初始桶数为 61。"),
    (1, "概念或关键词变化", "类型检查发生在语义分析阶段。",
     "类型检查发生在词法分析阶段。"),
    (1, "顺序反转", "垃圾回收先标记再清除。",
     "垃圾回收先清除再标记。"),
    (1, "比较符号变化", "随机写的吞吐低于顺序写。",
     "随机写的吞吐高于顺序写。"),
    (1, "前提条件变化", "仅当页表项有效时才会访问物理内存。",
     "页表项无效时也可以访问物理内存。"),
    (1, "结论方向变化", "样本量增加时方差通常下降。",
     "样本量增加时方差一定上升。"),
    (1, "范围变化", "该优化只适用于等值查询。",
     "该优化对所有查询都有效。"),
    (1, "必要条件变化", "必须先加写锁才能修改共享变量。",
     "不加写锁也能修改共享变量。"),
    (1, "数字或单位变化", "该协议的重传超时是 1 秒。",
     "该协议的重传超时是 10 秒。"),
    (1, "概念或关键词变化", "该索引结构是 B+ 树。",
     "该索引结构是哈希表。"),
    (1, "顺序反转", "编译时先做语法分析再做语义分析。",
     "编译时先做语义分析再做语法分析。"),
    (1, "结论方向变化", "缓存过小时命中率可能明显下滑。",
     "缓存过小时命中率一定保持稳定。"),
    (1, "范围变化", "该压缩算法无损，适用于文本。",
     "该压缩算法有损，适用于任意二进制。"),
    (1, "比较关系变化", "列存的扫描速度比行存快。",
     "列存的扫描速度比行存慢。"),
]

# 第三组：完全换语域（医学、经济、法律、生物、化学、物理），
# 用词与训练集的计算机语料几乎零重合，用来估“换一门课还能不能用”。
FRESH: list[tuple[int, str, str, str]] = [
    (0, "语义一致", "动脉血氧饱和度低于 90% 提示低氧血症。",
     "血氧饱和度降到 90% 以下要考虑低氧血症。"),
    (1, "概念或关键词变化", "胰岛素由胰岛 β 细胞分泌，作用是降低血糖。",
     "胰岛素由胰岛 α 细胞分泌，作用是降低血糖。"),
    (0, "语义一致", "GDP 的支出法等于消费、投资、政府购买与净出口之和。",
     "用支出法算 GDP，要把消费、投资、政府购买和净出口加起来。"),
    (1, "比较关系变化", "需求价格弹性大于 1 时，降价会使总收益上升。",
     "需求价格弹性大于 1 时，降价会使总收益下降。"),
    (0, "语义一致", "合同标的物毁损风险在交付前由出卖人承担。",
     "交付之前货物毁损的风险归出卖人。"),
    (1, "否定词变化", "诉讼时效期间届满后，权利人丧失胜诉权。",
     "诉讼时效期间届满后，权利人仍可主张胜诉权。"),
    (0, "语义一致", "光合作用的暗反应在叶绿体基质中进行，需要 ATP 和 NADPH。",
     "暗反应发生在叶绿体基质，要消耗 ATP 与 NADPH。"),
    (1, "顺序反转", "DNA 复制时以 5'→3' 方向合成新链，模板链方向相反。",
     "DNA 复制时新链沿 3'→5' 方向合成。"),
    (0, "语义一致", "催化剂降低反应活化能，不改变反应的平衡常数。",
     "催化剂只降低活化能，平衡常数不变。"),
    (1, "性质反转", "催化剂降低反应活化能，不改变平衡常数。",
     "催化剂降低活化能，同时提高平衡常数。"),
    (0, "语义一致", "机会成本是指放弃的最高价值选择。",
     "机会成本就是放弃掉的那个最高价值。"),
    (1, "比较关系变化", "牛顿第三定律指出作用力与反作用力大小相等方向相反。",
     "作用力与反作用力大小相等、方向相同。"),
    (0, "摘录", "溶酶体内含多种水解酶，能分解衰老细胞器，自身膜结构可保护细胞质。",
     "溶酶体含多种水解酶，能分解衰老的细胞器。"),
    (1, "概念或关键词变化", "溶酶体含多种水解酶，能分解衰老细胞器。",
     "溶酶体含多种水解酶，能合成新的细胞器。"),
]


def run_group(name, samples, csv_name, clf, rule, corpus) -> None:
    print(f"\n===== {name}：{len(samples)} 条 =====")
    rows = []
    hit = 0
    fp = 0
    fn = 0
    fused_hit = 0
    clean_hit = 0
    clean_total = 0
    corpus = training_corpus()
    service = SemanticService()
    STRONG = {"否定词变化", "比较符号变化", "数字或单位变化", "前提条件变化",
              "结论方向变化", "概念或关键词变化"}
    for expect, dtype, textbook, note in samples:
        pred = clf.predict(textbook, note)
        label = int(pred["label"])
        prob = float(pred["probability_inconsistent"])
        r = rule.compare(textbook, note)
        rule_types_list = list(r["diff_types"])
        rule_types = "、".join(rule_types_list) or "无"
        ok = label == expect
        if ok:
            hit += 1
        elif expect == 0:
            fp += 1
        else:
            fn += 1
        leak = max(max_similarity(textbook, corpus), max_similarity(note, corpus))
        if leak < 0.85:
            clean_total += 1
            if ok:
                clean_hit += 1
        # 线上判定口径：通用模型 + 顺序/方向/范围结构证据 + 摘录放行，
        # 与 app.py 里“通用模型”这一项完全一致。
        fused_label = int(service.predict(textbook, note, method="通用模型")["label"])
        fused_ok = fused_label == expect
        if fused_ok:
            fused_hit += 1
        rows.append(
            {
                "期望": "一致" if expect == 0 else "不一致",
                "构造类型": dtype,
                "课件句": textbook,
                "笔记句": note,
                "模型概率": round(prob, 4),
                "模型判定": "不一致" if label else "一致",
                "模型是否命中": "命中" if ok else "判错",
                "模型+规则判定": "不一致" if fused_label else "一致",
                "模型+规则是否命中": "命中" if fused_ok else "判错",                "规则差异类型": rule_types,
                "训练集最高相似度": round(leak, 3),
                "是否疑似训练集覆盖": "是" if leak >= 0.85 else "否",
            }
        )
        print(
            f"{'命中' if ok else '判错'} | {'一致' if expect == 0 else '不一致'} | {dtype:8s} | "
            f"p={prob:.3f} -> {'不一致' if label else '一致'} | "
            f"融合{'命中' if fused_ok else '判错'} | 相似度{leak:.2f} | 规则:{rule_types}"
        )

    total = len(samples)
    out = ROOT / "results" / csv_name
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"\n合计 {total} 条。模型单独：命中 {hit}，准确率 {hit / total:.4f}，误报 {fp}，漏报 {fn}；"
        f"线上判定（通用模型+结构规则+摘录放行）：命中 {fused_hit}，准确率 {fused_hit / total:.4f}"
    )
    print("相似度＝与训练句的最高字面相似度；≥0.85 视为训练集已覆盖，泛化估计只看未覆盖子集。")

    print(f"明细已写 {out}")
    print(f"未被训练集覆盖（相似度 <0.85）的 {clean_total} 条上，模型命中 {clean_hit}，"
          f"准确率 {clean_hit / max(clean_total, 1):.4f}")

    print("\n阈值扫描（同一批探针，看哪个阈值既不误伤也不漏判）：")
    for thr in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        ok_all = fp_t = fn_t = 0
        for expect, _dtype, textbook, note in samples:
            prob = float(clf.predict(textbook, note)["probability_inconsistent"])
            label = 1 if prob >= thr else 0
            if label == expect:
                ok_all += 1
            elif expect == 0:
                fp_t += 1
            else:
                fn_t += 1
        print(
            f"  阈值 {thr:.2f}：命中 {ok_all}/{total} = {ok_all / total:.4f}，"
            f"误报 {fp_t}，漏报 {fn_t}"
        )


def main() -> None:
    clf = PairClassifier()
    rule = RuleBasedComparator()
    if not clf.ready:
        raise SystemExit("模型不可用，请先跑 scripts\\train_pair_universal.py")
    corpus = training_corpus()
    run_group("设计探针（跨九门学科，可能有模板重合）", SAMPLES, "probe_samples.csv", clf, rule, corpus)
    run_group("留出探针（刻意避开训练措辞）", HELDOUT, "probe_holdout.csv", clf, rule, corpus)
    run_group("换语域探针（医学/经济/法律/生物/化学）", FRESH, "probe_fresh.csv", clf, rule, corpus)


if __name__ == "__main__":
    main()

