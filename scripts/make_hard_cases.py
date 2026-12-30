# -*- coding: utf-8 -*-
"""生成第二批“难例”训练数据：跨领域种子句 + 通用改写/置换规则。

用途：补足上次训练里两块短板——语义一致（正例被误判成不同）和概念/关键词替换。
生成方式全部是通用规则（同义替换、连接词调整、缩写展开、数字改动、同类概念互换、
方向词对调），没有针对任何单句写死的判定逻辑；每条样本带独立 group_id，
新样本一律进 train，旧 322 条留出 test 保持不动，方便和上一版指标直接对比。

输出：data/build_pair/hard_cases_v2.csv
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "build_pair" / "hard_cases_v2.csv"

SEEDS: list[str] = [
    "栈是一种后进先出的线性表。",
    "队列是一种先进先出的线性表。",
    "二叉搜索树左子树所有节点的值都小于根节点的值。",
    "红黑树插入删除后通过旋转和变色保持近似平衡，查找最坏为O(logn)。",
    "哈希表装填因子越大，冲突概率越高。",
    "B+树所有数据都在叶子节点，叶子之间用双向链表相连。",
    "快速排序平均时间复杂度为O(nlogn)，最坏为O(n²)。",
    "归并排序需要额外的O(n)辅助空间。",
    "深度优先搜索用栈实现，广度优先搜索用队列实现。",
    "动态规划要求子问题具有最优子结构和重叠子问题。",
    "TCP是面向连接的可靠传输协议，提供重传和流量控制。",
    "UDP是无连接的，不保证可靠交付，开销小。",
    "HTTP默认使用80端口，HTTPS默认使用443端口。",
    "DNS把域名解析成IP地址。",
    "三次握手需要交换SYN和ACK报文。",
    "子网掩码用来划分网络号与主机号。",
    "进程是资源分配的基本单位，线程是调度的基本单位。",
    "页表把虚拟地址映射到物理地址。",
    "最近最少使用算法淘汰最长时间没有被访问的页面。",
    "死锁的四个必要条件是互斥、占有并等待、不可剥夺和循环等待。",
    "信号量可以用来实现互斥和同步。",
    "文件系统用索引节点记录文件的属性和数据块位置。",
    "SQL中主键不能为空且必须唯一。",
    "事务的ACID特性包括原子性、一致性、隔离性和持久性。",
    "索引可以加快查询，但会增加写入和维护的开销。",
    "视图是虚表，不存储实际数据。",
    "第三范式要求每个属性都不传递依赖于其他属性。",
    "批量归一化在每层输入上按小批量统计的均值和方差做标准化。",
    "Dropout在训练时按概率把神经元输出置零，推理时关闭。",
    "自注意力通过查询和键的点积计算相似度，再除以维度平方根。",
    "学习率过大会导致训练发散，过小则收敛缓慢。",
    "卷积层用局部感受野和权值共享减少参数量。",
    "交叉熵损失常用于分类任务。",
    "过拟合表现为训练误差小而验证误差大。",
    "正则化可以抑制过拟合。",
    "pH越大说明氢氧根离子浓度越高，碱性越强。",
    "酶的催化具有高效性和专一性。",
    "光合作用把光能转成化学能储存在有机物里。",
    "需求价格弹性大于1时，降价会使总收益上升。",
    "合同标的物毁损风险在交付前由出卖人承担。",
    "计算机中1KB等于1024字节。",
    "一个字节等于8位。",
    "IPv4地址长度为32位。",
    "TCP头部最小为20字节。",
    "缓存命中率超过90%时平均访存时间明显下降。",
    "时间片轮转的时间片一般取10到100毫秒。",
    "人体正常体温约为37摄氏度。",
    "pH等于7时溶液呈中性。",
    "索引通常用B+树组织数据。",
    "数据仓库用于分析，事务数据库用于联机事务处理。",
    "β细胞分泌胰岛素，α细胞分泌胰高血糖素。",
    "DNA由两条反向平行的链组成双螺旋结构。",
    "温度升高时酶的活性下降。",
    "缓存容量越大，命中率越高。",
    "需求曲线通常向右下方倾斜。",
    "所有关系模式都必须满足第一范式。",
    "生产者和消费者通过信号量实现同步。",
    "外键用来保证参照完整性。",
    "排序算法稳定性指相等元素相对次序不变。",
]

SYNONYMS = [
    ("可以", "能够"), ("使用", "采用"), ("因此", "所以"), ("因为", "由于"),
    ("提高", "提升"), ("降低", "减少"), ("通常", "一般"), ("主要", "核心"),
    ("例如", "比如"), ("需要", "要"), ("必须", "务必"), ("包括", "包含"),
    ("保证", "确保"), ("导致", "造成"), ("存储", "保存"), ("处理", "加工"),
    ("建立", "构建"), ("如果", "若"), ("但是", "但"), ("并且", "而且"),
]
ABBR = [
    ("TCP", "传输控制协议"), ("UDP", "用户数据报协议"), ("HTTP", "超文本传输协议"),
    ("HTTPS", "超文本传输安全协议"), ("SQL", "结构化查询语言"), ("CPU", "中央处理器"),
    ("DNS", "域名系统"), ("ACID", "原子性一致性隔离性持久性"),
]
CONCEPTS = [
    ("栈", "队列"), ("队列", "栈"), ("列表", "元组"), ("元组", "列表"),
    ("原子性", "隔离性"), ("隔离性", "原子性"), ("HTTP", "FTP"), ("TCP", "UDP"),
    ("UDP", "TCP"), ("索引", "视图"), ("进程", "线程"), ("线程", "进程"),
    ("深度优先", "广度优先"), ("广度优先", "深度优先"), ("叶子节点", "根节点"),
    ("主键", "外键"), ("氢氧根", "氢离子"), ("碱性", "酸性"), ("酸性", "碱性"),
]
DIRECTIONS = [
    ("越高", "越低"), ("越低", "越高"), ("上升", "下降"), ("下降", "上升"),
    ("增加", "减少"), ("减少", "增加"), ("增大", "减小"), ("减小", "增大"),
    ("大于", "小于"), ("小于", "大于"), ("可以", "不能"), ("支持", "不支持"),
    ("最长时间没有", "最近刚刚"), ("高效", "低效"),
]
NUMBER_PAIRS = [("1024", "1000"), ("80", "443"), ("443", "80"), ("1", "2"),
                ("2", "3"), ("10", "100"), ("100", "10"), ("0", "1")]


def substitute(text: str, pairs: list[tuple[str, str]], limit: int = 2) -> tuple[str, int]:
    used = 0
    for left, right in pairs:
        if used >= limit:
            break
        if left in text:
            text = text.replace(left, right, 1)
            used += 1
    return text, used


def number_swap(text: str) -> tuple[str, int]:
    for wrong, right in NUMBER_PAIRS:
        if right in text:
            return text.replace(right, wrong, 1), 1
    numbers = re.findall(r"\d+", text)
    if numbers:
        first = numbers[0]
        return text.replace(first, str(int(first) + 1), 1), 1
    return "", 0


rows: list[dict[str, str]] = []

for index, seed in enumerate(SEEDS, 1):
    group = f"hc{index:02d}"

    # 正例 1：同义替换
    note, used = substitute(seed, SYNONYMS)
    if not used:
        note = "需要注意，" + seed
    rows.append({"group_id": group, "textbook": seed, "note": note, "label": "0",
                 "diff_type": "语义一致", "split": "train", "augmentation": "同义替换"})

    # 正例 2：缩写展开 / 连接词调整
    note, used = substitute(seed, ABBR, limit=1)
    if not used:
        note, used = substitute(seed, [("，", "，"), ("；", "，")], limit=1)
    if not used:
        note = seed.replace("。", "，这一点在多数教材里都会强调。")
    rows.append({"group_id": group, "textbook": seed, "note": note, "label": "0",
                 "diff_type": "语义一致", "split": "train", "augmentation": "术语展开"})

    # 正例 3：摘录式概括（只保留前半句，属允许的概括）
    head = re.split(r"，|。", seed)[0]
    if len(head) >= 8:
        rows.append({"group_id": group, "textbook": seed, "note": head + "。",
                     "label": "0", "diff_type": "语义一致", "split": "train",
                     "augmentation": "摘录概括"})

    # 负例 1：数字改动
    note, used = number_swap(seed)
    if used:
        rows.append({"group_id": group, "textbook": seed, "note": note, "label": "1",
                     "diff_type": "数字或单位变化", "split": "train",
                     "augmentation": "数字改动"})

    # 负例 2：概念互换
    note, used = substitute(seed, CONCEPTS, limit=1)
    if used:
        rows.append({"group_id": group, "textbook": seed, "note": note, "label": "1",
                     "diff_type": "概念或关键词变化", "split": "train",
                     "augmentation": "概念互换"})

    # 负例 3：方向/结论写反
    note, used = substitute(seed, DIRECTIONS, limit=1)
    if used:
        rows.append({"group_id": group, "textbook": seed, "note": note, "label": "1",
                     "diff_type": "结论方向变化", "split": "train",
                     "augmentation": "方向写反"})

    # 负例 4：范围放大/缩小（只在一侧加“所有/部分”才会改变命题范围）
    note, used = substitute(seed, [("所有", "部分"), ("部分", "所有"), ("都", "并非都")], limit=1)
    if used:
        rows.append({"group_id": group, "textbook": seed, "note": note, "label": "1",
                     "diff_type": "范围变化", "split": "train",
                     "augmentation": "范围扩大"})

random.seed(20261229)
random.shuffle(rows)

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(
        handle, fieldnames=["group_id", "textbook", "note", "label", "diff_type", "split", "augmentation"]
    )
    writer.writeheader()
    writer.writerows(rows)

positive = sum(1 for row in rows if row["label"] == "0")
print("写出", len(rows), "条 →", OUT)
print("正例（语义一致）", positive, "负例", len(rows) - positive)
from collections import Counter
print(Counter(row["diff_type"] for row in rows))
