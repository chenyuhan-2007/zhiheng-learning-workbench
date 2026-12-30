"""用通用对立词表把课件句“写反一处”，生成“整句几乎一样、只有一处相反”的负样本。

这类样本是现有模型最缺的：两句相似度 0.98+，但含义相反。
词对是通用语言对立（方位/程度/位置/极性/增减/开关/首尾），不绑定任何课程；
只在训练时用一次，运行时不靠它做逐份判断（运行时靠训练出的模型 + 差异段证据）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from studyguard.diff_align import OPPOSITE_PAIRS  # noqa: E402

PAIR = ROOT / "data" / "build_500" / "pair_500.csv"
EXTRA = ROOT / "data" / "build_pair" / "pair_extra.csv"
HARDC = ROOT / "data" / "build_pair" / "hard_cases_v2.csv"
CROSS = ROOT / "data" / "build_pair" / "hard_cases_v4.csv"
OUT = ROOT / "data" / "build_pair" / "hard_cases_v5.csv"

frames = [pd.read_csv(PAIR)]
for path in (EXTRA, HARDC, CROSS):
    if path.exists():
        frames.append(pd.read_csv(path))
frame = pd.concat(frames, ignore_index=True)

# 用“正确的课件句”当底本，替换出一处相反的说法。
texts = sorted({str(text) for text in frame["textbook"].dropna() if 12 <= len(str(text)) <= 200})
print("底本句数：", len(texts))

rows = []
index = 0
for text in texts:
    usable = [(a, b) for a, b in OPPOSITE_PAIRS if a in text and b not in text]
    if not usable:
        usable = [(b, a) for a, b in OPPOSITE_PAIRS if b in text and a not in text]
    # 优先替换更长的词，避免单字“大/小”乱换
    usable.sort(key=lambda pair: -len(pair[0]))
    for first, second in usable[:2]:
        note = text.replace(first, second, 1)
        if note == text or len(note) < 8:
            continue
        index += 1
        rows.append(
            {
                "group_id": f"v5-{index}",
                "textbook": text,
                "note": note,
                "label": 1,
                "diff_type": "对立替换",
                "split": "train",
                "augmentation": "opposite",
            }
        )

result = pd.DataFrame(rows)
result.to_csv(OUT, index=False, encoding="utf-8")
print("生成负样本：", len(result), "条 →", OUT)
print("样例：")
for row in result.head(6).itertuples():
    print("  课件:", row.textbook[:52])
    print("  笔记:", row.note[:52])
