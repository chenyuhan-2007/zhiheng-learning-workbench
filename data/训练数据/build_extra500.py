"""从库内真实资料生成 500 条“标题 / 碎片”标注样本，规则打标，不依赖现有模型。"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, r"D:\DL1\知衡学习工作台")
from studyguard import db  # noqa: E402

OUT = Path(r"D:\DL1\训练数据\新增500条_训练集.csv")
EXIST = Path(r"D:\DL1\训练数据\标题判定_训练集.csv")

TAILS = (
    "的", "了", "和", "与", "是", "为", "在", "对", "而", "则", "即", "被", "把",
    "从", "由", "或", "以及", "并", "但", "也", "就", "都", "很", "更", "较", "及", "、",
)
PUNCT = re.compile(r"[，,。；;：:！!？?]")


def core(text: str) -> str:
    return re.sub(r"[\W_]+", "", text)


def han_ratio(text: str) -> float:
    c = core(text)
    if not c:
        return 0.0
    return len(re.findall(r"[\u4e00-\u9fff]", c)) / len(c)


def is_fragment_like(text: str) -> bool:
    c = core(text)
    if len(c) < 3:
        return False
    if han_ratio(text) < 0.2 and "%" in text:
        return False
    if text.rstrip().endswith(TAILS):
        return True
    if re.search(r"[（(]\s*[A-Za-z]{0,3}$", text):
        return True
    return False


def is_heading_like(lines: list[str], index: int) -> bool:
    text = lines[index].strip()
    c = core(text)
    if not (3 <= len(c) <= 18):
        return False
    if PUNCT.search(text) or "%" in text:
        return False
    if han_ratio(text) < 0.6:
        return False
    if text.rstrip().endswith(TAILS):
        return False
    if re.match(r"^第[一二三四五六七八九十0-9]+[章节部分]", text):
        return False
    following = next((item.strip() for item in lines[index + 1 : index + 4] if core(item)), "")
    if re.match(r"^\s*(?:\d+[\.、．）]|（\d+）|\d+）)", text):
        return True
    if not following:
        return False
    return len(core(following)) >= len(c) + 4 and not PUNCT.search(following[:2])


def main() -> None:
    materials = [m for m in db.list_materials() if int(m["id"]) not in (1, 2, 3)]
    existing: set[str] = set()
    if EXIST.exists():
        with EXIST.open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                existing.add(core(row["text"]).lower())

    heads: list[tuple[str, str]] = []
    frags: list[tuple[str, str]] = []
    for material in materials:
        content = str(material.get("content") or "")
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        group = f"m{material['id']}"
        for index, line in enumerate(lines):
            c = core(line)
            if not (2 <= len(c) <= 30):
                continue
            if c.lower() in existing:
                continue
            if len(line) > 40:
                continue
            if is_fragment_like(line):
                frags.append((line, group))
            elif is_heading_like(lines, index):
                heads.append((line, group))

    # 库里已经通过出口检查的知识点术语本身就是“真标题”，补足标题正样本。
    for item in db.list_knowledge():
        term = str(item.get("term") or "").strip()
        c = core(term)
        if not (3 <= len(c) <= 18) or PUNCT.search(term) or "%" in term:
            continue
        if han_ratio(term) < 0.6:
            continue
        if c.lower() in existing:
            continue
        heads.append((term, f"m{item['material_id']}"))

    # 同一文本只留一次，组按首次出现。
    seen: dict[str, str] = {}
    for text, group in heads:
        seen.setdefault(core(text).lower(), group)
    heads = [(text, seen[core(text).lower()]) for text, group in heads if seen.get(core(text).lower()) == group]
    heads = list(dict.fromkeys(heads))
    seen = {}
    for text, group in frags:
        seen.setdefault(core(text).lower(), group)
    frags = [(text, seen[core(text).lower()]) for text, group in frags if seen.get(core(text).lower()) == group]
    frags = list(dict.fromkeys(frags))

    print("head candidates", len(heads), "frag candidates", len(frags))
    take_h = min(len(heads), 260)
    take_f = min(len(frags), 500 - take_h)
    picked = [(t, "标题", g) for t, g in heads[:take_h]] + [
        (t, "碎片", g) for t, g in frags[:take_f]
    ]
    # 真实碎片不够时，用“真标题按句意截断”做增广：截断后的半句必然是碎片，
    # 标签确定，也不需要人再标一遍。截断点避开标题里的顿号/括号。
    if len(picked) < 500:
        done = {(t, l) for t, l, _ in picked}
        for cut in range(3, 18):
            for text, group in heads:
                if len(picked) >= 500:
                    break
                body = re.sub(r"^\s*(?:\d+[\.、．）]|（\d+）)", "", text).strip()
                piece_core = re.sub(r"[\W_]+", "", body)
                if len(piece_core) <= cut + 1:
                    continue
                piece = piece_core[:cut]
                if (piece, "碎片") in done or piece == body:
                    continue
                done.add((piece, "碎片"))
                picked.append((piece, "碎片", group))
            if len(picked) >= 500:
                break
        for drop in (1, 2, 3):
            for text, group in heads:
                if len(picked) >= 500:
                    break
                pc = core(text)
                piece = pc[:-drop]
                if len(piece) < 3 or (piece, "碎片") in done or piece == pc:
                    continue
                done.add((piece, "碎片"))
                picked.append((piece, "碎片", group))
    picked = picked[:500]
    print("selected", len(picked))

    rows = []
    for index, (text, label, group) in enumerate(picked):
        rows.append(
            {
                "text": text,
                "label": label,
                "group": f"x500:{group}",
                "fold": f"fold{index % 5}",
                "split": "train",
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label", "group", "fold", "split"])
        writer.writeheader()
        writer.writerows(rows)
    print("written", OUT, len(rows))
    for row in rows[:12]:
        print(" ", row["label"], "|", row["text"])


if __name__ == "__main__":
    main()
