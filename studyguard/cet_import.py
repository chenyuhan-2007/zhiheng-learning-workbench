from __future__ import annotations

import json
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from . import db
from .data_io import extract_file_text
from .knowledge import extract_knowledge
from .questions import parse_exam_text


TABLE_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls"}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def _normalize_header(value: Any) -> str:
    text = _clean(value).lower()
    text = re.sub(r"[\s_\-（）()\[\]【】:：/]+", "", text)
    return text


DICTIONARY_ALIASES = {
    "term": {"word", "term", "单词", "词汇", "词条", "headword", "英文"},
    "phonetic": {"phonetic", "pronunciation", "音标", "发音"},
    "part_of_speech": {"pos", "partofspeech", "词性", "类型", "kind"},
    "meaning": {"meaning", "explanation", "definition", "释义", "中文释义", "中文意思", "含义"},
    "collocations": {"collocations", "collocation", "structure", "rule", "搭配", "结构", "规则", "用法"},
    "example": {"example", "sentence", "例句", "示例"},
    "category": {"category", "type", "分类", "知识类型", "类别"},
}

QUESTION_ALIASES = {
    "qtype": {"qtype", "type", "题型", "题目类型"},
    "stem": {"stem", "question", "题干", "题目", "问题"},
    "options": {"options", "option", "选项"},
    "answer": {"answer", "correctanswer", "答案", "正确答案"},
    "explanation": {"explanation", "analysis", "解析", "说明", "答案解析"},
    "knowledge_point": {"knowledgepoint", "knowledge", "知识点", "考点", "词汇点"},
    "difficulty": {"difficulty", "难度"},
    "source": {"source", "来源", "出处"},
}


def _column_mapping(columns: list[Any], aliases: dict[str, set[str]]) -> dict[str, str]:
    normalized = {_normalize_header(column): str(column) for column in columns}
    mapping: dict[str, str] = {}
    for canonical, names in aliases.items():
        for candidate in names:
            if candidate in normalized:
                mapping[canonical] = normalized[candidate]
                break
    return mapping


def _read_table(filename: str, data: bytes) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    if suffix in {".csv", ".tsv"}:
        for encoding in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return pd.read_csv(
                    BytesIO(data),
                    encoding=encoding,
                    sep=None,
                    engine="python",
                    dtype=str,
                ).fillna("")
            except UnicodeDecodeError:
                continue
        raise ValueError("CSV编码无法识别，请另存为UTF-8或GB18030。")
    if suffix == ".xlsx":
        return pd.read_excel(BytesIO(data), engine="openpyxl", dtype=str).fillna("")
    if suffix == ".xls":
        try:
            return pd.read_excel(BytesIO(data), engine="xlrd", dtype=str).fillna("")
        except ImportError as exc:
            raise ValueError("读取旧版.xls需要安装xlrd，建议另存为.xlsx或CSV。") from exc
    raise ValueError(f"不支持的表格格式：{suffix}")


def _card_line(record: dict[str, Any]) -> str:
    category = record.get("category") or "词汇"
    term = record.get("term") or ""
    phonetic = record.get("phonetic") or "-"
    pos = record.get("part_of_speech") or "-"
    explanation = record.get("explanation") or ""
    extras: list[str] = []
    if record.get("collocations"):
        extras.append(f"搭配或规则：{record['collocations']}")
    if record.get("example"):
        extras.append(f"例句：{record['example']}")
    suffix = " | " + " | ".join(extras) if extras else ""
    return f"[{category}] {term} | {phonetic} | {pos} | {explanation}{suffix}"


def _infer_category(part_of_speech: str, explicit: str = "") -> str:
    if explicit in {"词汇", "搭配", "语法", "句型", "易混词", "写作表达"}:
        return explicit
    value = part_of_speech.lower().strip()
    if value in {"phrase", "搭配"}:
        return "搭配"
    if value in {"grammar", "语法"}:
        return "语法"
    if value in {"sentence pattern", "句型"}:
        return "句型"
    return "词汇"


def _records_from_dataframe(frame: pd.DataFrame, aliases: dict[str, set[str]]) -> list[dict[str, Any]]:
    mapping = _column_mapping(list(frame.columns), aliases)
    if "term" not in mapping or "meaning" not in mapping:
        return []
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        record = {
            "term": _clean(row.get(mapping.get("term", ""), "")),
            "phonetic": _clean(row.get(mapping.get("phonetic", ""), "")),
            "part_of_speech": _clean(row.get(mapping.get("part_of_speech", ""), "")),
            "explanation": _clean(row.get(mapping.get("meaning", ""), "")),
            "collocations": _clean(row.get(mapping.get("collocations", ""), "")),
            "example": _clean(row.get(mapping.get("example", ""), "")),
            "category": _infer_category(
                _clean(row.get(mapping.get("part_of_speech", ""), "")),
                _clean(row.get(mapping.get("category", ""), "")),
            ),
        }
        if record["term"] and record["explanation"]:
            record["key_sentence"] = _card_line(record)
            records.append(record)
    return records


PLAIN_WORD_RE = re.compile(
    r"^\s*(?P<word>[A-Za-z][A-Za-z'’\- ]{0,39}?)\s+"
    r"(?P<phon>/(?:[^/]{1,48})/)?\s*"
    r"(?P<pos>n\.|v\.|adj\.|adv\.|prep\.|conj\.|pron\.|num\.)\s*"
    r"(?P<meaning>[^。\n]{1,120}?)\s*$",
    flags=re.IGNORECASE,
)


def parse_dictionary_file(filename: str, data: bytes) -> list[dict[str, Any]]:
    suffix = Path(filename).suffix.lower()
    if suffix in TABLE_SUFFIXES:
        frame = _read_table(filename, data)
        records = _records_from_dataframe(frame, DICTIONARY_ALIASES)
        if not records:
            raise ValueError(
                "词典表格至少需要“单词/word”和“释义/meaning”两列，可参考模板。"
            )
        return records

    text, _, _ = extract_file_text(filename, data)
    structured = extract_knowledge(text, max_items=5000)
    records: list[dict[str, Any]] = []
    for item in structured:
        if item.get("category") or "|" in item.get("key_sentence", ""):
            records.append(
                {
                    "term": item["term"],
                    "phonetic": item.get("phonetic", ""),
                    "part_of_speech": item.get("part_of_speech", ""),
                    "explanation": item["explanation"],
                    "collocations": item.get("collocations", ""),
                    "example": item.get("example", ""),
                    "category": item.get("category") or "词汇",
                    "key_sentence": item["key_sentence"],
                }
            )
    if records:
        return records

    for line in text.splitlines():
        match = PLAIN_WORD_RE.match(line.strip())
        if not match:
            continue
        record = {
            "term": match.group("word").strip(),
            "phonetic": match.group("phon").strip("/") if match.group("phon") else "",
            "part_of_speech": match.group("pos").lower(),
            "explanation": match.group("meaning").strip(),
            "collocations": "",
            "example": "",
            "category": "词汇",
        }
        record["key_sentence"] = _card_line(record)
        records.append(record)
    if not records:
        raise ValueError(
            "没有解析到词典词条。请使用CSV/Excel模板，或按“word /音标/ v. 中文释义”每行一条整理。"
        )
    return records


def import_dictionary_records(
    records: list[dict[str, Any]],
    *,
    source_title: str,
    status: str = "待确认",
    subject_id: int | None = None,
) -> dict[str, int]:
    existing = {
        (
            str(item.get("term") or "").strip().lower(),
            str(item.get("category") or "").strip(),
        )
        for item in db.list_knowledge(subject_id=subject_id)
    }
    imported = 0
    skipped = 0
    for record in records:
        key = (
            str(record.get("term") or "").strip().lower(),
            str(record.get("category") or "词汇").strip(),
        )
        if not key[0] or key in existing:
            skipped += 1
            continue
        db.add_knowledge(
            material_id=None,
            term=record["term"],
            explanation=record["explanation"],
            key_sentence=record.get("key_sentence") or _card_line(record),
            source_title=source_title,
            source_kind="词典导入",
            status=status if status in {"待确认", "已确认"} else "待确认",
            category=record.get("category") or "词汇",
            phonetic=record.get("phonetic", ""),
            part_of_speech=record.get("part_of_speech", ""),
            collocations=record.get("collocations", ""),
            example=record.get("example", ""),
            subject_id=subject_id,
        )
        existing.add(key)
        imported += 1
    return {"imported": imported, "skipped": skipped}


def _parse_options(value: Any) -> list[str]:
    text = _clean(value)
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    if "|" in text:
        raw = [part.strip() for part in text.split("|") if part.strip()]
    elif "\n" in text:
        raw = [part.strip() for part in text.splitlines() if part.strip()]
    else:
        raw = re.split(r"\s{2,}", text)
    options: list[str] = []
    for index, item in enumerate(raw):
        if re.match(r"^[A-Da-d]\s*[\.、．:：]", item):
            options.append(item[0].upper() + ". " + re.sub(r"^[A-Da-d]\s*[\.、．:：]\s*", "", item))
        else:
            options.append(f"{'ABCD'[index % 4]}. {item}")
    return options


def _infer_qtype(stem: str, options: list[str], answer: str) -> str:
    if options:
        return "单项选择题"
    if "____" in stem or "________" in stem:
        return "填空题"
    if answer.strip().upper() in {"A", "B", "C", "D"}:
        return "单项选择题"
    return "简答题"


def _question_records_from_dataframe(frame: pd.DataFrame) -> list[dict[str, Any]]:
    mapping = _column_mapping(list(frame.columns), QUESTION_ALIASES)
    if "stem" not in mapping:
        return []
    records: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        stem = _clean(row.get(mapping.get("stem", ""), ""))
        if not stem:
            continue
        options = _parse_options(row.get(mapping.get("options", ""), ""))
        answer = _clean(row.get(mapping.get("answer", ""), ""))
        qtype = _clean(row.get(mapping.get("qtype", ""), "")) or _infer_qtype(
            stem, options, answer
        )
        records.append(
            {
                "qtype": qtype,
                "stem": stem,
                "options": options,
                "answer": answer or "未提供",
                "explanation": _clean(row.get(mapping.get("explanation", ""), ""))
                or "请结合参考资料复核。",
                "knowledge_point": _clean(row.get(mapping.get("knowledge_point", ""), "")),
                "difficulty": _clean(row.get(mapping.get("difficulty", ""), "")) or "基础",
                "source": _clean(row.get(mapping.get("source", ""), "")),
            }
        )
    return records


def parse_question_file(filename: str, data: bytes) -> list[dict[str, Any]]:
    suffix = Path(filename).suffix.lower()
    if suffix in TABLE_SUFFIXES:
        frame = _read_table(filename, data)
        records = _question_records_from_dataframe(frame)
        if not records:
            raise ValueError(
                "试卷表格至少需要“题干/stem”列，可参考模板。"
            )
        return records
    text, _, _ = extract_file_text(filename, data)
    records = parse_exam_text(text)
    if not records:
        raise ValueError(
            "没有解析到题目。文本题号请使用“1.”、“2.”，选项使用“A.”、“B.”，"
            "并填写“答案：”“解析：”“知识点：”。"
        )
    return records


def match_knowledge_id(
    knowledge_point: str, subject_id: int | None = None
) -> int | None:
    point = knowledge_point.strip().lower()
    if not point:
        return None
    cards = db.list_knowledge(subject_id=subject_id)
    cards.sort(key=lambda item: 0 if item.get("status") == "已确认" else 1)
    for card in cards:
        term = str(card.get("term") or "").strip().lower()
        if point == term:
            return int(card["id"])
    for card in cards:
        term = str(card.get("term") or "").strip().lower()
        if point and term and (point in term or term in point):
            return int(card["id"])
    return None


def import_question_records(
    records: list[dict[str, Any]],
    *,
    source_title: str,
    subject_id: int | None = None,
) -> dict[str, int]:
    existing_stems = {
        re.sub(r"\s+", "", str(item.get("stem") or "")).lower()
        for item in db.list_questions(subject_id=subject_id)
    }
    imported = 0
    skipped = 0
    linked = 0
    for record in records:
        stem_key = re.sub(r"\s+", "", str(record.get("stem") or "")).lower()
        if not stem_key or stem_key in existing_stems:
            skipped += 1
            continue
        knowledge_point = str(record.get("knowledge_point") or "").strip()
        knowledge_id = match_knowledge_id(
            knowledge_point, subject_id=subject_id
        )
        if knowledge_id:
            linked += 1
        source_parts = [part for part in (source_title, knowledge_point) if part]
        db.add_question(
            knowledge_id=knowledge_id,
            qtype=record.get("qtype") or "简答题",
            stem=record["stem"],
            options=record.get("options") or [],
            answer=record.get("answer") or "未提供",
            explanation=record.get("explanation") or "请结合参考资料复核。",
            source=" · ".join(source_parts),
            difficulty=record.get("difficulty") or "基础",
            subject_id=subject_id,
        )
        existing_stems.add(stem_key)
        imported += 1
    return {"imported": imported, "skipped": skipped, "linked": linked}
