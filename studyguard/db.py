from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

from .config import DATABASE_PATH, ensure_directories


SCHEMA = """
CREATE TABLE IF NOT EXISTS subjects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS materials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    title TEXT NOT NULL,
    kind TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT '文本',
    content TEXT NOT NULL,
    source_path TEXT DEFAULT '',
    ocr_meta TEXT DEFAULT '[]',
    trusted INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    material_id INTEGER,
    term TEXT NOT NULL,
    explanation TEXT NOT NULL,
    key_sentence TEXT NOT NULL,
    source_title TEXT DEFAULT '',
    source_kind TEXT DEFAULT '',
    category TEXT DEFAULT '',
    phonetic TEXT DEFAULT '',
    part_of_speech TEXT DEFAULT '',
    collocations TEXT DEFAULT '',
    example TEXT DEFAULT '',
    topic_id INTEGER DEFAULT 0,
    importance TEXT DEFAULT '一般了解',
    cluster_score REAL DEFAULT 0,
    generation_mode TEXT DEFAULT '规则抽取',
    source_ids TEXT DEFAULT '[]',
    source_page INTEGER DEFAULT 0,
    source_block_ids TEXT DEFAULT '[]',
    knowledge_type TEXT DEFAULT '待复核',
    needs_review INTEGER DEFAULT 0,
    status TEXT NOT NULL DEFAULT '待确认',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    textbook TEXT NOT NULL,
    note TEXT NOT NULL,
    aligned_textbook TEXT DEFAULT '',
    label INTEGER NOT NULL,
    diff_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    method TEXT NOT NULL,
    rule_details TEXT DEFAULT '[]',
    model_details TEXT DEFAULT '{}',
    status TEXT NOT NULL DEFAULT '待确认',
    basis TEXT DEFAULT '',
    nli_label TEXT DEFAULT '',
    similarity REAL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    knowledge_id INTEGER,
    qtype TEXT NOT NULL,
    stem TEXT NOT NULL,
    options TEXT DEFAULT '[]',
    answer TEXT NOT NULL,
    explanation TEXT NOT NULL,
    source TEXT DEFAULT '',
    difficulty TEXT DEFAULT '基础',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL,
    user_answer TEXT NOT NULL,
    is_correct INTEGER NOT NULL,
    score REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS wrongbook (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL UNIQUE,
    wrong_count INTEGER NOT NULL DEFAULT 1,
    last_wrong_at TEXT NOT NULL,
    mastered INTEGER NOT NULL DEFAULT 0,
    note TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    title TEXT NOT NULL,
    scope TEXT DEFAULT '',
    mode TEXT DEFAULT '',
    total_score REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id INTEGER NOT NULL,
    question_id INTEGER NOT NULL,
    score REAL NOT NULL DEFAULT 1,
    position INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS practice_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    material_id INTEGER NOT NULL,
    knowledge_id INTEGER NOT NULL,
    node_term TEXT DEFAULT '',
    batch_id TEXT DEFAULT '',
    qtype TEXT NOT NULL,
    stem TEXT NOT NULL,
    options TEXT DEFAULT '[]',
    answer TEXT NOT NULL,
    acceptable_answers TEXT DEFAULT '[]',
    explanation TEXT NOT NULL,
    source_evidence TEXT DEFAULT '',
    difficulty TEXT NOT NULL DEFAULT '基础',
    semantic_status TEXT DEFAULT '语义复核通过',
    semantic_score REAL DEFAULT 0,
    semantic_details TEXT DEFAULT '{}',
    model_name TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS practice_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    material_id INTEGER NOT NULL,
    question_id INTEGER NOT NULL,
    knowledge_id INTEGER NOT NULL,
    attempt_no INTEGER NOT NULL DEFAULT 1,
    user_answer TEXT NOT NULL,
    correct_answer TEXT NOT NULL,
    is_correct INTEGER NOT NULL,
    score REAL NOT NULL DEFAULT 0,
    error_type TEXT DEFAULT '',
    duration_seconds REAL NOT NULL DEFAULT 0,
    llm_feedback TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS practice_wrongbook (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    material_id INTEGER NOT NULL,
    question_id INTEGER NOT NULL UNIQUE,
    knowledge_id INTEGER NOT NULL,
    wrong_count INTEGER NOT NULL DEFAULT 1,
    last_error_type TEXT DEFAULT '',
    root_cause TEXT DEFAULT '',
    llm_feedback TEXT DEFAULT '',
    mastered INTEGER NOT NULL DEFAULT 0,
    last_wrong_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS practice_progress_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER,
    material_id INTEGER NOT NULL,
    report_text TEXT NOT NULL,
    stats_json TEXT DEFAULT '{}',
    model_name TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_practice_questions_subject
ON practice_questions(subject_id);
CREATE INDEX IF NOT EXISTS idx_practice_questions_material
ON practice_questions(material_id);
CREATE INDEX IF NOT EXISTS idx_practice_questions_knowledge
ON practice_questions(knowledge_id);
CREATE INDEX IF NOT EXISTS idx_practice_attempts_subject
ON practice_attempts(subject_id);
CREATE INDEX IF NOT EXISTS idx_practice_attempts_material
ON practice_attempts(material_id);
CREATE INDEX IF NOT EXISTS idx_practice_attempts_question
ON practice_attempts(question_id);
CREATE INDEX IF NOT EXISTS idx_practice_wrongbook_subject
ON practice_wrongbook(subject_id);
CREATE INDEX IF NOT EXISTS idx_practice_wrongbook_material
ON practice_wrongbook(material_id);
"""


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def connection() -> Iterator[sqlite3.Connection]:
    ensure_directories()
    conn = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    return {
        row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }


def _default_subject_id(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT id FROM subjects ORDER BY id LIMIT 1").fetchone()
    if row:
        return int(row["id"])
    cur = conn.execute(
        "INSERT INTO subjects(name, description, created_at) VALUES (?, ?, ?)",
        ("综合课程", "默认科目空间", now_text()),
    )
    return int(cur.lastrowid)


def _resolve_subject_id(
    conn: sqlite3.Connection, subject_id: int | None
) -> int:
    if subject_id is not None:
        exists = conn.execute(
            "SELECT id FROM subjects WHERE id = ?", (int(subject_id),)
        ).fetchone()
        if exists:
            return int(exists["id"])
    return _default_subject_id(conn)


def init_db() -> None:
    with connection() as conn:
        conn.executescript(SCHEMA)

        knowledge_columns = _column_names(conn, "knowledge")
        knowledge_migrations = {
            "subject_id": "INTEGER DEFAULT 0",
            "category": "TEXT DEFAULT ''",
            "phonetic": "TEXT DEFAULT ''",
            "part_of_speech": "TEXT DEFAULT ''",
            "collocations": "TEXT DEFAULT ''",
            "example": "TEXT DEFAULT ''",
            "topic_id": "INTEGER DEFAULT 0",
            "importance": "TEXT DEFAULT '一般了解'",
            "cluster_score": "REAL DEFAULT 0",
            "generation_mode": "TEXT DEFAULT '规则抽取'",
            "source_ids": "TEXT DEFAULT '[]'",
            "source_page": "INTEGER DEFAULT 0",
            "source_block_ids": "TEXT DEFAULT '[]'",
            "knowledge_type": "TEXT DEFAULT '待复核'",
            "needs_review": "INTEGER DEFAULT 0",
        }
        for column, definition in knowledge_migrations.items():
            if column not in knowledge_columns:
                conn.execute(
                    f"ALTER TABLE knowledge ADD COLUMN {column} {definition}"
                )

        practice_question_columns = _column_names(
            conn, "practice_questions"
        )
        if "node_term" not in practice_question_columns:
            conn.execute(
                "ALTER TABLE practice_questions "
                "ADD COLUMN node_term TEXT DEFAULT ''"
            )

        for table in ("materials", "checks", "questions"):
            if "subject_id" not in _column_names(conn, table):
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN subject_id INTEGER DEFAULT 0"
                )
        check_columns = _column_names(conn, "checks")
        if "basis" not in check_columns:
            conn.execute("ALTER TABLE checks ADD COLUMN basis TEXT DEFAULT ''")
        if "nli_label" not in check_columns:
            conn.execute("ALTER TABLE checks ADD COLUMN nli_label TEXT DEFAULT ''")
        if "similarity" not in check_columns:
            conn.execute("ALTER TABLE checks ADD COLUMN similarity REAL DEFAULT 0.0")
        if "trusted" not in _column_names(conn, "materials"):
            conn.execute(
                "ALTER TABLE materials ADD COLUMN trusted INTEGER NOT NULL DEFAULT 1"
            )

        conn.execute(
            "INSERT OR IGNORE INTO subjects(name, description, created_at) VALUES (?, ?, ?)",
            ("综合课程", "默认科目空间", now_text()),
        )
        default_subject = _default_subject_id(conn)
        for table in ("materials", "knowledge", "checks", "questions"):
            conn.execute(
                f"UPDATE {table} SET subject_id = ? "
                "WHERE subject_id IS NULL OR subject_id = 0",
                (default_subject,),
            )
        conn.execute(
            """
            UPDATE materials
            SET trusted = 0
            WHERE source_type LIKE '%文字识别%' OR source_type LIKE '%OCR%'
            """
        )
        conn.execute(
            """
            UPDATE materials
            SET trusted = 1
            WHERE trusted IS NULL
            """
        )
        _deduplicate_materials_in_connection(conn)
        conn.execute(
            """
            UPDATE knowledge
            SET status = '已确认'
            WHERE status = '待确认'
              AND material_id IN (
                  SELECT id FROM materials WHERE trusted = 1
              )
            """
        )
        for table in ("materials", "knowledge", "checks", "questions"):
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_subject "
                f"ON {table}(subject_id)"
            )


def clear_uploaded_learning_data() -> dict[str, int]:
    """Clear imported materials and derived records, preserving subjects.

    Training datasets, model artifacts and evaluation results live outside the
    SQLite database and are intentionally untouched.
    """
    tables = [
        "paper_questions",
        "papers",
        "wrongbook",
        "attempts",
        "questions",
        "practice_wrongbook",
        "practice_attempts",
        "practice_progress_reports",
        "practice_questions",
        "checks",
        "knowledge",
        "materials",
    ]
    removed: dict[str, int] = {}
    with connection() as conn:
        for table in tables:
            count = int(
                conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            )
            conn.execute(f"DELETE FROM {table}")
            removed[table] = count
        conn.execute(
            "DELETE FROM sqlite_sequence WHERE name IN (%s)"
            % ",".join("?" for _ in tables),
            tables,
        )
    return removed


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(row) for row in rows]


def list_subjects() -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute("SELECT * FROM subjects ORDER BY id").fetchall()
        return rows_to_dicts(rows)


def add_subject(name: str, description: str = "") -> int:
    name = name.strip()
    if not name:
        raise ValueError("科目名称不能为空。")
    with connection() as conn:
        existing = conn.execute(
            "SELECT id, description FROM subjects WHERE name = ?", (name,)
        ).fetchone()
        if existing:
            if description.strip():
                conn.execute(
                    "UPDATE subjects SET description = ? WHERE id = ?",
                    (description.strip(), existing["id"]),
                )
            return int(existing["id"])
        cur = conn.execute(
            "INSERT INTO subjects(name, description, created_at) VALUES (?, ?, ?)",
            (name, description.strip(), now_text()),
        )
        return int(cur.lastrowid)


def get_subject(subject_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM subjects WHERE id = ?", (subject_id,)
        ).fetchone()
        return dict(row) if row else None


def _normalized_material_content(content: str) -> str:
    """Normalize whitespace and compatibility glyphs for duplicate checks."""
    value = unicodedata.normalize("NFKC", str(content or ""))
    value = value.replace("\ufeff", "")
    return re.sub(r"\s+", "", value)


def _material_reference_score(
    conn: sqlite3.Connection, material_id: int
) -> int:
    """Prefer the duplicate with the most learning data when merging."""
    score = 0
    for table, weight in (
        ("knowledge", 5),
        ("practice_questions", 3),
        ("practice_attempts", 2),
        ("practice_wrongbook", 2),
        ("practice_progress_reports", 1),
    ):
        row = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE material_id = ?",
            (int(material_id),),
        ).fetchone()
        score += int(row[0] or 0) * weight
    return score


def _deduplicate_materials_in_connection(
    conn: sqlite3.Connection,
) -> dict[str, int]:
    """Merge materials with the same subject, kind and normalized content."""
    rows = conn.execute(
        "SELECT id, subject_id, kind, content FROM materials ORDER BY id"
    ).fetchall()
    groups: dict[tuple[int, str, str], list[int]] = {}
    for row in rows:
        key = (
            int(row["subject_id"] or 0),
            str(row["kind"] or ""),
            _normalized_material_content(row["content"]),
        )
        groups.setdefault(key, []).append(int(row["id"]))

    removed = 0
    affected_groups = 0
    for ids in groups.values():
        if len(ids) <= 1:
            continue
        affected_groups += 1
        keeper = max(
            ids,
            key=lambda material_id: (
                _material_reference_score(conn, material_id),
                -material_id,
            ),
        )
        for duplicate_id in ids:
            if duplicate_id == keeper:
                continue
            for table in (
                "knowledge",
                "practice_questions",
                "practice_attempts",
                "practice_wrongbook",
                "practice_progress_reports",
            ):
                conn.execute(
                    f"UPDATE {table} SET material_id = ? "
                    "WHERE material_id = ?",
                    (int(keeper), int(duplicate_id)),
                )
            conn.execute(
                "DELETE FROM materials WHERE id = ?",
                (int(duplicate_id),),
            )
            removed += 1
    return {
        "groups": affected_groups,
        "removed": removed,
    }


def deduplicate_materials() -> dict[str, int]:
    """Remove historical duplicate materials and merge their linked rows."""
    with connection() as conn:
        return _deduplicate_materials_in_connection(conn)


def add_material(
    title: str,
    kind: str,
    content: str,
    source_type: str = "文本",
    source_path: str = "",
    ocr_meta: list[dict[str, Any]] | None = None,
    subject_id: int | None = None,
    trusted: bool | None = None,
) -> int:
    with connection() as conn:
        resolved_subject = _resolve_subject_id(conn, subject_id)
        normalized_content = _normalized_material_content(content)
        if normalized_content:
            existing_rows = conn.execute(
                "SELECT id, content FROM materials "
                "WHERE subject_id = ? AND kind = ? ORDER BY id",
                (resolved_subject, kind),
            ).fetchall()
            for existing in existing_rows:
                if (
                    _normalized_material_content(existing["content"])
                    == normalized_content
                ):
                    return int(existing["id"])
        if trusted is None:
            trusted = not (
                "文字识别" in source_type or "OCR" in source_type.upper()
            )
        cur = conn.execute(
            """
            INSERT INTO materials(
                subject_id, title, kind, source_type, content,
                source_path, ocr_meta, trusted, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_subject,
                title,
                kind,
                source_type,
                content,
                source_path,
                json.dumps(ocr_meta or [], ensure_ascii=False),
                int(bool(trusted)),
                now_text(),
            ),
        )
        return int(cur.lastrowid)


def list_materials(
    kind: str | None = None, subject_id: int | None = None
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if kind:
        clauses.append("kind = ?")
        params.append(kind)
    if subject_id is not None:
        clauses.append("subject_id = ?")
        params.append(int(subject_id))
    sql = "SELECT * FROM materials"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC"
    with connection() as conn:
        return rows_to_dicts(conn.execute(sql, params).fetchall())


def get_material(material_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM materials WHERE id = ?", (material_id,)
        ).fetchone()
        return dict(row) if row else None


def _delete_material_learning_records(
    conn: sqlite3.Connection,
    material_id: int,
) -> dict[str, int]:
    """Delete generated/learning rows for a material inside one transaction."""
    material_id = int(material_id)
    removed: dict[str, int] = {}

    question_rows = conn.execute(
        """
        SELECT q.id
        FROM questions q
        JOIN knowledge k ON k.id = q.knowledge_id
        WHERE k.material_id = ?
        """,
        (material_id,),
    ).fetchall()
    question_ids = [int(row["id"]) for row in question_rows]
    if question_ids:
        placeholders = ",".join("?" for _ in question_ids)
        for table in ("paper_questions", "wrongbook", "attempts"):
            cur = conn.execute(
                f"DELETE FROM {table} "
                f"WHERE question_id IN ({placeholders})",
                question_ids,
            )
            removed[table] = int(cur.rowcount or 0)
        cur = conn.execute(
            f"DELETE FROM questions WHERE id IN ({placeholders})",
            question_ids,
        )
        removed["questions"] = int(cur.rowcount or 0)

    for table in (
        "practice_wrongbook",
        "practice_attempts",
        "practice_progress_reports",
        "practice_questions",
    ):
        cur = conn.execute(
            f"DELETE FROM {table} WHERE material_id = ?",
            (material_id,),
        )
        removed[table] = int(cur.rowcount or 0)

    cur = conn.execute(
        "DELETE FROM knowledge WHERE material_id = ?",
        (material_id,),
    )
    removed["knowledge"] = int(cur.rowcount or 0)
    return removed


def delete_knowledge_for_material(material_id: int) -> dict[str, int]:
    """Delete a generated knowledge tree while keeping its source material."""
    with connection() as conn:
        return _delete_material_learning_records(conn, material_id)


def delete_material(material_id: int) -> None:
    """Delete a material and every generated or practice-linked record."""
    with connection() as conn:
        _delete_material_learning_records(conn, material_id)
        conn.execute(
            "DELETE FROM materials WHERE id = ?",
            (int(material_id),),
        )


def rename_material(material_id: int, title: str) -> None:
    """Rename the generated knowledge tree shown in the notebook."""
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("知识树名称不能为空。")
    with connection() as conn:
        conn.execute(
            "UPDATE materials SET title = ? WHERE id = ?",
            (clean_title[:120], int(material_id)),
        )
        conn.execute(
            "UPDATE knowledge SET source_title = ? WHERE material_id = ?",
            (clean_title[:120], int(material_id)),
        )


def move_material_to_subject(material_id: int, subject_id: int) -> None:
    with connection() as conn:
        resolved_subject = _resolve_subject_id(conn, subject_id)
        conn.execute(
            "UPDATE materials SET subject_id = ? WHERE id = ?",
            (resolved_subject, material_id),
        )
        conn.execute(
            "UPDATE knowledge SET subject_id = ? WHERE material_id = ?",
            (resolved_subject, material_id),
        )
        conn.execute(
            """
            UPDATE questions
            SET subject_id = ?
            WHERE knowledge_id IN (
                SELECT id FROM knowledge WHERE material_id = ?
            )
            """,
            (resolved_subject, material_id),
        )
        for table in (
            "practice_questions",
            "practice_attempts",
            "practice_wrongbook",
            "practice_progress_reports",
        ):
            conn.execute(
                f"UPDATE {table} SET subject_id = ? WHERE material_id = ?",
                (resolved_subject, material_id),
            )


def replace_knowledge_for_material(
    material_id: int,
    source_title: str,
    source_kind: str,
    items: list[dict[str, Any]],
) -> list[int]:
    ids: list[int] = []
    with connection() as conn:
        material = conn.execute(
            "SELECT subject_id, trusted FROM materials WHERE id = ?", (material_id,)
        ).fetchone()
        subject_id = (
            int(material["subject_id"])
            if material and material["subject_id"]
            else _default_subject_id(conn)
        )
        initial_status = (
            "已确认"
            if not material or int(material["trusted"] or 0) == 1
            else "待确认"
        )
        _delete_material_learning_records(conn, material_id)
        for item in items:
            cur = conn.execute(
                """
                INSERT INTO knowledge(
                    subject_id, material_id, term, explanation, key_sentence,
                    source_title, source_kind, category, phonetic,
                    part_of_speech, collocations, example, topic_id,
                    importance, cluster_score, generation_mode, source_ids,
                    source_page, source_block_ids, knowledge_type,
                    needs_review, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    subject_id,
                    material_id,
                    item["term"],
                    item["explanation"],
                    item["key_sentence"],
                    source_title,
                    source_kind,
                    item.get("category", ""),
                    item.get("phonetic", ""),
                    item.get("part_of_speech", ""),
                    item.get("collocations", ""),
                    item.get("example", ""),
                    int(item.get("topic_id") or 0),
                    item.get("importance") or "一般了解",
                    float(item.get("cluster_score") or 0),
                    item.get("generation_mode") or "规则抽取",
                    (
                        json.dumps(
                            item.get("source_ids") or [],
                            ensure_ascii=False,
                        )
                        if isinstance(item.get("source_ids"), list)
                        else str(item.get("source_ids") or "[]")
                    ),
                    int(item.get("source_page") or 0),
                    (
                        json.dumps(
                            item.get("source_block_ids") or [],
                            ensure_ascii=False,
                        )
                        if isinstance(item.get("source_block_ids"), list)
                        else str(item.get("source_block_ids") or "[]")
                    ),
                    item.get("knowledge_type") or "待复核",
                    int(bool(item.get("needs_review"))),
                    initial_status,
                    now_text(),
                ),
            )
            ids.append(int(cur.lastrowid))
    return ids


def add_knowledge(
    material_id: int | None,
    term: str,
    explanation: str,
    key_sentence: str,
    source_title: str = "",
    source_kind: str = "",
    status: str = "待确认",
    category: str = "",
    phonetic: str = "",
    part_of_speech: str = "",
    collocations: str = "",
    example: str = "",
    subject_id: int | None = None,
    topic_id: int = 0,
    importance: str = "一般了解",
    cluster_score: float = 0.0,
    generation_mode: str = "规则抽取",
    source_ids: list[str] | None = None,
    source_page: int = 0,
    source_block_ids: list[str] | None = None,
    knowledge_type: str = "待复核",
    needs_review: bool = False,
) -> int:
    with connection() as conn:
        resolved_subject = subject_id
        if resolved_subject is None and material_id is not None:
            material = conn.execute(
                "SELECT subject_id FROM materials WHERE id = ?", (material_id,)
            ).fetchone()
            if material:
                resolved_subject = int(material["subject_id"])
        resolved_subject = _resolve_subject_id(conn, resolved_subject)
        cur = conn.execute(
            """
            INSERT INTO knowledge(
                subject_id, material_id, term, explanation, key_sentence,
                source_title, source_kind, category, phonetic,
                part_of_speech, collocations, example, topic_id,
                importance, cluster_score, generation_mode, source_ids,
                source_page, source_block_ids, knowledge_type, needs_review,
                status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_subject,
                material_id,
                term,
                explanation,
                key_sentence,
                source_title,
                source_kind,
                category,
                phonetic,
                part_of_speech,
                collocations,
                example,
                int(topic_id or 0),
                importance or "一般了解",
                float(cluster_score or 0),
                generation_mode or "规则抽取",
                json.dumps(source_ids or [], ensure_ascii=False),
                int(source_page or 0),
                json.dumps(source_block_ids or [], ensure_ascii=False),
                knowledge_type or "待复核",
                int(bool(needs_review)),
                status,
                now_text(),
            ),
        )
        return int(cur.lastrowid)


def list_knowledge(
    status: str | None = None, subject_id: int | None = None
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if subject_id is not None:
        clauses.append("subject_id = ?")
        params.append(int(subject_id))
    sql = "SELECT * FROM knowledge"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC"
    with connection() as conn:
        return rows_to_dicts(conn.execute(sql, params).fetchall())


def get_knowledge(knowledge_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM knowledge WHERE id = ?", (knowledge_id,)
        ).fetchone()
        return dict(row) if row else None


def update_knowledge(
    knowledge_id: int,
    *,
    status: str | None = None,
    explanation: str | None = None,
    term: str | None = None,
    category: str | None = None,
    phonetic: str | None = None,
    part_of_speech: str | None = None,
    collocations: str | None = None,
    example: str | None = None,
    subject_id: int | None = None,
    topic_id: int | None = None,
    importance: str | None = None,
    cluster_score: float | None = None,
    generation_mode: str | None = None,
    source_ids: list[str] | None = None,
    source_page: int | None = None,
    source_block_ids: list[str] | None = None,
    knowledge_type: str | None = None,
    needs_review: bool | None = None,
) -> None:
    fields: list[str] = []
    values: list[Any] = []
    for column, value in (
        ("status", status),
        ("explanation", explanation),
        ("term", term),
        ("category", category),
        ("phonetic", phonetic),
        ("part_of_speech", part_of_speech),
        ("collocations", collocations),
        ("example", example),
        ("subject_id", subject_id),
        ("topic_id", topic_id),
        ("importance", importance),
        ("cluster_score", cluster_score),
        ("generation_mode", generation_mode),
        (
            "source_ids",
            (
                json.dumps(source_ids, ensure_ascii=False)
                if source_ids is not None
                else None
            ),
        ),
        ("source_page", source_page),
        (
            "source_block_ids",
            (
                json.dumps(source_block_ids, ensure_ascii=False)
                if source_block_ids is not None
                else None
            ),
        ),
        ("knowledge_type", knowledge_type),
        (
            "needs_review",
            int(bool(needs_review)) if needs_review is not None else None,
        ),
    ):
        if value is not None:
            fields.append(f"{column} = ?")
            values.append(value)
    if not fields:
        return
    values.append(knowledge_id)
    with connection() as conn:
        conn.execute(
            f"UPDATE knowledge SET {', '.join(fields)} WHERE id = ?", values
        )


def delete_knowledge(knowledge_id: int) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM knowledge WHERE id = ?", (knowledge_id,))


def add_check(
    textbook: str,
    note: str,
    aligned_textbook: str,
    label: int,
    diff_type: str,
    confidence: float,
    method: str,
    rule_details: list[dict[str, Any]],
    model_details: dict[str, Any],
    status: str = "待确认",
    subject_id: int | None = None,
    basis: str = "",
    nli_label: str = "",
    similarity: float = 0.0,
) -> int:
    with connection() as conn:
        resolved_subject = _resolve_subject_id(conn, subject_id)
        cur = conn.execute(
            """
            INSERT INTO checks(
                subject_id, textbook, note, aligned_textbook, label, diff_type,
                confidence, method, rule_details, model_details, basis, nli_label,
                similarity, status, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_subject,
                textbook,
                note,
                aligned_textbook,
                int(label),
                diff_type,
                float(confidence),
                method,
                json.dumps(rule_details, ensure_ascii=False),
                json.dumps(model_details, ensure_ascii=False),
                basis,
                nli_label,
                float(similarity),
                status,
                now_text(),
            ),
        )
        return int(cur.lastrowid)



def list_checks(
    status: str | None = None, subject_id: int | None = None
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if subject_id is not None:
        clauses.append("subject_id = ?")
        params.append(int(subject_id))
    sql = "SELECT * FROM checks"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC"
    with connection() as conn:
        result = rows_to_dicts(conn.execute(sql, params).fetchall())
        for row in result:
            row["rule_details"] = json.loads(row.get("rule_details") or "[]")
            row["model_details"] = json.loads(row.get("model_details") or "{}")
        return result


def update_check_status(check_id: int, status: str) -> None:
    with connection() as conn:
        conn.execute(
            "UPDATE checks SET status = ? WHERE id = ?", (status, check_id)
        )


def clear_checks(subject_id: int | None = None) -> None:
    with connection() as conn:
        if subject_id is None:
            conn.execute("DELETE FROM checks")
        else:
            conn.execute(
                "DELETE FROM checks WHERE subject_id = ?", (int(subject_id),)
            )


def add_question(
    knowledge_id: int | None,
    qtype: str,
    stem: str,
    options: list[str],
    answer: str,
    explanation: str,
    source: str = "",
    difficulty: str = "基础",
    subject_id: int | None = None,
) -> int:
    with connection() as conn:
        resolved_subject = subject_id
        if resolved_subject is None and knowledge_id is not None:
            knowledge = conn.execute(
                "SELECT subject_id FROM knowledge WHERE id = ?", (knowledge_id,)
            ).fetchone()
            if knowledge:
                resolved_subject = int(knowledge["subject_id"])
        resolved_subject = _resolve_subject_id(conn, resolved_subject)
        cur = conn.execute(
            """
            INSERT INTO questions(
                subject_id, knowledge_id, qtype, stem, options, answer,
                explanation, source, difficulty, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_subject,
                knowledge_id,
                qtype,
                stem,
                json.dumps(options, ensure_ascii=False),
                answer,
                explanation,
                source,
                difficulty,
                now_text(),
            ),
        )
        return int(cur.lastrowid)


def list_questions(
    qtype: str | None = None, subject_id: int | None = None
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if qtype:
        clauses.append("qtype = ?")
        params.append(qtype)
    if subject_id is not None:
        clauses.append("subject_id = ?")
        params.append(int(subject_id))
    sql = "SELECT * FROM questions"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC"
    with connection() as conn:
        result = rows_to_dicts(conn.execute(sql, params).fetchall())
        for row in result:
            row["options"] = json.loads(row.get("options") or "[]")
        return result


def get_question(question_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM questions WHERE id = ?", (question_id,)
        ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["options"] = json.loads(result.get("options") or "[]")
        return result


def delete_question(question_id: int) -> None:
    with connection() as conn:
        conn.execute("DELETE FROM questions WHERE id = ?", (question_id,))


def update_question_content(
    question_id: int,
    *,
    stem: str,
    options: list[str],
    answer: str,
    explanation: str,
    source: str,
    difficulty: str,
) -> None:
    with connection() as conn:
        conn.execute(
            """
            UPDATE questions
            SET stem = ?, options = ?, answer = ?, explanation = ?,
                source = ?, difficulty = ?
            WHERE id = ?
            """,
            (
                stem,
                json.dumps(options, ensure_ascii=False),
                answer,
                explanation,
                source,
                difficulty,
                question_id,
            ),
        )


def record_attempt(
    question_id: int, user_answer: str, is_correct: bool, score: float
) -> None:
    timestamp = now_text()
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO attempts(question_id, user_answer, is_correct, score, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (question_id, user_answer, int(is_correct), float(score), timestamp),
        )
        if not is_correct:
            existing = conn.execute(
                "SELECT id FROM wrongbook WHERE question_id = ?",
                (question_id,),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE wrongbook
                    SET wrong_count = wrong_count + 1, last_wrong_at = ?, mastered = 0
                    WHERE question_id = ?
                    """,
                    (timestamp, question_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO wrongbook(question_id, wrong_count, last_wrong_at, mastered)
                    VALUES (?, 1, ?, 0)
                    """,
                    (question_id, timestamp),
                )
        else:
            conn.execute(
                "UPDATE wrongbook SET mastered = 1 WHERE question_id = ?",
                (question_id,),
            )


def list_attempts() -> list[dict[str, Any]]:
    with connection() as conn:
        rows = conn.execute("SELECT * FROM attempts ORDER BY id DESC").fetchall()
        return rows_to_dicts(rows)


def list_wrongbook(
    include_mastered: bool = False, subject_id: int | None = None
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if not include_mastered:
        clauses.append("w.mastered = 0")
    if subject_id is not None:
        clauses.append("q.subject_id = ?")
        params.append(int(subject_id))
    sql = """
        SELECT w.*, q.qtype, q.stem, q.options, q.answer, q.explanation,
               q.source, q.knowledge_id, q.subject_id
        FROM wrongbook w
        JOIN questions q ON q.id = w.question_id
    """
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY w.last_wrong_at DESC, w.wrong_count DESC"
    with connection() as conn:
        result = rows_to_dicts(conn.execute(sql, params).fetchall())
        for row in result:
            row["options"] = json.loads(row.get("options") or "[]")
        return result


def add_practice_question(
    *,
    material_id: int,
    knowledge_id: int,
    qtype: str,
    stem: str,
    options: list[str] | None = None,
    answer: str,
    acceptable_answers: list[str] | None = None,
    explanation: str,
    source_evidence: str = "",
    difficulty: str = "基础",
    semantic_status: str = "语义复核通过",
    semantic_score: float = 0.0,
    semantic_details: dict[str, Any] | None = None,
    model_name: str = "",
    batch_id: str = "",
    node_term: str = "",
    subject_id: int | None = None,
) -> int:
    """Persist one LLM question only after it passed scope/semantic checks."""
    with connection() as conn:
        resolved_subject = subject_id
        node_term = ""
        if resolved_subject is None:
            row = conn.execute(
                "SELECT subject_id, term FROM knowledge WHERE id = ?",
                (int(knowledge_id),),
            ).fetchone()
            if row:
                resolved_subject = int(row["subject_id"])
                node_term = str(row["term"] or "")
        elif not node_term:
            row = conn.execute(
                "SELECT term FROM knowledge WHERE id = ?",
                (int(knowledge_id),),
            ).fetchone()
            if row:
                node_term = str(row["term"] or "")
        resolved_subject = _resolve_subject_id(conn, resolved_subject)
        cur = conn.execute(
            """
            INSERT INTO practice_questions(
                subject_id, material_id, knowledge_id, node_term, batch_id,
                qtype, stem,
                options, answer, acceptable_answers, explanation,
                source_evidence, difficulty, semantic_status, semantic_score,
                semantic_details, model_name, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_subject,
                int(material_id),
                int(knowledge_id),
                node_term,
                str(batch_id or ""),
                str(qtype),
                str(stem),
                json.dumps(options or [], ensure_ascii=False),
                str(answer),
                json.dumps(acceptable_answers or [answer], ensure_ascii=False),
                str(explanation),
                str(source_evidence or ""),
                str(difficulty or "基础"),
                str(semantic_status or "语义复核通过"),
                float(semantic_score or 0.0),
                json.dumps(semantic_details or {}, ensure_ascii=False),
                str(model_name or ""),
                now_text(),
            ),
        )
        return int(cur.lastrowid)


def _decode_practice_question(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for field, fallback in (
        ("options", []),
        ("acceptable_answers", []),
        ("semantic_details", {}),
    ):
        raw = result.get(field)
        if isinstance(raw, (list, dict)):
            continue
        try:
            result[field] = json.loads(raw or json.dumps(fallback))
        except json.JSONDecodeError:
            result[field] = fallback
    return result


def list_practice_questions(
    *,
    subject_id: int | None = None,
    material_id: int | None = None,
    knowledge_id: int | None = None,
    batch_id: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    for field, value in (
        ("subject_id", subject_id),
        ("material_id", material_id),
        ("knowledge_id", knowledge_id),
        ("batch_id", batch_id),
    ):
        if value is not None:
            clauses.append(f"{field} = ?")
            params.append(int(value) if field != "batch_id" else str(value))
    sql = "SELECT * FROM practice_questions"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(max(int(limit), 0))
    with connection() as conn:
        rows = conn.execute(sql, params).fetchall()
        return [_decode_practice_question(row) for row in rows]


def get_practice_question(question_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        row = conn.execute(
            "SELECT * FROM practice_questions WHERE id = ?",
            (int(question_id),),
        ).fetchone()
        return _decode_practice_question(row) if row else None


def record_practice_attempt(
    *,
    question_id: int,
    user_answer: str,
    is_correct: bool,
    score: float,
    error_type: str = "",
    duration_seconds: float = 0.0,
    llm_feedback: str = "",
    root_cause: str = "",
) -> dict[str, Any]:
    """Append an immutable attempt and update the derived wrong-book view."""
    timestamp = now_text()
    with connection() as conn:
        question = conn.execute(
            "SELECT * FROM practice_questions WHERE id = ?",
            (int(question_id),),
        ).fetchone()
        if not question:
            raise ValueError("练习题不存在。")
        attempt_no = (
            int(
                conn.execute(
                    "SELECT COUNT(*) FROM practice_attempts WHERE question_id = ?",
                    (int(question_id),),
                ).fetchone()[0]
            )
            + 1
        )
        resolved_subject = _resolve_subject_id(
            conn, question["subject_id"]
        )
        cur = conn.execute(
            """
            INSERT INTO practice_attempts(
                subject_id, material_id, question_id, knowledge_id, attempt_no,
                user_answer, correct_answer, is_correct, score, error_type,
                duration_seconds, llm_feedback, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_subject,
                int(question["material_id"]),
                int(question_id),
                int(question["knowledge_id"]),
                attempt_no,
                str(user_answer or ""),
                str(question["answer"] or ""),
                int(bool(is_correct)),
                float(score or 0.0),
                str(error_type or ""),
                max(float(duration_seconds or 0.0), 0.0),
                str(llm_feedback or ""),
                timestamp,
            ),
        )
        if is_correct:
            conn.execute(
                """
                UPDATE practice_wrongbook
                SET mastered = 1, updated_at = ?
                WHERE question_id = ?
                """,
                (timestamp, int(question_id)),
            )
        else:
            conn.execute(
                """
                INSERT INTO practice_wrongbook(
                    subject_id, material_id, question_id, knowledge_id,
                    wrong_count, last_error_type, root_cause, llm_feedback,
                    mastered, last_wrong_at, updated_at
                )
                VALUES (?, ?, ?, ?, 1, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(question_id) DO UPDATE SET
                    wrong_count = practice_wrongbook.wrong_count + 1,
                    last_error_type = excluded.last_error_type,
                    root_cause = CASE
                        WHEN (
                            excluded.root_cause = ''
                            OR excluded.root_cause = excluded.last_error_type
                        ) AND practice_wrongbook.root_cause <> ''
                        THEN practice_wrongbook.root_cause
                        ELSE excluded.root_cause
                    END,
                    llm_feedback = CASE
                        WHEN excluded.llm_feedback <> ''
                        THEN excluded.llm_feedback
                        ELSE practice_wrongbook.llm_feedback
                    END,
                    mastered = 0,
                    last_wrong_at = excluded.last_wrong_at,
                    updated_at = excluded.updated_at
                """,
                (
                    resolved_subject,
                    int(question["material_id"]),
                    int(question_id),
                    int(question["knowledge_id"]),
                    str(error_type or "待分析"),
                    str(root_cause or error_type or "待分析"),
                    str(llm_feedback or ""),
                    timestamp,
                    timestamp,
                ),
            )
        return {
            "id": int(cur.lastrowid),
            "attempt_no": attempt_no,
            "created_at": timestamp,
        }


def list_practice_attempts(
    *,
    subject_id: int | None = None,
    material_id: int | None = None,
    knowledge_id: int | None = None,
    question_id: int | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    for field, value in (
        ("a.subject_id", subject_id),
        ("a.material_id", material_id),
        ("a.knowledge_id", knowledge_id),
        ("a.question_id", question_id),
    ):
        if value is not None:
            clauses.append(f"{field} = ?")
            params.append(int(value))
    sql = """
        SELECT a.*, q.qtype, q.stem, q.difficulty, q.options,
               q.answer AS current_answer,
               COALESCE(k.term, q.node_term, '') AS node_term,
               k.category AS node_category
        FROM practice_attempts a
        LEFT JOIN practice_questions q ON q.id = a.question_id
        LEFT JOIN knowledge k ON k.id = a.knowledge_id
    """
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY a.id ASC"
    with connection() as conn:
        rows = rows_to_dicts(conn.execute(sql, params).fetchall())
        for row in rows:
            try:
                row["options"] = json.loads(row.get("options") or "[]")
            except json.JSONDecodeError:
                row["options"] = []
        return rows


def list_practice_wrongbook(
    *,
    subject_id: int | None = None,
    material_id: int | None = None,
    include_mastered: bool = False,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if not include_mastered:
        clauses.append("w.mastered = 0")
    if subject_id is not None:
        clauses.append("w.subject_id = ?")
        params.append(int(subject_id))
    if material_id is not None:
        clauses.append("w.material_id = ?")
        params.append(int(material_id))
    sql = """
        SELECT w.*, q.qtype, q.stem, q.options, q.answer,
               q.acceptable_answers, q.explanation, q.source_evidence,
               q.difficulty, q.semantic_status, q.model_name,
               COALESCE(k.term, q.node_term, '') AS node_term,
               k.category AS node_category
        FROM practice_wrongbook w
        JOIN practice_questions q ON q.id = w.question_id
        LEFT JOIN knowledge k ON k.id = w.knowledge_id
    """
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += (
        " ORDER BY w.mastered ASC, w.wrong_count DESC, "
        "w.last_wrong_at DESC"
    )
    with connection() as conn:
        rows = rows_to_dicts(conn.execute(sql, params).fetchall())
        result: list[dict[str, Any]] = []
        for row in rows:
            try:
                row["options"] = json.loads(row.get("options") or "[]")
            except json.JSONDecodeError:
                row["options"] = []
            try:
                row["acceptable_answers"] = json.loads(
                    row.get("acceptable_answers") or "[]"
                )
            except json.JSONDecodeError:
                row["acceptable_answers"] = []
            result.append(row)
        return result


def mark_practice_wrong_mastered(
    question_id: int,
    mastered: bool = True,
) -> None:
    with connection() as conn:
        conn.execute(
            """
            UPDATE practice_wrongbook
            SET mastered = ?, updated_at = ?
            WHERE question_id = ?
            """,
            (int(bool(mastered)), now_text(), int(question_id)),
        )


def add_practice_progress_report(
    *,
    subject_id: int | None,
    material_id: int,
    report_text: str,
    stats: dict[str, Any],
    model_name: str = "",
) -> int:
    with connection() as conn:
        resolved_subject = _resolve_subject_id(conn, subject_id)
        cur = conn.execute(
            """
            INSERT INTO practice_progress_reports(
                subject_id, material_id, report_text, stats_json,
                model_name, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_subject,
                int(material_id),
                str(report_text),
                json.dumps(stats, ensure_ascii=False),
                str(model_name or ""),
                now_text(),
            ),
        )
        return int(cur.lastrowid)


def list_practice_progress_reports(
    *,
    subject_id: int | None = None,
    material_id: int | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if subject_id is not None:
        clauses.append("subject_id = ?")
        params.append(int(subject_id))
    if material_id is not None:
        clauses.append("material_id = ?")
        params.append(int(material_id))
    sql = "SELECT * FROM practice_progress_reports"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(max(int(limit), 0))
    with connection() as conn:
        rows = rows_to_dicts(conn.execute(sql, params).fetchall())
        for row in rows:
            try:
                row["stats"] = json.loads(row.get("stats_json") or "{}")
            except json.JSONDecodeError:
                row["stats"] = {}
        return rows


def mark_wrongbook_mastered(question_id: int, mastered: bool = True) -> None:
    with connection() as conn:
        conn.execute(
            "UPDATE wrongbook SET mastered = ? WHERE question_id = ?",
            (int(mastered), question_id),
        )


def add_paper(
    subject_id: int | None,
    title: str,
    scope: str,
    mode: str,
    items: list[tuple[int, float]],
) -> int:
    total_score = sum(float(score) for _, score in items)
    with connection() as conn:
        resolved_subject = _resolve_subject_id(conn, subject_id)
        cur = conn.execute(
            """
            INSERT INTO papers(subject_id, title, scope, mode, total_score, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                resolved_subject,
                title,
                scope,
                mode,
                total_score,
                now_text(),
            ),
        )
        paper_id = int(cur.lastrowid)
        for position, (question_id, score) in enumerate(items, start=1):
            conn.execute(
                """
                INSERT INTO paper_questions(paper_id, question_id, score, position)
                VALUES (?, ?, ?, ?)
                """,
                (paper_id, question_id, float(score), position),
            )
        return paper_id


def list_papers(subject_id: int | None = None) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if subject_id is not None:
        clauses.append("subject_id = ?")
        params.append(int(subject_id))
    sql = "SELECT * FROM papers"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC"
    with connection() as conn:
        return rows_to_dicts(conn.execute(sql, params).fetchall())


def get_paper(paper_id: int) -> dict[str, Any] | None:
    with connection() as conn:
        paper = conn.execute(
            "SELECT * FROM papers WHERE id = ?", (paper_id,)
        ).fetchone()
        if not paper:
            return None
        result = dict(paper)
        rows = conn.execute(
            """
            SELECT pq.score AS paper_score, pq.position,
                   q.id AS question_id, q.qtype, q.stem, q.options,
                   q.answer, q.explanation, q.source, q.knowledge_id,
                   q.subject_id
            FROM paper_questions pq
            JOIN questions q ON q.id = pq.question_id
            WHERE pq.paper_id = ?
            ORDER BY pq.position
            """,
            (paper_id,),
        ).fetchall()
        items = rows_to_dicts(rows)
        for item in items:
            item["options"] = json.loads(item.get("options") or "[]")
        result["items"] = items
        return result


def dashboard_stats(subject_id: int | None = None) -> dict[str, int]:
    with connection() as conn:
        def count(table: str, conditions: list[str] | None = None) -> int:
            clauses = list(conditions or [])
            params: list[Any] = []
            if subject_id is not None and table != "wrongbook":
                clauses.append("subject_id = ?")
                params.append(int(subject_id))
            sql = f"SELECT COUNT(*) FROM {table}"
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            return int(conn.execute(sql, params).fetchone()[0])

        if subject_id is None:
            wrong = int(
                conn.execute(
                    "SELECT COUNT(*) FROM wrongbook WHERE mastered = 0"
                ).fetchone()[0]
            )
        else:
            wrong = int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM wrongbook w
                    JOIN questions q ON q.id = w.question_id
                    WHERE w.mastered = 0 AND q.subject_id = ?
                    """,
                    (int(subject_id),),
                ).fetchone()[0]
            )
        return {
            "materials": count("materials"),
            "knowledge": count("knowledge"),
            "knowledge_confirmed": count("knowledge", ["status = '已确认'"]),
            "checks": count("checks"),
            "checks_suspicious": count("checks", ["label = 1"]),
            "checks_pending": count("checks", ["status = '待确认'"]),
            "questions": count("questions"),
            "wrong": wrong,
        }
