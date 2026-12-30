import unittest
import uuid
from pathlib import Path

from studyguard import db


class MaterialDedupTest(unittest.TestCase):
    def setUp(self):
        self.original_path = db.DATABASE_PATH
        runtime_dir = Path(__file__).resolve().parents[1] / "runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        test_db = runtime_dir / f"material_dedup_{uuid.uuid4().hex}.db"
        self.addCleanup(test_db.unlink, missing_ok=True)
        db.DATABASE_PATH = test_db
        db.init_db()

    def tearDown(self):
        db.DATABASE_PATH = self.original_path

    def test_add_material_reuses_same_subject_kind_and_content(self):
        subject_id = db.list_subjects()[0]["id"]
        first = db.add_material(
            "重复资料",
            "教材",
            "栈是后进先出的线性表。",
            subject_id=subject_id,
        )
        second = db.add_material(
            "另一标题",
            "教材",
            "  栈是后进先出的线性表。\n",
            subject_id=subject_id,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(db.list_materials()), 1)

        note_id = db.add_material(
            "同名笔记",
            "笔记",
            "栈是后进先出的线性表。",
            subject_id=subject_id,
        )
        other_subject = db.add_subject("其他课程")
        other_id = db.add_material(
            "其他课程教材",
            "教材",
            "栈是后进先出的线性表。",
            subject_id=other_subject,
        )
        self.assertEqual(len({first, note_id, other_id}), 3)

    def test_historical_duplicates_merge_without_losing_knowledge(self):
        subject_id = db.list_subjects()[0]["id"]
        timestamp = db.now_text()
        with db.connection() as conn:
            ids = []
            for title in ("重复 A", "重复 B"):
                cur = conn.execute(
                    """
                    INSERT INTO materials(
                        subject_id, title, kind, source_type, content,
                        source_path, ocr_meta, trusted, created_at
                    ) VALUES (?, ?, '教材', '文本', ?, '', '[]', 1, ?)
                    """,
                    (
                        subject_id,
                        title,
                        "队列是先进先出的线性表。",
                        timestamp,
                    ),
                )
                ids.append(int(cur.lastrowid))
        knowledge_id = db.add_knowledge(
            ids[1],
            "队列",
            "先进先出",
            "队列是先进先出的线性表。",
            subject_id=subject_id,
            status="已确认",
        )
        removed = db.deduplicate_materials()
        self.assertEqual(removed["removed"], 1)
        materials = db.list_materials()
        self.assertEqual(len(materials), 1)
        knowledge = next(
            item
            for item in db.list_knowledge()
            if int(item["id"]) == knowledge_id
        )
        self.assertEqual(
            int(knowledge["material_id"]),
            int(materials[0]["id"]),
        )
        self.assertEqual(db.deduplicate_materials()["removed"], 0)


if __name__ == "__main__":
    unittest.main()
