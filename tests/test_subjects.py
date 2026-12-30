import unittest
from pathlib import Path

from studyguard import db


class SubjectIsolationTest(unittest.TestCase):
    def test_subject_scoped_storage(self):
        original_path = db.DATABASE_PATH
        root = Path(__file__).resolve().parents[1]
        test_db = root / "runtime" / "test_subject_isolation.db"
        test_db.parent.mkdir(parents=True, exist_ok=True)
        test_db.unlink(missing_ok=True)
        db.DATABASE_PATH = test_db
        try:
            db.init_db()
            default_subject = db.list_subjects()[0]["id"]
            network_subject = db.add_subject("计算机网络", "网络课程")
            material_id = db.add_material(
                "网络笔记",
                "笔记",
                "TCP是一种面向连接的传输层协议。",
                subject_id=network_subject,
            )
            db.replace_knowledge_for_material(
                material_id,
                "网络笔记",
                "笔记",
                [
                    {
                        "term": "TCP",
                        "explanation": "面向连接的传输层协议",
                        "key_sentence": "TCP是一种面向连接的传输层协议。",
                    }
                ],
            )
            knowledge = db.list_knowledge(subject_id=network_subject)[0]
            db.update_knowledge(knowledge["id"], status="已确认")
            db.add_question(
                knowledge["id"],
                "单项选择题",
                "TCP属于哪一层？",
                ["A. 应用层", "B. 传输层"],
                "B",
                "TCP属于传输层。",
                subject_id=network_subject,
            )
            self.assertEqual(
                len(db.list_materials(subject_id=network_subject)), 1
            )
            self.assertEqual(
                len(db.list_materials(subject_id=default_subject)), 0
            )
            self.assertEqual(
                len(db.list_knowledge(subject_id=network_subject)), 1
            )
            self.assertEqual(
                len(db.list_knowledge(subject_id=default_subject)), 0
            )
            self.assertEqual(
                len(db.list_questions(subject_id=network_subject)), 1
            )
            self.assertEqual(
                len(db.list_questions(subject_id=default_subject)), 0
            )

            official_material = db.add_material(
                "官方讲义",
                "教材",
                "队列是一种先进先出的线性表。",
                source_type="PDF",
                subject_id=default_subject,
            )
            db.replace_knowledge_for_material(
                official_material,
                "官方讲义",
                "教材",
                [
                    {
                        "term": "队列",
                        "explanation": "一种先进先出的线性表",
                        "key_sentence": "队列是一种先进先出的线性表。",
                    }
                ],
            )
            official_knowledge = [
                item
                for item in db.list_knowledge(subject_id=default_subject)
                if item.get("material_id") == official_material
            ][0]
            self.assertEqual(official_knowledge["status"], "已确认")

            photo_material = db.add_material(
                "拍照笔记",
                "笔记",
                "栈是一种后进先出的线性表。",
                source_type="图片文字识别",
                subject_id=default_subject,
            )
            db.replace_knowledge_for_material(
                photo_material,
                "拍照笔记",
                "笔记",
                [
                    {
                        "term": "栈",
                        "explanation": "一种后进先出的线性表",
                        "key_sentence": "栈是一种后进先出的线性表。",
                    }
                ],
            )
            photo_knowledge = [
                item
                for item in db.list_knowledge(subject_id=default_subject)
                if item.get("material_id") == photo_material
            ][0]
            self.assertEqual(photo_knowledge["status"], "待确认")
            db.move_material_to_subject(material_id, default_subject)
            self.assertEqual(
                len(db.list_knowledge(subject_id=default_subject)), 3
            )
            self.assertEqual(
                len(db.list_questions(subject_id=default_subject)), 1
            )
        finally:
            db.DATABASE_PATH = original_path
            test_db.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
