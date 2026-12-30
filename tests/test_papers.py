import unittest
from pathlib import Path

from studyguard import db
from studyguard.services import repair_malformed_generated_questions


class PaperStorageTest(unittest.TestCase):
    def test_paper_stores_questions_and_scores(self):
        original_path = db.DATABASE_PATH
        root = Path(__file__).resolve().parents[1]
        test_db = root / "runtime" / "test_papers.db"
        test_db.parent.mkdir(parents=True, exist_ok=True)
        test_db.unlink(missing_ok=True)
        db.DATABASE_PATH = test_db
        try:
            db.init_db()
            subject_id = db.add_subject("试卷测试科目")
            question_1 = db.add_question(
                knowledge_id=None,
                qtype="单项选择题",
                stem="测试选择题",
                options=["A. 对", "B. 错"],
                answer="A",
                explanation="测试解析",
                subject_id=subject_id,
            )
            question_2 = db.add_question(
                knowledge_id=None,
                qtype="填空题",
                stem="测试填空题____",
                options=[],
                answer="答案",
                explanation="测试解析",
                subject_id=subject_id,
            )
            paper_id = db.add_paper(
                subject_id,
                "自动测试试卷",
                "全部资料库",
                "自动出题",
                [(question_1, 2.0), (question_2, 3.0)],
            )
            paper = db.get_paper(paper_id)
            self.assertIsNotNone(paper)
            self.assertEqual(paper["total_score"], 5.0)
            self.assertEqual(len(paper["items"]), 2)
            self.assertEqual(paper["items"][0]["paper_score"], 2.0)
            self.assertEqual(paper["items"][1]["qtype"], "填空题")
            self.assertEqual(len(db.list_papers(subject_id)), 1)

            knowledge_id = db.add_knowledge(
                material_id=None,
                term="1.4节习题要点",
                explanation=(
                    "从用户的观点看，操作系统是用户与计算机之间的接口；"
                    "特权指令只能在管态下执行；"
                    "中断是指暂停处理机对现行程序的执行。"
                ),
                key_sentence="答案：A\n答案：B\n答案：C",
                source_title="操作系统题库",
                source_kind="试卷",
                status="已确认",
                category="习题提炼",
                subject_id=subject_id,
            )
            malformed_id = db.add_question(
                knowledge_id=knowledge_id,
                qtype="简答题",
                stem="请概括知识点",
                options=[],
                answer="答案：A\n答案：B",
                explanation="可结合教材原句回答：答案：A\n答案：B\n答案：C",
                source="测试",
                subject_id=subject_id,
            )
            repaired = repair_malformed_generated_questions()
            self.assertGreaterEqual(repaired, 1)
            repaired_question = db.get_question(malformed_id)
            self.assertLess(
                repaired_question["explanation"].count("答案："), 2
            )
            self.assertLess(len(repaired_question["explanation"]), 300)
        finally:
            db.DATABASE_PATH = original_path
            test_db.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
