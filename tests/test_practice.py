import json
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace

from studyguard import db
from studyguard.config import DATABASE_PATH as DEFAULT_DATABASE_PATH
from studyguard.practice import (
    analyze_mistake,
    build_practice_analytics,
    generate_practice_batch,
    generate_progress_report,
    grade_practice_answer,
    validate_generated_question,
)


class FakeLLM:
    def __init__(self, questions):
        self.questions = questions
        self.config = SimpleNamespace(model="fake-qwen")
        self.configured = True
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return json.dumps({"questions": self.questions}, ensure_ascii=False)


class StaticLLM:
    def __init__(self, response):
        self.response = response
        self.config = SimpleNamespace(model="fake-qwen")
        self.configured = True
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return self.response


class PracticeFeatureTest(unittest.TestCase):
    def setUp(self):
        self.original_database_path = db.DATABASE_PATH

    def tearDown(self):
        db.DATABASE_PATH = self.original_database_path

    def _temp_database(self):
        runtime_dir = Path(__file__).resolve().parents[1] / "runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        test_path = (
            runtime_dir
            / f"practice_test_{uuid.uuid4().hex}.db"
        )
        self.addCleanup(test_path.unlink, missing_ok=True)
        db.DATABASE_PATH = test_path
        db.init_db()
        return db.DATABASE_PATH

    def test_question_schema_choice_and_scope_validation(self):
        node = {
            "id": 7,
            "material_id": 3,
            "term": "栈",
            "explanation": "栈是一种后进先出的线性表。",
            "key_sentence": "栈只能在栈顶插入和删除，遵循后进先出。",
        }
        valid, reason = validate_generated_question(
            {
                "knowledge_id": 7,
                "qtype": "选择题",
                "stem": "栈的存取特点是什么？",
                "options": ["后进先出", "先进先出"],
                "answer": "A",
                "explanation": "栈只能在栈顶进出，因此是后进先出。",
                "source_evidence": "栈遵循后进先出，只能在栈顶插入和删除。",
                "difficulty": "基础",
            },
            node,
            allowed_types=["选择题"],
            difficulty="基础",
        )
        self.assertIsNotNone(valid, reason)
        self.assertEqual(valid["answer"], "后进先出")
        self.assertEqual(valid["knowledge_id"], 7)

        invalid, reason = validate_generated_question(
            {
                "knowledge_id": 7,
                "qtype": "选择题",
                "stem": "完全无关的题目？",
                "options": ["甲", "乙"],
                "answer": "甲",
                "explanation": "来自其他教材的内容。",
                "source_evidence": "TCP三次握手与拥塞控制。",
                "difficulty": "基础",
            },
            node,
            allowed_types=["选择题"],
            difficulty="基础",
        )
        self.assertIsNone(invalid)
        self.assertIn("范围", reason)

    def test_generation_rejects_semantic_failures(self):
        node = {
            "id": 12,
            "material_id": 4,
            "term": "队列",
            "explanation": "队列是先进先出的线性表。",
            "key_sentence": "队列在队尾插入、队头删除，遵循先进先出。",
        }
        questions = [
            {
                "knowledge_id": 12,
                "qtype": "判断题",
                "stem": "队列遵循先进先出。",
                "options": ["正确", "错误"],
                "answer": "正确",
                "explanation": "队列在队尾插入、队头删除。",
                "source_evidence": "队列遵循先进先出，在队尾插入、队头删除。",
                "difficulty": "基础",
            },
            {
                "knowledge_id": 12,
                "qtype": "判断题",
                "stem": "需要语义拦截的题目。",
                "options": ["正确", "错误"],
                "answer": "错误",
                "explanation": "该解析故意被复核器拦截。",
                "source_evidence": "队列遵循先进先出，在队尾插入、队头删除。",
                "difficulty": "基础",
            },
        ]
        llm = FakeLLM(questions)
        result = generate_practice_batch(
            [node],
            question_types=["判断题"],
            difficulty="基础",
            questions_per_node=2,
            llm_client=llm,
            verifier=lambda current_node, question: {
                "passed": "语义拦截" not in question["stem"],
                "status": "语义复核通过",
                "score": 0.93,
                "details": {"reasons": ["测试复核器检出冲突"]},
            },
            max_retries=0,
        )
        self.assertEqual(len(result["questions"]), 1)
        self.assertEqual(result["questions"][0]["answer"], "正确")
        self.assertTrue(result["rejected"])
        self.assertIn(
            "测试复核器",
            result["rejected"][0]["reason"],
        )

    def test_program_grading_supports_all_question_types(self):
        choice = {
            "qtype": "选择题",
            "answer": "后进先出",
            "acceptable_answers": ["后进先出"],
        }
        judgement = {
            "qtype": "判断题",
            "answer": "正确",
            "acceptable_answers": ["正确"],
        }
        blank = {
            "qtype": "填空题",
            "answer": "先进先出",
            "acceptable_answers": ["先进先出", "FIFO"],
        }
        short = {
            "qtype": "简答题",
            "answer": "栈只能在栈顶插入和删除",
            "acceptable_answers": ["栈只能在栈顶插入和删除"],
        }
        self.assertTrue(grade_practice_answer(choice, "后进先出")[0])
        self.assertTrue(grade_practice_answer(judgement, "对")[0])
        self.assertTrue(grade_practice_answer(blank, "FIFO")[0])
        self.assertTrue(
            grade_practice_answer(
                short, "栈只能在栈顶插入和删除"
            )[0]
        )
        self.assertFalse(grade_practice_answer(choice, "先进先出")[0])

    def test_attempts_are_immutable_and_wrongbook_updates(self):
        self._temp_database()
        material_id = db.add_material(
            "数据结构",
            "教材",
            "栈和队列",
        )
        knowledge_id = db.add_knowledge(
            material_id,
            "栈",
            "栈是后进先出的线性表。",
            "栈只能在栈顶插入和删除。",
            status="已确认",
        )
        question_id = db.add_practice_question(
            material_id=material_id,
            knowledge_id=knowledge_id,
            qtype="判断题",
            stem="栈是后进先出的线性表。",
            options=["正确", "错误"],
            answer="正确",
            explanation="栈只能在栈顶进出。",
            source_evidence="栈只能在栈顶插入和删除。",
        )
        first = db.record_practice_attempt(
            question_id=question_id,
            user_answer="错误",
            is_correct=False,
            score=0.0,
            error_type="概念混淆",
            duration_seconds=12,
            llm_feedback="混淆了栈和队列。",
            root_cause="后进先出与先进先出混淆",
        )
        second = db.record_practice_attempt(
            question_id=question_id,
            user_answer="错误",
            is_correct=False,
            score=0.0,
            error_type="概念混淆",
            duration_seconds=8,
        )
        third = db.record_practice_attempt(
            question_id=question_id,
            user_answer="正确",
            is_correct=True,
            score=1.0,
            duration_seconds=5,
        )
        self.assertEqual(first["attempt_no"], 1)
        self.assertEqual(second["attempt_no"], 2)
        self.assertEqual(third["attempt_no"], 3)
        attempts = db.list_practice_attempts(question_id=question_id)
        self.assertEqual(
            [item["user_answer"] for item in attempts],
            ["错误", "错误", "正确"],
        )
        wrongbook = db.list_practice_wrongbook(
            include_mastered=True
        )
        self.assertEqual(len(wrongbook), 1)
        self.assertEqual(wrongbook[0]["wrong_count"], 2)
        self.assertEqual(wrongbook[0]["mastered"], 1)
        self.assertEqual(
            wrongbook[0]["root_cause"],
            "后进先出与先进先出混淆",
        )

    def test_tree_and_material_deletion_clean_related_records(self):
        self._temp_database()
        material_id = db.add_material(
            "待清理资料",
            "教材",
            "栈是后进先出的线性表。",
        )
        knowledge_id = db.add_knowledge(
            material_id,
            "栈",
            "栈是后进先出的线性表。",
            "栈只能在栈顶插入和删除。",
            status="已确认",
        )
        question_id = db.add_practice_question(
            material_id=material_id,
            knowledge_id=knowledge_id,
            qtype="判断题",
            stem="栈是后进先出的线性表。",
            options=["正确", "错误"],
            answer="正确",
            explanation="栈只能在栈顶进出。",
            source_evidence="栈只能在栈顶插入和删除。",
        )
        db.record_practice_attempt(
            question_id=question_id,
            user_answer="错误",
            is_correct=False,
            score=0.0,
            error_type="概念混淆",
        )
        db.add_practice_progress_report(
            subject_id=None,
            material_id=material_id,
            report_text="测试报告",
            stats={"total_attempts": 1},
        )

        db.delete_knowledge_for_material(material_id)
        self.assertIsNotNone(db.get_material(material_id))
        self.assertEqual(
            [
                item
                for item in db.list_knowledge()
                if int(item.get("material_id") or 0) == material_id
            ],
            [],
        )
        self.assertEqual(
            db.list_practice_questions(material_id=material_id),
            [],
        )
        self.assertEqual(
            db.list_practice_attempts(material_id=material_id),
            [],
        )
        self.assertEqual(
            db.list_practice_progress_reports(
                material_id=material_id
            ),
            [],
        )

        new_knowledge_id = db.add_knowledge(
            material_id,
            "队列",
            "队列是先进先出的线性表。",
            "队列在队尾插入、队头删除。",
            status="已确认",
        )
        db.add_practice_question(
            material_id=material_id,
            knowledge_id=new_knowledge_id,
            qtype="判断题",
            stem="队列是先进先出的线性表。",
            options=["正确", "错误"],
            answer="正确",
            explanation="队列在队尾插入、队头删除。",
            source_evidence="队列在队尾插入、队头删除。",
        )
        db.delete_material(material_id)
        self.assertIsNone(db.get_material(material_id))
        self.assertEqual(
            [
                item
                for item in db.list_knowledge()
                if int(item.get("material_id") or 0) == material_id
            ],
            [],
        )
        self.assertEqual(
            db.list_practice_questions(material_id=material_id),
            [],
        )

    def test_progress_requires_ample_samples(self):
        nodes = [
            {"id": 1, "term": "样本不足节点"},
            {"id": 2, "term": "反复出错节点"},
            {"id": 3, "term": "新掌握节点"},
        ]
        attempts = [
            {
                "id": 1,
                "knowledge_id": 1,
                "question_id": 101,
                "is_correct": 1,
                "duration_seconds": 10,
                "error_type": "",
                "created_at": "2026-12-01 10:00:00",
            },
            {
                "id": 2,
                "knowledge_id": 1,
                "question_id": 101,
                "is_correct": 1,
                "duration_seconds": 9,
                "error_type": "",
                "created_at": "2026-12-02 10:00:00",
            },
            {
                "id": 3,
                "knowledge_id": 2,
                "question_id": 102,
                "is_correct": 0,
                "duration_seconds": 20,
                "error_type": "概念混淆",
                "created_at": "2026-12-01 11:00:00",
            },
            {
                "id": 4,
                "knowledge_id": 2,
                "question_id": 102,
                "is_correct": 0,
                "duration_seconds": 18,
                "error_type": "概念混淆",
                "created_at": "2026-12-02 11:00:00",
            },
            {
                "id": 5,
                "knowledge_id": 2,
                "question_id": 102,
                "is_correct": 1,
                "duration_seconds": 15,
                "error_type": "",
                "created_at": "2026-12-03 11:00:00",
            },
            {
                "id": 6,
                "knowledge_id": 3,
                "question_id": 103,
                "is_correct": 0,
                "duration_seconds": 25,
                "error_type": "否定条件遗漏",
                "created_at": "2026-12-01 12:00:00",
            },
            {
                "id": 7,
                "knowledge_id": 3,
                "question_id": 103,
                "is_correct": 1,
                "duration_seconds": 14,
                "error_type": "",
                "created_at": "2026-12-02 12:00:00",
            },
            {
                "id": 8,
                "knowledge_id": 3,
                "question_id": 103,
                "is_correct": 1,
                "duration_seconds": 12,
                "error_type": "",
                "created_at": "2026-12-03 12:00:00",
            },
        ]
        analytics = build_practice_analytics(nodes, [], attempts)
        rows = {
            item["knowledge_id"]: item
            for item in analytics["node_rows"]
        }
        self.assertEqual(rows[1]["status"], "样本不足")
        self.assertEqual(rows[2]["status"], "反复出错")
        self.assertEqual(rows[3]["status"], "新掌握")
        summary = analytics["summary"]
        self.assertEqual(summary["total_attempts"], 8)
        self.assertEqual(summary["nodes_with_enough_samples"], 2)
        self.assertEqual(len(analytics["error_rate_curve"]), 3)
        self.assertIsNotNone(summary["review_accuracy"])

    def test_llm_only_explains_sufficient_statistics(self):
        insufficient = {
            "summary": {"total_attempts": 2}
        }
        llm = StaticLLM("不应调用")
        report = generate_progress_report(
            insufficient, llm_client=llm
        )
        self.assertEqual(llm.calls, 0)
        self.assertIn("样本", report)

        enough = {
            "summary": {
                "total_attempts": 5,
                "overall_accuracy": 0.6,
                "nodes": [],
            }
        }
        llm = StaticLLM("程序统计显示已完成 5 次有效作答。")
        report = generate_progress_report(enough, llm_client=llm)
        self.assertEqual(llm.calls, 1)
        self.assertIn("5 次", report)

    def test_mistake_llm_result_keeps_original_analysis_shape(self):
        question = {
            "qtype": "判断题",
            "stem": "栈是先进先出的线性表。",
            "options": ["正确", "错误"],
            "answer": "错误",
            "explanation": "栈是后进先出的线性表。",
            "source_evidence": "栈只能在栈顶插入和删除。",
            "node_term": "栈",
        }
        llm = StaticLLM(
            json.dumps(
                {
                    "error_type": "概念混淆",
                    "root_cause": "把栈与队列的特点混淆",
                    "feedback": "先复述后进先出的特点。",
                    "review_advice": "复习栈并重做一题。",
                },
                ensure_ascii=False,
            )
        )
        result = analyze_mistake(
            question, "正确", llm_client=llm
        )
        self.assertEqual(llm.calls, 1)
        self.assertEqual(result["error_type"], "概念混淆")
        self.assertIn("后进先出", result["feedback"])


if __name__ == "__main__":
    unittest.main()
