import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from studyguard import db
from studyguard.knowledge import split_sentences_with_metadata
from studyguard.questions import ADVANCED_QUESTION_TYPES, BASIC_QUESTION_TYPES
from studyguard.semantic import (
    RuleBasedComparator,
    SemanticService,
    is_excerpt,
    semantic_check_documents,
)
from studyguard.validation_flow import (
    note_units,
    review_progress,
    unit_role,
    validate_materials_for_review,
)
from studyguard.rewrite_samples import load_curated_pairs


class CountingSemanticService:
    def __init__(self):
        self.calls = 0

    def predict(self, textbook, note, method="BiLSTM+Attention"):
        self.calls += 1
        return {
            "label": 0,
            "diff_type": "无",
            "confidence": 0.8,
            "method": method,
            "rule": {"details": []},
            "logreg": {},
            "mlp": {},
            "deep": {
                "available": True,
                "probability_inconsistent": 0.2,
            },
            "roberta": {"available": False},
            "textbook": textbook,
            "aligned_textbook": textbook,
        }


class AlignmentPriorityService:
    def predict(self, textbook, note, method="BiLSTM+Attention"):
        conflict = "后进先出" in textbook and "先进先出" in note
        probability = 0.98 if conflict else 0.01
        return {
            "label": 1 if conflict else 0,
            "diff_type": "概念或关键词变化" if conflict else "无",
            "confidence": probability if conflict else 0.99,
            "method": method,
            "rule": {"details": []},
            "logreg": {},
            "mlp": {},
            "deep": {
                "available": True,
                "probability_inconsistent": probability,
            },
            "roberta": {"available": False},
            "textbook": textbook,
            "aligned_textbook": textbook,
        }


class FakeRetriever:
    def __init__(self, candidates):
        self.candidates = candidates

    def retrieve(self, note_sentence, top_n=3):
        if "队列" in note_sentence:
            return [
                ("队列是先进先出的线性表。", 1.0),
                ("栈是一种后进先出的线性表。", 0.85),
            ]
        return [("栈是一种后进先出的线性表。", 0.95)]


class SemanticPipelineTest(unittest.TestCase):
    def test_curated_rewrite_samples_keep_paraphrases_and_catch_errors(self):
        frame = load_curated_pairs()
        self.assertEqual(len(frame), 10)
        rule = RuleBasedComparator()
        service = SemanticService()
        for row in frame.itertuples():
            prediction = service.predict(
                row.textbook,
                row.note,
                method="通用模型",
            )
            self.assertEqual(
                prediction["label"],
                int(row.label),
                msg=f"第{row.intent}组预测错误：{prediction}",
            )

        # “否则/不然” and “如果/要是” are equivalent, not polarity changes.
        dropout = frame.iloc[9]
        dropout_rule = rule.compare(
            dropout.textbook,
            dropout.note,
        )
        self.assertNotIn("否定词变化", dropout_rule["diff_types"])
        condition = rule.compare(
            "如果命中缓存，否则回源数据库。",
            "要是命中缓存，不然回源数据库。",
        )
        self.assertNotIn("前提条件变化", condition["diff_types"])

        # BatchNorm's separate training/inference statistics were collapsed.
        batchnorm = frame.iloc[6]
        batchnorm_rule = rule.compare(
            batchnorm.textbook,
            batchnorm.note,
        )
        self.assertIn("范围变化", batchnorm_rule["diff_types"])

    def test_teammate_final_validation_is_fully_integrated(self):
        rule = RuleBasedComparator()
        order = rule.compare(
            "先读取数据，再写入磁盘。",
            "先写入磁盘，再读取数据。",
        )
        self.assertIn("顺序反转", order["diff_types"])

        direction = rule.compare(
            "方案甲比方案乙快。",
            "方案甲比方案乙慢。",
        )
        self.assertIn("比较关系变化", direction["diff_types"])

        expanded = rule.compare(
            "该方法只适用于等值查询。",
            "该方法对所有查询都有效。",
        )
        self.assertIn("范围变化", expanded["diff_types"])

        source = (
            "激活函数引入非线性，如果没有激活函数，"
            "多层网络等价于单层。"
        )
        excerpt = "激活函数能够为神经网络带来非线性。"
        self.assertTrue(is_excerpt(excerpt, source))

        service = SemanticService()
        self.assertTrue(service.pair and service.pair.ready)
        self.assertGreaterEqual(
            float(
                service.pair.metrics.get("test", {}).get(
                    "accuracy", 0.0
                )
            ),
            0.90,
        )
        prediction = service.predict(
            "该方法只适用于等值查询。",
            "该方法对所有查询都有效。",
            method="通用模型",
        )
        self.assertEqual(prediction["label"], 1)
        self.assertIn("范围变化", prediction["diff_type"])
        self.assertTrue(prediction["vector"]["available"])

        excerpt_prediction = service.predict(
            source,
            excerpt,
            method="通用模型",
        )
        self.assertEqual(excerpt_prediction["label"], 0)
        self.assertTrue(excerpt_prediction["excerpt"])

        runtime_dir = (
            Path(__file__).resolve().parents[1] / "runtime"
        )
        runtime_dir.mkdir(parents=True, exist_ok=True)
        test_db = runtime_dir / (
            f"semantic_teammate_flow_{uuid.uuid4().hex}.db"
        )
        original_path = db.DATABASE_PATH
        db.DATABASE_PATH = test_db
        try:
            db.init_db()
            subject_id = db.list_subjects()[0]["id"]
            reference_id = db.add_material(
                "范围参考",
                "教材",
                "该方法只适用于等值查询。",
                subject_id=subject_id,
            )
            note_id = db.add_material(
                "范围笔记",
                "笔记",
                "该方法对所有查询都有效。",
                subject_id=subject_id,
            )
            stats = validate_materials_for_review(
                reference_id,
                note_id,
                service=service,
            )
            checks = [
                item
                for item in db.list_checks()
                if int(item["id"])
                in set(stats["check_ids"])
            ]
            self.assertEqual(len(checks), 1)
            self.assertEqual(checks[0]["method"], "通用模型")
            self.assertEqual(checks[0]["label"], 1)
            self.assertIn("范围变化", checks[0]["diff_type"])
        finally:
            db.DATABASE_PATH = original_path
            test_db.unlink(missing_ok=True)

    def test_tree_generation_requires_all_reviews(self):
        stats = {"aligned_count": 3, "suspicious_count": 3}
        pending = [
            {"id": 1, "label": 1, "status": "待确认"},
            {"id": 2, "label": 1, "status": "待确认"},
            {"id": 3, "label": 1, "status": "待确认"},
        ]
        self.assertFalse(review_progress(stats, pending)["complete"])
        self.assertFalse(
            review_progress(
                stats,
                [
                    {"id": 1, "label": 1, "status": "已确认不一致"},
                    {"id": 2, "label": 1, "status": "待确认"},
                    {"id": 3, "label": 1, "status": "待确认"},
                ],
            )["complete"]
        )
        self.assertFalse(
            review_progress(
                stats,
                [
                    {"id": 1, "label": 1, "status": "已确认不一致"},
                    {"id": 2, "label": 1, "status": "可能简写或遗漏"},
                    {"id": 3, "label": 1, "status": "待确认"},
                ],
            )["complete"]
        )
        self.assertTrue(
            review_progress(
                stats,
                [
                    {"id": 1, "label": 1, "status": "已确认不一致"},
                    {"id": 2, "label": 1, "status": "确认一致"},
                    {"id": 3, "label": 1, "status": "图片识别错误"},
                ],
            )["complete"]
        )
        self.assertFalse(
            review_progress(stats, pending[:2])["integrity_ok"]
        )

    def test_note_units_merge_wrapped_lines_and_filter_structure(self):
        text = (
            "日期：2024-01-01\n"
            "1. 栈的定义\n"
            "栈是一种后进先出的线性表，\n"
            "只能在栈顶插入和删除。\n"
            "为什么使用栈？\n"
            "队列是一种先进先出的线性表。"
        )
        units = note_units(text)
        self.assertTrue(
            any(
                "栈是一种后进先出的线性表" in unit
                and "只能在栈顶插入和删除" in unit
                for unit in units
            )
        )
        roles = [unit_role(unit) for unit in units]
        self.assertTrue(
            any(role in {"提问", "片段", "过短"} for role in roles)
            or any("？" in unit for unit in units)
        )

    def test_long_fragment_is_marked_and_not_sent_to_deep_model(self):
        service = CountingSemanticService()
        long_note = "这是一个没有句号和逗号的安全边界用于测试超长文本保护的长片段" * 8
        with patch(
            "studyguard.embedding_similarity.get_knowledge_encoder",
            return_value=None,
        ):
            records = semantic_check_documents(
                service,
                "短教材句子。",
                long_note,
                method="BiLSTM+Attention",
            )
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["skipped"])
        self.assertEqual(records[0]["method"], "长文本保护")
        self.assertIn("过长", records[0]["diff_type"])
        self.assertEqual(service.calls, 0)

    def test_split_sentences_uses_punctuation_and_marks_unbreakable_long_text(self):
        clause = "这是一个较长的分句用来检查安全标点切分" * 4
        text = "；".join([clause, clause, clause])
        items = split_sentences_with_metadata(text, max_chars=180)
        self.assertGreaterEqual(len(items), 2)
        self.assertTrue(all(item["length"] <= 180 for item in items))

        unbreakable = "没有标点符号的超长连续文本" * 20
        marked = split_sentences_with_metadata(
            unbreakable, max_chars=180
        )
        self.assertTrue(marked[0]["too_long"])
        self.assertIn("超过180字", marked[0]["reason"])

    def test_question_type_defaults_keep_advanced_types_hidden(self):
        self.assertEqual(
            BASIC_QUESTION_TYPES,
            ["单项选择题", "判断题", "填空题", "简答题"],
        )
        self.assertEqual(
            ADVANCED_QUESTION_TYPES,
            ["计算题", "流程题", "代码题"],
        )

    def test_alignment_score_beats_an_unrelated_inconsistent_candidate(self):
        service = AlignmentPriorityService()
        with patch(
            "studyguard.semantic.BgeCandidateRetriever",
            FakeRetriever,
        ):
            records = semantic_check_documents(
                service,
                "栈是一种后进先出的线性表。队列是先进先出的线性表。",
                "队列是先进先出的线性表。",
            )
        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0]["aligned_textbook"],
            "队列是先进先出的线性表。",
        )
        self.assertEqual(records[0]["label"], 0)


if __name__ == "__main__":
    unittest.main()
