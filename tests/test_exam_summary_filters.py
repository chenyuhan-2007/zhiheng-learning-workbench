import unittest
from unittest.mock import patch

from studyguard.exam_summary import (
    is_calculation_question,
    is_valid_question_term,
    normalize_question_term,
    summarize_question,
)
from studyguard.services import extract_material_knowledge


class ExamSummaryFilterTest(unittest.TestCase):
    def test_calculation_question_is_skipped(self):
        question = {
            "stem": (
                "采用段页式存储管理的系统中，若地址用32位表示，"
                "其中10位表示段号，页的大小为4KB，则每段最多有多少页？"
            ),
            "options": ["A. 1024页", "B. 4096页"],
        }
        self.assertTrue(
            is_calculation_question(question, "1024页")
        )
        self.assertIsNone(
            summarize_question(question, "1024页")
        )

    def test_particles_and_generic_fragments_are_not_terms(self):
        for value in ("的", "的是", "了", "知识要点", "习题知识点"):
            self.assertFalse(is_valid_question_term(value), value)
        self.assertEqual(
            normalize_question_term("在段式存储管理中"),
            "段式存储管理",
        )
        self.assertTrue(
            is_valid_question_term("段式存储管理")
        )

    def test_question_bank_skips_calculations_and_bad_titles(self):
        content = """1. 一个分段存储管理系统中，地址长度32位，其中段号占8位，则最大段长是多少？
A. 256字节
B. 16MB
答案：B

2. 在段式存储管理的地址转换时，若段内地址大于段表中该段的长度，则发生（ ）
A. 缺页中断
B. 地址越界中断
答案：B
解析：在段式存储管理的地址转换时，若段内地址大于段表中该段的长度，则发生地址越界中断。

3. 下列叙述中正确的是（ ）
A. 分页由操作系统完成
B. 分段由操作系统自动完成
答案：A
解析：分页是操作系统进行的，分段是用户确定的。"""
        material = {
            "title": "操作系统试题",
            "kind": "试卷",
            "content": content,
        }
        with patch(
            "studyguard.services.organize_knowledge_with_bge",
            side_effect=lambda items: items,
        ):
            items = extract_material_knowledge(material)
        terms = [str(item.get("term") or "") for item in items]
        self.assertNotIn("的", terms)
        self.assertNotIn("的是", terms)
        self.assertNotIn("知识要点", terms)
        self.assertFalse(
            any("最大段长" in term or "分段存储管理系统" in term for term in terms)
        )
        self.assertIn("地址越界中断", terms)


if __name__ == "__main__":
    unittest.main()
