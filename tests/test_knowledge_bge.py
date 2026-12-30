import unittest
from unittest.mock import patch

import numpy as np

from studyguard.embedding_similarity import organize_knowledge_with_bge
from studyguard.exam_summary import summarize_question
from studyguard.knowledge import extract_knowledge
from studyguard.questions import generate_questions
from studyguard.services import extract_material_knowledge


class FakeEncoder:
    def encode(self, texts, batch_size=16):
        vectors = [
            [1.0, 0.0, 0.0],
            [0.99, 0.02, 0.0],
            [0.0, 1.0, 0.0],
        ]
        if len(texts) == 2:
            vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        return np.asarray(vectors[: len(texts)], dtype=np.float32)


class KnowledgeOrganizationTest(unittest.TestCase):
    def test_exam_summary_uses_question_intent_and_answer(self):
        cases = [
            (
                {
                    "stem": "文件系统与       密切相关，它们共同提供方便。",
                    "options": ["A. 处理器管理", "B. 设备管理"],
                },
                "设备管理",
                "文件系统与设备管理",
            ),
            (
                {
                    "stem": "系统在接到用户关于文件的       操作命令后，就在目录中登记。",
                    "options": ["A. 建立", "B. 打开"],
                },
                "建立",
                "文件建立",
            ),
            (
                {
                    "stem": "磁盘是共享设备，每一时刻       进程与它交换信息。",
                    "options": ["A. 可有任意多个", "D. 最多有一个"],
                },
                "最多有一个",
                "磁盘的共享特征",
            ),
        ]
        for question, answer, expected in cases:
            term, detail = summarize_question(question, answer)
            self.assertEqual(term, expected)
            self.assertTrue(detail)

    def test_caret_question_bank_uploaded_as_note_is_summarised_by_question(self):
        content = (
            "~~01|6.1|1|2\n"
            "^^下列文件中属于逻辑结构的是\n"
            "A、连续文件 B、系统文件 C、目录文件 D、流式文件\n"
            "^^C\n"
            "~~01|6.1|1|3\n"
            "^^若要读一个文件，那么描述次序正确的是\n"
            "A、打开文件、读文件、关闭文件\n"
            "B、读文件、打开文件、关闭文件\n"
            "^^A\n"
        )
        material = {
            "title": "操作系统题库",
            "kind": "笔记",
            "content": content,
        }
        with patch(
            "studyguard.services.organize_knowledge_with_bge",
            side_effect=lambda items: items,
        ):
            items = extract_material_knowledge(material)
        self.assertEqual(len(items), 2)
        self.assertTrue(all(item["category"] == "6.1" for item in items))
        self.assertFalse(any("^^" in item["term"] for item in items))
        self.assertIn("目录文件", items[0]["explanation"])
        self.assertIn(
            "打开文件、读文件、关闭文件",
            items[1]["explanation"],
        )

    def test_structured_pages_are_checked_before_question_bank_detection(self):
        material = {
            "id": 88,
            "title": "第01章 大数据概论",
            "kind": "教材",
            "source_type": "PDF",
            "content": (
                "第1页\n【页面标题】大数据概论\n"
                "第2页\n【页面标题】个人简历刘文正\n"
                "09-2016.06 浙江大学 数学科学学院 硕士\n"
                "09-2013.06 河北师范大学 数学与应用数学 学士"
            ),
            "ocr_meta": [
                {
                    "page": 1,
                    "title": "大数据概论",
                    "blocks": [
                        {
                            "id": "p1t",
                            "kind": "title",
                            "text": "大数据概论",
                        }
                    ],
                },
                {
                    "page": 2,
                    "title": "个人简历刘文正",
                    "blocks": [
                        {
                            "id": "p2b",
                            "kind": "body",
                            "text": "09-2016.06 浙江大学 硕士",
                        }
                    ],
                },
                {
                    "page": 3,
                    "title": "大数据背景",
                    "blocks": [
                        {
                            "id": "p3b",
                            "kind": "body",
                            "text": "大数据技术主要用于海量数据的采集和分析。",
                        }
                    ],
                },
            ],
        }
        with patch(
            "studyguard.services.organize_knowledge_with_bge",
            side_effect=lambda items: items,
        ):
            items = extract_material_knowledge(material)
        combined = " ".join(
            item["term"] + item["explanation"] for item in items
        )
        self.assertNotIn("个人简历", combined)
        self.assertNotIn("浙江大学", combined)
        self.assertFalse(
            any(item.get("category") == "习题提炼" for item in items)
        )

    def test_ocr_note_headings_become_multiple_tree_topics(self):
        text = (
            "第一章 随机事件与概率\n"
            "一随机事件及其运算\n"
            "1.基本概念\n"
            "随机事件：样本空间的子集\n"
            "随机变量：用来表示随机试验结果的变量\n"
            "2.事件间的关系\n"
            "包含：A包含于B\n"
            "(2)相等：A包含B且B包含A\n"
            "(3)互斥：事件A与B不能同时发生\n"
            "3.事件间的运算\n"
            "并事件：A与B至少有一个发生\n"
            "交事件：A与B同时发生\n"
            "二概率的定义及其确定方法\n"
            "1概率的公理化定义\n"
            "非负性、正则性和可列可加性\n"
        )
        items = extract_knowledge(text, preserve_lines=True)
        terms = " ".join(item["term"] for item in items)
        self.assertGreaterEqual(len(items), 4)
        self.assertIn("基本概念", terms)
        self.assertIn("事件间的关系", terms)
        self.assertIn("事件间的运算", terms)
        self.assertTrue(
            all("随机事件与概率" in item["category"] for item in items)
        )

    def test_ppt_text_is_not_mistaken_for_question_bank(self):
        material = {
            "title": "第01章 大数据概论",
            "kind": "教材",
            "content": (
                "个人简历\n"
                "2017.03-2020.06 国防科技大学 计算机学院 博士\n"
                "大数据（Big Data）：指无法在一定时间范围内用常规软件"
                "工具进行捕捉、管理和处理的数据集合。\n"
                "大数据技术主要解决海量数据的采集、存储和分析计算问题。\n"
                "零售：分析用户消费习惯，从而提升商品销量。\n"
            ),
        }
        with patch(
            "studyguard.embedding_similarity.get_knowledge_encoder",
            return_value=None,
        ):
            items = extract_material_knowledge(material)
        self.assertGreaterEqual(len(items), 3)
        terms = {item["term"] for item in items}
        self.assertIn("大数据（Big Data）", terms)
        self.assertNotIn("习题综合要点", terms)
        self.assertTrue(all(item["explanation"] for item in items))

    def test_bge_clustering_merges_paraphrases_and_keeps_distinct_topic(self):
        candidates = [
            {
                "term": "栈",
                "explanation": "栈是一种后进先出的线性表",
                "key_sentence": "栈是一种后进先出的线性表。",
                "category": "线性表",
                "rule_score": 5.0,
            },
            {
                "term": "栈",
                "explanation": "栈只能在栈顶进行插入和删除",
                "key_sentence": "栈只能在栈顶进行插入和删除。",
                "category": "线性表",
                "rule_score": 4.5,
            },
            {
                "term": "队列",
                "explanation": "队列是一种先进先出的线性表",
                "key_sentence": "队列是一种先进先出的线性表。",
                "category": "线性表",
                "rule_score": 5.0,
            },
        ]
        with patch(
            "studyguard.embedding_similarity.get_knowledge_encoder",
            return_value=FakeEncoder(),
        ):
            organized = organize_knowledge_with_bge(
                candidates, similarity_threshold=0.7
            )
        self.assertEqual(len(organized), 2)
        merged = next(item for item in organized if item["term"] == "栈")
        self.assertEqual(len(merged["source_ids"]), 2)
        self.assertIn("后进先出", merged["explanation"])
        self.assertIn("栈顶", merged["explanation"])
        # After fine-grained merging, the second BGE layer may also assign a
        # topic-tree label to the card.
        self.assertIn("BGE", merged["generation_mode"])
        self.assertIn(
            merged["importance"], {"重点掌握", "一般了解", "基础内容"}
        )

    def test_question_generation_uses_real_knowledge_not_generic_placeholders(self):
        knowledge = {
            "id": 9,
            "term": "栈",
            "category": "概念",
            "explanation": "栈是一种后进先出的线性表。",
            "key_sentence": "栈是一种后进先出的线性表。",
            "source_title": "数据结构",
            "source_kind": "教材",
        }
        generated = generate_questions(
            knowledge,
            ["单项选择题", "判断题", "填空题", "简答题", "计算题", "流程题"],
            distractor_pool=["队列是一种先进先出的线性表。"],
        )
        combined = " ".join(
            item["stem"] + " " + item["answer"] for item in generated
        )
        self.assertNotIn("请结合教材原文复核", combined)
        self.assertNotIn("的说法并不成立", combined)
        self.assertNotIn("填空：________。", combined)
        self.assertTrue(any("后进先出" in item["stem"] + item["answer"] for item in generated))


if __name__ == "__main__":
    unittest.main()
