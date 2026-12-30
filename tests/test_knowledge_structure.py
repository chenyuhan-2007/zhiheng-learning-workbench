import unittest

from studyguard.knowledge import extract_knowledge_from_structure


class StructuredKnowledgeExtractionTest(unittest.TestCase):
    def test_ppt_numbering_and_stray_section_numbers_are_normalised(self):
        pages = [
            {
                "page": 3,
                "title": "2.1节 Hadoop 简介",
                "source": "PPT原生文本",
                "blocks": [
                    {
                        "id": "p3b",
                        "kind": "body",
                        "text": (
                            "2.9\n"
                            "1）Hadoop是一个分布式系统基础架构。\n"
                            "2）主要解决海量数据的存储和分析计算问题。"
                        ),
                    }
                ],
            }
        ]
        items = extract_knowledge_from_structure(pages)
        terms = [item["term"] for item in items]
        self.assertIn("Hadoop 简介", terms)
        self.assertNotIn("2)", terms)
        self.assertNotIn("2.9", terms)
        self.assertFalse(any(term.startswith("1节") for term in terms))

    def test_ppt_template_decoration_and_agenda_pages_are_not_knowledge(self):
        pages = [
            {
                "page": 1,
                "title": "HDFS接口",
                "source": "PDF页面文字识别",
                "blocks": [
                    {
                        "id": "p1t",
                        "kind": "title",
                        "text": "HDFS接口",
                    },
                    {
                        "id": "p1b",
                        "kind": "body",
                        "text": "有你的参与更精彩",
                    },
                ],
            },
            {
                "page": 2,
                "title": "主要内容",
                "source": "PDF页面文字识别",
                "blocks": [
                    {
                        "id": "p2b",
                        "kind": "body",
                        "text": "命令行接口\nJava接口\n有你的参与更精彩",
                    },
                ],
            },
        ]
        for page_number in range(3, 7):
            pages.append(
                {
                    "page": page_number,
                    "title": "HDFS接口",
                    "source": "PDF文本层",
                    "blocks": [
                        {
                            "id": f"p{page_number}b",
                            "kind": "body",
                            "text": "HDFS提供了可扩展的分布式文件系统接口。\n有你的参与更精彩",
                        },
                    ],
                }
            )
        items = extract_knowledge_from_structure(pages)
        combined = " ".join(
            item["term"] + item["explanation"] for item in items
        )
        self.assertNotIn("有你的参与", combined)
        self.assertFalse(
            any("页内容" in item["term"] for item in items)
        )
        self.assertTrue(items)

    def test_uses_chapter_topic_list_tables_and_source_pages(self):
        pages = [
            {
                "page": 1,
                "title": "第1章 HDFS运行机制",
                "source": "PPT原生文本＋图片文字识别",
                "confidence": 0.95,
                "needs_review": False,
                "blocks": [
                    {
                        "id": "p1_b1",
                        "kind": "title",
                        "text": "第1章 HDFS运行机制",
                        "source": "PPT原生文本",
                        "confidence": 1.0,
                        "needs_review": False,
                    }
                ],
            },
            {
                "page": 2,
                "title": "RPC基本概念",
                "source": "PPT原生文本",
                "confidence": 1.0,
                "needs_review": False,
                "blocks": [
                    {
                        "id": "p2_b1",
                        "kind": "title",
                        "text": "RPC基本概念",
                        "source": "PPT原生文本",
                        "confidence": 1.0,
                        "needs_review": False,
                    },
                    {
                        "id": "p2_b2",
                        "kind": "bullet",
                        "text": "通信模块\n代理程序\n调度程序",
                        "items": [
                            {"text": "通信模块", "level": 0},
                            {"text": "代理程序", "level": 0},
                            {"text": "调度程序", "level": 0},
                        ],
                        "source": "PPT原生文本",
                        "confidence": 1.0,
                        "needs_review": False,
                    },
                    {
                        "id": "p2_b3",
                        "kind": "body",
                        "text": "RPC是一种远程过程调用协议，它使程序可以",
                        "source": "PPT原生文本",
                        "confidence": 1.0,
                        "needs_review": False,
                    },
                    {
                        "id": "p2_b4",
                        "kind": "body",
                        "text": "像调用本地方法一样调用远程服务。",
                        "source": "PPT原生文本",
                        "confidence": 1.0,
                        "needs_review": False,
                    },
                    {
                        "id": "p2_b5",
                        "kind": "table",
                        "text": "模块 | 作用\n代理 | 发起调用",
                        "rows": [["模块", "作用"], ["代理", "发起调用"]],
                        "source": "PPT表格",
                        "confidence": 1.0,
                        "needs_review": False,
                    },
                ],
            },
            {
                "page": 3,
                "title": "主要内容",
                "source": "PDF页面文字识别",
                "confidence": 0.55,
                "needs_review": True,
                "blocks": [
                    {
                        "id": "p3_b1",
                        "kind": "image_ocr",
                        "text": "无法确认的图片文字原文",
                        "source": "PDF页面文字识别",
                        "confidence": 0.55,
                        "needs_review": True,
                    }
                ],
            },
        ]
        items = extract_knowledge_from_structure(pages)
        by_term = {item["term"]: item for item in items}
        self.assertIn("RPC基本概念", by_term)
        self.assertIn("通信模块", by_term["RPC基本概念"]["explanation"])
        self.assertIn("调度程序", by_term["RPC基本概念"]["explanation"])
        self.assertEqual(by_term["RPC基本概念"]["source_page"], 2)
        self.assertIn("p2_b2", by_term["RPC基本概念"]["source_block_ids"])

        definition = next(
            item for item in items if "RPC是一种远程过程调用协议" in item["explanation"]
        )
        self.assertIn("像调用本地方法一样调用远程服务", definition["explanation"])
        self.assertEqual(definition["knowledge_type"], "定义")

        table_item = next(
            item for item in items if "发起调用" in item["explanation"]
        )
        self.assertEqual(table_item["source_page"], 2)
        self.assertTrue(
            any(block_id.startswith("p2_b") for block_id in table_item["source_block_ids"])
        )

        # Generic "主要内容" must not become a knowledge-point title. The
        # unreadable page must still be preserved as pending review.
        self.assertNotIn("主要内容", by_term)
        pending = next(
            item for item in items if item["source_page"] == 3
        )
        self.assertTrue(pending["needs_review"])
        self.assertIn("无法确认", pending["explanation"])
        self.assertNotIn(pending["term"], {"核心", "主要", "特点", "意义"})


if __name__ == "__main__":
    unittest.main()
