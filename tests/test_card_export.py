import io
import unittest

from PIL import Image

from studyguard.card_export import (
    CARD_WIDTH,
    build_knowledge_tree_card_png,
    safe_card_filename,
)


class CardExportTest(unittest.TestCase):
    def test_knowledge_tree_card_is_complete_png(self):
        data = build_knowledge_tree_card_png(
            title="操作系统第3章",
            subject_label="综合课程",
            kind_label="参考资料",
            created_at="2026-12-29 14:00:00",
            items=[
                {
                    "term": "进程",
                    "category": "操作系统 > 进程管理",
                    "explanation": "进程是资源分配的基本单位。",
                    "key_sentence": "进程具有动态性和并发性。",
                },
                {
                    "term": "死锁",
                    "category": "操作系统 > 同步互斥",
                    "explanation": "进程互相等待而无法继续执行。",
                    "key_sentence": "死锁有四个必要条件。",
                },
            ],
        )
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.width, CARD_WIDTH)
            self.assertGreater(image.height, 500)
        self.assertEqual(
            safe_card_filename('操作系统:第3章?"重点"'),
            "知识树卡片_操作系统_第3章_重点.png",
        )


if __name__ == "__main__":
    unittest.main()
