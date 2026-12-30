import unittest
from io import BytesIO
from unittest.mock import patch

import fitz
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from studyguard.data_io import extract_file_text


class PPTExtractionTest(unittest.TestCase):
    def test_pdf_short_text_layer_does_not_trigger_expensive_ocr(self):
        pdf = fitz.open()
        page = pdf.new_page(width=720, height=405)
        page.insert_text((72, 72), "HDFS API interface")
        data = pdf.tobytes()
        pdf.close()
        with patch(
            "studyguard.data_io.ocr_image_bytes"
        ) as ocr:
            text, source_type, metadata = extract_file_text(
                "slides.pdf", data
            )
        self.assertEqual(source_type, "PDF")
        self.assertIn("HDFS API interface", text)
        self.assertEqual(metadata[0]["source"], "PDF文本层")
        ocr.assert_not_called()

    def test_pptx_text_and_notes(self):
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = "第三章 栈和队列"
        body = slide.placeholders[1].text_frame
        body.text = "栈是一种后进先出的线性表。"
        second = body.add_paragraph()
        second.text = "只允许在栈顶插入和删除"
        second.level = 1
        definition_box = slide.shapes.add_textbox(
            Inches(1), Inches(4), Inches(6), Inches(1)
        )
        definition_box.text_frame.text = (
            "队列是一种先进先出的线性表。"
        )
        table = slide.shapes.add_table(
            2, 2, Inches(1), Inches(5), Inches(5), Inches(1)
        ).table
        table.cell(0, 0).text = "结构"
        table.cell(0, 1).text = "特点"
        table.cell(1, 0).text = "栈"
        table.cell(1, 1).text = "后进先出"
        image_buffer = BytesIO()
        Image.new("RGB", (120, 80), "white").save(
            image_buffer, format="PNG"
        )
        image_buffer.seek(0)
        slide.shapes.add_picture(
            image_buffer, Inches(7), Inches(1), Inches(2), Inches(1)
        )
        slide.notes_slide.notes_text_frame.text = "课堂重点：区分栈和队列"
        buffer = BytesIO()
        presentation.save(buffer)

        with patch(
            "studyguard.data_io.ocr_image_bytes",
            return_value=(
                "图片中的关键定义：栈顶是唯一操作端。",
                [{"text": "图片中的关键定义", "confidence": 0.91}],
            ),
        ):
            text, source_type, metadata = extract_file_text(
                "chapter3.pptx", buffer.getvalue()
            )
        self.assertEqual(source_type, "PPT演示文稿")
        self.assertIn("栈是一种后进先出的线性表", text)
        self.assertIn("课堂重点", text)
        self.assertIn("图片中的关键定义", text)
        self.assertIn("【项目列表】", text)
        self.assertIn("【表格】", text)
        self.assertEqual(metadata[0]["page"], 1)
        self.assertEqual(metadata[0]["title"], "第三章 栈和队列")
        kinds = {block["kind"] for block in metadata[0]["blocks"]}
        self.assertTrue(
            {"title", "bullet", "table", "image_ocr", "notes"}.issubset(
                kinds
            )
        )
        self.assertTrue(
            all(
                block.get("order", 0) > 0
                for block in metadata[0]["blocks"]
            )
        )

    def test_legacy_ppt_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "另存为.pptx"):
            extract_file_text("old.ppt", b"not-a-real-ppt")


if __name__ == "__main__":
    unittest.main()
