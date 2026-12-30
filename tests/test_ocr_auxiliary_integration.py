import unittest

from PIL import Image, ImageDraw

from studyguard.auxiliary_quality import (
    is_fragment_term,
    is_noise_sentence,
)
from studyguard.layout import rebuild_text, reflow_ocr_lines
from studyguard.ocr import (
    _drop_short_low_confidence_noise,
    _document_crop_box,
    _fuse_passes,
    _model_crop_box,
    _normalise_domain_terms,
    _normalise_math_symbols,
    _xy_cut,
)


def _line(
    text: str,
    confidence: float,
    pass_name: str,
    left: float,
    top: float,
    right: float,
    bottom: float,
):
    return {
        "text": text,
        "confidence": confidence,
        "box": [
            [left, top],
            [right, top],
            [right, bottom],
            [left, bottom],
        ],
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "pass_name": pass_name,
    }


class OcrFusionIntegrationTest(unittest.TestCase):
    def test_short_low_confidence_hallucinations_are_removed(self):
        lines = [
            {
                "text": "真十三",
                "confidence": 0.52,
            },
            {
                "text": "二、频率稳定性",
                "confidence": 0.65,
            },
            {
                "text": "随机现象",
                "confidence": 0.76,
            },
        ]
        kept = _drop_short_low_confidence_noise(lines)
        self.assertEqual(
            [item["text"] for item in kept],
            ["二、频率稳定性", "随机现象"],
        )

    def test_high_precision_domain_confusions_are_normalised(self):
        text = (
            "概牵与频牵；随机事牛；必然事牛；"
            "互孕；称三为统计规律性；么理化定义"
        )
        corrected = _normalise_domain_terms(text)
        self.assertIn("概率与频率", corrected)
        self.assertIn("随机事件", corrected)
        self.assertIn("必然事件", corrected)
        self.assertIn("互斥", corrected)
        self.assertIn("称之为", corrected)
        self.assertIn("公理化定义", corrected)

    def test_math_context_normalises_set_symbols(self):
        self.assertIn("A∪B", _normalise_math_symbols("AUB"))
        self.assertIn("A∩B", _normalise_math_symbols("ANB"))
        self.assertIn("A∩B", _normalise_math_symbols("AOB"))
        self.assertIn("A⊂B", _normalise_math_symbols("ACB"))
        self.assertIn("ω∈S", _normalise_math_symbols("WES"))
        self.assertIn("ω∉S", _normalise_math_symbols("w±S"))
        self.assertEqual(
            _normalise_math_symbols("普通文本A与B"),
            "普通文本A与B",
        )

    def test_wrapped_definition_lines_are_joined_but_headings_stay(self):
        meta = [
            _line("一、样本空间", 0.9, "原图", 0, 0, 180, 20),
            _line(
                "对随机现象的研究必然要联系到对客观事物进行“调",
                0.9,
                "原图",
                0,
                40,
                300,
                60,
            ),
            _line(
                "查、观察或实验”，统称为随机试验",
                0.9,
                "原图",
                0,
                72,
                300,
                92,
            ),
            _line(
                "二、事件",
                0.9,
                "原图",
                0,
                110,
                100,
                130,
            ),
        ]
        text = reflow_ocr_lines(meta)
        lines = text.splitlines()
        self.assertEqual(lines[0], "一、样本空间")
        self.assertIn("调查、观察或实验", lines[1])
        self.assertIn("随机试验", lines[1])
        self.assertEqual(lines[2], "二、事件")

    def test_dark_phone_bars_are_cropped_automatically(self):
        image = Image.new("RGB", (300, 600), "black")
        draw = ImageDraw.Draw(image)
        draw.rectangle((15, 150, 285, 450), fill="white")
        box = _document_crop_box(image)
        self.assertIsNotNone(box)
        self.assertGreaterEqual(box[1], 140)
        self.assertLessEqual(box[3], 460)

    def test_model_boxes_separate_status_bar_from_dense_page(self):
        ui_lines = [
            _line("7:12", 0.9, "原图", 20, 20, 80, 40),
            _line("64", 0.9, "原图", 250, 20, 280, 40),
            _line("1/10", 0.9, "原图", 120, 100, 180, 120),
        ]
        page_lines = [
            _line(
                f"正文第{index}行内容",
                0.9,
                "原图",
                20,
                180 + index * 35,
                280,
                200 + index * 35,
            )
            for index in range(8)
        ]
        box = _model_crop_box((300, 600), ui_lines + page_lines)
        self.assertIsNotNone(box)
        self.assertGreater(box[1], 120)
        self.assertGreaterEqual(box[0], 0)

    def test_model_crop_removes_neighbouring_page_strip(self):
        main_lines = [
            _line(
                f"主页第{index}行文字内容",
                0.9,
                "原图",
                20,
                100 + index * 35,
                330,
                122 + index * 35,
            )
            for index in range(9)
        ]
        neighbour_lines = [
            _line(
                f"邻页{index}",
                0.9,
                "原图",
                530,
                130 + index * 70,
                595,
                150 + index * 70,
            )
            for index in range(3)
        ]
        box = _model_crop_box(
            (600, 520),
            main_lines + neighbour_lines,
        )
        self.assertIsNotNone(box)
        self.assertLess(box[2], 530)

    def test_passes_are_fused_by_box_and_agreement_beats_single_verbose_pass(self):
        box = (10, 20, 180, 45)
        passes = [
            [_line("云计箅服务", 0.61, "原图", *box)],
            [_line("云计算服务", 0.79, "放大", *box)],
            [_line("云计算服务模式", 0.78, "增强", *box)],
        ]
        fused = _fuse_passes(passes)
        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["text"], "云计算服务")
        self.assertEqual(fused[0]["pass_count"], 3)
        self.assertTrue(fused[0]["alternatives"])
        self.assertTrue(fused[0]["needs_review"])

    def test_union_keeps_a_line_missed_by_one_pass(self):
        passes = [
            [_line("第一行", 0.9, "原图", 0, 0, 100, 20)],
            [_line("第二行", 0.9, "放大", 0, 40, 100, 60)],
        ]
        fused = _fuse_passes(passes)
        self.assertEqual(
            {item["text"] for item in fused},
            {"第一行", "第二行"},
        )

    def test_two_column_reading_order_is_recovered(self):
        lines = [
            _line("问题一", 0.9, "原图", 0, 0, 70, 20),
            _line("答案一", 0.9, "原图", 200, 0, 320, 20),
            _line("问题二", 0.9, "原图", 0, 50, 70, 70),
            _line("答案二", 0.9, "原图", 200, 50, 320, 70),
        ]
        order = _xy_cut([0, 1, 2, 3], lines, 320, 80)
        texts = [lines[index]["text"] for index in order]
        self.assertEqual(
            texts,
            ["问题一", "问题二", "答案一", "答案二"],
        )

    def test_layout_rebuild_pairs_cornell_questions_and_sections(self):
        meta = [
            _line("什么是栈？", 0.9, "原图", 0, 0, 90, 20),
            _line("1. 定义", 0.9, "原图", 180, 0, 300, 20),
            _line("栈是后进先出的线性表", 0.9, "原图", 180, 30, 350, 50),
            _line("队列是什么？", 0.9, "原图", 0, 80, 100, 100),
            _line("2. 队列", 0.9, "原图", 180, 80, 280, 100),
            _line("队列是先进先出的线性表", 0.9, "原图", 180, 110, 350, 130),
        ]
        text = rebuild_text(meta)
        self.assertLess(text.index("什么是栈"), text.index("栈是后进先出"))
        self.assertLess(text.index("什么是栈"), text.index("队列是什么"))
        self.assertLess(text.index("队列是什么"), text.index("队列是先进先出"))


class AuxiliaryFilterTest(unittest.TestCase):
    def test_obvious_noise_and_valid_question_are_classified_conservatively(self):
        self.assertTrue(is_noise_sentence("第 12 页"))
        self.assertTrue(is_fragment_term("够大"))
        self.assertTrue(is_fragment_term("构培养"))
        self.assertFalse(is_fragment_term("为什么使用Hive？"))
        self.assertFalse(is_fragment_term("云计算服务模式"))
        self.assertFalse(is_fragment_term("主要功能"))


if __name__ == "__main__":
    unittest.main()
