import unittest

from studyguard.knowledge import extract_knowledge, split_sentences
from studyguard.questions import generate_questions, parse_exam_text
from studyguard.semantic import RuleBasedComparator, best_alignment
from studyguard.services import extract_material_knowledge, grade_answer


class CoreFlowTest(unittest.TestCase):
    def test_rule_catches_negation_comparator_and_number(self):
        rule = RuleBasedComparator()
        cases = [
            (
                "栈是一种后进先出的线性表。",
                "栈不是一种线性表。",
                "否定词变化",
            ),
            (
                "三角形的内角和等于180°。",
                "三角形的内角和等于190°。",
                "数字或单位变化",
            ),
            (
                "若a>b，则a+c>b+c。",
                "若a≥b，则a+c≥b+c。",
                "比较符号变化",
            ),
        ]
        for textbook, note, expected in cases:
            result = rule.compare(textbook, note)
            self.assertEqual(result["label"], 1)
            self.assertIn(expected, result["diff_types"])

    def test_rule_accepts_equivalent_paraphrase(self):
        textbook = "若函数f在区间I上可导且f'(x)大于等于0，则f在区间I上单调不减。"
        note = "如果函数f在区间I上可导，并且f'(x)≥0，那么f在该区间上单调不减。"
        result = RuleBasedComparator().compare(textbook, note)
        self.assertEqual(result["label"], 0)

    def test_knowledge_extraction(self):
        text = "栈是一种后进先出的线性表。队列是一种先进先出的线性表。"
        items = extract_knowledge(text)
        terms = {item["term"] for item in items}
        self.assertIn("栈", terms)
        self.assertIn("队列", terms)

    def test_knowledge_extraction_preserves_sections_for_summary(self):
        text = (
            "第一章 栈和队列\n"
            "栈是一种后进先出的线性表。队列是一种先进先出的线性表。\n"
            "第二章 排序\n"
            "冒泡排序是一种交换排序方法。"
        )
        items = extract_knowledge(text)
        categories = {item["term"]: item["category"] for item in items}
        self.assertEqual(categories.get("栈"), "栈和队列")
        self.assertEqual(categories.get("队列"), "栈和队列")
        self.assertEqual(categories.get("冒泡排序"), "排序")

    def test_alignment_and_exam_parser(self):
        textbook = [
            "栈是一种后进先出的线性表。",
            "队列是一种先进先出的线性表。",
        ]
        aligned, _ = best_alignment("栈按照后进先出的规则操作。", textbook)
        self.assertEqual(aligned, textbook[0])
        exam = """1. 栈的特点是（ ）
A. 先进先出
B. 后进先出
答案：B
解析：栈是后进先出的线性表。
知识点：栈"""
        parsed = parse_exam_text(exam)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["answer"], "B")
        self.assertEqual(parsed[0]["qtype"], "单项选择题")

    def test_question_generation_and_grading(self):
        knowledge = {
            "id": 1,
            "term": "栈",
            "explanation": "一种后进先出的线性表",
            "key_sentence": "栈是一种后进先出的线性表。",
            "source_title": "测试教材",
            "source_kind": "教材",
        }
        questions = generate_questions(
            knowledge, ["单项选择题", "填空题", "简答题"]
        )
        self.assertEqual(len(questions), 3)
        mcq = next(item for item in questions if item["qtype"] == "单项选择题")
        correct_letter = mcq["answer"]
        is_correct, score, _ = grade_answer(mcq, correct_letter)
        self.assertTrue(is_correct)
        self.assertEqual(score, 1.0)

    def test_extract_knowledge_from_exercises(self):
        material = {
            "id": 9,
            "title": "练习题",
            "kind": "试卷",
            "content": """1. 栈的主要特点是（ ）
A. 先进先出
B. 后进先出
答案：B
解析：栈是一种后进先出的线性表。
知识点：栈

2. 队列的主要特点是（ ）
A. 先进先出
B. 后进先出
答案：A
解析：队列是一种先进先出的线性表。
知识点：队列""",
        }
        items = extract_material_knowledge(material)
        by_term = {item["term"]: item for item in items}
        self.assertIn("栈", by_term)
        self.assertIn("队列", by_term)
        self.assertEqual(by_term["栈"]["category"], "习题提炼")
        self.assertIn("后进先出", by_term["栈"]["explanation"])

    def test_parse_caret_question_bank_and_summarize(self):
        content = """~~01|1.1|1|2
^^操作系统是对        进行管理的软件。
A、系统软件
B、系统硬件
C、计算机资源
D、计算机程序
^^C
~~01|1.2|1|2
^^分时操作系统通常采用_______策略为用户服务。
A、可靠性    B、时间片轮转
C、静态分配    D、短作业优先
^^B"""
        parsed = parse_exam_text(content)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["section"], "1.1")
        self.assertEqual(parsed[0]["answer"], "C")
        items = extract_material_knowledge(
            {"content": content, "kind": "试卷", "title": "题库"}
        )
        terms = {item["term"] for item in items}
        self.assertNotIn("1.1节习题要点", terms)
        self.assertNotIn("1.2节习题要点", terms)
        self.assertTrue(any("操作系统" in term for term in terms))
        self.assertTrue(any("分时" in term for term in terms))
        explanation = " ".join(item["explanation"] for item in items)
        self.assertIn("计算机资源", explanation)
        self.assertIn("时间片轮转", explanation)

    def test_generated_questions_use_single_fact_not_long_summary(self):
        item = {
            "id": 99,
            "term": "1.2节习题要点",
            "category": "习题提炼",
            "explanation": (
                "操作系统中采用多道程序设计技术提高CPU和外部设备的利用率；"
                "操作系统的基本类型主要有实时操作系统、批处理操作系统及分时操作系统；"
                "分时操作系统通常采用时间片轮转策略为用户服务。"
            ),
            "key_sentence": "整节很长的一段原始总结，不应该直接进入单题题干。",
            "source_title": "操作系统题库",
            "source_kind": "试卷",
        }
        fill = generate_questions(item, ["填空题"])[0]
        self.assertEqual(fill["stem"].count("________"), 1)
        self.assertLess(len(fill["stem"]), 100)
        self.assertIn(fill["answer"], item["explanation"])
        mcq = generate_questions(item, ["单项选择题"])[0]
        self.assertLess(len(mcq["stem"]), 60)
        for option in mcq["options"]:
            self.assertNotIn("资料中没有这一表述", option)
            self.assertLess(len(option), 120)

    def test_additional_question_types_and_grading(self):
        stack_knowledge = {
            "id": 201,
            "term": "栈",
            "category": "概念",
            "explanation": "栈是一种后进先出的线性表。",
            "key_sentence": "栈是一种后进先出的线性表。",
            "source_title": "数据结构",
            "source_kind": "教材",
        }
        generated = generate_questions(
            stack_knowledge,
            ["判断题", "流程题", "代码题"],
            variant=0,
        )
        by_type = {item["qtype"]: item for item in generated}
        self.assertIn("判断题", by_type)
        # A concept without ordered steps must not receive a fabricated flow
        # question. Supported types are generated only when the source permits.
        self.assertNotIn("流程题", by_type)
        self.assertIn("代码题", by_type)
        judgment = by_type["判断题"]
        is_correct, _, _ = grade_answer(judgment, judgment["answer"])
        self.assertTrue(is_correct)
        code_result = grade_answer(by_type["代码题"], by_type["代码题"]["answer"])
        self.assertTrue(code_result[0])

        process_knowledge = {
            "id": 203,
            "term": "数据处理流程",
            "category": "流程",
            "explanation": "主要流程包括：采集数据→清洗数据→分析结果。",
            "key_sentence": "数据处理主要流程包括：采集数据→清洗数据→分析结果。",
            "source_title": "大数据概论",
            "source_kind": "教材",
        }
        flow_questions = generate_questions(
            process_knowledge, ["流程题"], variant=0
        )
        self.assertEqual(len(flow_questions), 1)
        self.assertIn("→", flow_questions[0]["answer"])

        calculation_knowledge = {
            "id": 202,
            "term": "样本方差分母",
            "category": "公式",
            "explanation": "样本方差计算中，分母通常使用n-1。",
            "key_sentence": "样本方差计算中，分母通常使用n-1。",
            "source_title": "概率统计",
            "source_kind": "教材",
        }
        calculation = generate_questions(
            calculation_knowledge, ["计算题"], variant=0
        )[0]
        self.assertIn("n=", calculation["stem"])
        self.assertTrue(calculation["answer"].isdigit())
        self.assertTrue(grade_answer(calculation, calculation["answer"])[0])


if __name__ == "__main__":
    unittest.main()
