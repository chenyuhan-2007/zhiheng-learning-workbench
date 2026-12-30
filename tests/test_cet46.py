import unittest

from studyguard.knowledge import extract_knowledge
from studyguard.questions import generate_questions
from studyguard.semantic import RuleBasedComparator


class CET46DomainTest(unittest.TestCase):
    def test_structured_knowledge_card_extraction(self):
        text = (
            "[词汇] abandon | /əˈbændən/ | v. | 放弃；抛弃 | "
            "搭配：abandon a plan | 例句：He abandoned the plan.\n"
            "[语法] The number of + 复数名词 | - | grammar | "
            "表示“……的数量”，作主语时谓语动词用单数 | "
            "规则：The number of students is increasing."
        )
        cards = extract_knowledge(text)
        self.assertEqual(len(cards), 2)
        self.assertEqual(cards[0]["category"], "词汇")
        self.assertEqual(cards[0]["term"], "abandon")
        self.assertEqual(cards[0]["part_of_speech"], "v.")
        self.assertIn("abandon a plan", cards[0]["collocations"])
        self.assertEqual(cards[1]["category"], "语法")

    def test_english_rule_detectors(self):
        rule = RuleBasedComparator()
        pos = rule.compare(
            "[词汇] abandon | /əˈbændən/ | v. | 放弃；抛弃",
            "[词汇] abandon | /əˈbændən/ | adj. | 放弃；抛弃",
        )
        self.assertIn("词性变化", pos["diff_types"])
        collocation = rule.compare(
            "be accustomed to doing sth. | 结构：be accustomed to + V-ing",
            "be accustomed to doing sth. | 结构：be accustomed to + 动词原形",
        )
        self.assertIn("搭配或介词变化", collocation["diff_types"])
        grammar = rule.compare(
            "The number of students is increasing.",
            "The number of students are increasing.",
        )
        self.assertIn("语法形式变化", grammar["diff_types"])

    def test_cet_question_generation(self):
        card = {
            "id": 7,
            "category": "词汇",
            "term": "abandon",
            "phonetic": "/əˈbændən/",
            "part_of_speech": "v.",
            "explanation": "放弃；抛弃",
            "key_sentence": "[词汇] abandon | v. | 放弃；抛弃",
            "collocations": "搭配：abandon a plan",
            "example": "He abandoned the plan.",
            "source_title": "CET-4/6词表",
            "source_kind": "教材",
        }
        questions = generate_questions(
            card, ["单项选择题", "填空题", "简答题"], ["n. 影响；结果"]
        )
        self.assertEqual(len(questions), 3)
        mcq = next(item for item in questions if item["qtype"] == "单项选择题")
        self.assertEqual(len(mcq["options"]), 4)
        self.assertIn("abandon", mcq["stem"].lower())
        fill = next(item for item in questions if item["qtype"] == "填空题")
        self.assertEqual(fill["answer"], "abandon")
        self.assertIn("________", fill["stem"])


if __name__ == "__main__":
    unittest.main()
