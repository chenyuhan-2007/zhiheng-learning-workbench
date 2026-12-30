import unittest
from pathlib import Path

from studyguard.cet_import import parse_dictionary_file, parse_question_file


class CETImportTest(unittest.TestCase):
    def test_parse_dictionary_csv_template(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "data" / "templates" / "cet_dictionary_template.csv"
        records = parse_dictionary_file(path.name, path.read_bytes())
        self.assertGreaterEqual(len(records), 3)
        self.assertEqual(records[0]["term"], "abandon")
        self.assertEqual(records[0]["part_of_speech"], "v.")
        self.assertEqual(records[1]["category"], "搭配")

    def test_parse_question_csv_template(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "data" / "templates" / "cet_exam_template.csv"
        records = parse_question_file(path.name, path.read_bytes())
        self.assertGreaterEqual(len(records), 2)
        self.assertEqual(records[0]["qtype"], "单项选择题")
        self.assertEqual(len(records[0]["options"]), 4)
        self.assertEqual(records[1]["qtype"], "填空题")

    def test_parse_text_exam_file(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "data" / "materials" / "cet46_exam.txt"
        records = parse_question_file(path.name, path.read_bytes())
        self.assertEqual(len(records), 5)
        self.assertEqual(records[0]["answer"], "B")
        self.assertEqual(records[2]["qtype"], "填空题")


if __name__ == "__main__":
    unittest.main()
