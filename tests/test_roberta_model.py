import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROBERTA_DIR = ROOT / "artifacts" / "roberta_semantic"
ROBERTA_METRICS = ROOT / "results" / "roberta_metrics.json"


@unittest.skipUnless(
    ROBERTA_DIR.exists()
    and ROBERTA_METRICS.exists()
    and any(
        (ROBERTA_DIR / filename).exists()
        for filename in ("model.safetensors", "pytorch_model.bin")
    ),
    "中文RoBERTa微调模型尚未训练",
)
class RobertaModelTest(unittest.TestCase):
    def test_local_roberta_model_loads_and_predicts(self):
        from studyguard.roberta_semantic import RobertaSemanticService

        service = RobertaSemanticService(ROBERTA_DIR)
        self.assertTrue(service.available)
        result = service.predict(
            "三角形内角和等于180°。",
            "三角形的三个内角之和是180度。",
        )
        self.assertTrue(result["available"])
        self.assertIn(result["label"], {0, 1})
        self.assertGreaterEqual(result["probability_inconsistent"], 0.0)
        self.assertLessEqual(result["probability_inconsistent"], 1.0)

    def test_roberta_metrics_are_recorded(self):
        summary = json.loads(ROBERTA_METRICS.read_text(encoding="utf-8"))
        self.assertEqual(summary["model"], "中文RoBERTa微调")
        self.assertIn(summary["pretrained_model"], {
            "uer/chinese_roberta_L-4_H-256",
            "hfl/chinese-roberta-wwm-ext",
        })
        self.assertIn("f1", summary["metrics"])
        self.assertGreaterEqual(summary["metrics"]["f1"], 0.0)
        self.assertLessEqual(summary["metrics"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
