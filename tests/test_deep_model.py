import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "semantic_pairs.csv"
DEEP_ARTIFACT = ROOT / "artifacts" / "bilstm_semantic.pt"


class DeepSemanticDatasetTest(unittest.TestCase):
    def test_dataset_is_group_split_without_leakage(self):
        frame = pd.read_csv(DATASET_PATH)
        self.assertGreaterEqual(len(frame), 1100)
        self.assertEqual(
            set(frame.columns),
            {
                "group_id",
                "textbook",
                "note",
                "label",
                "diff_type",
                "split",
                "augmentation",
            },
        )
        group_splits = frame.groupby("group_id")["split"].nunique()
        self.assertEqual(int(group_splits.max()), 1)
        self.assertEqual(set(frame["split"]), {"train", "dev", "test"})
        self.assertTrue(set(frame["label"]).issubset({0, 1}))
        handwritten = frame[frame["group_id"].str.startswith("hw")]
        self.assertGreaterEqual(len(handwritten), 280)
        self.assertTrue(
            handwritten["augmentation"].str.startswith("手写笔记-").all()
        )


@unittest.skipUnless(DEEP_ARTIFACT.exists(), "深度模型尚未训练")
class DeepSemanticInferenceTest(unittest.TestCase):
    def test_bilstm_model_loads_and_predicts(self):
        import torch
        from studyguard.deep_semantic import (
            BiLSTMAttentionClassifier,
            DeepSemanticService,
        )

        service = DeepSemanticService()
        self.assertTrue(service.ready)
        exact = service.predict(
            "三角形的内角和等于180°。",
            "三角形的内角和等于180°。",
        )
        self.assertEqual(exact["label"], 0)
        self.assertTrue(exact["available"])
        result = service.predict(
            "栈是一种后进先出的线性表。",
            "栈是一种先进先出的线性表。",
        )
        self.assertTrue(result["available"])
        self.assertIn(result["label"], {0, 1})
        self.assertGreaterEqual(result["probability_inconsistent"], 0.0)
        self.assertLessEqual(result["probability_inconsistent"], 1.0)

        # The serialized artifact must reconstruct an executable PyTorch model.
        payload = torch.load(
            DEEP_ARTIFACT, map_location="cpu", weights_only=False
        )
        config = payload["config"]
        model = BiLSTMAttentionClassifier(
            vocab_size=len(payload["vocab"]),
            embedding_dim=config["embedding_dim"],
            hidden_dim=config["hidden_dim"],
            dropout=config["dropout"],
            feature_dim=config["feature_dim"],
        )
        model.load_state_dict(payload["state_dict"])
        self.assertEqual(
            payload["config"]["feature_dim"], 15
        )


if __name__ == "__main__":
    unittest.main()
