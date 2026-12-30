from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import ARTIFACTS_DIR, PAIRS_PATH, RESULTS_DIR
from .semantic import binary_metrics


DEFAULT_ROBERTA_MODEL = "uer/chinese_roberta_L-4_H-256"
FULL_ROBERTA_MODEL = "hfl/chinese-roberta-wwm-ext"
ROBERTA_METHOD_NAME = "中文RoBERTa微调"


def _require_transformers():
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "尚未安装 transformers。请先运行："
            "python -m pip install transformers"
        ) from exc
    return AutoTokenizer, AutoModelForSequenceClassification


class SentencePairDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.textbook = frame["textbook"].astype(str).tolist()
        self.note = frame["note"].astype(str).tolist()
        self.labels = frame["label"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "textbook": self.textbook[index],
            "note": self.note[index],
            "label": self.labels[index],
        }


def _make_loader(
    frame: pd.DataFrame,
    tokenizer,
    *,
    batch_size: int,
    max_length: int,
    shuffle: bool,
) -> DataLoader:
    def collate(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = tokenizer(
            [item["textbook"] for item in items],
            [item["note"] for item in items],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(
            [item["label"] for item in items], dtype=torch.long
        )
        return dict(encoded)

    return DataLoader(
        SentencePairDataset(frame),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
    )


def _evaluate_model(
    model,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[float], float]:
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            total_loss += float(output.loss.item()) * len(batch["labels"])
            probs = torch.softmax(output.logits, dim=-1)[:, 1].cpu().tolist()
            probabilities.extend(float(value) for value in probs)
            labels.extend(int(value) for value in batch["labels"].cpu().tolist())
    return (
        labels,
        probabilities,
        total_loss / max(len(loader.dataset), 1),
    )


def train_roberta(
    pairs_path: Path = PAIRS_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    results_dir: Path = RESULTS_DIR,
    *,
    model_name: str = DEFAULT_ROBERTA_MODEL,
    epochs: int = 3,
    batch_size: int = 16,
    max_length: int = 256,
    learning_rate: float = 3e-5,
) -> dict[str, Any]:
    """Fine-tune an open-source Chinese RoBERTa/BERT on sentence pairs.

    The pretrained model is downloaded once and saved locally. Runtime
    inference and the rest of the application never need an external LLM API.
    """
    AutoTokenizer, AutoModelForSequenceClassification = _require_transformers()
    artifacts_dir = Path(artifacts_dir)
    results_dir = Path(results_dir)
    output_dir = artifacts_dir / "roberta_semantic"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(min(6, max(1, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frame = pd.read_csv(pairs_path)
    train_df = frame[frame["split"] == "train"].copy()
    dev_df = frame[frame["split"] == "dev"].copy()
    test_df = frame[frame["split"] == "test"].copy()
    if train_df.empty or dev_df.empty or test_df.empty:
        raise ValueError("训练集、验证集或测试集为空。")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    ).to(device)
    if hasattr(model.config, "hidden_dropout_prob"):
        model.config.hidden_dropout_prob = 0.20
    if hasattr(model.config, "attention_probs_dropout_prob"):
        model.config.attention_probs_dropout_prob = 0.20
    if hasattr(model, "classifier") and hasattr(model.classifier, "dropout"):
        model.classifier.dropout = torch.nn.Dropout(0.20)
    train_loader = _make_loader(
        train_df,
        tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        shuffle=True,
    )
    dev_loader = _make_loader(
        dev_df,
        tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        shuffle=False,
    )
    test_loader = _make_loader(
        test_df,
        tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.05
    )
    total_steps = max(len(train_loader) * epochs, 1)

    def lr_lambda(step: int) -> float:
        progress = min(max(step / total_steps, 0.0), 1.0)
        return max(0.1, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_dev_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            loss = F.cross_entropy(
                output.logits,
                batch["labels"],
                label_smoothing=0.05,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * len(batch["labels"])

        dev_labels, dev_probs, dev_loss = _evaluate_model(
            model, dev_loader, device
        )
        dev_pred = [1 if probability >= 0.5 else 0 for probability in dev_probs]
        dev_metrics = binary_metrics(dev_labels, dev_pred)
        dev_f1 = float(dev_metrics["f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(
                    total_loss / max(len(train_loader.dataset), 1), 4
                ),
                "dev_loss": round(dev_loss, 4),
                "dev_f1": round(dev_f1, 4),
            }
        )
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)

    dev_labels, dev_probs, _ = _evaluate_model(model, dev_loader, device)
    thresholds = np.arange(0.20, 0.81, 0.025)
    best_threshold = 0.5
    best_threshold_f1 = -1.0
    for threshold in thresholds:
        candidate = [
            1 if probability >= float(threshold) else 0
            for probability in dev_probs
        ]
        candidate_f1 = binary_metrics(dev_labels, candidate)["f1"]
        if candidate_f1 > best_threshold_f1:
            best_threshold_f1 = candidate_f1
            best_threshold = float(threshold)

    test_labels, test_probs, _ = _evaluate_model(model, test_loader, device)
    test_pred = [
        1 if probability >= best_threshold else 0
        for probability in test_probs
    ]
    test_metrics = binary_metrics(test_labels, test_pred)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    prediction_frame = test_df[
        ["group_id", "textbook", "note", "label", "diff_type"]
    ].copy()
    prediction_frame[ROBERTA_METHOD_NAME] = test_pred
    prediction_frame["RoBERTa不一致概率"] = [
        round(float(value), 6) for value in test_probs
    ]
    prediction_frame.to_csv(
        results_dir / "roberta_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dev_prediction_frame = dev_df[
        ["group_id", "textbook", "note", "label", "diff_type"]
    ].copy()
    dev_prediction_frame["RoBERTa不一致概率"] = [
        round(float(value), 6) for value in dev_probs
    ]
    dev_prediction_frame.to_csv(
        results_dir / "roberta_dev_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "model": ROBERTA_METHOD_NAME,
        "pretrained_model": model_name,
        "task": "句子对语义一致性二分类",
        "device": str(device),
        "dataset": {
            "train": int(len(train_df)),
            "dev": int(len(dev_df)),
            "test": int(len(test_df)),
        },
        "config": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "max_length": int(max_length),
            "learning_rate": float(learning_rate),
            "decision_threshold": round(best_threshold, 4),
        },
        "best_dev_f1": round(best_dev_f1, 4),
        "threshold_dev_f1": round(best_threshold_f1, 4),
        "metrics": test_metrics,
        "history": history,
        "artifact_dir": str(output_dir),
    }
    (results_dir / "roberta_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


class RobertaSemanticService:
    """Load a locally fine-tuned RoBERTa/BERT artifact without network calls."""

    def __init__(self, artifact_dir: Path = ARTIFACTS_DIR / "roberta_semantic"):
        self.artifact_dir = Path(artifact_dir)
        self.tokenizer = None
        self.model = None
        self.threshold = 0.5
        self.available = False
        try:
            if not (self.artifact_dir / "config.json").exists():
                return
            AutoTokenizer, AutoModelForSequenceClassification = _require_transformers()
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.artifact_dir, local_files_only=True
            )
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.artifact_dir, local_files_only=True
            )
            self.model.eval()
            metrics_path = RESULTS_DIR / "roberta_metrics.json"
            if metrics_path.exists():
                summary = json.loads(metrics_path.read_text(encoding="utf-8"))
                self.threshold = float(
                    summary.get("config", {}).get("decision_threshold", 0.5)
                )
            self.available = True
        except Exception:
            self.available = False

    def predict(self, textbook: str, note: str) -> dict[str, Any]:
        if not self.available or self.tokenizer is None or self.model is None:
            return {
                "label": 0,
                "confidence": 0.0,
                "probability_inconsistent": 0.0,
                "available": False,
                "threshold": self.threshold,
            }
        encoded = self.tokenizer(
            textbook,
            note,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        )
        with torch.no_grad():
            logits = self.model(**encoded).logits
            probability = float(
                torch.softmax(logits, dim=-1)[0, 1].cpu().item()
            )
        label = 1 if probability >= self.threshold else 0
        return {
            "label": label,
            "confidence": round(
                probability if label else 1.0 - probability, 4
            ),
            "probability_inconsistent": round(probability, 4),
            "available": True,
            "threshold": self.threshold,
        }


def merge_roberta_metrics_into_unified(results_dir: Path = RESULTS_DIR) -> None:
    """Append an existing RoBERTa result to the common experiment table."""
    results_dir = Path(results_dir)
    roberta_path = results_dir / "roberta_metrics.json"
    metrics_path = results_dir / "metrics.json"
    if not roberta_path.exists():
        return
    roberta_summary = json.loads(roberta_path.read_text(encoding="utf-8"))
    if metrics_path.exists():
        summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "dataset": roberta_summary["dataset"],
            "metrics": {},
            "models": [],
        }
    method = ROBERTA_METHOD_NAME
    summary.setdefault("metrics", {})[method] = roberta_summary["metrics"]
    models = summary.setdefault("models", [])
    if method not in models:
        models.append(method)
    summary["roberta_model"] = {
        "pretrained_model": roberta_summary["pretrained_model"],
        "device": roberta_summary["device"],
        "config": roberta_summary["config"],
        "best_dev_f1": roberta_summary["best_dev_f1"],
        "epochs_run": len(roberta_summary["history"]),
    }
    metrics_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rows = [
        {"方法": name, **values}
        for name, values in summary["metrics"].items()
    ]
    pd.DataFrame(rows).to_csv(
        results_dir / "metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    base_predictions = results_dir / "test_predictions.csv"
    roberta_predictions = results_dir / "roberta_test_predictions.csv"
    if base_predictions.exists() and roberta_predictions.exists():
        base = pd.read_csv(base_predictions)
        roberta = pd.read_csv(roberta_predictions)
        for column in (
            ROBERTA_METHOD_NAME,
            "RoBERTa不一致概率",
        ):
            if column in roberta.columns and len(base) == len(roberta):
                base[column] = roberta[column].values
        base.to_csv(
            base_predictions, index=False, encoding="utf-8-sig"
        )
