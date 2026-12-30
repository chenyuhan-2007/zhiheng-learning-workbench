from __future__ import annotations

import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import ARTIFACTS_DIR, PAIRS_PATH, RESULTS_DIR
from .semantic import binary_metrics, pair_numeric_features


SPECIAL_TOKENS = {"[PAD]": 0, "[UNK]": 1, "[SEP]": 2}


def _char_tokens(text: str) -> list[str]:
    return [token for token in str(text).strip().lower() if not token.isspace()]


def build_vocab(pairs: list[tuple[str, str]]) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for textbook, note in pairs:
        counter.update(_char_tokens(textbook))
        counter.update(_char_tokens(note))
    vocab = dict(SPECIAL_TOKENS)
    for token, count in counter.most_common():
        if count >= 1 and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_pair(
    textbook: str, note: str, vocab: dict[str, int], max_length: int = 256
) -> tuple[list[int], int]:
    tokens = (
        _char_tokens(textbook)
        + ["[SEP]"]
        + _char_tokens(note)
    )
    ids = [vocab.get(token, vocab["[UNK]"]) for token in tokens][:max_length]
    original_length = max(len(ids), 1)
    if len(ids) < max_length:
        ids.extend([vocab["[PAD]"]] * (max_length - len(ids)))
    return ids, original_length


class PairDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        vocab: dict[str, int],
        max_length: int = 256,
        feature_mean: np.ndarray | None = None,
        feature_std: np.ndarray | None = None,
    ):
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.samples: list[tuple[list[int], int, int, list[float]]] = []
        for _, row in frame.iterrows():
            ids, length = encode_pair(
                str(row["textbook"]), str(row["note"]), vocab, max_length
            )
            features = np.asarray(
                pair_numeric_features(str(row["textbook"]), str(row["note"])),
                dtype=np.float32,
            )
            if feature_mean is not None and feature_std is not None:
                features = (features - feature_mean) / feature_std
            self.samples.append(
                (ids, length, int(row["label"]), features.tolist())
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        ids, length, label, features = self.samples[index]
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(length, dtype=torch.long),
            torch.tensor(label, dtype=torch.float32),
            torch.tensor(features, dtype=torch.float32),
        )


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 96,
        hidden_dim: int = 64,
        dropout: float = 0.30,
        feature_dim: int = 15,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=SPECIAL_TOKENS["[PAD]"]
        )
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        # Two-branch fusion: the BiLSTM-Attention branch models the complete
        # sentence pair, while the compact feature branch keeps logically
        # important differences such as negation or changed numbers stable
        # when a test sample contains an unseen knowledge point.
        self.sequence_classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.feature_classifier = nn.Sequential(
            nn.Linear(feature_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True
        )
        max_length = output.size(1)
        mask = torch.arange(max_length, device=output.device).unsqueeze(0)
        mask = mask < lengths.unsqueeze(1).to(output.device)

        attention_logits = self.attention(output).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~mask, -1e9)
        attention_weights = torch.softmax(attention_logits, dim=1)
        attention_pooled = torch.sum(
            output * attention_weights.unsqueeze(-1), dim=1
        )
        max_pooled = output.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values
        sequence_repr = self.dropout(
            torch.cat([attention_pooled, max_pooled], dim=1)
        )
        sequence_logit = self.sequence_classifier(sequence_repr).squeeze(-1)
        feature_logit = self.feature_classifier(features).squeeze(-1)
        return sequence_logit + feature_logit


def _predict_logits(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[float]]:
    probabilities = _predict_probs(model, loader, device)
    labels = [1 if probability >= 0.5 else 0 for probability in probabilities]
    return labels, probabilities


def _predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> list[float]:
    model.eval()
    probabilities: list[float] = []
    with torch.no_grad():
        for input_ids, lengths, batch_labels, features in loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            features = features.to(device)
            logits = model(input_ids, lengths, features)
            probs = torch.sigmoid(logits).cpu().numpy()
            probabilities.extend(probs.tolist())
    return probabilities


def load_deep_model(
    artifact_path: Path = ARTIFACTS_DIR / "bilstm_semantic.pt",
) -> tuple[
    BiLSTMAttentionClassifier,
    dict[str, int],
    dict[str, Any],
    float,
    np.ndarray,
    np.ndarray,
] | None:
    if not artifact_path.exists():
        return None
    payload = torch.load(artifact_path, map_location="cpu", weights_only=False)
    vocab = payload["vocab"]
    config = payload["config"]
    feature_mean = np.asarray(payload["feature_mean"], dtype=np.float32)
    feature_std = np.asarray(payload["feature_std"], dtype=np.float32)
    model = BiLSTMAttentionClassifier(
        vocab_size=len(vocab),
        embedding_dim=int(config.get("embedding_dim", 96)),
        hidden_dim=int(config.get("hidden_dim", 64)),
        dropout=float(config.get("dropout", 0.30)),
        feature_dim=int(config.get("feature_dim", 15)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    threshold = float(payload.get("threshold", 0.5))
    return model, vocab, config, threshold, feature_mean, feature_std


class DeepSemanticService:
    """Optional local BiLSTM+Attention inference adapter."""

    def __init__(
        self,
        artifact_path: Path = ARTIFACTS_DIR / "bilstm_semantic.pt",
    ):
        self.artifact_path = Path(artifact_path)
        self.payload = None
        try:
            self.payload = load_deep_model(self.artifact_path)
        except Exception:
            self.payload = None

    @property
    def ready(self) -> bool:
        return self.payload is not None

    def predict(self, textbook: str, note: str) -> dict[str, Any]:
        if self.payload is None:
            return {
                "label": 0,
                "confidence": 0.0,
                "probability_inconsistent": 0.0,
                "available": False,
            }
        model, vocab, config, threshold, feature_mean, feature_std = self.payload
        normalized_textbook = re.sub(
            r"[\W_]+", "", str(textbook).lower()
        )
        normalized_note = re.sub(r"[\W_]+", "", str(note).lower())
        if normalized_textbook and normalized_textbook == normalized_note:
            return {
                "label": 0,
                "confidence": 0.99,
                "probability_inconsistent": 0.01,
                "threshold": round(threshold, 4),
                "available": True,
            }
        ids, length = encode_pair(
            textbook, note, vocab, int(config.get("max_length", 256))
        )
        input_ids = torch.tensor([ids], dtype=torch.long)
        lengths = torch.tensor([length], dtype=torch.long)
        features = np.asarray(
            pair_numeric_features(textbook, note), dtype=np.float32
        )
        features = (features - feature_mean) / feature_std
        feature_tensor = torch.as_tensor(
            np.expand_dims(features, axis=0), dtype=torch.float32
        )
        with torch.no_grad():
            prob = float(
                torch.sigmoid(
                    model(input_ids, lengths, feature_tensor)
                ).cpu().item()
            )
        label = 1 if prob >= threshold else 0
        return {
            "label": label,
            "confidence": round(prob if label else 1.0 - prob, 4),
            "probability_inconsistent": round(prob, 4),
            "threshold": round(threshold, 4),
            "available": True,
        }


def train_bilstm(
    pairs_path: Path = PAIRS_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    results_dir: Path = RESULTS_DIR,
    epochs: int = 24,
    max_length: int = 256,
) -> dict[str, Any]:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    artifacts_dir = Path(artifacts_dir)
    results_dir = Path(results_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(pairs_path)
    train_df = frame[frame["split"] == "train"].copy()
    dev_df = frame[frame["split"] == "dev"].copy()
    test_df = frame[frame["split"] == "test"].copy()
    train_pairs = list(
        zip(train_df["textbook"].astype(str), train_df["note"].astype(str))
    )
    # Include validation text only in vocabulary construction; no validation
    # labels are used for training.
    vocab_pairs = train_pairs + list(
        zip(dev_df["textbook"].astype(str), dev_df["note"].astype(str))
    )
    vocab = build_vocab(vocab_pairs)
    max_length = max(
        max_length,
        max(
            len(_char_tokens(a)) + len(_char_tokens(b)) + 1
            for a, b in vocab_pairs
        ),
    )
    config = {
        "embedding_dim": 96,
        "hidden_dim": 64,
        "dropout": 0.30,
        "feature_dim": 15,
        "max_length": max_length,
    }
    model = BiLSTMAttentionClassifier(
        vocab_size=len(vocab),
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        feature_dim=config["feature_dim"],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    raw_train_features = np.asarray(
        [
            pair_numeric_features(str(a), str(b))
            for a, b in train_pairs
        ],
        dtype=np.float32,
    )
    feature_mean = raw_train_features.mean(axis=0)
    feature_std = raw_train_features.std(axis=0)
    feature_std[feature_std == 0] = 1.0
    train_dataset = PairDataset(
        train_df,
        vocab,
        max_length=max_length,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    dev_dataset = PairDataset(
        dev_df,
        vocab,
        max_length=max_length,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    test_dataset = PairDataset(
        test_df,
        vocab,
        max_length=max_length,
        feature_mean=feature_mean,
        feature_std=feature_std,
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    positives = int(train_df["label"].sum())
    negatives = len(train_df) - positives
    pos_weight = torch.tensor(
        [max(negatives / max(positives, 1), 1.0)], device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_dev_f1 = -1.0
    best_state = None
    patience = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, lengths, labels, features in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            features = features.to(device)
            optimizer.zero_grad()
            logits = model(input_ids, lengths, features)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)

        dev_pred, _ = _predict_logits(model, dev_loader, device)
        dev_metrics = binary_metrics(dev_df["label"].astype(int).tolist(), dev_pred)
        dev_f1 = float(dev_metrics["f1"])
        scheduler.step(dev_f1)
        history.append(
            {
                "epoch": epoch,
                "loss": round(total_loss / max(len(train_dataset), 1), 4),
                "dev_f1": round(dev_f1, 4),
            }
        )
        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= 6:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    dev_probs = _predict_probs(model, dev_loader, device)
    thresholds = np.arange(0.10, 0.81, 0.025)
    best_threshold = 0.5
    best_threshold_f1 = -1.0
    dev_labels = dev_df["label"].astype(int).tolist()
    for threshold in thresholds:
        candidate_pred = [
            1 if probability >= float(threshold) else 0
            for probability in dev_probs
        ]
        candidate_f1 = binary_metrics(dev_labels, candidate_pred)["f1"]
        if candidate_f1 > best_threshold_f1:
            best_threshold_f1 = candidate_f1
            best_threshold = float(threshold)
    dev_prediction_frame = dev_df[
        ["group_id", "textbook", "note", "label", "diff_type"]
    ].copy()
    dev_prediction_frame["BiLSTM不一致概率"] = [
        round(float(probability), 6) for probability in dev_probs
    ]
    dev_prediction_frame.to_csv(
        results_dir / "deep_dev_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    test_probs = _predict_probs(model, test_loader, device)
    test_pred = [
        1 if probability >= best_threshold else 0
        for probability in test_probs
    ]
    deep_metrics = binary_metrics(
        test_df["label"].astype(int).tolist(), test_pred
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifacts_dir / "bilstm_semantic.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab,
            "config": config,
            "threshold": best_threshold,
            "feature_mean": feature_mean.tolist(),
            "feature_std": feature_std.tolist(),
        },
        artifact_path,
    )
    prediction_frame = test_df[
        ["group_id", "textbook", "note", "label", "diff_type"]
    ].copy()
    prediction_frame["BiLSTM+Attention"] = test_pred
    prediction_frame["BiLSTM不一致概率"] = [
        round(float(probability), 6) for probability in test_probs
    ]
    prediction_frame.to_csv(
        results_dir / "deep_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    deep_summary = {
        "model": "BiLSTM+Attention",
        "device": str(device),
        "dataset": {
            "train": int(len(train_df)),
            "dev": int(len(dev_df)),
            "test": int(len(test_df)),
        },
        "config": config,
        "decision_threshold": round(best_threshold, 4),
        "threshold_dev_f1": round(best_threshold_f1, 4),
        "best_dev_f1": round(best_dev_f1, 4),
        "metrics": deep_metrics,
        "history": history,
    }
    (results_dir / "deep_metrics.json").write_text(
        __import__("json").dumps(
            deep_summary, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    return deep_summary
