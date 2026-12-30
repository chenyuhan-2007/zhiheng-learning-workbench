from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ARTIFACTS_DIR, PAIRS_PATH, RESULTS_DIR, ensure_directories
from .dataset import write_pairs_csv
from .semantic import PairFeaturizer, RuleBasedComparator, SemanticService, binary_metrics


def _load_pairs(path: Path = PAIRS_PATH) -> pd.DataFrame:
    if not path.exists():
        write_pairs_csv(path)
    df = pd.read_csv(path)
    required = {"group_id", "textbook", "note", "label", "diff_type", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"数据集缺少字段：{sorted(missing)}")
    return df


def _pairs(df: pd.DataFrame) -> list[tuple[str, str]]:
    return list(zip(df["textbook"].astype(str), df["note"].astype(str)))


def _predict_labels(model, pairs: list[tuple[str, str]]) -> list[int]:
    return [int(value) for value in model.predict(pairs)]


def train_and_evaluate(
    pairs_path: Path = PAIRS_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    ensure_directories()
    df = _load_pairs(Path(pairs_path))
    train_df = df[df["split"] == "train"].copy()
    dev_df = df[df["split"] == "dev"].copy()
    test_df = df[df["split"] == "test"].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("训练集或测试集为空，请检查split字段。")

    x_train, y_train = _pairs(train_df), train_df["label"].astype(int).tolist()
    x_dev, y_dev = _pairs(dev_df), dev_df["label"].astype(int).tolist()
    x_test, y_test = _pairs(test_df), test_df["label"].astype(int).tolist()
    x_fit = x_train + x_dev
    y_fit = y_train + y_dev

    logreg = Pipeline(
        [
            ("features", PairFeaturizer(max_features=18000, ngram_max=5)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2500,
                    class_weight="balanced",
                    C=2.0,
                    random_state=42,
                ),
            ),
        ]
    )
    logreg.fit(x_fit, y_fit)

    def make_mlp(svd_components: int, hidden: tuple[int, ...], alpha: float) -> Pipeline:
        return Pipeline(
            [
                ("features", PairFeaturizer(max_features=18000, ngram_max=5)),
                ("svd", TruncatedSVD(n_components=svd_components, random_state=42)),
                ("scale", StandardScaler()),
                (
                    "classifier",
                    MLPClassifier(
                        hidden_layer_sizes=hidden,
                        activation="relu",
                        alpha=alpha,
                        learning_rate_init=0.002,
                        max_iter=1500,
                        random_state=42,
                    ),
                ),
            ]
        )

    # Select MLP hyperparameters on the validation split only.
    best_dev_f1 = -1.0
    best_config: tuple[int, tuple[int, ...], float] = (32, (64, 32), 0.001)
    if x_dev and len(set(y_dev)) > 1:
        for svd_components, hidden, alpha in (
            (16, (32,), 0.001),
            (16, (64,), 0.001),
            (24, (64,), 0.001),
            (32, (64,), 0.001),
            (32, (64, 32), 0.001),
            (32, (64, 32), 0.01),
            (48, (64, 32), 0.001),
        ):
            candidate = make_mlp(svd_components, hidden, alpha)
            candidate.fit(x_train, y_train)
            dev_pred = _predict_labels(candidate, x_dev)
            dev_f1 = binary_metrics(y_dev, dev_pred)["f1"]
            if dev_f1 > best_dev_f1:
                best_dev_f1 = dev_f1
                best_config = (svd_components, hidden, alpha)

    mlp = make_mlp(*best_config)
    mlp.fit(x_fit, y_fit)

    rule = RuleBasedComparator()
    predictions: dict[str, list[int]] = {
        "纯规则": [rule.compare(a, b)["label"] for a, b in x_test],
        "TF-IDF+逻辑回归": _predict_labels(logreg, x_test),
        "TF-IDF+MLP": _predict_labels(mlp, x_test),
    }

    logreg_probs = logreg.predict_proba(x_test)[:, 1]
    mlp_probs = mlp.predict_proba(x_test)[:, 1]
    rule_types = []
    for (a, b) in x_test:
        result = rule.compare(a, b)
        rule_types.append(set(result["diff_types"]))
    hybrid_predictions: list[int] = []
    strong = {
        "否定词变化",
        "比较符号变化",
        "数字或单位变化",
        "前提条件变化",
        "结论方向变化",
        "词性变化",
        "搭配或介词变化",
        "语法形式变化",
        "概念或关键词变化",
    }
    for rules, lr_prob, mlp_prob in zip(rule_types, logreg_probs, mlp_probs):
        max_prob = max(float(lr_prob), float(mlp_prob))
        threshold = 0.30 if (rules & strong) else 0.45
        hybrid_predictions.append(1 if max_prob >= threshold else 0)
    predictions["混合方案"] = hybrid_predictions

    # Train the project-owned PyTorch model on the same group-isolated split.
    # Keeping one entry point makes the full experiment reproducible with one
    # command while the standalone script remains available for ablation.
    from .deep_semantic import train_bilstm

    deep_summary = train_bilstm(
        pairs_path=Path(pairs_path),
        artifacts_dir=artifacts_dir,
        results_dir=results_dir,
    )
    deep_prediction_path = results_dir / "deep_test_predictions.csv"
    deep_predictions = pd.read_csv(deep_prediction_path)
    if len(deep_predictions) != len(test_df):
        raise ValueError("深度模型测试集预测数量与测试集不一致。")
    predictions["BiLSTM+Attention"] = (
        deep_predictions["BiLSTM+Attention"].astype(int).tolist()
    )
    deep_probs = deep_predictions["BiLSTM不一致概率"].astype(float).tolist()

    metrics: dict[str, dict[str, float]] = {}
    for name, pred in predictions.items():
        metrics[name] = binary_metrics(y_test, pred)

    artifacts_dir = Path(artifacts_dir)
    results_dir = Path(results_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(logreg, artifacts_dir / "tfidf_logreg.joblib")
    joblib.dump(mlp, artifacts_dir / "tfidf_mlp.joblib")

    prediction_frame = test_df[
        ["group_id", "textbook", "note", "label", "diff_type"]
    ].copy()
    prediction_frame["纯规则"] = predictions["纯规则"]
    prediction_frame["TF-IDF+逻辑回归"] = predictions["TF-IDF+逻辑回归"]
    prediction_frame["TF-IDF+MLP"] = predictions["TF-IDF+MLP"]
    prediction_frame["混合方案"] = predictions["混合方案"]
    prediction_frame["BiLSTM+Attention"] = predictions["BiLSTM+Attention"]
    prediction_frame["逻辑回归不一致概率"] = [round(float(v), 4) for v in logreg_probs]
    prediction_frame["MLP不一致概率"] = [round(float(v), 4) for v in mlp_probs]
    prediction_frame["BiLSTM不一致概率"] = [
        round(float(v), 4) for v in deep_probs
    ]
    prediction_frame.to_csv(
        results_dir / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )

    summary = {
        "dataset": {
            "total": int(len(df)),
            "train": int(len(train_df)),
            "dev": int(len(dev_df)),
            "test": int(len(test_df)),
            "positive_rate": round(float(df["label"].mean()), 4),
        },
        "metrics": metrics,
        "models": [
            "纯规则",
            "TF-IDF+逻辑回归",
            "TF-IDF+MLP",
            "混合方案",
            "BiLSTM+Attention",
        ],
        "deep_model": {
            "name": deep_summary["model"],
            "device": deep_summary["device"],
            "config": deep_summary["config"],
            "decision_threshold": deep_summary["decision_threshold"],
            "best_dev_f1": deep_summary["best_dev_f1"],
            "epochs_run": len(deep_summary["history"]),
        },
        "mlp_selection": {
            "svd_components": best_config[0],
            "hidden_layer_sizes": list(best_config[1]),
            "alpha": best_config[2],
            "dev_f1": round(float(best_dev_f1), 4) if best_dev_f1 >= 0 else None,
        },
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metric_rows = []
    for name, values in metrics.items():
        metric_rows.append({"方法": name, **values})
    pd.DataFrame(metric_rows).to_csv(
        results_dir / "metrics.csv", index=False, encoding="utf-8-sig"
    )
    # Preserve an existing local RoBERTa fine-tuning result when the faster
    # baseline/deep experiment is retrained. This lets the reproducible
    # commands in either order keep one unified comparison table.
    try:
        from .roberta_semantic import merge_roberta_metrics_into_unified

        merge_roberta_metrics_into_unified(results_dir)
        summary = json.loads(
            (results_dir / "metrics.json").read_text(encoding="utf-8")
        )
    except Exception:
        pass
    return summary


def ensure_models() -> SemanticService:
    service = SemanticService()
    if not service.ready:
        train_and_evaluate()
        service.reload()
    return service
