"""用公开中文 NLI 模型（StructBERT base，达摩院 iic）做「一致 / 未涉及 / 不一致」判定。

与 chain/nli_judge.py 的区别：那个是我方用字符特征自训的线性模型，实测在课件语料上只有
0.50 上下；这里直接用公开语料上训练好的预训练 NLI 模型做后端推理，语义理解能力来自模型本身。

设计要点：
- 懒加载，模型只在第一次判定时载入内存（CPU，约 400MB），避免拖慢启动。
- 目录或依赖缺失时 available=False，调用方自动退回原有链路。
- 支持批量判定，一次请求几十句只做一次前向，避免逐句跑得太慢。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import ARTIFACTS_DIR

MODEL_DIR = ARTIFACTS_DIR / "nli_structbert"
MAX_LEN = 256
BATCH_SIZE = 8

# 模型自带标签名（中文或英文）-> 界面用的三分类
LABEL_ZH = {
    "entailment": "一致",
    "neutral": "未涉及",
    "contradiction": "不一致",
    "蕴涵": "一致",
    "蕴含": "一致",
    "中立": "未涉及",
    "矛盾": "不一致",
}
LABELS_ZH = ("一致", "未涉及", "不一致")


def _read_label_mapping() -> dict[int, str]:
    """读取模型自带的标签序号映射。

    iic 的 label_mapping.json 是 {"矛盾": 0, "蕴涵": 1, "中立": 2}（名称 -> 序号），
    也兼容 config.json 里 id2label 的 {序号 -> 名称} 写法。缺失时按 BERT 系 NLI 常见顺序兜底。
    """
    raw: dict[str, Any] = {}
    path = MODEL_DIR / "label_mapping.json"
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}
    if not raw:
        config_path = MODEL_DIR / "config.json"
        if config_path.exists():
            try:
                cfg = json.loads(config_path.read_text(encoding="utf-8"))
                raw = dict(cfg.get("id2label") or {})
            except Exception:
                raw = {}

    mapping: dict[int, str] = {}
    for key, value in raw.items():
        if isinstance(value, (int, float)) or (isinstance(value, str) and value.strip().isdigit()):
            # 名称 -> 序号
            name = str(key).strip().lower()
            mapping[int(value)] = LABEL_ZH.get(name, "未涉及")
        else:
            # 序号 -> 名称
            try:
                code = int(key)
            except (TypeError, ValueError):
                continue
            name = str(value).strip().lower()
            mapping[code] = LABEL_ZH.get(name, "未涉及")
    if not mapping:
        mapping = {0: "未涉及", 1: "一致", 2: "不一致"}
    return mapping


@lru_cache(maxsize=1)
def _load() -> tuple[Any, Any, dict[int, str]] | None:
    """按权重实际结构手工组装：encoder.* 是 BertModel，classifier 是 3 类线性头。"""
    bin_path = MODEL_DIR / "pytorch_model.bin"
    if not (MODEL_DIR / "config.json").exists() or not bin_path.exists():
        return None
    try:
        import torch
        from transformers import BertConfig, BertModel, BertTokenizer

        cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        cfg.setdefault("base_model_prefix", "encoder")
        config = BertConfig(**cfg)
        tokenizer = BertTokenizer.from_pretrained(str(MODEL_DIR))
        state = torch.load(bin_path, map_location="cpu", weights_only=True)

        encoder = BertModel(config)
        encoder_state = {
            key[len("encoder.") :]: value
            for key, value in state.items()
            if key.startswith("encoder.")
        }
        missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)
        if missing:
            raise RuntimeError(f"编码器权重缺失：{missing[:3]}")

        head = torch.nn.Linear(config.hidden_size, 3)
        head.load_state_dict(
            {
                "weight": state["classifier.weight"],
                "bias": state["classifier.bias"],
            }
        )

        class _NliNet(torch.nn.Module):
            def __init__(self, body, classifier):
                super().__init__()
                self.body = body
                self.classifier = classifier

            def forward(self, input_ids, attention_mask, token_type_ids=None):
                out = self.body(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
                return self.classifier(out.pooler_output)

        model = _NliNet(encoder, head).eval()
        return tokenizer, model, _read_label_mapping()
    except Exception as error:  # pragma: no cover - 环境缺依赖时退回原链路
        print(f"[nli_transformer] 模型不可用：{error}")
        return None


def available() -> bool:
    return _load() is not None


def judge(left: str, right: str) -> dict[str, Any]:
    results = judge_batch([(left, right)])
    return results[0]


def judge_batch(pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """一次前向判定多对句子，返回与输入同序的结果。"""
    loaded = _load()
    if loaded is None:
        return [
            {"available": False, "label": "", "code": -1, "confidence": 0.0, "probabilities": {}}
            for _ in pairs
        ]
    tokenizer, model, mapping = loaded
    import torch

    outputs: list[dict[str, Any]] = []
    for start in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[start : start + BATCH_SIZE]
        lefts = [item[0] or "" for item in batch]
        rights = [item[1] or "" for item in batch]
        encoded = tokenizer(
            lefts,
            rights,
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded)
        probs = torch.softmax(logits, dim=-1).tolist()
        for row in probs:
            code = int(max(range(len(row)), key=lambda i: row[i]))
            label = mapping.get(code, "未涉及")
            outputs.append(
                {
                    "available": True,
                    "label": label,
                    "code": code,
                    "confidence": round(float(row[code]), 4),
                    "probabilities": {
                        mapping.get(i, f"class{i}"): round(float(p), 4) for i, p in enumerate(row)
                    },
                }
            )
    return outputs
