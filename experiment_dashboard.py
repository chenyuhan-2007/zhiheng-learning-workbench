from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from studyguard.config import ARTIFACTS_DIR, DATA_DIR, RESULTS_DIR
from studyguard.rewrite_samples import load_curated_pairs
from studyguard.ui_theme import inject_theme


BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="知衡 · 实验报告数据看板",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_theme()

st.markdown(
    '<div class="hero"><h1>实验报告数据看板</h1>'
    "<p>独立查看语义一致性实验的数据集、指标、混淆矩阵、错误案例和复现信息</p></div>",
    unsafe_allow_html=True,
)


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append(
            "| "
            + " | ".join(str(row[column]) for column in frame.columns)
            + " |"
        )
    return "\n".join(lines)


metrics_path = RESULTS_DIR / "metrics.json"
metrics_csv_path = RESULTS_DIR / "metrics.csv"
predictions_path = RESULTS_DIR / "test_predictions.csv"
pairs_path = DATA_DIR / "semantic_pairs.csv"
deep_metrics_path = RESULTS_DIR / "deep_metrics.json"
roberta_metrics_path = RESULTS_DIR / "roberta_metrics.json"
pair_metrics_path = RESULTS_DIR / "pair_model_metrics.json"
validation_note_metrics_path = RESULTS_DIR / "validation_note_quality_metrics.json"

if not metrics_path.exists() or not pairs_path.exists():
    st.warning("尚未找到完整实验数据，请先运行项目训练脚本。")
    st.code(
        "python scripts/build_dataset.py\n"
        "python scripts/train_model.py\n"
        "python -m streamlit run experiment_dashboard.py --server.port 8502",
        language="powershell",
    )
    st.stop()

summary = load_json(metrics_path)
dataset = pd.read_csv(pairs_path)
metric_table = pd.read_csv(metrics_csv_path) if metrics_csv_path.exists() else pd.DataFrame(
    [{"方法": name, **values} for name, values in summary.get("metrics", {}).items()]
)
deep_summary = load_json(deep_metrics_path)
roberta_summary = load_json(roberta_metrics_path)
pair_summary = load_json(pair_metrics_path)
validation_note_summary = load_json(validation_note_metrics_path)
predictions = pd.read_csv(predictions_path) if predictions_path.exists() else pd.DataFrame()

pair_base_path = DATA_DIR / "build_500" / "pair_500.csv"
pair_extra_path = DATA_DIR / "build_pair" / "pair_extra.csv"
note_quality_path = DATA_DIR / "build_500" / "note_500.csv"
pair_base = pd.read_csv(pair_base_path) if pair_base_path.exists() else pd.DataFrame()
pair_extra = pd.read_csv(pair_extra_path) if pair_extra_path.exists() else pd.DataFrame()
curated_pairs = load_curated_pairs()
note_quality_dataset = pd.read_csv(note_quality_path) if note_quality_path.exists() else pd.DataFrame()
ocr_pages_path = DATA_DIR / "handwritten_notes" / "ocr" / "ocr_pages.csv"
ocr_pages = pd.read_csv(ocr_pages_path) if ocr_pages_path.exists() else pd.DataFrame()
wordvec_metrics_path = DATA_DIR / "训练数据" / "wordvec_metrics.json"
wordvec_summary = load_json(wordvec_metrics_path)


def normalize_dashboard_dataset(
    frame: pd.DataFrame,
    *,
    source_name: str,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    if "textbook" not in result.columns and "text" in result.columns:
        result["textbook"] = result["text"].astype(str)
        result["note"] = ""
    if "group_id" not in result.columns and "group" in result.columns:
        result["group_id"] = result["group"].astype(str)
    if "split" not in result.columns:
        result["split"] = "未划分"
    if "augmentation" not in result.columns:
        result["augmentation"] = source_name
    if "label" in result.columns:
        result["source_label"] = result["label"].astype(str)
        if result["label"].dtype == object:
            result["label"] = result["label"].map(
                {"知识点": 0, "问题": 1, "噪声": 1}
            ).fillna(result["label"])
    else:
        result["source_label"] = ""
    if "diff_type" not in result.columns:
        result["diff_type"] = result.get("source_label", source_name)
    return result


pair_base_view = normalize_dashboard_dataset(
    pair_base, source_name="队友新增-基础配对"
)
pair_extra_view = normalize_dashboard_dataset(
    pair_extra, source_name="队友新增-规则增广"
)
curated_view = normalize_dashboard_dataset(
    curated_pairs, source_name="长文本正误回归"
)
pair_fusion_view = pd.concat(
    [pair_base_view, pair_extra_view, curated_view],
    ignore_index=True,
)
note_quality_view = normalize_dashboard_dataset(
    note_quality_dataset, source_name="校验笔记三分类"
)
dataset_registry = {
    "基础语义数据集（1111 条）": normalize_dashboard_dataset(
        dataset, source_name="前序基础语义"
    ),
    "队友基础配对（500 条）": pair_base_view,
    "队友规则增广（1299 条）": pair_extra_view,
    "长文本回归（10 条）": curated_view,
    "最终融合配对（1809 条）": pair_fusion_view,
    "校验笔记质量（500 条）": note_quality_view,
}

metric_columns = {
    "accuracy": "准确率",
    "precision": "精确率",
    "recall": "召回率",
    "f1": "F1值",
    "false_positive_rate": "误报率",
    "tp": "真正例",
    "tn": "真负例",
    "fp": "假正例",
    "fn": "假负例",
}
display_metrics = metric_table.rename(columns=metric_columns)
best_row = metric_table.sort_values("f1", ascending=False).iloc[0] if len(metric_table) else None

dataset_stats = summary.get("dataset", {})
handwritten_count = int(
    dataset["augmentation"].astype(str).str.startswith("手写笔记-").sum()
)
pair_dataset_stats = pair_summary.get("dataset", {})
pair_test = pair_summary.get("test", {})
new_sample_count = len(pair_fusion_view)
overview_cols = st.columns(4)
if pair_summary:
    overview_cols[0].metric(
        "训练总样本",
        pair_dataset_stats.get("total", 0),
        help="500 条基础配对 + 1299 条规则增广 + 10 条长文本回归",
    )
    overview_cols[1].metric(
        "分组 5 折 macro-F1",
        f"{float(pair_summary.get('cv_macro_f1', 0)):.4f}",
    )
    overview_cols[2].metric(
        "测试准确率",
        f"{float(pair_test.get('accuracy', 0)):.4f}",
    )
    overview_cols[3].metric(
        "测试 F1",
        f"{float(pair_test.get('f1', 0)):.4f}",
        help="与下方“最新通用配对模型与融合校验”为同一组最终指标",
    )
else:
    overview_cols[0].metric("基础语义样本", len(dataset))
    overview_cols[1].metric("知识点组", dataset["group_id"].nunique())
    overview_cols[2].metric("手写来源", handwritten_count)
    overview_cols[3].metric(
        "最佳基线 F1",
        f"{float(best_row['f1']):.4f}" if best_row is not None else "—",
    )

if roberta_summary:
    roberta_status = (
        f"已完成：{roberta_summary.get('pretrained_model', '中文RoBERTa')}"
    )
elif (ARTIFACTS_DIR / "roberta_semantic" / "config.json").exists():
    roberta_status = "已找到本地模型"
else:
    roberta_status = "尚未训练，可运行 scripts/train_roberta.py"
st.markdown(
    '<div class="dashboard-note">'
    "当前主结果来自最终融合配对模型："
    f"{len(pair_base_view)} 条基础配对 + {len(pair_extra_view)} 条规则增广 + "
    f"{len(curated_view)} 条长文本回归；上方四项指标与下方"
    "“最新通用配对模型与融合校验”完全一致。"
    f"前序 1111 条基础语义集及深度模型（双向LSTM＋注意力，中文RoBERTa：{roberta_status}）"
    "作为基线对照保留在数据集浏览器和方法指标页；只读取离线实验产物，不调用任何外部大模型API。"
    "</div>",
    unsafe_allow_html=True,
)

tabs = st.tabs(
    [
        "报告总览",
        "方法指标",
        "混淆矩阵",
        "错误分析",
        "训练数据集",
        "OCR与知识聚类",
        "模型与训练过程",
        "融合与迭代更新",
        "复现说明",
    ]
)

with tabs[0]:
    st.markdown("### 实验结论概览")
    if pair_summary:
        st.info(
            "队友后期训练的最终融合配对模型："
            f"分组 5 折 macro-F1={float(pair_summary.get('cv_macro_f1', 0)):.4f}，"
            f"测试准确率={float((pair_summary.get('test') or {}).get('accuracy', 0)):.4f}，"
            f"测试 F1={float((pair_summary.get('test') or {}).get('f1', 0)):.4f}。"
        )
    elif best_row is not None:
        st.info(
            f"当前综合F1最高的是 **{best_row['方法']}**："
            f"F1={float(best_row['f1']):.4f}，"
            f"准确率={float(best_row['accuracy']):.4f}，"
            f"召回率={float(best_row['recall']):.4f}。"
        )
    st.markdown(
        "本实验的核心任务是判断教材原句与个人笔记是否语义一致。"
        "语义相同但换了说法应判为一致；否定词、比较符、数字、条件、"
        "结论方向或核心概念发生变化时应标记为疑似不一致。"
    )
    primary_dataset = pair_fusion_view if not pair_fusion_view.empty else dataset
    primary_name = (
        f"最终融合配对数据集（{len(pair_fusion_view)} 条）"
        if not pair_fusion_view.empty
        else f"基础语义数据集（{len(dataset)} 条）"
    )
    left, right = st.columns(2)
    with left:
        st.markdown(f"#### {primary_name} · 标签分布")
        label_chart = (
            primary_dataset.assign(
                标签=primary_dataset["label"].map(
                    {0: "语义一致", 1: "疑似不一致"}
                )
            )
            .groupby(["split", "标签"])
            .size()
            .unstack(fill_value=0)
        )
        st.bar_chart(label_chart)
    with right:
        st.markdown(f"#### {primary_name} · 差异类型分布")
        diff_chart = (
            primary_dataset["diff_type"]
            .value_counts()
            .rename_axis("差异类型")
            .to_frame("数量")
        )
        st.bar_chart(diff_chart)
    if pair_summary:
        st.markdown("#### 最终融合配对模型测试结果")
        final_test_row = pd.DataFrame(
            [
                {
                    "方法": "最终融合配对模型",
                    "训练总样本": pair_dataset_stats.get("total", 0),
                    "分组5折macro-F1": float(
                        pair_summary.get("cv_macro_f1", 0)
                    ),
                    "准确率": float(pair_test.get("accuracy", 0)),
                    "精确率": float(pair_test.get("precision", 0)),
                    "召回率": float(pair_test.get("recall", 0)),
                    "F1值": float(pair_test.get("f1", 0)),
                }
            ]
        )
        st.dataframe(final_test_row, use_container_width=True, hide_index=True)
    st.markdown("#### 前序基础语义基线对照（1111 条）")
    st.caption(
        "以下为早期 1111 条基础语义集上的对照实验结果，"
        "仅作方法演进与基线参考，不参与上方最终融合模型指标。"
    )
    st.dataframe(
        display_metrics[
            [
                column
                for column in ["方法", "准确率", "精确率", "召回率", "F1值", "误报率"]
                if column in display_metrics.columns
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

with tabs[1]:
    st.markdown("### 各方法指标对比")
    chart_columns = [
        column
        for column in ["准确率", "精确率", "召回率", "F1值"]
        if column in display_metrics.columns
    ]
    if chart_columns:
        st.bar_chart(display_metrics.set_index("方法")[chart_columns])
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)
    st.markdown("### 指标含义")
    st.markdown(
        "- **准确率：** 全部判断中正确的比例。\n"
        "- **精确率：** 被判为疑似不一致的样本中，确实不一致的比例。\n"
        "- **召回率：** 真正不一致的样本中，被模型找出的比例。\n"
        "- **F1值：** 精确率与召回率的综合指标。\n"
        "- **误报率：** 本来语义一致却被标为疑似不一致的比例。"
    )

with tabs[2]:
    st.markdown("### 混淆矩阵")
    method_names = metric_table["方法"].tolist()
    selected_method = st.selectbox(
        "选择方法",
        method_names,
        key="report_confusion_method",
    )
    selected_metrics = metric_table[
        metric_table["方法"] == selected_method
    ].iloc[0]
    matrix = pd.DataFrame(
        [
            [
                int(selected_metrics.get("tn", 0)),
                int(selected_metrics.get("fp", 0)),
            ],
            [
                int(selected_metrics.get("fn", 0)),
                int(selected_metrics.get("tp", 0)),
            ],
        ],
        index=["实际：语义一致", "实际：疑似不一致"],
        columns=["预测：语义一致", "预测：疑似不一致"],
    )
    st.dataframe(matrix, use_container_width=True)
    cols = st.columns(4)
    cols[0].metric("真正例 TP", int(selected_metrics.get("tp", 0)))
    cols[1].metric("真负例 TN", int(selected_metrics.get("tn", 0)))
    cols[2].metric("假正例 FP", int(selected_metrics.get("fp", 0)))
    cols[3].metric("假负例 FN", int(selected_metrics.get("fn", 0)))
    st.caption(
        "假正例对应“换了说法却被误报”，假负例对应“意思已经变化但没有被发现”。"
    )

with tabs[3]:
    st.markdown("### 测试集错误案例")
    if predictions.empty:
        st.info("尚无测试集预测文件。")
    else:
        available_methods = [
            method
            for method in metric_table["方法"].tolist()
            if method in predictions.columns
        ]
        selected_error_method = st.selectbox(
            "选择要分析的方法",
            available_methods or metric_table["方法"].tolist(),
            key="report_error_method",
        )
        if selected_error_method not in predictions.columns:
            st.warning("该方法的逐样本预测尚未写入文件。")
        else:
            errors = predictions[
                predictions[selected_error_method].astype(int)
                != predictions["label"].astype(int)
            ].copy()
            errors["错误方向"] = errors.apply(
                lambda row: "误报（实际一致）"
                if int(row["label"]) == 0
                else "漏报（实际不一致）",
                axis=1,
            )
            st.metric("错误数量", len(errors))
            if len(errors):
                st.bar_chart(
                    errors["错误方向"].value_counts().rename_axis("错误方向").to_frame("数量")
                )
                st.bar_chart(
                    errors["diff_type"].value_counts().rename_axis("差异类型").to_frame("错误数量")
                )
                probability_column = {
                    "BiLSTM+Attention": "BiLSTM不一致概率",
                    "中文RoBERTa微调": "RoBERTa不一致概率",
                    "TF-IDF+逻辑回归": "逻辑回归不一致概率",
                    "TF-IDF+MLP": "MLP不一致概率",
                }.get(selected_error_method)
                display_columns = [
                    "group_id",
                    "label",
                    "diff_type",
                    "textbook",
                    "note",
                    "错误方向",
                ]
                if probability_column and probability_column in errors.columns:
                    display_columns.append(probability_column)
                st.dataframe(
                    errors[display_columns].rename(
                        columns={
                            "group_id": "知识点组",
                            "label": "真实标签",
                            "diff_type": "差异类型",
                            "textbook": "教材原句",
                            "note": "笔记句子",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
                st.markdown("#### 错误分析建议")
                st.markdown(
                    "- 误报优先检查：同义改写、省略表达、口语化简写是否被模型过度敏感地判断。\n"
                    "- 漏报优先检查：长句、多个条件同时变化、局部关键词被淹没的样本。\n"
                    "- 对概率接近决策阈值的样本，应在系统中提示“疑似不一致，请人工复核”。"
                )
            else:
                st.success("该方法在测试集上没有错误样本。")

with tabs[4]:
    st.markdown("### 训练数据集浏览器")
    dataset_names = list(dataset_registry)
    selected_dataset_name = st.selectbox(
        "选择数据集/样本批次",
        dataset_names,
        index=dataset_names.index("最终融合配对（1809 条）"),
        key="report_dataset_source",
    )
    active_dataset = dataset_registry[selected_dataset_name]
    filter_cols = st.columns(4)
    split_labels = {"全部": None, "训练集": "train", "验证集": "dev", "测试集": "test"}
    label_labels = {"全部": None, "语义一致": 0, "疑似不一致": 1}
    selected_split_label = filter_cols[0].selectbox(
        "数据划分", list(split_labels), key="report_split_filter"
    )
    selected_label_text = filter_cols[1].selectbox(
        "真实标签", list(label_labels), key="report_label_filter"
    )
    diff_types = ["全部"] + sorted(
        active_dataset["diff_type"].dropna().astype(str).unique().tolist()
    )
    selected_diff = filter_cols[2].selectbox(
        "差异类型", diff_types, key="report_diff_filter"
    )
    keyword = filter_cols[3].text_input(
        "搜索内容", key="report_dataset_keyword"
    )
    filtered = active_dataset.copy()
    if split_labels[selected_split_label]:
        filtered = filtered[
            filtered["split"] == split_labels[selected_split_label]
        ]
    if label_labels[selected_label_text] is not None:
        filtered = filtered[
            filtered["label"] == label_labels[selected_label_text]
        ]
    if selected_diff != "全部":
        filtered = filtered[filtered["diff_type"] == selected_diff]
    if keyword.strip():
        filtered = filtered[
            filtered["textbook"].str.contains(
                keyword.strip(), case=False, na=False
            )
            | filtered["note"].str.contains(
                keyword.strip(), case=False, na=False
            )
        ]
    st.caption(
        f"{selected_dataset_name}：当前显示 "
        f"{len(filtered)} / {len(active_dataset)} 条"
    )
    st.dataframe(filtered, use_container_width=True, hide_index=True, height=460)
    st.download_button(
        "下载当前筛选数据集",
        filtered.to_csv(index=False).encode("utf-8-sig"),
        file_name="语义一致性实验数据集.csv",
        mime="text/csv",
    )

with tabs[5]:
    st.markdown("### 照片提取文字与知识聚类过程")
    st.caption(
        "照片文字提取和知识聚类属于知识树生成链路，不是语义配对模型的训练轮次；"
        "本页展示这两个环节的数据、参数与验证结果。"
    )

    st.markdown("#### 1. 照片提取文字（OCR）")
    if not ocr_pages.empty:
        ocr_total_pages = len(ocr_pages)
        ocr_total_lines = int(ocr_pages["line_count"].sum())
        ocr_weighted_conf = float(
            (
                ocr_pages["line_count"] * ocr_pages["average_confidence"]
            ).sum()
            / max(ocr_total_lines, 1)
        )
        ocr_low_lines = int(ocr_pages["low_confidence_lines"].sum())
        ocr_cols = st.columns(4)
        ocr_cols[0].metric("手写照片", f"{ocr_total_pages} 张")
        ocr_cols[1].metric("候选文本行", ocr_total_lines)
        ocr_cols[2].metric("加权平均置信度", f"{ocr_weighted_conf:.4f}")
        ocr_cols[3].metric("低置信度行", ocr_low_lines)
        st.caption(
            "OCR 使用预训练 RapidOCR、多通道识别与版面恢复，不进行逐轮参数训练；"
            "低置信度内容保留为复核提示，不自动覆盖原文。"
        )
        ocr_chart = ocr_pages.set_index("page_id")[
            ["line_count", "average_confidence"]
        ]
        ocr_left, ocr_right = st.columns(2)
        with ocr_left:
            st.markdown("##### 逐页识别行数")
            st.bar_chart(ocr_chart[["line_count"]])
        with ocr_right:
            st.markdown("##### 逐页平均置信度")
            st.bar_chart(ocr_chart[["average_confidence"]])
        st.dataframe(
            ocr_pages.rename(
                columns={
                    "page_id": "页码",
                    "image": "图片",
                    "line_count": "识别行数",
                    "average_confidence": "平均置信度",
                    "low_confidence_lines": "低置信度行数",
                    "status": "状态",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("##### OCR 处理流程")
        st.markdown(
            "- 先裁出正文区域，排除手机状态栏、截图黑边等非正文内容；\n"
            "- 原图、增强图与光照净化图多路识别，按文本框坐标归一化匹配并融合结果；\n"
            "- 使用 XY-cut、双栏与 Cornell 版面恢复确定阅读顺序；\n"
            "- 根据文本框间距、右边界与编号合并物理换行，删除同行重复且互相包含的重叠框；\n"
            "- 对低置信度和多路分歧内容给出复核提示，由人工确认后再进入知识抽取。"
        )
    else:
        st.info("尚未找到手写照片 OCR 记录。")

    st.markdown("#### 2. 知识树聚类")
    cluster_cols = st.columns(4)
    cluster_cols[0].metric("同义合并阈值", "0.70")
    cluster_cols[1].metric("主题聚类阈值", "0.55")
    cluster_cols[2].metric(
        "BGE 模型",
        "bge-small-zh-v1.5",
    )
    cluster_cols[3].metric(
        "Word2Vec 语料",
        wordvec_summary.get("sentences", "—"),
    )
    if wordvec_summary:
        vec_cols = st.columns(4)
        vec_cols[0].metric("词表规模", wordvec_summary.get("vocab", 0))
        vec_cols[1].metric("向量维度", wordvec_summary.get("vector_size", 0))
        vec_cols[2].metric("训练轮数", wordvec_summary.get("epochs", 0))
        vec_cols[3].metric("训练单元", wordvec_summary.get("train_units", 0))
    st.caption(
        "BGE 使用开源预训练句向量，不重新训练；聚类在同一章节内按余弦相似度"
        "进行层次聚类，跨章节不强行合并。BGE 不可用时自动退回规则抽取。"
    )
    st.markdown("##### 聚类流程")
    st.markdown(
        "- 规则抽取先识别章节标题、编号条目、定义句和列表，保留原文依据；\n"
        "- 同一章节内计算 BGE 句向量余弦相似度，使用平均连接层次聚类合并同义重复项；\n"
        "- 相似度达到 0.70 的节点合并为同一知识点，主题级聚类阈值取 0.55；\n"
        "- 没有明确标题的自由文本保留为一个原文主题，不自动生成分类名；\n"
        "- Word2Vec 词向量只用于差异定位和“最不像词对”展示，不单独决定语义对错。"
    )

with tabs[6]:
    st.markdown("### 模型配置与训练过程")
    model_cols = st.columns(2)
    with model_cols[0]:
        st.markdown("#### 双向LSTM＋注意力")
        if deep_summary:
            st.json(
                {
                    "device": deep_summary.get("device"),
                    "config": deep_summary.get("config"),
                    "decision_threshold": deep_summary.get("decision_threshold"),
                    "best_dev_f1": deep_summary.get("best_dev_f1"),
                    "metrics": deep_summary.get("metrics"),
                },
                expanded=True,
            )
            history = pd.DataFrame(deep_summary.get("history", []))
            if not history.empty and {"epoch", "dev_f1"}.issubset(history.columns):
                st.line_chart(history.set_index("epoch")[["dev_f1"]])
        else:
            st.info("尚无深度模型训练记录。")
    with model_cols[1]:
        st.markdown("#### 中文RoBERTa微调")
        if roberta_summary:
            st.json(
                {
                    "pretrained_model": roberta_summary.get("pretrained_model"),
                    "device": roberta_summary.get("device"),
                    "config": roberta_summary.get("config"),
                    "best_dev_f1": roberta_summary.get("best_dev_f1"),
                    "metrics": roberta_summary.get("metrics"),
                },
                expanded=True,
            )
            history = pd.DataFrame(roberta_summary.get("history", []))
            if not history.empty and {"epoch", "dev_f1"}.issubset(history.columns):
                st.line_chart(history.set_index("epoch")[["dev_f1"]])
        else:
            st.info(
                "尚未生成本地RoBERTa结果。可运行："
                "python scripts/train_roberta.py"
            )
    st.markdown("#### 文件与指标")
    if deep_summary:
        st.caption(
            "深度主模型使用字符嵌入、双向LSTM、注意力池化、最大池化和15维"
            "差异特征双分支；验证集用于早停和阈值选择，测试集只用于最终评测。"
        )
    st.caption(
        "预训练语言模型微调使用开源中文RoBERTa，本地保存权重；"
        "它属于预训练模型微调实验，不等同于调用外部大模型API。"
    )

with tabs[7]:
    st.markdown("### 最新通用配对模型与融合校验")
    if pair_summary:
        p_cols = st.columns(4)
        dataset_summary = pair_summary.get("dataset") or {}
        test_summary = pair_summary.get("test") or {}
        p_cols[0].metric("训练总样本", dataset_summary.get("total", 0))
        p_cols[1].metric(
            "分组 5 折 macro-F1",
            f"{float(pair_summary.get('cv_macro_f1', 0)):.4f}",
        )
        p_cols[2].metric(
            "测试准确率",
            f"{float(test_summary.get('accuracy', 0)):.4f}",
        )
        p_cols[3].metric(
            "测试 F1",
            f"{float(test_summary.get('f1', 0)):.4f}",
        )
        st.json(
            {
                "数据集": dataset_summary,
                "留出测试集": test_summary,
                "阈值扫描": pair_summary.get("threshold_scan") or {},
                "长文本回归": pair_summary.get("curated_rewrite") or {},
            },
            expanded=False,
        )
    st.markdown("### 多次训练迭代记录")
    iteration_rows = []
    if pair_summary:
        iteration_rows.append(
            {
                "阶段": "通用配对模型最终融合版",
                "数据与改动": "500 基础 + 1299 增广 + 10 长文本回归",
                "核心指标": f"CV macro-F1={pair_summary.get('cv_macro_f1')}；"
                f"test F1={(pair_summary.get('test') or {}).get('f1')}",
            }
        )
    if deep_summary:
        iteration_rows.append(
            {
                "阶段": "BiLSTM-Attention",
                "数据与改动": "人工语义配对集，按事实组防泄漏切分",
                "核心指标": f"test F1={(deep_summary.get('metrics') or {}).get('f1')}；"
                f"epochs={len(deep_summary.get('history') or [])}",
            }
        )
    if roberta_summary:
        iteration_rows.append(
            {
                "阶段": "中文 RoBERTa 微调",
                "数据与改动": "uer/chinese_roberta_L-4_H-256，5 轮微调",
                "核心指标": f"test F1={(roberta_summary.get('metrics') or {}).get('f1')}",
            }
        )
    if validation_note_summary:
        iteration_rows.append(
            {
                "阶段": "校验笔记质量过滤模型",
                "数据与改动": "500 条 知识点/问题/噪声 三分类",
                "核心指标": f"test accuracy={(validation_note_summary.get('test') or {}).get('accuracy')}",
            }
        )
    if iteration_rows:
        st.dataframe(
            pd.DataFrame(iteration_rows),
            use_container_width=True,
            hide_index=True,
        )
    if deep_summary.get("history"):
        st.markdown("#### BiLSTM-Attention 逐轮训练")
        st.dataframe(
            pd.DataFrame(deep_summary["history"]),
            use_container_width=True,
            hide_index=True,
        )
    if roberta_summary.get("history"):
        st.markdown("#### 中文 RoBERTa 逐轮微调")
        st.dataframe(
            pd.DataFrame(roberta_summary["history"]),
            use_container_width=True,
            hide_index=True,
        )

with tabs[8]:
    st.markdown("### 复现命令")
    st.code(
        "python -m pip install -r requirements.txt\n"
        "python scripts/build_dataset.py\n"
        "python scripts/train_model.py\n"
        "python scripts/train_roberta.py\n"
        "python -m streamlit run experiment_dashboard.py --server.port 8502",
        language="powershell",
    )
    st.markdown("### 实验产物状态")
    artifacts = [
        ("训练数据集", DATA_DIR / "semantic_pairs.csv"),
        ("BiLSTM模型", ARTIFACTS_DIR / "bilstm_semantic.pt"),
        ("逻辑回归模型", ARTIFACTS_DIR / "tfidf_logreg.joblib"),
        ("MLP模型", ARTIFACTS_DIR / "tfidf_mlp.joblib"),
        ("RoBERTa模型目录", ARTIFACTS_DIR / "roberta_semantic"),
        ("综合指标", RESULTS_DIR / "metrics.json"),
        ("测试预测", RESULTS_DIR / "test_predictions.csv"),
        ("手写照片OCR记录", DATA_DIR / "handwritten_notes" / "ocr" / "ocr_pages.csv"),
        ("Word2Vec指标", DATA_DIR / "训练数据" / "wordvec_metrics.json"),
    ]
    status_rows = [
        {
            "产物": name,
            "状态": "存在" if path.exists() else "未生成",
            "路径": str(path.relative_to(BASE_DIR)),
        }
        for name, path in artifacts
    ]
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)
    st.markdown("### 报告可用数据摘要")
    report_lines = [
        "## 语义一致性实验结果摘要",
        "",
        "### 最终融合配对模型（当前主结果）",
        (
            f"- 训练总样本：{pair_dataset_stats.get('total', 0)}条"
            "（500条基础配对 + 1299条规则增广 + 10条长文本回归）"
            if pair_summary
            else "- 尚未生成最终融合配对模型指标。"
        ),
    ]
    if pair_summary:
        report_lines.extend(
            [
                f"- 训练/验证/测试：{pair_dataset_stats.get('train', 0)}/"
                f"{pair_dataset_stats.get('dev', 0)}/"
                f"{pair_dataset_stats.get('test', 0)}条",
                f"- 分组5折macro-F1：{float(pair_summary.get('cv_macro_f1', 0)):.4f}",
                f"- 测试准确率：{float(pair_test.get('accuracy', 0)):.4f}",
                f"- 测试精确率：{float(pair_test.get('precision', 0)):.4f}",
                f"- 测试召回率：{float(pair_test.get('recall', 0)):.4f}",
                f"- 测试F1：{float(pair_test.get('f1', 0)):.4f}",
            ]
        )
    report_lines.extend(
        [
        "",
        "### 前序基础语义基线对照（1111条）",
        "",
        f"- 数据集总量：{len(dataset)}条",
        f"- 独立知识点组：{dataset['group_id'].nunique()}个",
        f"- 训练/验证/测试：{dataset_stats.get('train', 0)}/{dataset_stats.get('dev', 0)}/{dataset_stats.get('test', 0)}条",
        f"- 对照方法：{ '、'.join(metric_table['方法'].tolist()) }",
        "",
        "### 指标表",
        "",
        markdown_table(
            display_metrics[
                [
                    column
                    for column in [
                        "方法",
                        "准确率",
                        "精确率",
                        "召回率",
                        "F1值",
                        "误报率",
                    ]
                    if column in display_metrics.columns
                ]
            ]
        ),
        "",
        "### 结论",
        (
            f"综合F1最高的方法是{best_row['方法']}，"
            f"F1为{float(best_row['f1']):.4f}。"
            if best_row is not None
            else "尚无可汇总指标。"
        ),
        "模型结果仅用于“疑似不一致”提示，最终应结合人工复核与教材原文确认。",
        ]
    )
    report_summary = "\n".join(report_lines)
    st.code(report_summary, language="markdown")
    st.download_button(
        "下载报告数据摘要",
        report_summary.encode("utf-8"),
        file_name="语义一致性实验报告摘要.md",
        mime="text/markdown",
    )
    st.download_button(
        "下载完整指标CSV",
        display_metrics.to_csv(index=False).encode("utf-8-sig"),
        file_name="语义一致性实验完整指标.csv",
        mime="text/csv",
    )
