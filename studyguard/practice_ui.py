"""Streamlit page for grounded practice, wrong-book review and progress."""
from __future__ import annotations

import time
import uuid
from collections import defaultdict
from typing import Any, Callable

import pandas as pd
import streamlit as st

from . import db
from .llm import LLMClient, LLMConfig
from .practice import (
    DIFFICULTIES,
    ERROR_TYPES,
    MIN_PROGRESS_SAMPLE,
    QUESTION_TYPES,
    analyze_mistake,
    build_practice_analytics,
    generate_practice_batch,
    generate_progress_report,
    grade_practice_answer,
)


def _esc(value: object) -> str:
    return (
        str(value or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )


def _page_header() -> None:
    st.markdown(
        '<div class="hero">'
        "<h1>智能练习与学习成长</h1>"
        "</div>",
        unsafe_allow_html=True,
    )


def _percent(value: object) -> str:
    return f"{float(value or 0.0):.1%}"


def _duration(value: object) -> str:
    seconds = float(value or 0.0)
    if seconds <= 0:
        return "—"
    if seconds < 60:
        return f"{seconds:.0f} 秒"
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes} 分 {remainder} 秒"


def _node_label(node: dict[str, Any]) -> str:
    term = str(node.get("term") or "未命名知识点")
    category = str(node.get("category") or "").strip()
    importance = str(node.get("importance") or "一般了解")
    prefix = f"{category} / " if category else ""
    return f"{prefix}{term} · {importance}"


def _latest_attempt(question_id: int) -> dict[str, Any] | None:
    attempts = db.list_practice_attempts(question_id=int(question_id))
    return attempts[-1] if attempts else None


def _answer_input(
    question: dict[str, Any],
    *,
    key: str,
) -> str:
    qtype = str(question.get("qtype") or "")
    if qtype == "选择题":
        options = list(question.get("options") or [])
        selected = st.radio(
            "请选择答案",
            ["请选择"] + options,
            index=0,
            key=key,
        )
        return "" if selected == "请选择" else str(selected)
    if qtype == "判断题":
        selected = st.radio(
            "请判断",
            ["请选择", "正确", "错误"],
            index=0,
            key=key,
        )
        return "" if selected == "请选择" else str(selected)
    if qtype == "填空题":
        return st.text_input(
            "填写答案",
            placeholder="请输入填空内容",
            key=key,
        ).strip()
    return st.text_area(
        "填写答案",
        height=92,
        placeholder="请写出你的答案或简要表述",
        key=key,
    ).strip()


def _render_question_card(
    question: dict[str, Any],
    *,
    key_prefix: str,
    llm_client: LLMClient,
    semantic_service=None,
    collapsed: bool = False,
) -> None:
    question_id = int(question["id"])
    term = str(
        question.get("node_term")
        or question.get("term")
        or "关联知识点"
    )
    title = (
        f"#{question_id} · {question.get('qtype')} · {term}"
        f" · {question.get('difficulty') or '基础'}"
    )
    host = st.container(border=True)
    with host:
        st.markdown(f"#### {_esc(title)}")
        latest = _latest_attempt(question_id)
        st.markdown(f"**{_esc(question.get('stem'))}**")
        with st.expander("查看本题原文依据", expanded=False):
            st.write(question.get("source_evidence") or "—")
        started_key = f"{key_prefix}_started_{question_id}"
        if started_key not in st.session_state:
            st.session_state[started_key] = time.time()
        form_key = f"{key_prefix}_answer_form_{question_id}"
        with st.form(form_key, clear_on_submit=False):
            user_answer = _answer_input(
                question,
                key=f"{key_prefix}_answer_{question_id}",
            )
            submitted = st.form_submit_button(
                "提交并判分",
                type="primary",
                use_container_width=True,
            )
        if submitted:
            if not str(user_answer or "").strip():
                st.warning("请先填写或选择答案。")
            else:
                duration = max(
                    time.time()
                    - float(
                        st.session_state.get(
                            started_key, time.time()
                        )
                    ),
                    0.0,
                )
                is_correct, score, _ = grade_practice_answer(
                    question,
                    user_answer,
                    semantic_service=semantic_service,
                )
                analysis = {
                    "error_type": "",
                    "root_cause": "",
                    "feedback": "回答正确，继续复习巩固。",
                }
                if not is_correct:
                    with st.spinner("正在分析本次错误原因……"):
                        analysis = analyze_mistake(
                            question,
                            user_answer,
                            llm_client=llm_client,
                        )
                db.record_practice_attempt(
                    question_id=question_id,
                    user_answer=user_answer,
                    is_correct=is_correct,
                    score=score,
                    error_type=analysis.get("error_type") or "",
                    duration_seconds=duration,
                    llm_feedback=(
                        f"{analysis.get('feedback') or ''} "
                        f"{analysis.get('review_advice') or ''}"
                    ).strip(),
                    root_cause=analysis.get("root_cause") or "",
                )
                st.session_state.pop(started_key, None)
                st.rerun()

        if latest:
            if int(latest.get("is_correct") or 0):
                st.success(
                    f"最近一次作答正确（第 {latest.get('attempt_no')} 次 · "
                    f"{_duration(latest.get('duration_seconds'))}）。"
                )
            else:
                st.error(
                    f"最近一次作答错误（第 {latest.get('attempt_no')} 次 · "
                    f"{_duration(latest.get('duration_seconds'))}）。"
                )
                st.markdown(
                    f"**上次答案：** {_esc(latest.get('user_answer'))}"
                )
                st.markdown(
                    f"**错误类型：** "
                    f"{_esc(latest.get('error_type') or '待分析')}"
                )
                if latest.get("llm_feedback"):
                    st.info(latest.get("llm_feedback"))
            st.markdown(
                f"**正确答案：** {_esc(question.get('answer'))}  \n"
                f"**解析：** {_esc(question.get('explanation'))}"
            )
            st.caption(
                f"作答时间：{latest.get('created_at') or '—'} · "
                f"本题累计作答 {latest.get('attempt_no')} 次"
            )


def _available_trees(
    subject_id: int,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    materials = db.list_materials(subject_id=int(subject_id))
    knowledge = db.list_knowledge(subject_id=int(subject_id))
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in knowledge:
        material_id = int(item.get("material_id") or 0)
        if material_id:
            grouped[material_id].append(item)
    available = [
        material
        for material in materials
        if grouped.get(int(material["id"]))
    ]
    for nodes in grouped.values():
        nodes.sort(key=lambda item: int(item.get("id") or 0))
    return available, grouped


def _render_generation_panel(
    *,
    subject_id: int,
    material: dict[str, Any],
    nodes: list[dict[str, Any]],
    analytics: dict[str, Any],
    llm_client: LLMClient,
    semantic_service_factory: Callable[[], Any] | None,
) -> None:
    tree_title = str(
        material.get("title") or "当前知识树"
    )
    st.markdown(
        f"### 根据《{_esc(tree_title)}》生成练习"
    )
    mode = st.selectbox(
        "选择出题范围",
        ["薄弱点定向出题", "手动选择知识点"],
        index=0,
        key=f"practice_mode_{material['id']}",
    )
    weak_rows = analytics.get("weak_ranking") or []
    weak_ids = [
        int(item["knowledge_id"]) for item in weak_rows[:3]
    ]
    node_map = {int(node["id"]): node for node in nodes}

    if mode == "薄弱点定向出题":
        selected_nodes = [
            node_map[node_id]
            for node_id in weak_ids
            if node_id in node_map
        ]
        if selected_nodes:
            st.markdown(
                f"**本轮优先知识点（来自《{_esc(tree_title)}》）**"
            )
            for index, node in enumerate(selected_nodes, start=1):
                row = next(
                    (
                        item
                        for item in weak_rows
                        if int(item["knowledge_id"])
                        == int(node["id"])
                    ),
                    {},
                )
                st.markdown(
                    f"{index}. **{_esc(node.get('term'))}** — "
                    f"{_esc(row.get('weak_reason') or '需要巩固')}"
                    f"（样本 {int(row.get('attempts') or 0)} 次）"
                )
    else:
        selected_ids = st.multiselect(
            f"选择知识点（来自《{tree_title}》，最多 6 个）",
            [int(node["id"]) for node in nodes],
            default=[
                int(node["id"])
                for node in nodes
                if int(node["id"]) in weak_ids[:2]
            ],
            format_func=lambda value: _node_label(
                node_map[int(value)]
            ),
            max_selections=6,
            key=f"practice_nodes_{material['id']}",
        )
        selected_nodes = [
            node_map[int(node_id)] for node_id in selected_ids
        ]

    config_cols = st.columns(3)
    question_types = config_cols[0].multiselect(
        "题型",
        list(QUESTION_TYPES),
        default=["选择题", "判断题", "填空题"],
        key=f"practice_types_{material['id']}",
    )
    difficulty = config_cols[1].selectbox(
        "难度",
        list(DIFFICULTIES),
        index=0,
        key=f"practice_difficulty_{material['id']}",
    )
    questions_per_node = config_cols[2].selectbox(
        "每个知识点题数",
        [1, 2, 3],
        index=0,
        key=f"practice_count_{material['id']}",
    )
    total_requested = (
        len(selected_nodes) * int(questions_per_node)
    )
    st.caption(f"预计生成 {total_requested} 道题。")
    generate = st.button(
        "生成定向练习",
        type="primary",
        use_container_width=True,
        disabled=(
            not llm_client.configured
            or not selected_nodes
            or not question_types
        ),
        key=f"practice_generate_{material['id']}",
    )
    if generate:
        if not llm_client.configured:
            st.error("尚未配置大模型 API，无法生成题目。")
        else:
            try:
                with st.spinner("正在依据知识树生成并复核题目……"):
                    semantic_service = (
                        semantic_service_factory()
                        if semantic_service_factory is not None
                        else None
                    )
                    batch_result = generate_practice_batch(
                        selected_nodes,
                        question_types=question_types,
                        difficulty=difficulty,
                        questions_per_node=int(questions_per_node),
                        llm_client=llm_client,
                        semantic_service=semantic_service,
                    )
                batch_id = uuid.uuid4().hex
                persisted_ids: list[int] = []
                for question in batch_result.get("questions") or []:
                    persisted_ids.append(
                        db.add_practice_question(
                            subject_id=subject_id,
                            material_id=int(material["id"]),
                            knowledge_id=int(
                                question["knowledge_id"]
                            ),
                            batch_id=batch_id,
                            qtype=str(question["qtype"]),
                            stem=str(question["stem"]),
                            options=list(
                                question.get("options") or []
                            ),
                            answer=str(question["answer"]),
                            acceptable_answers=list(
                                question.get(
                                    "acceptable_answers"
                                )
                                or [question["answer"]]
                            ),
                            explanation=str(
                                question["explanation"]
                            ),
                            source_evidence=str(
                                question.get("source_evidence")
                                or ""
                            ),
                            difficulty=str(
                                question.get("difficulty")
                                or difficulty
                            ),
                            semantic_status=str(
                                question.get("semantic_status")
                                or "语义复核通过"
                            ),
                            semantic_score=float(
                                question.get("semantic_score")
                                or 0.0
                            ),
                            semantic_details=dict(
                                question.get("semantic_details")
                                or {}
                            ),
                            model_name=str(
                                question.get("model_name")
                                or llm_client.config.model
                            ),
                        )
                    )
                st.session_state[
                    f"practice_generated_ids_{material['id']}"
                ] = persisted_ids
                st.session_state[
                    f"practice_rejected_{material['id']}"
                ] = batch_result.get("rejected") or []
                if persisted_ids:
                    st.success(
                        f"已通过校验并保存 {len(persisted_ids)} 道题。"
                    )
                else:
                    st.error(
                        "本轮没有题目通过知识范围与语义复核，请重试。"
                    )
                if batch_result.get("errors"):
                    st.caption(
                        "接口提示："
                        + "；".join(
                            str(item)[:180]
                            for item in batch_result["errors"][:2]
                        )
                    )
                st.rerun()
            except Exception as exc:
                st.error(f"出题失败：{exc}")

    rejected = (
        st.session_state.get(
            f"practice_rejected_{material['id']}"
        )
        or []
    )
    if rejected:
        with st.expander(
            f"已拦截 {len(rejected)} 道未通过校验的题",
            expanded=False,
        ):
            for item in rejected[:12]:
                st.write(f"- {item.get('reason') or '校验未通过'}")


def _render_question_session(
    *,
    material_id: int,
    nodes: list[dict[str, Any]],
    llm_client: LLMClient,
    semantic_service=None,
) -> None:
    session_key = f"practice_generated_ids_{material_id}"
    stored_ids = [
        int(value)
        for value in (st.session_state.get(session_key) or [])
    ]
    if not stored_ids:
        recent = db.list_practice_questions(
            material_id=material_id, limit=5
        )
        stored_ids = [int(item["id"]) for item in recent][::-1]
    if not stored_ids:
        st.info(
            "当前知识树还没有练习题。先在上方选择范围并点击“生成定向练习”。"
        )
        return
    node_map = {int(node["id"]): node for node in nodes}
    st.markdown("### 本轮练习")
    for index, question_id in enumerate(stored_ids, start=1):
        question = db.get_practice_question(question_id)
        if not question:
            continue
        node = node_map.get(int(question.get("knowledge_id") or 0))
        if node:
            question["node_term"] = str(node.get("term") or "")
            question["term"] = question["node_term"]
        st.markdown(f"#### 第 {index} 题")
        _render_question_card(
            question,
            key_prefix=f"practice_main_{material_id}",
            llm_client=llm_client,
            semantic_service=semantic_service,
            collapsed=False,
        )


def _render_wrongbook(
    *,
    subject_id: int,
    material_id: int,
    llm_client: LLMClient,
    semantic_service=None,
) -> None:
    include_mastered = st.checkbox(
        "显示已经重做正确的题",
        value=False,
        key=f"practice_wrong_include_mastered_{material_id}",
    )
    rows = db.list_practice_wrongbook(
        subject_id=subject_id,
        material_id=material_id,
        include_mastered=include_mastered,
    )
    if not rows:
        st.info(
            "目前没有需要订正的错题。答错后会自动保存，"
            "并按照“知识节点 + 错误类型”归并根本原因。"
        )
        return
    groups: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[
            (
                int(row.get("knowledge_id") or 0),
                str(row.get("last_error_type") or "待分析"),
            )
        ].append(row)
    st.caption(
        f"共 {len(rows)} 道错题，已按知识节点和根本原因归并为 "
        f"{len(groups)} 组。"
    )
    for (knowledge_id, error_type), items in sorted(
        groups.items(),
        key=lambda pair: (
            -sum(int(item.get("wrong_count") or 0) for item in pair[1]),
            pair[0][1],
        ),
    ):
        term = str(items[0].get("node_term") or "未命名知识点")
        title = (
            f"{term} · {error_type} · {len(items)} 道题"
        )
        with st.container(border=True):
            st.markdown(f"#### {_esc(title)}")
            st.caption(
                "这一组代表相同知识点上的相同错误根源。"
                "重做正确后会自动从待订正错题中移出。"
            )
            for row in items:
                question_id = int(row["question_id"])
                if int(row.get("mastered") or 0):
                    st.caption(
                        f"题目 #{question_id} 已重做正确，仍保留历史记录。"
                    )
                st.markdown("---")
                if row.get("root_cause"):
                    st.markdown(
                        f"**根本原因：** {_esc(row.get('root_cause'))}"
                    )
                if row.get("llm_feedback"):
                    st.info(row.get("llm_feedback"))
                action = st.button(
                    "标记为已掌握",
                    key=f"practice_mark_mastered_{question_id}",
                    use_container_width=True,
                    disabled=bool(int(row.get("mastered") or 0)),
                )
                if action:
                    db.mark_practice_wrong_mastered(
                        question_id, True
                    )
                    st.rerun()
                _render_question_card(
                    row,
                    key_prefix=f"practice_wrongbook_{material_id}",
                    llm_client=llm_client,
                    semantic_service=semantic_service,
                    collapsed=False,
                )


def _node_status_table(analytics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in analytics.get("node_rows") or []:
        rows.append(
            {
                "知识点": item.get("term"),
                "练习次数": int(item.get("attempts") or 0),
                "正确率": _percent(item.get("accuracy")),
                "最近3次正确率": _percent(
                    item.get("recent_accuracy")
                ),
                "掌握状态": item.get("status"),
                "状态依据": item.get("status_reason"),
                "平均耗时": _duration(
                    item.get("average_duration_seconds")
                ),
                "最近练习": item.get("last_attempt_at") or "—",
            }
        )
    return pd.DataFrame(rows)


def _render_growth(
    *,
    subject_id: int,
    material_id: int,
    analytics: dict[str, Any],
    llm_client: LLMClient,
) -> None:
    summary = analytics.get("summary") or {}
    st.markdown("### 学习变化趋势")
    st.caption(
        f"每个知识点至少累计 {MIN_PROGRESS_SAMPLE} 次有效作答后，"
        "才会给出“新掌握、正在遗忘、反复出错”等判断。"
    )
    metrics = st.columns(4)
    metrics[0].metric(
        "有效作答",
        int(summary.get("total_attempts") or 0),
    )
    metrics[1].metric(
        "总体正确率",
        _percent(summary.get("overall_accuracy")),
    )
    metrics[2].metric(
        "知识树覆盖率",
        _percent(summary.get("coverage_rate")),
    )
    metrics[3].metric(
        "样本充足节点",
        f"{int(summary.get('nodes_with_enough_samples') or 0)} / "
        f"{int(summary.get('total_nodes') or 0)}",
    )
    if int(summary.get("total_attempts") or 0) < MIN_PROGRESS_SAMPLE:
        st.info(
            "当前作答样本仍不足，先完成几道题后再判断学习变化。"
        )
    else:
        st.caption(
            f"未解决错题 {int(summary.get('unresolved_wrong_questions') or 0)} 道 · "
            f"错后重做正确率 "
            f"{_percent(summary.get('review_accuracy'))}"
            f"（重做样本 {int(summary.get('review_sample_count') or 0)} 次）"
        )

    weak = analytics.get("weak_ranking") or []
    if weak:
        st.markdown("#### 薄弱点与覆盖缺口排行")
        for index, item in enumerate(weak[:5], start=1):
            st.markdown(
                f"{index}. **{_esc(item.get('term'))}** · "
                f"{_esc(item.get('status'))} · "
                f"综合薄弱分 {float(item.get('weak_score') or 0):.2f} · "
                f"{_esc(item.get('weak_reason'))}（样本 "
                f"{int(item.get('attempts') or 0)} 次）"
            )

    st.markdown("#### 各知识点掌握情况")
    table = _node_status_table(analytics)
    st.dataframe(
        table,
        use_container_width=True,
        hide_index=True,
    )

    curve = analytics.get("error_rate_curve") or []
    if len(curve) >= 2:
        frame = pd.DataFrame(curve)
        frame["错误率"] = frame["error_rate"] * 100
        frame = frame.rename(columns={"date": "日期"})
        st.markdown("#### 错误率变化")
        st.line_chart(
            frame.set_index("日期")[["错误率"]],
            y_label="错误率（%）",
        )
    elif curve:
        st.caption("目前只有一天的有效作答，至少两天后才能绘制变化曲线。")

    duration_curve = analytics.get("duration_curve") or []
    if len(duration_curve) >= 2:
        frame = pd.DataFrame(duration_curve)
        frame = frame.rename(
            columns={
                "date": "日期",
                "average_seconds": "平均耗时（秒）",
            }
        )
        st.markdown("#### 作答耗时变化")
        st.line_chart(
            frame.set_index("日期")[["平均耗时（秒）"]],
            y_label="秒",
        )

    changes = analytics.get("error_type_changes") or []
    if changes:
        st.markdown("#### 同类错误是否减少")
        change_frame = pd.DataFrame(changes).rename(
            columns={
                "error_type": "错误类型",
                "early_count": "前期次数",
                "recent_count": "近期次数",
                "change": "变化",
            }
        )
        st.dataframe(
            change_frame,
            use_container_width=True,
            hide_index=True,
        )
        st.caption("变化为负数表示近期比前期减少；样本较少时仅作提示。")

    st.markdown("#### 阶段进步报告")
    reports = db.list_practice_progress_reports(
        subject_id=subject_id,
        material_id=material_id,
        limit=1,
    )
    can_report = (
        llm_client.configured
        and int(summary.get("total_attempts") or 0)
        >= MIN_PROGRESS_SAMPLE
    )
    if st.button(
        "生成阶段进步报告",
        use_container_width=True,
        disabled=not can_report,
        key=f"practice_report_button_{material_id}",
    ):
        try:
            with st.spinner("正在解释程序统计结果……"):
                report = generate_progress_report(
                    analytics,
                    llm_client=llm_client,
                )
            db.add_practice_progress_report(
                subject_id=subject_id,
                material_id=material_id,
                report_text=report,
                stats=summary,
                model_name=llm_client.config.model,
            )
            st.rerun()
        except Exception as exc:
            st.error(f"阶段报告生成失败：{exc}")
    if not can_report:
        st.caption(
            "至少完成 3 次有效作答并配置大模型后，才允许生成阶段报告。"
        )
    if reports:
        latest = reports[0]
        st.info(latest.get("report_text") or "")


def render_practice_page(
    subject_id: int,
    *,
    semantic_service_factory: Callable[[], Any] | None = None,
) -> None:
    """Render the isolated LLM practice module."""
    _page_header()
    llm_config = LLMConfig.from_env()
    llm_client = LLMClient(llm_config)
    if not llm_client.configured:
        st.error(
            "尚未配置在线大模型。请在本地 .env 设置 "
            "LLM_API_BASE、LLM_API_KEY 和 LLM_MODEL。"
        )

    available, nodes_by_material = _available_trees(subject_id)
    if not available:
        st.info(
            "当前科目还没有可用于出题的知识树。请先在"
            "“资料校验与知识树”中生成知识树，再回到本页。"
        )
        return
    material_ids = [int(item["id"]) for item in available]
    selected_material_id = st.selectbox(
        "选择知识树",
        material_ids,
        format_func=lambda value: next(
            (
                f"{item.get('title') or '未命名资料'}"
                f"（{len(nodes_by_material.get(int(item['id']), []))} 个知识点）"
                for item in available
                if int(item["id"]) == int(value)
            ),
            f"资料 #{value}",
        ),
        key="practice_tree_selector",
    )
    material = next(
        item
        for item in available
        if int(item["id"]) == int(selected_material_id)
    )
    nodes = nodes_by_material[int(selected_material_id)]
    questions = db.list_practice_questions(
        material_id=int(selected_material_id)
    )
    attempts = db.list_practice_attempts(
        material_id=int(selected_material_id)
    )
    analytics = build_practice_analytics(nodes, questions, attempts)

    tabs = st.tabs(["开始练习", "错题本", "学习成长"])
    with tabs[0]:
        _render_generation_panel(
            subject_id=subject_id,
            material=material,
            nodes=nodes,
            analytics=analytics,
            llm_client=llm_client,
            semantic_service_factory=semantic_service_factory,
        )
        st.divider()
        _render_question_session(
            material_id=int(selected_material_id),
            nodes=nodes,
            llm_client=llm_client,
            semantic_service=None,
        )
    with tabs[1]:
        _render_wrongbook(
            subject_id=subject_id,
            material_id=int(selected_material_id),
            llm_client=llm_client,
        )
    with tabs[2]:
        _render_growth(
            subject_id=subject_id,
            material_id=int(selected_material_id),
            analytics=analytics,
            llm_client=llm_client,
        )
