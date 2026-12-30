"""8502（源工程）语义校验页的移植版：结论横幅 + 覆盖率统计 + 教材原话 + 错题本 + 折叠详情。

函数体与源 app.py 同名函数逐字一致；只把 current_subject_id / current_subject_name
从模块全局改成 render_dashboard() 的入参，其余逻辑未改。
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from . import db, nli_transformer, vector_compare
from .config import RUNTIME_DIR, UPLOADS_DIR
from .data_io import extract_file_text
from .knowledge import split_sentences
from .fusion import VERDICT_CONSISTENT, VERDICT_INCONSISTENT, VERDICT_NOT_COVERED, decide
from .item_compare import align_clauses
from .semantic import (
    SPAN_EVIDENCE_TYPE,
    SemanticService,
    _extract_numbers,
    content_terms,
    ngram_jaccard,
)
from .semantic_display import (
    _span_type_label,
    apply_semantic_same,
    diff_panel_html,
    mark_spans_html,
    rejudge_with_new_pipeline,
    semantic_problem_spans,
    semantic_similarity,
)
from .services import (
    batch_check_materials,
    ensure_material_knowledge,
    seed_demo_data,
)
from .train import ensure_models

current_subject_id = 1
current_subject_name = "综合课程"


def esc(text: object) -> str:
    import html

    return html.escape(str(text or ""))


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-head"><div class="page-title">{esc(title)}</div>'
        f'<div class="page-subtitle">{esc(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def status_tag(status: str) -> str:
    palette = {
        "待确认": ("待确认", "#b26a00", "#fff4e0"),
        "确认一致": ("确认一致", "#2f7d32", "#e8f5e9"),
        "已修正": ("已修正", "#1565c0", "#e3f2fd"),
    }
    label, color, bg = palette.get(status, (status, "#555", "#eee"))
    return (
        f'<span class="tag" style="color:{color};background:{bg}">{esc(label)}</span>'
    )


def subject_name_lookup() -> dict[int, str]:
    return {int(item["id"]): item["name"] for item in db.list_subjects()}


def material_display_label(material: dict, names: dict[int, str] | None = None) -> str:
    names = names or subject_name_lookup()
    subject = names.get(int(material.get("subject_id") or 0), "")
    kind = str(material.get("kind") or "")
    title = str(material.get("title") or "")
    prefix = f"[{subject}] " if subject else ""
    return f"{prefix}{title}（{kind}）"


@st.cache_resource
def get_semantic_service():
    return ensure_models()


KIND_LABELS = {
    "教材": "课本／参考资料",
    "笔记": "个人笔记",
    "试卷": "试卷",
    "补充资料": "补充资料",
}

def extract_workspace_file(file_obj, prefix: str, fallback_title: str):
    """OCR/read a single upload once and keep editable text in session state."""
    if file_obj is None:
        return None
    data = file_obj.getvalue()
    digest = hashlib.md5(data).hexdigest()
    cache_key = f"workspace_{prefix}_extract_{digest}"
    cached = st.session_state.get(cache_key)
    if cached and cached.get("digest") == digest:
        return cached
    original_name = getattr(file_obj, "name", "") or f"{fallback_title}.jpg"
    with st.spinner(f"正在识别{fallback_title}……"):
        text, source_type, meta = extract_file_text(original_name, data)
    confidences = [
        float(item.get("confidence", 0.0))
        for item in meta
        if isinstance(item, dict) and "confidence" in item
    ]
    average_confidence = sum(confidences) / len(confidences) if confidences else 1.0
    result = {
        "digest": digest,
        "text": text.strip(),
        "source_type": source_type,
        "meta": meta,
        "average_confidence": average_confidence,
        "title": Path(original_name).stem if original_name else fallback_title,
    }
    st.session_state[cache_key] = result
    return result

def extract_workspace_upload(file_obj, prefix: str, fallback_title: str):
    """支持单文件和多文件：多张照片按上传顺序合并成一段文字。"""
    if file_obj is None:
        return None
    files = (
        list(file_obj)
        if isinstance(file_obj, (list, tuple))
        else [file_obj]
    )
    files = [item for item in files if item is not None]
    if not files:
        return None
    parts = [
        extract_workspace_file(item, prefix, fallback_title)
        for item in files
    ]
    parts = [part for part in parts if part]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    combined_digest = hashlib.md5(
        "|".join(str(part["digest"]) for part in parts).encode("utf-8")
    ).hexdigest()
    text = "\n\n".join(part["text"] for part in parts if part["text"])
    meta = [entry for part in parts for entry in part["meta"]]
    source_types = [str(part["source_type"]) for part in parts]
    source_type = (
        "图片文字识别" if "图片文字识别" in source_types else source_types[0]
    )
    confidences = [
        float(item.get("confidence", 0.0))
        for item in meta
        if isinstance(item, dict) and "confidence" in item
    ]
    average_confidence = sum(confidences) / len(confidences) if confidences else 1.0
    first_stem = Path(
        getattr(files[0], "name", "") or fallback_title
    ).stem
    return {
        "digest": combined_digest,
        "text": text.strip(),
        "source_type": source_type,
        "meta": meta,
        "average_confidence": average_confidence,
        "title": f"{first_stem}（共{len(parts)}份）",
    }

def knowledge_summary_html(items: list[dict]) -> str:
    """Render a visually structured, extractive revision sheet."""
    if not items:
        return '<div class="review-sheet"><div class="tree-item">笔记本暂无内容</div></div>'

    def split_points(text: str, max_points: int = 10) -> list[str]:
        cleaned = str(text or "").strip()
        if not cleaned:
            return []
        raw_parts = re.split(r"[；;\n]+|(?<=。)", cleaned)
        points: list[str] = []
        for part in raw_parts:
            value = re.sub(r"\s+", " ", part).strip(" 。；;")
            if not value:
                continue
            if value not in points:
                points.append(value)
        return points[:max_points]

    groups: dict[str, list[dict]] = {}
    for item in items:
        section = str(item.get("category") or "核心知识点").strip() or "核心知识点"
        groups.setdefault(section, []).append(item)

    section_count = len(groups)
    blocks = [
        '<div class="review-sheet">',
        '<div class="review-hero">'
        '<div><div class="review-kicker">章节复习提纲</div>'
        "<h2>知识点精讲总结</h2>"
        "<p>来自上传资料的抽取式归纳 · 彩色分区 · 重点速记</p></div>"
        f'<div class="review-count"><b>{section_count}</b><span>知识模块</span></div>'
        "</div>",
        '<div class="review-legend">'
        "<span>● 核心结论</span><span>● 分点整理</span><span>● 记忆提示</span>"
        "</div>",
        '<div class="review-sections">',
    ]
    numerals = "一二三四五六七八九十"
    themes = ["theme-blue", "theme-green", "theme-yellow", "theme-pink"]
    for index, (group, values) in enumerate(list(groups.items())[:8]):
        number = numerals[index] if index < len(numerals) else str(index + 1)
        concept_blocks: list[str] = []
        for item_index, item in enumerate(values[:10], start=1):
            term = str(item.get("term") or "").strip()
            explanation = str(item.get("explanation") or "").strip()
            key_sentence = str(item.get("key_sentence") or "").strip()
            category = str(item.get("category") or "").strip()
            body = explanation or key_sentence
            show_title = (
                bool(term)
                and term != body
                and (
                    len(term) <= 18
                    or (category and category not in {"核心知识点", "习题提炼"})
                )
            )
            point_list = split_points(body)
            if not point_list:
                point_list = [body or key_sentence]
            points_html = "".join(
                f"<li>{esc(point)}</li>" for point in point_list
            )
            title_html = (
                f"<h4>{esc(term)}"
                f'<span class="review-concept-tag">要点 {item_index}</span></h4>'
                if show_title
                else f"<h4>重点 {item_index}"
                f'<span class="review-concept-tag">{esc(category or "知识点")}</span></h4>'
            )
            example = str(item.get("example") or "").strip()
            memory_html = ""
            if example and category != "习题提炼":
                short_example = example if len(example) <= 110 else example[:107] + "…"
                memory_html = (
                    f'<div class="review-memory">记忆提示：{esc(short_example)}</div>'
                )
            concept_blocks.append(
                f'<div class="review-concept">{title_html}'
                f'<ul class="review-points">{points_html}</ul>'
                f"{memory_html}</div>"
            )
        concept_grid_class = (
            "review-concepts-grid single-column"
            if len(concept_blocks) == 1
            else "review-concepts-grid"
        )
        blocks.append(
            f'<section class="review-section {themes[index % len(themes)]}">'
            f'<div class="review-section-head"><div class="review-num">{number}</div>'
            f'<div><h3>{esc(group)}</h3>'
            f"<small>本节整理 {len(values)} 个知识要点</small></div></div>"
            f'<div class="{concept_grid_class}">{"".join(concept_blocks)}</div></section>'
        )
    blocks.append("</div></div>")
    return "".join(blocks)

def knowledge_outline_html(items: list[dict]) -> str:
    """Compact tree-like outline used on the combined validation page."""
    if not items:
        return (
            '<div class="outline-box"><div class="outline-legend">'
            '<span><i class="legend-dot dot-red"></i>重点掌握</span>'
            '<span><i class="legend-dot dot-blue"></i>一般了解</span>'
            '<span><i class="legend-dot dot-green"></i>基础内容</span></div>'
            '<div class="outline-item"><span class="leaf">暂无知识点</span></div></div>'
        )
    groups: dict[str, list[dict]] = {}
    for item in items:
        section = str(item.get("category") or "核心知识点").strip() or "核心知识点"
        groups.setdefault(section, []).append(item)

    blocks = [
        '<div class="outline-box"><div class="outline-legend">'
        '<span><i class="legend-dot dot-red"></i>重点掌握</span>'
        '<span><i class="legend-dot dot-blue"></i>一般了解</span>'
        '<span><i class="legend-dot dot-green"></i>基础内容</span></div>'
    ]
    for group, values in list(groups.items())[:5]:
        blocks.append(
            f'<div class="outline-group"><div class="outline-group-title">'
            f'<i class="legend-dot dot-red"></i>{esc(group)}</div>'
            '<div class="outline-branch">'
        )
        for item_index, item in enumerate(values[:5]):
            term = str(item.get("term") or "").strip()
            explanation = str(item.get("explanation") or item.get("key_sentence") or "").strip()
            points = [
                part.strip(" 。；;")
                for part in re.split(r"[；;\n]+|(?<=。)", explanation)
                if part.strip(" 。；;")
            ]
            if not points:
                points = [explanation]
            dot_class = "dot-red" if item_index == 0 else ("dot-blue" if item_index == 1 else "dot-green")
            node = term if term and len(term) <= 24 else f"重点 {item_index + 1}"
            leaf_html = "".join(
                f'<div class="leaf">└ {esc(point)}</div>'
                for point in points[:4]
            )
            if len(points) > 4:
                leaf_html += (
                    f'<div class="leaf">└ 另有 {len(points) - 4} 条要点，可切换到“📓 笔记本”查看</div>'
                )
            blocks.append(
                f'<div class="outline-item"><div class="node">'
                f'<i class="legend-dot {dot_class}"></i>{esc(node)}</div>'
                f"{leaf_html}</div>"
            )
        blocks.append("</div></div>")
    blocks.append("</div>")
    return "".join(blocks)

def render_check_details(result: dict, textbook: str, note: str) -> None:
    same = result["label"] != 1
    if same:
        st.success("语义相同：两句话意思一致，可能只是换了说法或句式。")
    else:
        st.error("语义不同：这两句话在关键处意思不一样，请对照核对。")
    cols = st.columns(4)
    cols[0].metric("语义判定", "语义相同" if same else "语义不同")
    cols[1].metric("词向量相似度", f"{semantic_similarity(textbook, note):.2f}")
    cols[2].metric("综合置信度", f"{result['confidence']:.1%}")
    cols[3].metric("使用方法", result["method"])
    st.markdown(
        f'<div class="panel"><b>教材原文</b><br>{esc(textbook)}<br><br>'
        f'<b>笔记内容</b><br>{esc(note)}</div>',
        unsafe_allow_html=True,
    )
    if result["label"] == 1 and result.get("suggestion"):
        suggestion = result["suggestion"]
        st.markdown("#### 推荐修改建议")
        st.info(suggestion["message"])
        st.code(suggestion["suggested_text"], language="text")
    details = result["rule"]["details"]
    if details:
        st.markdown("#### 差异依据")
        for detail in details:
            st.markdown(
                f'<div class="panel"><span class="tag tag-red">{esc(detail["type"])}</span>'
                f'{esc(detail["message"])}<br>'
                f'<span class="small-muted">教材证据：{esc(detail["textbook_evidence"])}'
                f'　｜　笔记证据：{esc(detail["note_evidence"])}</span></div>',
                unsafe_allow_html=True,
            )
    st.markdown("#### 判定模型输出")
    model_cols = st.columns(3)
    pair = result.get("pair") or {}
    model_cols[0].metric(
        "通用配对模型的不一致概率",
        f"{float(pair.get('probability_inconsistent', 0.0)):.1%}",
    )
    model_cols[1].metric(
        "词向量相似度",
        f"{semantic_similarity(textbook, note):.2f}",
    )
    nli = result.get("nli") or {}
    model_cols[2].metric(
        "公开 NLI 判断",
        (
            f"{nli.get('label')} {float(nli.get('confidence', 0.0)):.2f}"
            if nli.get("available")
            else "不可用"
        ),
    )

def render_notebook(show_header: bool = True) -> None:
    """笔记本：自动收入的知识清单 + 关键字搜索定位。"""
    if show_header:
        page_header(
            "笔记本",
            "上传或拍照的资料整理出的知识清单会自动收入这里；输入关键字即可定位到涵盖该词的笔记",
        )
    else:
        st.markdown("#### 笔记本")
        st.caption(
            "上传或拍照整理出的知识清单会自动收入这里；输入关键字即可定位到涵盖该词的笔记。"
        )

    scope_col, search_col = st.columns([0.9, 2.4])
    scope = scope_col.radio(
        "搜索范围",
        ["当前科目", "全部资料中心"],
        horizontal=True,
        key="notebook_scope",
    )
    keyword = search_col.text_input(
        "搜索关键字",
        placeholder="输入术语、解释、原文依据或例句里的关键字，例如：二叉树、互斥、1024",
        key="notebook_keyword",
    ).strip()

    if scope == "当前科目":
        all_items = db.list_knowledge(subject_id=int(current_subject_id))
    else:
        all_items = db.list_knowledge()
    all_items = sorted(
        all_items,
        key=lambda item: str(item.get("created_at") or ""),
        reverse=True,
    )
    today_prefix = time.strftime("%Y-%m-%d")
    today_count = sum(
        1
        for item in all_items
        if str(item.get("created_at") or "").startswith(today_prefix)
    )

    word = keyword.lower()

    def matches(item: dict) -> bool:
        if not word:
            return True
        return any(
            word in str(item.get(field) or "").lower()
            for field in (
                "term",
                "explanation",
                "key_sentence",
                "example",
                "collocations",
            )
        )

    matched = [item for item in all_items if matches(item)]
    scope_label = current_subject_name if scope == "当前科目" else "全部科目"
    summary = (
        "上传或拍照整理完成后，知识清单会自动收入笔记本，无需手动导入。"
        f"{scope_label}共 {len(all_items)} 条笔记，今天新增 {today_count} 条"
    )
    if keyword:
        summary += f"；关键字“{keyword}”命中 {len(matched)} 条"
    st.caption(summary)

    if not matched:
        if keyword:
            st.info(
                f"没有找到包含“{keyword}”的笔记，可以换一个词，"
                "或把搜索范围切到“全部资料中心”。"
            )
        else:
            st.info("笔记本还是空的：上传课本或笔记照片整理一次，知识清单会自动收入这里。")
        return

    names = subject_name_lookup()
    groups: dict[int, list[dict]] = {}
    for item in matched:
        groups.setdefault(int(item.get("material_id") or 0), []).append(item)
    ordered_materials = sorted(
        groups,
        key=lambda material_id: str(groups[material_id][0].get("created_at") or ""),
        reverse=True,
    )

    shown = 0
    for material_id in ordered_materials:
        entries = groups[material_id]
        material = db.get_material(material_id) if material_id else None
        if material:
            title = str(material.get("title") or "未命名资料")
            subject_label = names.get(int(material.get("subject_id") or 0), "未分类")
            kind_label = KIND_LABELS.get(
                material.get("kind"), material.get("kind") or "资料"
            )
            meta_line = (
                f"{subject_label} · {kind_label} · 收入于 {material.get('created_at', '')}"
            )
        else:
            title = str(entries[0].get("source_title") or "未关联资料")
            meta_line = "未关联到资料中心记录"
        st.markdown(f"### 📒《{title}》")
        st.caption(f"{meta_line} · 命中 {len(entries)} 条")
        for item in entries[:80]:
            term = str(item.get("term") or "未命名知识点")
            with st.expander(term, expanded=False):
                st.markdown(
                    f"{status_tag(item.get('status') or '待确认')}"
                    f'<span class="tag">{esc(item.get("category") or "知识点")}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**解释**：{item.get('explanation') or '—'}")
                if item.get("collocations"):
                    st.markdown(f"**搭配／规则**：{item['collocations']}")
                if item.get("example"):
                    st.markdown(f"**例句**：{item['example']}")
                st.markdown(f"**原文依据**：{item.get('key_sentence') or '—'}")
                st.caption(
                    f"收入时间：{item.get('created_at') or '—'} · 笔记 #{item['id']}"
                )
                buttons = st.columns([1, 1, 1])
                if buttons[0].button(
                    "确认可用",
                    key=f"notebook_confirm_{item['id']}",
                    use_container_width=True,
                ):
                    db.update_knowledge(int(item["id"]), status="已确认")
                    st.rerun()
                if buttons[1].button(
                    "标记不完整",
                    key=f"notebook_incomplete_{item['id']}",
                    use_container_width=True,
                ):
                    db.update_knowledge(int(item["id"]), status="信息不完整")
                    st.rerun()
                if buttons[2].button(
                    "移出笔记本",
                    key=f"notebook_delete_{item['id']}",
                    use_container_width=True,
                ):
                    db.delete_knowledge(int(item["id"]))
                    st.rerun()
            shown += 1
        if len(entries) > 80:
            st.caption(f"该资料还有 {len(entries) - 80} 条，输入关键字可以缩小范围。")
    st.caption(f"本页共显示 {shown} 条笔记。")

def _render_dashboard_impl() -> None:
    st.markdown(
        '<div class="workspace-title">'
        "<h1>智能笔记校验与笔记本</h1>"
        f"<span>当前科目：{esc(current_subject_name)} · 从资料到笔记本，再到出题与错题复盘</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    workspace_tab = st.radio(
        "主功能",
        [
            "📚 智能笔记校验",
            "📓 笔记本",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="workspace_top_tab",
    )
    if workspace_tab == "📓 笔记本":
        render_notebook(show_header=False)
        return

    left, right = st.columns([0.84, 1.16], gap="large")
    with left:
        with st.container(border=True, height=760):
            st.markdown('<div class="section-title">录入资料</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-copy">课本＋笔记都上传：先做语义分歧识别，有分歧就报错；'
                '只上传课本：按课本整理知识清单；只上传笔记：按笔记整理知识清单。</div>',
                unsafe_allow_html=True,
            )
            input_mode = st.radio(
                "录入方式",
                ["上传文件", "直接拍照", "粘贴文字"],
                horizontal=True,
                label_visibility="collapsed",
                key="workspace_input_mode",
            )
            reference_file = None
            note_file = None
            pasted_text = ""
            pasted_note_text = ""
            if input_mode == "上传文件":
                st.markdown(
                    '<div class="field-label book-label">📘 课本内容（标准·教材原话，可选，可多张）</div>',
                    unsafe_allow_html=True,
                )
                reference_file = st.file_uploader(
                    "选择课本或参考资料（可多张，按上传顺序合并）",
                    type=["png", "jpg", "jpeg", "webp", "bmp", "pdf", "docx", "doc", "pptx", "ppt", "txt", "md"],
                    accept_multiple_files=True,
                    key="workspace_reference_upload",
                    label_visibility="collapsed",
                )
                st.markdown(
                    '<div class="field-label note-label">📝 笔记内容（可选，可多张）</div>',
                    unsafe_allow_html=True,
                )
                note_file = st.file_uploader(
                    "选择个人笔记（可多张，按上传顺序合并）",
                    type=["png", "jpg", "jpeg", "webp", "bmp", "pdf", "docx", "doc", "pptx", "ppt", "txt", "md"],
                    accept_multiple_files=True,
                    key="workspace_note_upload",
                    label_visibility="collapsed",
                )
            elif input_mode == "直接拍照":
                st.markdown(
                    '<div class="field-label book-label">📘 拍摄课本／讲义（可选）</div>',
                    unsafe_allow_html=True,
                )
                reference_file = st.camera_input(
                    "拍摄课本或讲义",
                    key="workspace_reference_camera",
                    label_visibility="collapsed",
                )
                st.markdown(
                    '<div class="field-label note-label">📝 拍摄个人笔记</div>',
                    unsafe_allow_html=True,
                )
                note_file = st.camera_input(
                    "拍摄个人笔记",
                    key="workspace_note_camera",
                    label_visibility="collapsed",
                )
            else:
                st.markdown(
                    '<div class="field-label book-label">📘 课本内容（标准·教材原话，可选）</div>',
                    unsafe_allow_html=True,
                )
                pasted_text = st.text_area(
                    "课本内容（可直接粘贴）",
                    placeholder="粘贴教材、讲义中的定理、概念或知识点段落……",
                    height=200,
                    label_visibility="collapsed",
                    key="workspace_pasted_text",
                )
                st.markdown(
                    '<div class="field-label note-label">📝 笔记内容（可直接粘贴）</div>',
                    unsafe_allow_html=True,
                )
                pasted_note_text = st.text_area(
                    "笔记内容（可直接粘贴）",
                    placeholder="粘贴自己的课堂笔记、复习提纲或错题记录……",
                    height=240,
                    label_visibility="collapsed",
                    key="workspace_pasted_note_text",
                )
            if input_mode == "粘贴文字":
                st.caption(
                    "课本＋笔记都粘贴：先做语义分歧识别，有分歧就报错；"
                    "只粘贴课本：按课本整理知识清单；只粘贴笔记：按笔记整理知识清单。"
                )
            else:
                st.caption(
                    "课本＋笔记都上传：先做语义分歧识别，有分歧就报错；只上传课本：按课本整理知识清单；"
                    "只上传笔记：按笔记整理知识清单。拍照后会先显示文字识别结果，可校对后再整理。"
                )
            global_materials = db.list_materials()
            global_names = subject_name_lookup()
            with st.expander("从资料中心选择已有资料", expanded=False):
                library_reference_id = st.selectbox(
                    "选择已有课本／参考资料",
                    [0] + [int(item["id"]) for item in global_materials],
                    format_func=lambda value: "不使用资料中心资料"
                    if value == 0
                    else material_display_label(
                        next(item for item in global_materials if item["id"] == value),
                        global_names,
                    ),
                    key="workspace_library_reference",
                )
                library_note_id = st.selectbox(
                    "选择已有笔记／习题资料",
                    [0] + [int(item["id"]) for item in global_materials],
                    format_func=lambda value: "不使用资料中心资料"
                    if value == 0
                    else material_display_label(
                        next(item for item in global_materials if item["id"] == value),
                        global_names,
                    ),
                    key="workspace_library_note",
                )
                if library_reference_id and library_reference_id == library_note_id:
                    st.warning("课本和笔记选择了同一份资料，建议选择不同资料进行语义对比。")
            note_extracted = extract_workspace_upload(
                note_file, "note", "个人笔记"
            )
            reference_extracted = extract_workspace_upload(
                reference_file, "reference", "课本资料"
            )
            note_edited_text = None
            if note_extracted:
                if note_extracted["source_type"] == "图片文字识别":
                    confidence = note_extracted["average_confidence"]
                    if confidence < 0.72:
                        st.warning(
                            f"笔记图片识别平均置信度只有 {confidence:.0%}，手写内容可能存在误识别。"
                            "请先修改下面的识别文字，再开始整理。"
                        )
                    else:
                        st.caption(f"笔记图片识别平均置信度：{confidence:.0%}")
                note_edited_text = st.text_area(
                    "笔记内容（可直接校对）",
                    value=note_extracted["text"],
                    height=150,
                    key=f"workspace_note_edit_{note_extracted['digest']}",
                )
            reference_edited_text = None
            if reference_extracted:
                if reference_extracted["source_type"] == "图片文字识别":
                    confidence = reference_extracted["average_confidence"]
                    if confidence < 0.72:
                        st.warning(
                            f"课本图片识别平均置信度只有 {confidence:.0%}，请核对识别文字。"
                        )
                    else:
                        st.caption(f"课本图片识别平均置信度：{confidence:.0%}")
                reference_edited_text = st.text_area(
                    "课本内容（可直接校对）",
                    value=reference_extracted["text"],
                    height=150,
                    key=f"workspace_reference_edit_{reference_extracted['digest']}",
                )
            if input_mode != "粘贴文字":
                pasted_text = st.text_area(
                    "或直接粘贴课本内容（标准·教材原话，可选）",
                    placeholder="粘贴教材、讲义中的定理、概念或知识点段落……",
                    height=150,
                    key="workspace_pasted_text",
                )
                pasted_note_text = st.text_area(
                    "或直接粘贴笔记内容（可选）",
                    placeholder="粘贴自己的课堂笔记、复习提纲或错题记录……",
                    height=130,
                    key="workspace_pasted_note_text",
                )
            button_cols = st.columns([1.25, 1])
            start = button_cols[0].button(
                "开始整理 + 校验",
                type="primary",
                use_container_width=True,
                key="workspace_start_button",
            )
            clear = button_cols[1].button(
                "清空结果",
                use_container_width=True,
                key="workspace_clear_button",
            )
            if clear:
                st.session_state.pop("workspace_result", None)
                st.rerun()

            auto_signature = ""
            if input_mode != "粘贴文字":
                signature_parts = [str(int(current_subject_id))]
                if note_extracted:
                    signature_parts.append(str(note_extracted["digest"]))
                if reference_extracted:
                    signature_parts.append(str(reference_extracted["digest"]))
                if len(signature_parts) > 1:
                    auto_signature = "|".join(signature_parts)
            auto_run = bool(auto_signature) and (
                st.session_state.get("workspace_auto_saved_sig") != auto_signature
            )
            if auto_signature:
                st.caption(
                    "已自动识别文字，马上自动整理并把知识点保存到当前科目；"
                    "校对识别文字后可再点“开始整理 + 校验”覆盖保存。"
                )
            if start or auto_run:
                if auto_signature:
                    st.session_state["workspace_auto_saved_sig"] = auto_signature
                if auto_run:
                    st.info("照片已识别完成，正在自动整理知识点并保存，无需再点按钮。")
                try:
                    note_text = ""
                    note_title = ""
                    note_source_type = "文本"
                    note_meta: list[dict] = []
                    note_existing_id = None
                    if note_extracted:
                        note_text = (note_edited_text or "").strip()
                        note_title = note_extracted["title"]
                        note_source_type = note_extracted["source_type"]
                        note_meta = note_extracted["meta"]
                    elif library_note_id:
                        library_note = db.get_material(int(library_note_id))
                        if library_note:
                            note_text = str(library_note["content"]).strip()
                            note_title = library_note["title"]
                            note_source_type = library_note["source_type"]
                            note_meta = json.loads(library_note.get("ocr_meta") or "[]")
                            note_existing_id = int(library_note["id"])

                    reference_parts: list[str] = []
                    reference_name = "粘贴的课程资料"
                    reference_source_type = "粘贴文字"
                    reference_meta: list[dict] = []
                    reference_existing_id = None
                    if reference_extracted:
                        ref_text = (reference_edited_text or "").strip()
                        if ref_text:
                            reference_parts.append(ref_text)
                        reference_name = reference_extracted["title"]
                        reference_source_type = reference_extracted["source_type"]
                        reference_meta = reference_extracted["meta"]
                    if pasted_text.strip():
                        reference_parts.append(pasted_text.strip())
                    reference_text = "\n\n".join(reference_parts).strip()
                    if not reference_text and library_reference_id:
                        library_reference = db.get_material(int(library_reference_id))
                        if library_reference:
                            reference_text = str(library_reference["content"]).strip()
                            reference_name = library_reference["title"]
                            reference_source_type = library_reference["source_type"]
                            reference_meta = json.loads(
                                library_reference.get("ocr_meta") or "[]"
                            )
                            reference_existing_id = int(library_reference["id"])
                    if pasted_note_text.strip():
                        pasted_note = pasted_note_text.strip()
                        note_text = (
                            f"{note_text}\n\n{pasted_note}".strip()
                            if note_text
                            else pasted_note
                        )
                        note_title = note_title or "粘贴的个人笔记"
                        note_source_type = note_source_type or "粘贴文字"
                    if not reference_text and not note_text:
                        st.error("请至少上传资料，或粘贴课本内容、笔记内容。")
                    else:
                        with st.spinner("正在识别资料、提取知识点并执行笔记校验……"):
                            reference_id = None
                            knowledge_material_id = None
                            knowledge_title = ""
                            knowledge_items: list[dict] = []
                            note_id = None
                            check_ids: list[int] = []

                            if note_text:
                                if note_existing_id:
                                    note_id = note_existing_id
                                else:
                                    note_id = db.add_material(
                                        title=note_title,
                                        kind="笔记",
                                        content=note_text,
                                        source_type=note_source_type,
                                        ocr_meta=note_meta,
                                        subject_id=int(current_subject_id),
                                    )
                            if reference_text:
                                if reference_existing_id:
                                    reference_id = reference_existing_id
                                else:
                                    reference_id = db.add_material(
                                        title=reference_name,
                                        kind="教材",
                                        content=reference_text,
                                        source_type=reference_source_type,
                                        ocr_meta=reference_meta,
                                        subject_id=int(current_subject_id),
                                    )
                                knowledge_material_id = reference_id
                                knowledge_title = reference_name
                                ensure_material_knowledge(
                                    reference_id,
                                    force=reference_existing_id is None,
                                )
                                knowledge_items = list(reversed([
                                    item
                                    for item in db.list_knowledge()
                                    if item.get("material_id") == reference_id
                                ]))
                                if note_id is not None:
                                    check_ids = batch_check_materials(
                                        reference_id,
                                        note_id,
                                        service=get_semantic_service(),
                                    )
                            else:
                                knowledge_material_id = note_id
                                knowledge_title = note_title
                                ensure_material_knowledge(
                                    note_id,
                                    force=note_existing_id is None,
                                )
                                knowledge_items = list(reversed([
                                    item
                                    for item in db.list_knowledge()
                                    if item.get("material_id") == note_id
                                ]))
                            coverage = None
                            textbook_sentence_count = 0
                            note_only_count = 0
                            if check_ids and reference_text:
                                check_rows = [
                                    item
                                    for item in db.list_checks()
                                    if item["id"] in set(check_ids)
                                ]
                                book_sentences = split_sentences(reference_text)
                                note_sentences = (
                                    split_sentences(note_text) if note_text else []
                                )
                                textbook_sentence_count = len(book_sentences)
                                covered = {
                                    str(row.get("textbook") or "")
                                    for row in check_rows
                                }
                                coverage = (
                                    len(covered) / textbook_sentence_count
                                    if textbook_sentence_count
                                    else None
                                )
                                note_only_count = max(
                                    len(note_sentences)
                                    - len(
                                        {
                                            str(row.get("note") or "")
                                            for row in check_rows
                                        }
                                    ),
                                    0,
                                )
                            st.session_state["workspace_result"] = {
                                "reference_id": reference_id,
                                "knowledge_material_id": knowledge_material_id,
                                "note_id": note_id,
                                "reference_title": knowledge_title,
                                "note_title": note_title,
                                "reference_excerpt": reference_text[:280],
                                "knowledge_count": len(knowledge_items),
                                "check_ids": check_ids,
                                "coverage": coverage,
                                "textbook_sentence_count": textbook_sentence_count,
                                "note_only_count": note_only_count,
                                "material_ids": [
                                    int(value)
                                    for value in (note_id, reference_id)
                                    if value
                                ],
                                "auto_saved": bool(auto_run),
                                "saved_at": time.strftime("%H:%M:%S"),
                                "subject_name": current_subject_name,
                            }
                except Exception as exc:
                    st.error(f"处理失败：{exc}")

    result = st.session_state.get("workspace_result") or {}
    with right:
        with st.container(border=True, height=760):
            st.markdown(
                '<div class="section-title">校验结果与知识整理</div>'
                '<div class="section-copy">先看校验结论和原文依据，再看树状知识清单。</div>',
                unsafe_allow_html=True,
            )
            knowledge_material_id = result.get("knowledge_material_id")
            if knowledge_material_id:
                items = [
                    item
                    for item in db.list_knowledge()
                    if item.get("material_id") == knowledge_material_id
                ]
                items.reverse()
            else:
                textbook = next(
                    (
                        m
                        for m in db.list_materials(
                            "教材", subject_id=int(current_subject_id)
                        )
                    ),
                    None,
                )
                items = (
                    [
                        item
                        for item in db.list_knowledge(
                            subject_id=int(current_subject_id)
                        )
                        if item.get("material_id") == textbook["id"]
                    ]
                    if textbook
                    else db.list_knowledge(
                        subject_id=int(current_subject_id)
                    )[:10]
                )
                items.reverse()

            check_ids = set(result.get("check_ids") or [])
            checks = (
                [
                    item
                    for item in db.list_checks()
                    if item["id"] in check_ids
                ]
                if result
                else []
            )
            suspicious = [item for item in checks if item["label"] == 1]
            consistent = [item for item in checks if item["label"] == 0]
            high_risk_markers = (
                "否定词",
                "比较符号",
                "数字或单位",
                "结论方向",
                "前提条件",
                "语义冲突",
                "语义不同",
                "信息遗漏",
            )
            high_risk = [
                item
                for item in suspicious
                if any(
                    marker in str(item.get("diff_type") or "")
                    for marker in high_risk_markers
                )
            ]
            wording_diff = [
                item for item in suspicious if item not in high_risk
            ]

            if result:
                saved_materials = [
                    db.get_material(int(material_id))
                    for material_id in (result.get("material_ids") or [])
                ]
                saved_materials = [item for item in saved_materials if item]
                if saved_materials:
                    saved_text = (
                        "已自动保存到"
                        if result.get("auto_saved")
                        else "已保存到"
                    ) + f"「{result.get('subject_name') or current_subject_name}」："
                    saved_text += "、".join(
                        f"《{item['title']}》#{item['id']}"
                        for item in saved_materials
                    )
                    saved_text += (
                        f" · 知识点 {result.get('knowledge_count', 0)} 条 · "
                        f"{result.get('saved_at', '')}"
                    )
                    if result.get("auto_saved"):
                        st.success(saved_text)
                    else:
                        st.caption(saved_text)
                has_reference = bool(result.get("reference_id"))
                has_note = bool(result.get("note_id"))
                if has_reference and has_note:
                    if high_risk:
                        st.markdown(
                            f'<div class="result-banner result-bad">'
                            f"笔记校验不通过：{len(high_risk)} 条高风险分歧"
                            f"（另有 {len(wording_diff)} 条表述差异、"
                            f"{len(consistent)} 条一致）</div>",
                            unsafe_allow_html=True,
                        )
                        st.error(
                            f"校验不通过：共 {len(high_risk)} 条改变含义的高风险分歧，"
                            "差异与修改建议见下方；知识清单仍按课本原文整理。"
                        )
                    elif wording_diff:
                        st.markdown(
                            '<div class="result-banner result-good">'
                            f"笔记校验通过：未发现改变含义的关键差异，"
                            f"另有 {len(wording_diff)} 处表述差异（一致 {len(consistent)} 条）</div>",
                            unsafe_allow_html=True,
                        )
                        st.success(
                            "校验通过：结论没有和课本不一致，只是用词或句式不同。"
                        )
                    else:
                        st.markdown(
                            '<div class="result-banner result-good">'
                            f"笔记校验通过：{len(consistent)} 条对比未发现关键语义差异</div>",
                            unsafe_allow_html=True,
                        )
                        st.success("校验通过：笔记与课本表述基本一致。")
                elif has_note:
                    st.markdown(
                        '<div class="result-banner result-neutral">'
                        f"未上传课本，本次不做语义校验：已按笔记"
                        f"《{esc(result.get('note_title') or result.get('reference_title'))}》"
                        f"整理 {result['knowledge_count']} 个知识点</div>",
                        unsafe_allow_html=True,
                    )
                    st.info(
                        "只有笔记输入时无法查错：想核对笔记是否正确，"
                        "再补传对应课本或讲义即可做语义分歧识别。"
                    )
                else:
                    st.markdown(
                        '<div class="result-banner result-neutral">'
                        f"未上传笔记，本次不做语义校验：已按课本"
                        f"《{esc(result['reference_title'])}》"
                        f"整理 {result['knowledge_count']} 个知识点</div>",
                        unsafe_allow_html=True,
                    )
                    st.info("上传笔记后可与这份课本做语义分歧识别。")
                if checks and result.get("reference_id") and result.get("note_id"):
                    average_confidence = sum(
                        float(item.get("confidence") or 0.0)
                        for item in checks
                    ) / len(checks)
                    st.caption(
                        "本次校验由项目自训练的双向LSTM＋注意力深度模型完成；"
                        f"平均置信度 {average_confidence:.1%}，差异类型由可解释规则定位。"
                    )
                    stats_parts: list[str] = []
                    coverage = result.get("coverage")
                    book_total = int(result.get("textbook_sentence_count") or 0)
                    if coverage is not None and book_total:
                        stats_parts.append(
                            f"课本覆盖率 {coverage:.0%}"
                            f"（命中 {round(coverage * book_total)}/{book_total} 句）"
                        )
                    stats_parts.append(f"一致 {len(consistent)} 条")
                    stats_parts.append(f"高风险 {len(high_risk)} 条")
                    stats_parts.append(f"表述差异 {len(wording_diff)} 条")
                    if result.get("note_only_count"):
                        stats_parts.append(
                            f"笔记独有 {int(result['note_only_count'])} 条"
                        )
                    st.caption(" · ".join(stats_parts))

                source_text = ""
                if suspicious:
                    source_text = suspicious[0].get("aligned_textbook") or suspicious[0].get("textbook", "")
                elif checks:
                    source_text = checks[0].get("textbook", "")
                elif items:
                    source_text = items[0].get("key_sentence", "")
                if source_text:
                    if result.get("reference_id"):
                        source_label = "教材原话（标准）"
                        source_hint = ""
                    else:
                        source_label = "笔记原文（这次没有课本可比对）"
                        source_hint = (
                            "本次只录入了笔记，没有上传课本或参考资料，"
                            "所以这里展示的是你笔记里的原句，不是教材标准表述。"
                        )
                    st.markdown(
                        f'<div class="source-card"><b>{source_label}</b><br>'
                        f"{esc(source_text)}</div>",
                        unsafe_allow_html=True,
                    )
                    if source_hint:
                        st.caption(source_hint)
                if suspicious:
                    if st.button(
                        "将本次差异记录到错题本",
                        key="workspace_record_check_wrong",
                    ):
                        first = (high_risk or suspicious)[0]
                        question_id = db.add_question(
                            knowledge_id=None,
                            qtype="简答题",
                            stem=f"请对照标准内容，核对并修正下面的笔记：\n{first['note']}",
                            options=[],
                            answer=first.get("aligned_textbook") or first["textbook"],
                            explanation=(
                                f"差异类型：{first['diff_type']}。"
                                f"标准内容：{first['textbook']}"
                            ),
                            source="语义校验差异",
                            difficulty="基础",
                            subject_id=int(current_subject_id),
                        )
                        db.record_attempt(
                            question_id, "待核对", False, 0.0
                        )
                        st.success("已记录到当前科目的错题本。")
            else:
                st.markdown(
                    '<div class="result-banner result-neutral">'
                    "等待开始：上传课本或笔记后会自动整理；也可点“开始整理 + 校验”</div>",
                    unsafe_allow_html=True,
                )

            if result and suspicious:
                with st.expander(
                    f"查看差异详情与修改建议（高风险 {len(high_risk)} 条 · "
                    f"表述差异 {len(wording_diff)} 条）",
                    expanded=bool(high_risk),
                ):
                    for severity_label, group in (
                        ("高风险（会改变含义）", high_risk),
                        ("表述差异（用词或句式不同）", wording_diff),
                    ):
                        if not group:
                            continue
                        st.markdown(f"**{severity_label} · {len(group)} 条**")
                        for item in group[:6]:
                            st.markdown(
                                diff_panel_html(item), unsafe_allow_html=True
                            )
                    if len(suspicious) > 12:
                        st.caption(
                            f"共 {len(suspicious)} 条，已展示前 12 条；"
                            "完整记录可在侧栏“7. 人工复核”查看。"
                        )

            knowledge_from = "课本" if result.get("reference_id") else "笔记"
            knowledge_title = result.get("reference_title") or result.get("note_title") or ""
            if result and knowledge_title:
                st.markdown(
                    f"#### 知识清单（依据{knowledge_from}"
                    f"《{knowledge_title}》整理）"
                )
            else:
                st.markdown("#### 知识清单（树状整理）")
            st.markdown(knowledge_outline_html(items[:18]), unsafe_allow_html=True)
            if result and knowledge_from == "课本" and result.get("note_id"):
                st.caption("知识清单按课本原文整理；笔记只参与上面的语义校验，不会混入清单。")
            st.caption("题目生成与试卷组卷功能已统一放在侧栏“2. 生成试卷题目”页面。")
    st.markdown(
        '<div class="app-footer">课本与笔记智能整理系统 · 人工智能课程大作业</div>',
        unsafe_allow_html=True,
    )

def render_dashboard(subject_id: int, subject_name: str) -> None:
    global current_subject_id, current_subject_name
    current_subject_id = int(subject_id)
    current_subject_name = str(subject_name)
    _render_dashboard_impl()
