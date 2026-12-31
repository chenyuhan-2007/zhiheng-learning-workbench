from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from pathlib import Path

import streamlit as st

from studyguard import db
from studyguard.card_export import (
    build_knowledge_tree_card_png,
    safe_card_filename,
)
from studyguard.config import (
    RUNTIME_DIR,
    UPLOADS_DIR,
    ensure_directories,
)
from studyguard.data_io import extract_file_text
from studyguard.services import (
    batch_check_materials,
    ensure_material_knowledge,
    seed_demo_data,
)
from studyguard.practice_ui import render_practice_page
from studyguard.semantic_display import (
    diff_panel_html as semantic_diff_panel_html,
)
from studyguard.train import ensure_models
from studyguard.ui_theme import inject_theme
from studyguard.validation_flow import (
    review_progress,
    validate_materials_for_review,
)


st.set_page_config(
    page_title="知衡 · 资料知识树与笔记语义校验",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ensure_directories()
db.init_db()
inject_theme()


@st.cache_resource
def get_semantic_service():
    return ensure_models()


def initialize_demo() -> None:
    skip_demo_seed = RUNTIME_DIR / "skip_demo_seed"
    is_clean_main_database = (
        Path(db.DATABASE_PATH).resolve()
        == (RUNTIME_DIR / "studyguard.db").resolve()
    )
    if not (is_clean_main_database and skip_demo_seed.exists()):
        if not db.list_materials():
            seed_demo_data(force=False)


initialize_demo()


def esc(value: object) -> str:
    return (
        str(value or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br>")
    )


def current_subject_label() -> str:
    current = db.get_subject(int(current_subject_id))
    return current["name"] if current else "默认科目"


def page_header(title: str, subtitle: str) -> None:
    del subtitle
    st.markdown(
        '<div class="hero">'
        f"<h1>{esc(title)}</h1>"
        "</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False, max_entries=128)
def notebook_card_png(
    material_id: int,
    title: str,
    subject_label: str,
    kind_label: str,
    created_at: str,
    items: list[dict],
) -> bytes:
    """Build and cache one downloadable PNG card for a knowledge tree."""
    _ = material_id
    return build_knowledge_tree_card_png(
        title=title,
        subject_label=subject_label,
        kind_label=kind_label,
        created_at=created_at,
        items=items,
    )


def status_tag(status: str) -> str:
    css = ""
    if "不一致" in status or "有误" in status:
        css = " tag-red"
    elif "已确认" in status or "正确" in status:
        css = " tag-green"
    elif "待" in status or "不完整" in status:
        css = " tag-amber"
    return f'<span class="tag{css}">{esc(status)}</span>'


KIND_LABELS = {
    "教材": "参考资料",
    "笔记": "个人笔记",
    "试卷": "补充资料",
    "补充资料": "补充资料",
}


def subject_name_lookup() -> dict[int, str]:
    return {
        int(item["id"]): str(item["name"])
        for item in db.list_subjects()
    }


def material_display_label(
    material: dict,
    names: dict[int, str] | None = None,
) -> str:
    names = names or subject_name_lookup()
    subject = names.get(
        int(material.get("subject_id") or 0), "未分类"
    )
    kind = KIND_LABELS.get(
        str(material.get("kind") or ""),
        str(material.get("kind") or "资料"),
    )
    return f"[{subject}] {kind} · {material.get('title') or '未命名资料'}"


def stitch_sequential_parts(parts: list[str]) -> str:
    """Merge ordered uploads while keeping cross-image sentences continuous."""
    merged = ""
    continuation_start = re.compile(
        r"^(?:的|了|和|与|及|或|而|则|为|是|在|其|这|那|"
        r"可|能|也|都|又|再|并|且|但|使|由|从|到)"
    )
    structural_start = re.compile(
        r"^(?:第[一二三四五六七八九十0-9]+[章节部分]|"
        r"[一二三四五六七八九十]+[、.．]|"
        r"\d+(?:\.\d+)*[、.．)]|[（(]\d+[)）]|"
        r"[①②③④⑤⑥⑦⑧⑨⑩])"
    )
    for part in parts:
        value = str(part or "").strip()
        if not value:
            continue
        if not merged:
            merged = value
            continue
        previous_lines = merged.splitlines()
        next_lines = value.splitlines()
        previous_tail = previous_lines[-1].rstrip()
        next_head = next_lines[0].lstrip()
        separate = (
            previous_tail.endswith(("。", "！", "？", "!", "?", "；", ";"))
            or bool(structural_start.match(next_head))
        )
        if separate:
            merged = f"{merged.rstrip()}\n{value}"
            continue
        should_join = (
            len(previous_tail) >= 18
            or previous_tail.endswith(("，", ",", "、", "：", ":"))
            or bool(continuation_start.match(next_head))
        )
        if should_join:
            joined = previous_tail + next_head
            rebuilt = previous_lines[:-1] + [joined] + next_lines[1:]
            merged = "\n".join(rebuilt)
        else:
            merged = f"{merged.rstrip()}\n{value}"
    return merged.strip()


def _extract_workspace_upload_single(
    file_obj,
    *,
    cache_prefix: str,
    fallback_title: str,
) -> dict | None:
    """Read/OCR one upload with the original single-file cache."""
    if file_obj is None:
        return None
    data = file_obj.getvalue()
    digest = hashlib.md5(data).hexdigest()
    cache_key = f"workspace_{cache_prefix}_extract"
    cached = st.session_state.get(cache_key)
    if cached and cached.get("digest") == digest:
        return cached
    original_name = (
        getattr(file_obj, "name", "") or f"{fallback_title}.jpg"
    )
    with st.spinner(f"正在识别{fallback_title}……"):
        text, source_type, meta = extract_file_text(
            original_name, data
        )
    confidences = [
        float(item.get("confidence", 0.0))
        for item in flatten_meta(meta)
        if item.get("confidence") is not None
    ]
    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences
        else 1.0
    )
    result = {
        "digest": digest,
        "text": str(text or "").strip(),
        "display_text": structured_display_text(
            meta,
            str(text or ""),
        ),
        "source_type": source_type,
        "meta": meta,
        "average_confidence": average_confidence,
        "title": (
            Path(original_name).stem
            if original_name
            else fallback_title
        ),
    }
    st.session_state[cache_key] = result
    return result


def extract_workspace_upload(
    file_obj,
    *,
    cache_prefix: str,
    fallback_title: str,
) -> dict | None:
    """Read one or multiple uploads in order and merge unfinished sentences."""
    if file_obj is None:
        return None
    files = (
        [item for item in file_obj if item is not None]
        if isinstance(file_obj, (list, tuple))
        else [file_obj]
    )
    if not files:
        return None
    if len(files) == 1:
        return _extract_workspace_upload_single(
            files[0],
            cache_prefix=cache_prefix,
            fallback_title=fallback_title,
        )
    data_list = [item.getvalue() for item in files]
    file_digests = [
        hashlib.md5(data).hexdigest()
        for data in data_list
    ]
    digest = hashlib.md5(
        "|".join(file_digests).encode("utf-8")
    ).hexdigest()
    cache_key = f"workspace_{cache_prefix}_extract"
    cached = st.session_state.get(cache_key)
    if cached and cached.get("digest") == digest:
        return cached

    texts: list[str] = []
    metas: list[dict] = []
    source_types: list[str] = []
    for index, (file, data) in enumerate(
        zip(files, data_list),
        start=1,
    ):
        original_name = (
            getattr(file, "name", "")
            or f"{fallback_title}_{index}.jpg"
        )
        with st.spinner(
            f"正在识别{fallback_title} {index}/{len(files)}……"
        ):
            text, source_type, meta = extract_file_text(
                original_name,
                data,
            )
        texts.append(str(text or "").strip())
        metas.extend(meta or [])
        source_types.append(str(source_type))

    source_type = (
        "图片文字识别"
        if source_types
        and all(item == "图片文字识别" for item in source_types)
        else "多文件导入"
    )
    confidences = [
        float(item.get("confidence", 0.0))
        for item in flatten_meta(metas)
        if item.get("confidence") is not None
    ]
    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences
        else 1.0
    )
    merged_text = stitch_sequential_parts(texts)
    first_name = (
        getattr(files[0], "name", "")
        or fallback_title
    )
    result = {
        "digest": digest,
        "text": merged_text,
        "display_text": structured_display_text(
            metas,
            merged_text,
        ),
        "source_type": source_type,
        "meta": metas,
        "average_confidence": average_confidence,
        "title": (
            f"{Path(first_name).stem}（共{len(files)}份）"
        ),
    }
    st.session_state[cache_key] = result
    return result


def flatten_meta(meta: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for item in meta or []:
        if not isinstance(item, dict):
            continue
        blocks = item.get("blocks")
        if isinstance(blocks, list):
            rows.extend(
                block for block in blocks if isinstance(block, dict)
            )
            continue
        lines = item.get("lines")
        if isinstance(lines, list):
            rows.extend(
                line for line in lines if isinstance(line, dict)
            )
            continue
        rows.append(item)
    return rows


def structured_display_text(
    meta: list[dict],
    fallback_text: str,
) -> str:
    """Hide internal page/block markers from the editable OCR preview."""
    def clean_preview_text(raw_value: object) -> list[str]:
        cleaned: list[str] = []
        for raw_line in str(raw_value or "").splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                continue
            if line.startswith("~~"):
                continue
            if re.fullmatch(r"\^\^\s*[A-Da-d]\s*", line):
                continue
            line = line.replace("^^", "").strip()
            if not line:
                continue
            if re.fullmatch(
                r"(?:\d+(?:\.\d+)*)(?:\s+\d+(?:\.\d+)*)*",
                line,
            ):
                continue
            if re.fullmatch(r"[\W_—–\-·•]+", line):
                continue
            cleaned.append(line)
        return cleaned

    pages = [
        item
        for item in meta or []
        if isinstance(item, dict)
        and isinstance(item.get("blocks"), list)
    ]
    if not pages:
        return "\n".join(
            clean_preview_text(fallback_text)
        )
    output: list[str] = []
    seen: set[str] = set()

    def append_value(raw_value: object) -> None:
        for line in clean_preview_text(raw_value):
            if line not in seen:
                output.append(line)
                seen.add(line)

    for page in pages:
        page_title = str(page.get("title") or "").strip()
        append_value(page_title)
        for block in page.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            kind = str(block.get("kind") or "")
            if kind == "title":
                continue
            if kind == "bullet" and isinstance(
                block.get("items"), list
            ):
                for entry in block["items"]:
                    value = (
                        str(entry.get("text") or "").strip()
                        if isinstance(entry, dict)
                        else str(entry or "").strip()
                    )
                    append_value(value)
                continue
            value = str(block.get("text") or "").strip()
            append_value(value)
    return "\n".join(output).strip() or "\n".join(
        clean_preview_text(fallback_text)
    )


def render_ocr_review(
    extracted: dict,
    *,
    key_prefix: str,
) -> None:
    """Show OCR disagreements and low-confidence lines next to editable text."""
    if not extracted:
        return
    rows = flatten_meta(extracted.get("meta") or [])
    review_rows = [
        item
        for item in rows
        if item.get("needs_review")
        or float(item.get("confidence") or 0.0) < 0.78
        or item.get("alternatives")
    ]
    if extracted.get("source_type") == "图片文字识别":
        confidence = float(extracted.get("average_confidence") or 0.0)
        if confidence < 0.72:
            st.warning(
                f"图片识别平均置信度只有 {confidence:.0%}。"
                "请先对照原图校对识别文字；低置信度不会自动判成笔记错误。"
            )
        else:
            st.caption(
                f"图片识别平均置信度：{confidence:.0%}。"
                "可在下方直接修改识别文字。"
            )
    if not review_rows:
        return
    with st.expander(
        f"OCR 复核提示（{len(review_rows)} 处）",
        expanded=False,
    ):
        st.caption(
            "以下位置存在低置信度或多路识别差异。"
            "只提示，不自动改写原文。"
        )
        for index, item in enumerate(review_rows[:15], start=1):
            alternatives = item.get("alternatives") or []
            alternative_text = (
                "；候选：" + " / ".join(
                    str(value) for value in alternatives[:2]
                )
                if alternatives
                else ""
            )
            st.markdown(
                f"{index}. **{esc(item.get('text'))}** "
                f"（置信度 {float(item.get('confidence') or 0.0):.0%}）"
                f"{esc(alternative_text)}"
            )


def read_uploaded_text(
    file_obj,
    *,
    cache_prefix: str,
    fallback_title: str,
    edit_key_prefix: str,
) -> tuple[str, str, str, list[dict]]:
    extracted = extract_workspace_upload(
        file_obj,
        cache_prefix=cache_prefix,
        fallback_title=fallback_title,
    )
    if not extracted:
        return "", "", "", []
    render_ocr_review(extracted, key_prefix=edit_key_prefix)
    display_value = (
        extracted.get("display_text")
        or structured_display_text(
            list(extracted.get("meta") or []),
            str(extracted.get("text") or ""),
        )
    )
    value = st.text_area(
        "识别文字（可直接校对）",
        value=display_value,
        height=320,
        key=(
            f"{edit_key_prefix}_text_"
            f"{extracted['digest']}"
        ),
    )
    st.caption(
        f"已识别 {len(str(value or ''))} 个字符、"
        f"{len(flatten_meta(extracted.get('meta') or []))} 行；"
        "文本框可继续向下滚动或拖动右下角展开。"
    )
    return (
        (
            str(extracted.get("text") or "").strip()
            if str(value or "").strip()
            == str(display_value or "").strip()
            else str(value or "").strip()
        ),
        str(extracted["title"]),
        str(extracted["source_type"]),
        list(extracted.get("meta") or []),
    )


def ensure_knowledge(
    material_id: int,
    *,
    force: bool = False,
) -> int:
    return ensure_material_knowledge(
        material_id,
        force=force,
        use_llm=False,
    )


def concise_tree_points(
    explanation: str,
    *,
    max_points: int = 4,
    max_chars: int = 96,
) -> list[str]:
    """Split explanations into complete tree bullets without ellipsis clipping."""
    _ = max_chars
    cleaned = re.sub(
        r"^关于“[^”]+”，应了解[:：]",
        "",
        str(explanation or "").strip(),
    )
    raw_points = [
        part.strip(" 。；;，,")
        for part in re.split(r"[；;\n]+|(?<=。)", cleaned)
        if part.strip(" 。；;，,")
    ]
    points: list[str] = []
    for point in raw_points:
        point = re.sub(
            r"^(?:根据资料|资料显示|可以说|通常来说|一般来说)[：，,\s]*",
            "",
            point,
        ).strip()
        point = re.sub(r"(?:\.{3,}|…+)\s*$", "", point).strip()
        if not point:
            continue
        if any(
            point == existing
            or point in existing
            or existing in point
            for existing in points
        ):
            continue
        points.append(point)
        if len(points) >= max_points:
            break
    return points or [cleaned.rstrip("。")] if cleaned else []


def knowledge_tree_html(items: list[dict]) -> str:
    """Render the original grouped, collapsible chapter → knowledge tree."""
    if not items:
        return (
            '<div class="outline-box knowledge-tree">'
            '<div class="outline-item"><span class="leaf">'
            "暂无知识点清单</span></div></div>"
        )
    groups: dict[str, list[dict]] = {}
    for item in items:
        category = str(item.get("category") or "").strip()
        path = [
            part.strip()
            for part in re.split(r"\s*>\s*", category)
            if part.strip()
        ]
        if path and path[0] not in {
            "核心知识点",
            "待复核章节",
            "习题提炼",
        }:
            section = path[0]
        else:
            section = (
                str(item.get("source_title") or "").strip()
                or "课程知识清单"
            )
        groups.setdefault(section, []).append(item)

    blocks = [
        '<div class="outline-box knowledge-tree">'
        '<div class="outline-legend">'
        '<span><i class="legend-dot dot-red"></i>重点掌握</span>'
        '<span><i class="legend-dot dot-blue"></i>一般了解</span>'
        '<span><i class="legend-dot dot-green"></i>基础内容</span>'
        "</div>"
    ]
    for group, values in groups.items():
        blocks.append(
            '<details class="outline-group knowledge-section" open>'
            '<summary class="outline-group-title">'
            f'<i class="legend-dot dot-red"></i>{esc(group)}'
            f'<span class="knowledge-section-count">'
            f"{len(values)} 个要点</span></summary>"
            '<div class="outline-branch">'
        )
        for index, item in enumerate(values, start=1):
            term = str(item.get("term") or "").strip()
            explanation = str(
                item.get("explanation")
                or item.get("key_sentence")
                or ""
            ).strip()
            points = concise_tree_points(explanation)
            node = term if term and len(term) <= 28 else f"知识要点 {index}"
            normalized_node = re.sub(
                r"[\W_]+",
                "",
                node,
            ).lower()
            points = [
                point
                for point in points
                if re.sub(r"[\W_]+", "", point).lower()
                != normalized_node
            ]
            importance = str(
                item.get("importance") or "一般了解"
            )
            dot_class = (
                "dot-red"
                if importance == "重点掌握"
                else (
                    "dot-green"
                    if importance == "基础内容"
                    else "dot-blue"
                )
            )
            leaves = "".join(
                '<div class="leaf knowledge-leaf">'
                '<span class="knowledge-leaf-hook">└</span>'
                f"<span>{esc(point)}</span></div>"
                for point in points
            )
            blocks.append(
                '<details class="outline-item knowledge-node" open>'
                '<summary class="node">'
                f'<i class="legend-dot {dot_class}"></i>'
                f'<span class="knowledge-node-title">{esc(node)}</span>'
                f'<span class="knowledge-node-tag">{esc(importance)}</span>'
                "</summary>"
                f'<div class="knowledge-leaf-group">{leaves}'
                "</div></details>"
            )
        blocks.append("</div></details>")
    blocks.append("</div>")
    return "".join(blocks)


def diff_highlight_html(
    reference: str,
    note: str,
) -> tuple[str, str]:
    matcher = difflib.SequenceMatcher(
        None,
        str(reference or ""),
        str(note or ""),
        autojunk=False,
    )
    reference_parts: list[str] = []
    note_parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        left = str(reference or "")[i1:i2]
        right = str(note or "")[j1:j2]
        if tag == "equal":
            reference_parts.append(esc(left))
            note_parts.append(esc(right))
        else:
            if left:
                reference_parts.append(
                    f'<span class="diff-correct">{esc(left)}</span>'
                )
            if right:
                note_parts.append(
                    f'<span class="diff-wrong">{esc(right)}</span>'
                )
    return "".join(reference_parts), "".join(note_parts)


def diff_panel_html(item: dict) -> str:
    reference_html, note_html = diff_highlight_html(
        str(item.get("textbook") or ""),
        str(item.get("note") or ""),
    )
    suggestion = str(
        item.get("aligned_textbook")
        or item.get("textbook")
        or ""
    )
    model_details = item.get("model_details") or {}
    hint = str(model_details.get("diff_hint") or "")
    return (
        '<div class="diff-card">'
        f'<span class="tag tag-red">'
        f'{esc(item.get("diff_type") or "疑似不一致")}</span>'
        '<div class="diff-compare-grid">'
        '<div class="diff-column">'
        '<div class="diff-column-label">个人笔记 · 错误位置标红</div>'
        f"{note_html}</div>"
        '<div class="diff-column">'
        '<div class="diff-column-label">参考资料 · 标准位置标绿</div>'
        f"{reference_html}</div></div>"
        + (
            '<div class="diff-suggest"><b>差异定位：</b>'
            f"{esc(hint)}</div>"
            if hint
            else ""
        )
        +
        f'<div class="diff-suggest"><b>建议修改：</b>'
        f"{esc(suggestion)}</div></div>"
    )


def render_inline_review(
    checks: list[dict],
    *,
    key_prefix: str,
    active_review_id: int | None = None,
    show_header: bool = True,
    expand_pending: bool = False,
) -> None:
    """Human review stays inside the note-validation workflow."""
    if not checks:
        return
    actions = [
        ("已确认不一致", "确认不一致"),
        ("确认一致", "实际一致"),
        ("可能简写或遗漏", "可能遗漏"),
        ("图片识别错误", "OCR 错误"),
        ("暂时忽略", "暂时忽略"),
    ]
    if show_header:
        st.markdown("#### 人工复核")
        st.caption(
            "疑似不一致不等于一定是笔记错误。"
            "请区分真实错误、简写遗漏和 OCR 错误；"
            "点击任意条目可展开查看完整差异和红绿定位。"
        )
    if active_review_id is None:
        active_review_id = next(
            (
                int(item["id"])
                for item in checks
                if item.get("status") == "待确认"
            ),
            0,
        )
    for item in checks:
        title = (
            f"#{item['id']} · "
            f"{'疑似不一致' if item.get('label') == 1 else '语义一致'}"
            f" · {item.get('diff_type') or '无'}"
            f" · {item.get('status') or '待确认'}"
        )
        expanded = (
            item.get("status") == "待确认"
            and (
                expand_pending
                or int(item["id"]) == int(active_review_id)
            )
        )
        with st.expander(title, expanded=expanded):
            if int(item.get("label") or 0) == 1:
                st.markdown(
                    semantic_diff_panel_html(item),
                    unsafe_allow_html=True,
                )
            else:
                st.write("参考资料：", item.get("textbook") or "")
                st.write("个人笔记：", item.get("note") or "")
            st.caption(
                f"方法：{item.get('method') or '通用模型'}　"
                f"置信度：{float(item.get('confidence') or 0.0):.1%}"
            )
            model_details = item.get("model_details") or {}
            vector = model_details.get("vector") or {}
            worst_pairs = vector.get("worst_pairs") or []
            if vector.get("available") and worst_pairs:
                pair_text = "；".join(
                    f"{pair[0]}↔{pair[1]}({float(pair[2]):.2f})"
                    for pair in worst_pairs[:3]
                    if len(pair) >= 3
                )
                if pair_text:
                    st.caption(
                        "词向量对齐提示：" + pair_text
                    )
            for detail in item.get("rule_details") or []:
                st.write(
                    f"- **{detail.get('type') or '差异'}**："
                    f"{detail.get('message') or ''}"
                )
            cols = st.columns(len(actions))
            for index, (status, label) in enumerate(actions):
                if cols[index].button(
                    label,
                    key=(
                        f"{key_prefix}_{item['id']}_{index}"
                    ),
                    use_container_width=True,
                    disabled=item.get("status") == status,
                ):
                    db.update_check_status(int(item["id"]), status)
                    st.rerun()


def render_material_tree_page() -> None:
    page_header(
        "资料生成知识树",
        "上传一份资料，经 OCR、标题/噪声过滤和 BGE 聚类生成树状知识清单",
    )
    left, right = st.columns([0.88, 1.12], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("### 上传资料")
            file_obj = st.file_uploader(
                "教材、PPT、讲义或笔记",
                type=[
                    "png",
                    "jpg",
                    "jpeg",
                    "webp",
                    "bmp",
                    "pdf",
                    "docx",
                    "doc",
                    "pptx",
                    "ppt",
                    "txt",
                    "md",
                ],
                key="tree_upload",
            )
            edited_text, title, source_type, meta = read_uploaded_text(
                file_obj,
                cache_prefix="tree",
                fallback_title="课程资料",
                edit_key_prefix="tree",
            )

            materials = db.list_materials()
            names = subject_name_lookup()
            with st.expander(
                "从已保存资料中选择",
                expanded=False,
            ):
                library_id = st.selectbox(
                    "已有资料",
                    [0] + [int(item["id"]) for item in materials],
                    format_func=lambda value: (
                        "不使用已保存资料"
                        if value == 0
                        else material_display_label(
                            next(
                                item
                                for item in materials
                                if int(item["id"]) == int(value)
                            ),
                            names,
                        )
                    ),
                    key="tree_library_material",
                )

            pasted = st.text_area(
                "或直接粘贴课程内容",
                height=150,
                placeholder=(
                    "粘贴教材、PPT、讲义或课堂笔记……"
                ),
                key="tree_pasted_text",
            )
            if st.button(
                "生成知识树",
                type="primary",
                use_container_width=True,
                key="tree_start_button",
            ):
                parts = []
                if edited_text:
                    parts.append(edited_text)
                if pasted.strip():
                    parts.append(pasted.strip())
                content = "\n\n".join(parts).strip()
                try:
                    if not content and library_id:
                        material_id = int(library_id)
                    elif content:
                        material_id = db.add_material(
                            title=title or "粘贴的课程资料",
                            kind="教材",
                            content=content,
                            source_type=source_type or "粘贴文字",
                            ocr_meta=meta,
                            subject_id=int(current_subject_id),
                        )
                    else:
                        st.error("请上传资料、选择已有资料或粘贴文字。")
                        material_id = None
                    if material_id:
                        with st.spinner(
                            "正在恢复版面、过滤噪声并用 BGE 组织知识树……"
                        ):
                            ensure_knowledge(
                                int(material_id),
                                force=True,
                            )
                        st.session_state["tree_result_id"] = int(
                            material_id
                        )
                except Exception as exc:
                    st.error(f"处理失败：{exc}")

        render_generation_result_card(
            st.session_state.get("unified_result") or {}
        )

    right_tree_items: list[dict] = []
    remaining_tree_items: list[dict] = []
    remaining_review_items: list[dict] = []
    with right:
        with st.container(border=True):
            st.markdown("### 生成结果")
            result_id = st.session_state.get("tree_result_id")
            if result_id:
                material = db.get_material(int(result_id))
                items = [
                    item
                    for item in db.list_knowledge()
                    if int(item.get("material_id") or 0)
                    == int(result_id)
                ]
                items.reverse()
                if material:
                    st.success(
                        f"已从《{material.get('title') or '课程资料'}》"
                        f"整理 {len(items)} 个知识要点。"
                    )
                st.caption(
                    "生成顺序：版面恢复 → OCR 复核提示 → "
                    "标题/噪声过滤 → 规则候选 → BGE 同义合并与主题聚类。"
                )
                st.markdown(
                    knowledge_tree_html(items),
                    unsafe_allow_html=True,
                )
            else:
                st.info(
                    "等待生成：上传或粘贴一份资料后，"
                    "右侧会显示树状知识清单。"
                )


def render_note_validation_page() -> None:
    page_header(
        "笔记校验＋知识树",
        "教材与笔记按语义单元对齐，用通用配对模型、结构证据和摘录放行查错，并将疑似问题送入人工复核",
    )
    left, right = st.columns([0.88, 1.12], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("### 上传参考资料与个人笔记")
            reference_file = st.file_uploader(
                "参考资料（教材／PPT／讲义）",
                type=[
                    "png",
                    "jpg",
                    "jpeg",
                    "webp",
                    "bmp",
                    "pdf",
                    "docx",
                    "doc",
                    "pptx",
                    "ppt",
                    "txt",
                    "md",
                ],
                key="validation_reference_upload",
            )
            note_file = st.file_uploader(
                "个人笔记",
                type=[
                    "png",
                    "jpg",
                    "jpeg",
                    "webp",
                    "bmp",
                    "pdf",
                    "docx",
                    "doc",
                    "pptx",
                    "ppt",
                    "txt",
                    "md",
                ],
                key="validation_note_upload",
            )

            reference_text, reference_title, reference_source, reference_meta = (
                read_uploaded_text(
                    reference_file,
                    cache_prefix="validation_reference",
                    fallback_title="参考资料",
                    edit_key_prefix="validation_reference",
                )
            )
            note_text, note_title, note_source, note_meta = (
                read_uploaded_text(
                    note_file,
                    cache_prefix="validation_note",
                    fallback_title="个人笔记",
                    edit_key_prefix="validation_note",
                )
            )

            materials = db.list_materials()
            names = subject_name_lookup()
            with st.expander(
                "从已保存资料中选择",
                expanded=False,
            ):
                reference_library_id = st.selectbox(
                    "已有参考资料",
                    [0] + [int(item["id"]) for item in materials],
                    format_func=lambda value: (
                        "不使用已保存资料"
                        if value == 0
                        else material_display_label(
                            next(
                                item
                                for item in materials
                                if int(item["id"]) == int(value)
                            ),
                            names,
                        )
                    ),
                    key="validation_library_reference",
                )
                note_library_id = st.selectbox(
                    "已有个人笔记",
                    [0] + [int(item["id"]) for item in materials],
                    format_func=lambda value: (
                        "不使用已保存资料"
                        if value == 0
                        else material_display_label(
                            next(
                                item
                                for item in materials
                                if int(item["id"]) == int(value)
                            ),
                            names,
                        )
                    ),
                    key="validation_library_note",
                )
                if (
                    reference_library_id
                    and reference_library_id == note_library_id
                ):
                    st.warning(
                        "参考资料和笔记不能选择同一份资料。"
                    )

            pasted_reference = st.text_area(
                "或直接粘贴参考资料",
                height=130,
                key="validation_pasted_reference",
                placeholder="粘贴教材或讲义中的标准表述……",
            )
            pasted_note = st.text_area(
                "或直接粘贴个人笔记",
                height=120,
                key="validation_pasted_note",
                placeholder="粘贴需要核对的课堂笔记或复习提纲……",
            )
            if st.button(
                "开始校验并生成知识树",
                type="primary",
                use_container_width=True,
                key="validation_start_button",
            ):
                try:
                    reference_parts = []
                    if reference_text:
                        reference_parts.append(reference_text)
                    if pasted_reference.strip():
                        reference_parts.append(
                            pasted_reference.strip()
                        )
                    final_reference = "\n\n".join(
                        reference_parts
                    ).strip()
                    final_note = (
                        note_text
                        + (
                            "\n\n" + pasted_note.strip()
                            if pasted_note.strip()
                            else ""
                        )
                    ).strip()

                    if (
                        not final_reference
                        and reference_library_id
                    ):
                        existing = db.get_material(
                            int(reference_library_id)
                        )
                        if existing:
                            final_reference = str(
                                existing.get("content") or ""
                            ).strip()
                            reference_title = str(
                                existing.get("title") or "参考资料"
                            )
                            reference_source = str(
                                existing.get("source_type")
                                or "已有资料"
                            )
                            reference_meta = json.loads(
                                existing.get("ocr_meta") or "[]"
                            )
                    if not final_note and note_library_id:
                        existing = db.get_material(
                            int(note_library_id)
                        )
                        if existing:
                            final_note = str(
                                existing.get("content") or ""
                            ).strip()
                            note_title = str(
                                existing.get("title") or "个人笔记"
                            )
                            note_source = str(
                                existing.get("source_type")
                                or "已有资料"
                            )
                            note_meta = json.loads(
                                existing.get("ocr_meta") or "[]"
                            )
                    if not final_reference or not final_note:
                        st.error(
                            "需要同时提供参考资料和个人笔记。"
                            "如果只想整理一份资料，请切换到"
                            "“资料生成知识树”。"
                        )
                    else:
                        with st.spinner(
                            "正在对齐句子、判断语义并生成知识树……"
                        ):
                            reference_id = (
                                int(reference_library_id)
                                if (
                                    not reference_text
                                    and not pasted_reference.strip()
                                    and reference_library_id
                                )
                                else db.add_material(
                                    title=reference_title
                                    or "参考资料",
                                    kind="教材",
                                    content=final_reference,
                                    source_type=reference_source
                                    or "粘贴文字",
                                    ocr_meta=reference_meta,
                                    subject_id=int(
                                        current_subject_id
                                    ),
                                )
                            )
                            note_id = (
                                int(note_library_id)
                                if (
                                    not note_text
                                    and not pasted_note.strip()
                                    and note_library_id
                                )
                                else db.add_material(
                                    title=note_title or "个人笔记",
                                    kind="笔记",
                                    content=final_note,
                                    source_type=note_source
                                    or "粘贴文字",
                                    ocr_meta=note_meta,
                                    subject_id=int(
                                        current_subject_id
                                    ),
                                )
                            )
                            ensure_knowledge(
                                int(reference_id),
                                force=True,
                            )
                            check_ids = batch_check_materials(
                                int(reference_id),
                                int(note_id),
                                service=get_semantic_service(),
                            )
                            st.session_state[
                                "validation_result"
                            ] = {
                                "reference_id": int(reference_id),
                                "note_id": int(note_id),
                                "check_ids": [
                                    int(value)
                                    for value in check_ids
                                ],
                            }
                except Exception as exc:
                    st.error(f"处理失败：{exc}")

        left_result = (
            st.session_state.get("unified_result") or {}
        )
        if left_result.get("phase") == "tree":
            left_knowledge_id = int(
                left_result.get("knowledge_id")
                or left_result.get("reference_id")
                or left_result.get("note_id")
            )
            left_material = db.get_material(left_knowledge_id)
            left_count = len(
                [
                    item
                    for item in db.list_knowledge()
                    if int(item.get("material_id") or 0)
                    == left_knowledge_id
                ]
            )
            with st.container(border=True):
                st.markdown("### 生成结果")
                mode = left_result.get("mode")
                if mode == "both":
                    st.success(
                        "两份资料已完成校验与复核，"
                        "知识树以参考资料为准生成。"
                    )
                    validation_stats = (
                        left_result.get("validation") or {}
                    )
                    if validation_stats:
                        st.caption(
                            f"校验摘要：参与 "
                            f"{validation_stats.get('aligned_count', 0)} 条 · "
                            f"一致 "
                            f"{validation_stats.get('consistent_count', 0)} 条 · "
                            f"疑似错误 "
                            f"{validation_stats.get('suspicious_count', 0)} 条 · "
                            f"已复核 "
                            f"{max(validation_stats.get('suspicious_count', 0), 0)}"
                            f" 条"
                        )
                        if int(
                            validation_stats.get(
                                "suspicious_count", 0
                            )
                        ) == 0:
                            st.info(
                                "系统已执行语义校验，"
                                "本次没有发现需要人工复核的疑似错误。"
                            )
                elif mode == "note_only":
                    st.success(
                        "本次只提供了个人笔记，"
                        "已直接生成笔记知识树。"
                    )
                else:
                    st.success(
                        "本次只提供了参考资料，"
                        "已直接生成知识树。"
                    )
                if left_material:
                    with st.form(
                        f"rename_tree_form_{left_knowledge_id}"
                    ):
                        renamed_title = st.text_input(
                            "知识树名称（进入笔记本后显示）",
                            value=str(
                                left_material.get("title")
                                or "课程知识树"
                            ),
                            key=(
                                f"rename_tree_input_"
                                f"{left_knowledge_id}"
                            ),
                        )
                        save_name = st.form_submit_button(
                            "保存名称并收入笔记本",
                            type="primary",
                            use_container_width=True,
                        )
                    if save_name:
                        try:
                            db.rename_material(
                                left_knowledge_id,
                                renamed_title,
                            )
                            st.success("知识树名称已保存。")
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
                    st.caption(
                        f"来源：《{left_material.get('title') or '课程资料'}》 · "
                        f"{left_count} 个知识要点"
                    )

    with right:
        with st.container(border=True):
            result = st.session_state.get(
                "validation_result"
            ) or {}
            if not result:
                st.markdown("### 校验结果与知识树")
                st.info(
                    "等待开始：同时提供参考资料和个人笔记后，"
                    "这里会显示疑似错误、原文依据和树状知识清单。"
                )
                return

            reference_id = int(result["reference_id"])
            check_id_set = set(result.get("check_ids") or [])
            checks = [
                item
                for item in db.list_checks()
                if int(item["id"]) in check_id_set
            ]
            suspicious = [
                item
                for item in checks
                if int(item.get("label") or 0) == 1
            ]
            consistent = [
                item
                for item in checks
                if int(item.get("label") or 0) == 0
            ]
            items = [
                item
                for item in db.list_knowledge()
                if int(item.get("material_id") or 0)
                == reference_id
            ]
            items.reverse()

            st.markdown("### 校验结果与知识树")
            average = (
                sum(
                    float(item.get("confidence") or 0.0)
                    for item in checks
                )
                / len(checks)
                if checks
                else 0.0
            )
            if suspicious:
                st.error(
                    f"发现 {len(suspicious)} 条疑似语义不一致，"
                    f"请人工复核；其余 {len(consistent)} 条判为基本一致。"
                )
            else:
                st.success(
                    "未发现高置信度语义冲突。"
                    "如 OCR 置信度较低，仍建议先核对识别文字。"
                )
            st.caption(
                "主模型：通用配对模型＋结构规则＋摘录放行；"
                "词向量对齐仅用于差异定位。"
                f"本次平均置信度：{average:.1%}"
            )

            if suspicious:
                st.markdown("#### 疑似错误与修改依据")
                for item in suspicious[:10]:
                    st.markdown(
                        semantic_diff_panel_html(item),
                        unsafe_allow_html=True,
                    )
            if consistent:
                with st.expander(
                    f"查看 {len(consistent)} 条基本一致内容",
                    expanded=False,
                ):
                    for item in consistent[:20]:
                        st.markdown(
                            f"**教材：** {esc(item.get('textbook'))}  \n"
                            f"**笔记：** {esc(item.get('note'))}"
                        )
                        st.caption(
                            f"置信度："
                            f"{float(item.get('confidence') or 0.0):.1%}"
                        )
                        st.divider()

            render_inline_review(
                suspicious,
                key_prefix="inline_review",
            )

            st.markdown("#### 树状知识清单")
            st.caption(
                "知识树来自上传的参考资料；笔记只用于语义校验，"
                "不会直接覆盖标准知识清单。"
            )
            st.markdown(
                knowledge_tree_html(items),
                unsafe_allow_html=True,
            )


def render_notebook_legacy() -> None:
    """Teammate-style notebook: auto-collected knowledge + keyword lookup."""
    page_header(
        "笔记本",
        "上传或整理后的知识清单会自动收入这里，可按关键字定位术语、解释和原文依据",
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
        placeholder="例如：概率、随机事件、频率、FN(A)",
        key="notebook_keyword",
    ).strip()

    all_items = (
        db.list_knowledge(subject_id=int(current_subject_id))
        if scope == "当前科目"
        else db.list_knowledge()
    )
    all_items = sorted(
        all_items,
        key=lambda item: str(item.get("created_at") or ""),
        reverse=True,
    )
    lowered = keyword.lower()

    def matches(item: dict) -> bool:
        if not lowered:
            return True
        return any(
            lowered in str(item.get(field) or "").lower()
            for field in (
                "term",
                "explanation",
                "key_sentence",
                "example",
                "collocations",
            )
        )

    matched = [item for item in all_items if matches(item)]
    scope_label = (
        current_subject_label()
        if scope == "当前科目"
        else "全部科目"
    )
    summary = f"{scope_label}共 {len(all_items)} 条笔记"
    if keyword:
        summary += f"；关键字“{keyword}”命中 {len(matched)} 条"
    st.caption(summary)
    if not matched:
        st.info(
            "没有找到符合条件的笔记。可以更换关键字，"
            "或切换搜索范围；资料生成知识树后会自动收入笔记本。"
        )
        return

    names = subject_name_lookup()
    groups: dict[int, list[dict]] = {}
    for item in matched:
        groups.setdefault(
            int(item.get("material_id") or 0), []
        ).append(item)
    ordered_material_ids = sorted(
        groups,
        key=lambda material_id: str(
            groups[material_id][0].get("created_at") or ""
        ),
        reverse=True,
    )

    shown = 0
    for material_id in ordered_material_ids:
        entries = groups[material_id]
        material = db.get_material(material_id) if material_id else None
        if material:
            title = str(material.get("title") or "未命名资料")
            subject_label = names.get(
                int(material.get("subject_id") or 0),
                "未分类",
            )
            kind_label = KIND_LABELS.get(
                str(material.get("kind") or ""),
                str(material.get("kind") or "资料"),
            )
            meta_line = (
                f"{subject_label} · {kind_label} · "
                f"收入于 {material.get('created_at') or ''}"
            )
        else:
            title = str(
                entries[0].get("source_title") or "未关联资料"
            )
            meta_line = "未关联到资料中心记录"
        st.markdown(f"### 📒《{title}》")
        st.caption(f"{meta_line} · 命中 {len(entries)} 条")
        for item in entries[:80]:
            term = str(item.get("term") or "未命名知识点")
            with st.expander(term, expanded=False):
                st.markdown(
                    f"{status_tag(str(item.get('status') or '待确认'))}"
                    f'<span class="tag">'
                    f'{esc(item.get("category") or "知识点")}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"**解释：** {item.get('explanation') or '—'}"
                )
                if item.get("collocations"):
                    st.markdown(
                        f"**搭配／规则：** {item['collocations']}"
                    )
                if item.get("example"):
                    st.markdown(
                        f"**例句：** {item['example']}"
                    )
                st.markdown(
                    f"**原文依据：** "
                    f"{item.get('key_sentence') or '—'}"
                )
                st.caption(
                    f"收入时间：{item.get('created_at') or '—'} · "
                    f"笔记 #{item['id']}"
                )
                buttons = st.columns(3)
                if buttons[0].button(
                    "确认可用",
                    key=f"notebook_confirm_{item['id']}",
                    use_container_width=True,
                ):
                    db.update_knowledge(
                        int(item["id"]),
                        status="已确认",
                        needs_review=False,
                    )
                    st.rerun()
                if buttons[1].button(
                    "标记不完整",
                    key=f"notebook_incomplete_{item['id']}",
                    use_container_width=True,
                ):
                    db.update_knowledge(
                        int(item["id"]),
                        status="信息不完整",
                    )
                    st.rerun()
                if buttons[2].button(
                    "移出笔记本",
                    key=f"notebook_delete_{item['id']}",
                    use_container_width=True,
                ):
                    db.delete_knowledge(int(item["id"]))
                    st.rerun()
                shown += 1
    st.caption(f"本页共显示 {shown} 条笔记。")


@st.dialog("知识树详情", width="large")
def show_notebook_tree_dialog(material_id: int) -> None:
    material = db.get_material(int(material_id))
    items = [
        item
        for item in db.list_knowledge()
        if int(item.get("material_id") or 0) == int(material_id)
    ]
    items.reverse()
    title = (
        str(material.get("title") or "未命名资料")
        if material
        else "知识树"
    )
    st.markdown(f"## 《{esc(title)}》")
    st.caption(f"共 {len(items)} 个知识要点")
    st.markdown(
        knowledge_tree_html(items),
        unsafe_allow_html=True,
    )


@st.dialog("下载知识树卡片", width="large")
def show_notebook_card_download_dialog(
    material_id: int,
) -> None:
    material = db.get_material(int(material_id))
    if not material:
        st.error("知识树不存在或已删除。")
        return
    items = [
        item
        for item in db.list_knowledge()
        if int(item.get("material_id") or 0)
        == int(material_id)
    ]
    items.reverse()
    title = str(material.get("title") or "未命名资料")
    names = subject_name_lookup()
    subject_label = names.get(
        int(material.get("subject_id") or 0),
        "未分类",
    )
    kind_label = KIND_LABELS.get(
        str(material.get("kind") or ""),
        str(material.get("kind") or "资料"),
    )
    with st.spinner("正在生成知识树卡片……"):
        download_data = notebook_card_png(
            int(material_id),
            title,
            subject_label,
            kind_label,
            str(material.get("created_at") or "—"),
            items,
        )
    st.image(
        download_data,
        caption=f"《{title}》知识树卡片预览",
        use_container_width=True,
    )
    st.download_button(
        "保存 PNG 卡片",
        data=download_data,
        file_name=safe_card_filename(title),
        mime="image/png",
        use_container_width=True,
        key=f"notebook_download_card_{material_id}",
    )


@st.dialog("删除知识树", width="small")
def confirm_delete_notebook_tree(material_id: int) -> None:
    material = db.get_material(int(material_id))
    if not material:
        st.error("知识树不存在或已删除。")
        return
    title = str(material.get("title") or "未命名资料")
    items = [
        item
        for item in db.list_knowledge()
        if int(item.get("material_id") or 0)
        == int(material_id)
    ]
    st.markdown(f"确定删除知识树 **《{esc(title)}》** 吗？")
    st.warning(
        f"将删除 {len(items)} 个知识点，以及从这棵树生成的练习题、"
        "作答记录、错题和阶段报告。原始资料仍保留在资料中心，"
        "之后可以重新生成知识树。"
    )
    actions = st.columns(2)
    if actions[0].button(
        "取消",
        use_container_width=True,
        key=f"notebook_delete_cancel_{material_id}",
    ):
        st.rerun()
    if actions[1].button(
        "确认删除",
        type="primary",
        use_container_width=True,
        key=f"notebook_delete_confirm_{material_id}",
    ):
        db.delete_knowledge_for_material(int(material_id))
        notebook_card_png.clear()
        st.session_state.pop(
            f"practice_generated_ids_{material_id}",
            None,
        )
        st.rerun()


@st.dialog("删除资料", width="small")
def confirm_delete_material(material_id: int) -> None:
    material = db.get_material(int(material_id))
    if not material:
        st.error("资料不存在或已删除。")
        return
    title = str(material.get("title") or "未命名资料")
    st.markdown(f"确定删除资料 **《{esc(title)}》** 吗？")
    st.error(
        "将同时删除这份资料、生成的知识树、练习题、作答记录、"
        "错题和学习报告。此操作无法恢复。"
    )
    actions = st.columns(2)
    if actions[0].button(
        "取消",
        use_container_width=True,
        key=f"materials_delete_cancel_{material_id}",
    ):
        st.rerun()
    if actions[1].button(
        "确认删除",
        type="primary",
        use_container_width=True,
        key=f"materials_delete_confirm_{material_id}",
    ):
        db.delete_material(int(material_id))
        notebook_card_png.clear()
        st.session_state.pop(
            f"practice_generated_ids_{material_id}",
            None,
        )
        st.rerun()


def render_notebook_page() -> None:
    """Notebook history: one card per generated knowledge tree."""
    page_header(
        "笔记本",
        "自动保存每次生成的知识树，下次打开时可以按科目和关键词找回，点击卡片查看完整内容",
    )
    scope_col, search_col = st.columns([0.9, 2.4])
    scope = scope_col.radio(
        "搜索范围",
        ["当前科目", "全部资料中心"],
        horizontal=True,
        key="notebook_scope",
    )
    keyword = search_col.text_input(
        "搜索标题、知识点或原文依据",
        placeholder="例如：Hadoop、概率、随机事件、HDFS",
        key="notebook_keyword",
    ).strip().lower()

    names = subject_name_lookup()
    materials = db.list_materials()
    knowledge = db.list_knowledge()
    items_by_material: dict[int, list[dict]] = {}
    for item in knowledge:
        material_id = int(item.get("material_id") or 0)
        if material_id:
            items_by_material.setdefault(
                material_id, []
            ).append(item)

    cards: list[dict] = []
    for material in materials:
        material_id = int(material["id"])
        items = items_by_material.get(material_id) or []
        if not items:
            continue
        if (
            scope == "当前科目"
            and int(material.get("subject_id") or 0)
            != int(current_subject_id)
        ):
            continue
        if keyword:
            haystack = " ".join(
                [
                    str(material.get("title") or ""),
                    str(material.get("content") or ""),
                ]
                + [
                    " ".join(
                        str(item.get(field) or "")
                        for field in (
                            "term",
                            "explanation",
                            "key_sentence",
                            "example",
                            "collocations",
                            "category",
                        )
                    )
                    for item in items
                ]
            ).lower()
            if keyword not in haystack:
                continue
        latest_time = max(
            [
                str(material.get("created_at") or ""),
                str(
                    max(
                        (
                            str(item.get("created_at") or "")
                            for item in items
                        ),
                        default="",
                    )
                ),
            ]
        )
        cards.append(
            {
                "material": material,
                "items": items,
                "latest_time": latest_time,
            }
        )
    cards.sort(
        key=lambda entry: entry["latest_time"],
        reverse=True,
    )
    scope_label = (
        current_subject_label()
        if scope == "当前科目"
        else "全部资料中心"
    )
    summary = f"{scope_label}已保存 {len(cards)} 份知识树"
    if keyword:
        summary += f"；关键词“{keyword}”命中 {len(cards)} 份"
    st.caption(summary)
    if not cards:
        st.info(
            "还没有可查看的知识树。上传资料并生成一次后，"
            "知识树会自动保存在这里。"
        )
        return

    for start in range(0, len(cards), 2):
        columns = st.columns(2, gap="large")
        for column, card in zip(columns, cards[start : start + 2]):
            material = card["material"]
            items = card["items"]
            title = str(material.get("title") or "未命名资料")
            subject_label = names.get(
                int(material.get("subject_id") or 0),
                "未分类",
            )
            kind_label = KIND_LABELS.get(
                str(material.get("kind") or ""),
                str(material.get("kind") or "资料"),
            )
            term_preview = "、".join(
                str(item.get("term") or "")
                for item in items[:6]
                if str(item.get("term") or "").strip()
            )
            category_preview = next(
                (
                    str(item.get("category") or "").split(">")[0].strip()
                    for item in items
                    if str(item.get("category") or "").strip()
                ),
                "",
            )
            with column:
                with st.container(border=True):
                    st.markdown(
                        '<div class="notebook-card-head">'
                        '<span class="notebook-card-icon">📒</span>'
                        f'<div class="notebook-card-title">《{esc(title)}》</div>'
                        "</div>"
                        '<div class="notebook-card-meta">'
                        f"{esc(subject_label)} · {esc(kind_label)} · "
                        f"保存于 {esc(str(material.get('created_at') or '—'))} · "
                        f"{len(items)} 个知识要点"
                        "</div>"
                        '<div class="notebook-card-summary">'
                        f"<b>主要内容：</b>"
                        f"{esc(term_preview or '点击查看完整知识树')}"
                        "</div>"
                        '<div class="notebook-card-tags">'
                        f'<span class="tag">{len(items)} 个节点</span>'
                        + (
                            f'<span class="tag">{esc(category_preview)}</span>'
                            if category_preview
                            else ""
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                    actions = st.columns(3)
                    if actions[0].button(
                        "查看完整知识树",
                        key=f"notebook_open_tree_{material['id']}",
                        use_container_width=True,
                    ):
                        show_notebook_tree_dialog(
                            int(material["id"])
                        )
                    if actions[1].button(
                        "下载知识树卡片",
                        use_container_width=True,
                        key=f"notebook_download_dialog_{material['id']}",
                    ):
                        show_notebook_card_download_dialog(
                            int(material["id"])
                        )
                    if actions[2].button(
                        "删除知识树",
                        use_container_width=True,
                        key=f"notebook_delete_tree_{material['id']}",
                    ):
                        confirm_delete_notebook_tree(
                            int(material["id"])
                        )


@st.dialog("资料详情", width="large")
def show_material_dialog(
    material_id: int,
    names: dict[int, str],
) -> None:
    material = db.get_material(int(material_id))
    if not material:
        st.error("资料不存在或已删除。")
        return
    try:
        meta = json.loads(material.get("ocr_meta") or "[]")
    except json.JSONDecodeError:
        meta = []
    clean_content = structured_display_text(
        meta,
        str(material.get("content") or ""),
    )
    title = str(material.get("title") or "未命名资料")
    subject_label = names.get(
        int(material.get("subject_id") or 0),
        "未分类",
    )
    kind_label = KIND_LABELS.get(
        str(material.get("kind") or ""),
        str(material.get("kind") or "资料"),
    )
    flat_meta = flatten_meta(meta)
    low_conf = [
        item
        for item in flat_meta
        if item.get("confidence") is not None
        and float(item.get("confidence") or 0.0) < 0.78
    ]
    st.markdown(f"## 《{esc(title)}》")
    st.caption(
        f"{subject_label} · {kind_label} · "
        f"{material.get('source_type') or '未知来源'} · "
        f"{len(str(material.get('content') or ''))} 字 · "
        f"资料 #{material_id}"
    )
    if low_conf:
        st.warning(
            f"发现 {len(low_conf)} 个低置信度识别文本块，"
            "建议核对原文后再重新生成知识树。"
        )
    st.text_area(
        "资料原文",
        clean_content,
        height=420,
        disabled=True,
        key=f"material_dialog_content_{material_id}",
    )
    if st.button(
        "重新生成知识树",
        key=f"material_dialog_reextract_{material_id}",
        use_container_width=True,
    ):
        with st.spinner("正在重新生成知识树……"):
            count = ensure_knowledge(
                material_id,
                force=True,
            )
        st.success(f"已更新 {count} 个知识要点。")


def render_materials_center_page() -> None:
    page_header(
        "资料中心",
        "统一管理已上传的教材、PPT、图片和笔记，可查看原文、重新生成知识树或删除资料",
    )
    tab_library, tab_upload, tab_paste = st.tabs(
        ["资料库", "上传文件", "粘贴文字"]
    )

    with tab_upload:
        st.info(
            f"新资料将保存到当前科目：{current_subject_label()}"
        )
        uploaded = st.file_uploader(
            "选择一个或多个文件",
            type=[
                "txt",
                "md",
                "docx",
                "doc",
                "pptx",
                "ppt",
                "pdf",
                "png",
                "jpg",
                "jpeg",
                "webp",
                "bmp",
            ],
            accept_multiple_files=True,
            key="materials_center_upload",
        )
        cols = st.columns(2)
        default_kind = cols[0].selectbox(
            "资料类型",
            ["教材", "笔记", "补充资料"],
            format_func=lambda value: KIND_LABELS[value],
            key="materials_center_kind",
        )
        auto_extract = cols[1].checkbox(
            "上传后自动生成知识清单",
            value=True,
            key="materials_center_auto_extract",
        )
        if uploaded and st.button(
            "开始导入",
            type="primary",
            key="materials_center_import_button",
        ):
            imported = 0
            for file_obj in uploaded:
                try:
                    data = file_obj.getvalue()
                    with st.spinner(
                        f"正在识别 {file_obj.name}……"
                    ):
                        text, source_type, meta = extract_file_text(
                            file_obj.name,
                            data,
                        )
                    if not str(text or "").strip():
                        st.warning(
                            f"{file_obj.name} 没有识别到文字。"
                        )
                        continue
                    digest = hashlib.md5(data).hexdigest()[:12]
                    stored_name = (
                        f"{digest}_{Path(file_obj.name).name}"
                    )
                    saved_path = UPLOADS_DIR / stored_name
                    saved_path.write_bytes(data)
                    material_id = db.add_material(
                        title=Path(file_obj.name).stem,
                        kind=default_kind,
                        content=str(text).strip(),
                        source_type=source_type,
                        source_path=str(saved_path),
                        ocr_meta=meta,
                        subject_id=int(current_subject_id),
                    )
                    if auto_extract:
                        ensure_knowledge(
                            int(material_id),
                            force=True,
                        )
                    imported += 1
                    st.success(
                        f"{file_obj.name} 导入成功，"
                        f"识别方式：{source_type}"
                    )
                except Exception as exc:
                    st.error(
                        f"{file_obj.name} 导入失败：{exc}"
                    )
            if imported:
                st.caption(
                    f"本次成功导入 {imported} 份资料。"
                )

    with tab_paste:
        with st.form("materials_center_paste_form"):
            title = st.text_input(
                "资料标题",
                placeholder="例如：概率论第一章课堂笔记",
            )
            kind = st.selectbox(
                "资料类型",
                ["教材", "笔记", "补充资料"],
                format_func=lambda value: KIND_LABELS[value],
            )
            content = st.text_area(
                "粘贴文字",
                height=320,
                placeholder="粘贴教材、PPT或笔记文字……",
            )
            submitted = st.form_submit_button(
                "保存并生成知识清单",
                type="primary",
            )
        if submitted:
            if not title.strip() or not content.strip():
                st.error("请填写资料标题和内容。")
            else:
                material_id = db.add_material(
                    title=title.strip(),
                    kind=kind,
                    content=content.strip(),
                    source_type="粘贴文字",
                    subject_id=int(current_subject_id),
                )
                count = ensure_knowledge(
                    int(material_id),
                    force=True,
                )
                st.success(
                    f"资料已保存，并生成 {count} 个知识要点。"
                )

    with tab_library:
        materials = db.list_materials()
        if not materials:
            st.info("资料库为空。")
            return
        names = subject_name_lookup()
        metrics = st.columns(4)
        metrics[0].metric("资料总数", len(materials))
        metrics[1].metric(
            "科目数量",
            len({int(item["subject_id"]) for item in materials}),
        )
        metrics[2].metric(
            "当前科目",
            sum(
                1
                for item in materials
                if int(item["subject_id"])
                == int(current_subject_id)
            ),
        )
        metrics[3].metric(
            "图片资料",
            sum(
                1
                for item in materials
                if "图片文字识别"
                in str(item.get("source_type") or "")
            ),
        )

        filters = st.columns([1.2, 1.2, 2.2])
        subject_filter = filters[0].selectbox(
            "按科目筛选",
            [0] + list(names),
            format_func=lambda value: (
                "全部科目"
                if value == 0
                else names[int(value)]
            ),
            key="materials_filter_subject",
        )
        type_filter = filters[1].selectbox(
            "按类型筛选",
            ["全部类型", "教材", "笔记", "补充资料"],
            key="materials_filter_type",
        )
        search_text = filters[2].text_input(
            "搜索标题或内容",
            placeholder="输入关键词",
            key="materials_filter_search",
        ).strip().lower()
        filtered = list(materials)
        if subject_filter:
            filtered = [
                item
                for item in filtered
                if int(item["subject_id"])
                == int(subject_filter)
            ]
        if type_filter != "全部类型":
            filtered = [
                item
                for item in filtered
                if item.get("kind") == type_filter
            ]
        if search_text:
            filtered = [
                item
                for item in filtered
                if search_text
                in (
                    str(item.get("title") or "")
                    + " "
                    + str(item.get("content") or "")
                ).lower()
            ]
        if not filtered:
            st.info("当前筛选条件下没有资料。")
            return

        st.caption(f"当前筛选结果共 {len(filtered)} 份资料")
        for start in range(0, len(filtered), 2):
            card_columns = st.columns(2, gap="large")
            for column, material in zip(
                card_columns,
                filtered[start : start + 2],
            ):
                material_id = int(material["id"])
                title = str(
                    material.get("title") or "未命名资料"
                )
                subject_label = names.get(
                    int(material.get("subject_id") or 0),
                    "未分类",
                )
                kind_label = KIND_LABELS.get(
                    str(material.get("kind") or ""),
                    str(material.get("kind") or "资料"),
                )
                source_label = str(
                    material.get("source_type") or "未知来源"
                )
                raw_content = str(
                    material.get("content") or ""
                )
                try:
                    material_meta = json.loads(
                        material.get("ocr_meta") or "[]"
                    )
                except json.JSONDecodeError:
                    material_meta = []
                cleaned_content = structured_display_text(
                    material_meta,
                    raw_content,
                )
                summary_lines = [
                    line.strip()
                    for line in cleaned_content.splitlines()
                    if line.strip()
                ][:2]
                summary = "；".join(summary_lines)
                if len(summary) > 120:
                    summary = summary[:118].rstrip() + "…"
                flat_meta = flatten_meta(material_meta)
                low_conf = [
                    item
                    for item in flat_meta
                    if item.get("confidence") is not None
                    and float(item.get("confidence") or 0.0) < 0.78
                ]
                with column:
                    with st.container(border=True):
                        st.markdown(
                            '<div class="notebook-card-head">'
                            '<span class="notebook-card-icon">📄</span>'
                            f'<div class="notebook-card-title">'
                            f"《{esc(title)}》</div></div>"
                            '<div class="notebook-card-meta">'
                            f"{esc(subject_label)} · {esc(kind_label)} · "
                            f"{esc(source_label)} · "
                            f"{len(raw_content)} 字 · "
                            f"资料 #{material_id}"
                            "</div>"
                            '<div class="notebook-card-summary">'
                            f"<b>内容摘要：</b>"
                            f"{esc(summary or '点击查看完整资料')}"
                            "</div>"
                            '<div class="notebook-card-tags">'
                            f'<span class="tag">{len(material_meta)} 个结构块</span>'
                            + (
                                f'<span class="tag tag-amber">'
                                f"{len(low_conf)} 处低置信度</span>"
                                if low_conf
                                else '<span class="tag tag-green">识别完整</span>'
                            )
                            + "</div>",
                            unsafe_allow_html=True,
                        )
                        material_actions = st.columns(2)
                        if material_actions[0].button(
                            "查看资料详情",
                            key=f"materials_open_{material_id}",
                            use_container_width=True,
                        ):
                            show_material_dialog(
                                material_id,
                                names,
                            )
                        if material_actions[1].button(
                            "删除资料",
                            key=f"materials_delete_{material_id}",
                            use_container_width=True,
                        ):
                            confirm_delete_material(material_id)


def render_review_page() -> None:
    page_header(
        "人工复核",
        "集中确认疑似错误、简写遗漏和图片识别问题，复核结果只记录判断，不自动覆盖原文",
    )
    filter_value = st.selectbox(
        "筛选",
        [
            "待确认",
            "全部",
            "已确认不一致",
            "确认一致",
            "可能简写或遗漏",
            "图片识别错误",
            "暂时忽略",
        ],
        key="review_page_filter",
    )
    checks = db.list_checks(
        None if filter_value == "全部" else filter_value,
        subject_id=int(current_subject_id),
    )
    st.caption(f"当前筛选条件下共 {len(checks)} 条")
    if not checks:
        st.info("目前没有需要复核的记录。")
        return
    render_inline_review(
        checks,
        key_prefix="review_page",
    )


def render_generation_result_card(result: dict) -> None:
    """Show generation status and notebook rename below the upload panel."""
    if not result or result.get("phase") != "tree":
        return
    knowledge_id = int(
        result.get("knowledge_id")
        or result.get("reference_id")
        or result.get("note_id")
    )
    material = db.get_material(knowledge_id)
    item_count = len(
        [
            item
            for item in db.list_knowledge()
            if int(item.get("material_id") or 0)
            == knowledge_id
        ]
    )
    with st.container(border=True):
        st.markdown("### 生成结果")
        mode = result.get("mode")
        if mode == "both":
            st.success(
                "两份资料已完成校验与复核，"
                "知识树以参考资料为准生成。"
            )
            validation_stats = result.get("validation") or {}
            if validation_stats:
                st.caption(
                    f"校验摘要：参与 "
                    f"{validation_stats.get('aligned_count', 0)} 条 · "
                    f"一致 "
                    f"{validation_stats.get('consistent_count', 0)} 条 · "
                    f"疑似错误 "
                    f"{validation_stats.get('suspicious_count', 0)} 条 · "
                    f"已复核 "
                    f"{validation_stats.get('suspicious_count', 0)} 条"
                )
                if int(validation_stats.get("suspicious_count", 0)) == 0:
                    st.info(
                        "系统已执行语义校验，"
                        "本次没有发现需要人工复核的疑似错误。"
                    )
        elif mode == "note_only":
            st.success(
                "本次只提供了个人笔记，"
                "已直接生成笔记知识树。"
            )
        else:
            st.success(
                "本次只提供了参考资料，"
                "已直接生成知识树。"
            )
        if material:
            with st.form(
                f"rename_tree_form_{knowledge_id}"
            ):
                renamed_title = st.text_input(
                    "知识树名称（进入笔记本后显示）",
                    value=str(
                        material.get("title") or "课程知识树"
                    ),
                    key=f"rename_tree_input_{knowledge_id}",
                )
                save_name = st.form_submit_button(
                    "保存名称并收入笔记本",
                    type="primary",
                    use_container_width=True,
                )
            if save_name:
                try:
                    db.rename_material(
                        knowledge_id,
                        renamed_title,
                    )
                    st.success("知识树名称已保存。")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
            st.caption(
                f"来源：《{material.get('title') or '课程资料'}》 · "
                f"{item_count} 个知识要点"
            )


def estimate_left_panel_height(
    reference_file,
    note_file,
    pasted_reference: str,
    pasted_note: str,
    *,
    has_result_card: bool,
) -> int:
    """Estimate available height before the full-width continuation section."""
    # The base form already contains two uploaders, the saved-material
    # selector, two paste boxes and the action row.
    height = 900
    if reference_file:
        height += 230
    if note_file:
        height += 230
    if str(pasted_reference or "").strip():
        height += 50
    if str(pasted_note or "").strip():
        height += 50
    if has_result_card:
        height += 220
    return max(900, min(height, 1950))


def estimated_result_height(item: dict, kind: str) -> int:
    if kind == "review":
        # The right column shows compact, collapsed review rows. The rich
        # comparison card is rendered only after the user expands a row.
        return 110
    explanation = str(
        item.get("explanation") or item.get("key_sentence") or ""
    )
    return min(290, 105 + int(len(explanation) * 0.55))


def dynamic_right_split(
    items: list[dict],
    budget: int,
    *,
    kind: str,
) -> tuple[list[dict], list[dict]]:
    right: list[dict] = []
    used = 0
    for index, item in enumerate(items):
        height = estimated_result_height(item, kind)
        if used + height > budget:
            return right, items[index:]
        right.append(item)
        used += height
    return right, []


def render_semantic_review_groups(
    items: list[dict],
) -> None:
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
        for item in items
        if any(
            marker in str(item.get("diff_type") or "")
            for marker in high_risk_markers
        )
    ]
    wording_diff = [
        item for item in items if item not in high_risk
    ]
    for severity_label, group in (
        ("高风险（会改变含义）", high_risk),
        ("表述差异（用词或句式不同）", wording_diff),
    ):
        if not group:
            continue
        st.markdown(f"**{severity_label} · {len(group)} 条**")
        for item in group:
            st.markdown(
                semantic_diff_panel_html(item),
                unsafe_allow_html=True,
            )


def render_unified_workspace() -> None:
    """One page: one upload → tree; two uploads → validate → review → tree."""
    page_header(
        "资料校验与知识树",
        "只上传一份时直接生成知识树；同时上传笔记与参考资料时，先校验、再人工复核，复核完成后生成知识树",
    )
    upload_types = [
        "png",
        "jpg",
        "jpeg",
        "webp",
        "bmp",
        "pdf",
        "docx",
        "doc",
        "pptx",
        "ppt",
        "txt",
        "md",
    ]
    left, right = st.columns([0.9, 1.1], gap="large")

    with left:
        st.markdown(
            '<span class="workspace-left-marker"></span>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            st.markdown("### 上传笔记与参考资料")
            st.caption(
                "两个都上传：自动进入校验→人工复核→知识树。"
                "只上传其中一个：直接生成知识树。"
            )
            reference_file = st.file_uploader(
                "📘 参考资料（教材、题目、PPT、讲义）",
                type=upload_types,
                accept_multiple_files=True,
                key="unified_reference_upload",
            )
            note_file = st.file_uploader(
                "📝 个人笔记",
                type=upload_types,
                accept_multiple_files=True,
                key="unified_note_upload",
            )

            reference_text = reference_title = reference_source = ""
            reference_meta: list[dict] = []
            note_text = note_title = note_source = ""
            note_meta: list[dict] = []
            if reference_file is not None:
                (
                    reference_text,
                    reference_title,
                    reference_source,
                    reference_meta,
                ) = read_uploaded_text(
                    reference_file,
                    cache_prefix="unified_reference",
                    fallback_title="参考资料",
                    edit_key_prefix="unified_reference",
                )
            if note_file is not None:
                (
                    note_text,
                    note_title,
                    note_source,
                    note_meta,
                ) = read_uploaded_text(
                    note_file,
                    cache_prefix="unified_note",
                    fallback_title="个人笔记",
                    edit_key_prefix="unified_note",
                )

            materials = db.list_materials()
            names = subject_name_lookup()
            with st.expander(
                "或从已保存资料中选择",
                expanded=False,
            ):
                reference_library_id = st.selectbox(
                    "已有参考资料",
                    [0] + [int(item["id"]) for item in materials],
                    format_func=lambda value: (
                        "不选择已有参考资料"
                        if value == 0
                        else material_display_label(
                            next(
                                item
                                for item in materials
                                if int(item["id"]) == int(value)
                            ),
                            names,
                        )
                    ),
                    key="unified_library_reference",
                )
                note_library_id = st.selectbox(
                    "已有个人笔记",
                    [0] + [int(item["id"]) for item in materials],
                    format_func=lambda value: (
                        "不选择已有个人笔记"
                        if value == 0
                        else material_display_label(
                            next(
                                item
                                for item in materials
                                if int(item["id"]) == int(value)
                            ),
                            names,
                        )
                    ),
                    key="unified_library_note",
                )
                if (
                    reference_library_id
                    and reference_library_id == note_library_id
                ):
                    st.warning("参考资料与个人笔记不能选择同一份资料。")

            pasted_reference = st.text_area(
                "或粘贴参考资料",
                height=110,
                key="unified_pasted_reference",
                placeholder="教材、PPT、题目等标准内容……",
            )
            pasted_note = st.text_area(
                "或粘贴个人笔记",
                height=110,
                key="unified_pasted_note",
                placeholder="课堂笔记、复习提纲……",
            )
            action_cols = st.columns([1.5, 1])
            start = action_cols[0].button(
                "开始处理",
                type="primary",
                use_container_width=True,
                key="unified_start",
            )
            if action_cols[1].button(
                "清空结果",
                use_container_width=True,
                key="unified_clear",
            ):
                st.session_state.pop("unified_result", None)
                st.rerun()

            if start:
                try:
                    final_reference = reference_text
                    final_note = note_text
                    if pasted_reference.strip():
                        final_reference = (
                            f"{final_reference}\n\n{pasted_reference.strip()}"
                            if final_reference
                            else pasted_reference.strip()
                        )
                    if pasted_note.strip():
                        final_note = (
                            f"{final_note}\n\n{pasted_note.strip()}"
                            if final_note
                            else pasted_note.strip()
                        )
                    reference_existing_id = None
                    note_existing_id = None
                    if not final_reference and reference_library_id:
                        existing = db.get_material(
                            int(reference_library_id)
                        )
                        if existing:
                            final_reference = str(
                                existing.get("content") or ""
                            ).strip()
                            reference_title = str(
                                existing.get("title") or "参考资料"
                            )
                            reference_source = str(
                                existing.get("source_type")
                                or "已有资料"
                            )
                            reference_meta = json.loads(
                                existing.get("ocr_meta") or "[]"
                            )
                            reference_existing_id = int(existing["id"])
                    if not final_note and note_library_id:
                        existing = db.get_material(int(note_library_id))
                        if existing:
                            final_note = str(
                                existing.get("content") or ""
                            ).strip()
                            note_title = str(
                                existing.get("title") or "个人笔记"
                            )
                            note_source = str(
                                existing.get("source_type")
                                or "已有资料"
                            )
                            note_meta = json.loads(
                                existing.get("ocr_meta") or "[]"
                            )
                            note_existing_id = int(existing["id"])
                    if not final_reference and not final_note:
                        st.error("请至少上传笔记或参考资料中的一份。")
                    else:
                        reference_id = reference_existing_id
                        note_id = note_existing_id
                        if final_reference and reference_id is None:
                            reference_id = db.add_material(
                                title=reference_title or "参考资料",
                                kind="教材",
                                content=final_reference,
                                source_type=reference_source
                                or "粘贴文字",
                                ocr_meta=reference_meta,
                                subject_id=int(current_subject_id),
                            )
                        if final_note and note_id is None:
                            note_id = db.add_material(
                                title=note_title or "个人笔记",
                                kind="笔记",
                                content=final_note,
                                source_type=note_source or "粘贴文字",
                                ocr_meta=note_meta,
                                subject_id=int(current_subject_id),
                            )

                        if reference_id and note_id:
                            with st.spinner(
                                "两份资料都已提供，正在做语义校验……"
                            ):
                                check_ids = batch_check_materials(
                                    int(reference_id),
                                    int(note_id),
                                    service=get_semantic_service(),
                                )
                                checks = [
                                    item
                                    for item in db.list_checks()
                                    if int(item["id"]) in set(check_ids)
                                ]
                                suspicious_checks = [
                                    item
                                    for item in checks
                                    if int(item.get("label") or 0) == 1
                                ]
                                stats = {
                                    "check_ids": [
                                        int(value) for value in check_ids
                                    ],
                                    "note_unit_count": len(checks),
                                    "kept_unit_count": len(checks),
                                    "filtered_reasons": {},
                                    "aligned_count": len(checks),
                                    "skipped_low_alignment": 0,
                                    "consistent_count": (
                                        len(checks)
                                        - len(suspicious_checks)
                                    ),
                                    "suspicious_count": len(
                                        suspicious_checks
                                    ),
                                    "pending_review_count": sum(
                                        1
                                        for item in suspicious_checks
                                        if item.get("status") == "待确认"
                                    ),
                                }
                            result = {
                                "mode": "both",
                                "reference_id": int(reference_id),
                                "note_id": int(note_id),
                                "validation": stats,
                                "phase": (
                                    "review"
                                    if stats["pending_review_count"] > 0
                                    else "tree"
                                ),
                            }
                            if result["phase"] == "tree":
                                ensure_knowledge(
                                    int(reference_id),
                                    force=True,
                                )
                            st.session_state["unified_result"] = result
                        else:
                            knowledge_id = int(
                                reference_id or note_id
                            )
                            with st.spinner(
                                "正在提取内容并生成知识树……"
                            ):
                                ensure_knowledge(
                                    knowledge_id,
                                    force=True,
                                )
                            st.session_state["unified_result"] = {
                                "mode": (
                                    "reference_only"
                                    if reference_id
                                    else "note_only"
                                ),
                                "reference_id": reference_id,
                                "note_id": note_id,
                                "knowledge_id": knowledge_id,
                                "phase": "tree",
                            }
                except Exception as exc:
                    st.error(f"处理失败：{exc}")

        current_left_result = (
            st.session_state.get("unified_result") or {}
        )
        left_panel_height = estimate_left_panel_height(
            reference_file,
            note_file,
            pasted_reference,
            pasted_note,
            has_result_card=False,
        )
        # Reserve space for the heading, metrics, status and review controls
        # shown above the cards in the right column.
        layout_budget = max(180, left_panel_height - 360)

    right_tree_items: list[dict] = []
    remaining_tree_items: list[dict] = []
    remaining_review_items: list[dict] = []
    with right:
        with st.container(border=True):
            st.markdown(
                '<span class="workspace-right-marker"></span>',
                unsafe_allow_html=True,
            )
            result = st.session_state.get("unified_result") or {}
            render_generation_result_card(result)
            if not result:
                st.markdown("### 处理流程")
                st.markdown(
                    '<div class="empty-workflow-grid">'
                    '<div class="empty-workflow-card">'
                    '<span class="empty-workflow-num">1</span>'
                    '<div><b>只上传一份资料</b>'
                    '<p>识别文字 → 过滤噪声 → 提炼考点 → '
                    "直接生成知识树并收入笔记本。</p></div></div>"
                    '<div class="empty-workflow-card">'
                    '<span class="empty-workflow-num">2</span>'
                    '<div><b>同时上传笔记和参考资料</b>'
                    '<p>先按语义单元重建笔记，再对齐参考资料并判断'
                    "哪些内容需要人工复核。</p></div></div>"
                    '<div class="empty-workflow-card">'
                    '<span class="empty-workflow-num">3</span>'
                    '<div><b>完成人工复核</b>'
                    '<p>确认错误、简写遗漏或 OCR 问题后，再生成最终'
                    "知识树，并可重命名保存。</p></div></div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                return

            if result.get("phase") == "review":
                stats = result.get("validation") or {}
                check_ids = set(result.get("validation", {}).get("check_ids") or [])
                checks = [
                    item
                    for item in db.list_checks()
                    if int(item["id"]) in check_ids
                ]
                suspicious = [
                    item
                    for item in checks
                    if int(item.get("label") or 0) == 1
                ]
                pending = [
                    item
                    for item in suspicious
                    if item.get("status") == "待确认"
                ]
                progress = review_progress(stats, checks)
                st.markdown("### 语义校验与人工复核")
                cols = st.columns(4)
                cols[0].metric(
                    "参与校验",
                    stats.get("aligned_count", 0),
                )
                cols[1].metric(
                    "语义一致",
                    stats.get("consistent_count", 0),
                )
                cols[2].metric(
                    "疑似错误",
                    stats.get("suspicious_count", 0),
                )
                cols[3].metric(
                    "待人工复核",
                    progress["pending_count"],
                )
                if not progress["integrity_ok"]:
                    st.error(
                        "本次复核记录已更新或失效，"
                        "不能据此生成最终知识树。"
                        "请重新点击“开始处理”重新校验。"
                    )
                    st.caption(
                        f"应有 {progress['expected_checks']} 条校验记录，"
                        f"当前找到 {progress['found_checks']} 条；"
                        f"应有 {progress['expected_suspicious']} 条疑似错误，"
                        f"当前找到 {progress['found_suspicious']} 条。"
                    )
                    return
                filtered = stats.get("filtered_reasons") or {}
                if filtered:
                    st.caption(
                        "已跳过不适合校验的结构行："
                        + "、".join(
                            f"{reason} {count} 行"
                            for reason, count in filtered.items()
                        )
                    )
                active_review_item = (
                    pending[0]
                    if pending
                    else (suspicious[0] if suspicious else None)
                )
                right_suspicious = (
                    [active_review_item]
                    if active_review_item is not None
                    else []
                )
                remaining_review_items = [
                    item
                    for item in suspicious
                    if active_review_item is None
                    or int(item["id"]) != int(active_review_item["id"])
                ]
                active_review_id = (
                    int(active_review_item["id"])
                    if active_review_item is not None and pending
                    else 0
                )
                if right_suspicious:
                    render_inline_review(
                        right_suspicious,
                        key_prefix="unified_review",
                        active_review_id=active_review_id,
                    )
                if pending:
                    st.warning(
                        f"已复核 {progress['reviewed_suspicious']} 条，"
                        f"还有 {progress['pending_count']} 条待人工复核，"
                        "全部确认后才会生成最终知识树。"
                    )
                elif progress["complete"]:
                    st.success("人工复核已完成。")
                    if st.button(
                        "复核完成，生成知识树",
                        type="primary",
                        use_container_width=True,
                        key="unified_generate_after_review",
                    ):
                        with st.spinner("正在生成树状知识清单……"):
                            ensure_knowledge(
                                int(result["reference_id"]),
                                force=True,
                            )
                        result["phase"] = "tree"
                        st.session_state["unified_result"] = result
                        st.rerun()

            if result.get("phase") == "tree":
                knowledge_id = int(
                result.get("knowledge_id")
                or result.get("reference_id")
                or result.get("note_id")
                )
                material = db.get_material(knowledge_id)
                items = [
                    item
                    for item in db.list_knowledge()
                    if int(item.get("material_id") or 0)
                    == knowledge_id
                ]
                items.reverse()
                right_tree_items, remaining_tree_items = (
                    dynamic_right_split(
                        items,
                        layout_budget,
                        kind="tree",
                    )
                )
                st.markdown("#### 树状知识清单")
                if remaining_tree_items:
                    st.caption(
                        f"当前先展示前 {len(right_tree_items)} 个要点，"
                        f"其余 {len(remaining_tree_items)} 个将在下方继续展开。"
                    )
                st.markdown(
                    knowledge_tree_html(right_tree_items),
                    unsafe_allow_html=True,
                )

    final_result = st.session_state.get("unified_result") or {}
    if (
        final_result.get("phase") == "review"
        and remaining_review_items
    ):
        with st.container(border=True):
            st.markdown("### 人工复核（续）")
            st.caption(
                f"剩余 {len(remaining_review_items)} 条疑似错误继续在下方复核。"
            )
            render_inline_review(
                remaining_review_items,
                key_prefix="unified_review_more",
                active_review_id=active_review_id,
                show_header=False,
                expand_pending=True,
            )
    if (
        final_result.get("phase") == "tree"
        and remaining_tree_items
    ):
        full_tree_id = int(
            final_result.get("knowledge_id")
            or final_result.get("reference_id")
            or final_result.get("note_id")
        )
        full_tree_material = db.get_material(full_tree_id)
        with st.container(border=True):
            st.markdown("### 树状知识清单（续）")
            if full_tree_material:
                st.caption(
                    f"《{full_tree_material.get('title') or '课程资料'}》 · "
                    f"后续 {len(remaining_tree_items)} 个知识要点"
                )
            st.markdown(
                knowledge_tree_html(remaining_tree_items),
                unsafe_allow_html=True,
            )


HOME_PAGE = "首页"
PAGE_OPTIONS = [
    HOME_PAGE,
    "资料校验与知识树",
    "笔记本",
    "智能练习与学习成长",
    "资料中心",
    "人工复核",
]

if "main_navigation" not in st.session_state:
    st.session_state["main_navigation"] = HOME_PAGE


def _enter_generate_tree() -> None:
    st.session_state["main_navigation"] = "资料校验与知识树"


with st.container(key="top_nav_bar"):
    brand_col, nav_col, subject_col, action_col = st.columns(
        [1.1, 5.7, 1.5, 0.95],
        gap="small",
        vertical_alignment="center",
    )
    with brand_col:
        st.markdown(
            '<div class="top-brand">'
            '<span class="top-brand-seal">衡</span>'
            '<span class="top-brand-text"><b>知衡</b>'
            "<small>学习工作台</small></span>"
            "</div>",
            unsafe_allow_html=True,
        )
    with nav_col:
        page = st.radio(
            "页面导航",
            PAGE_OPTIONS,
            key="main_navigation",
            label_visibility="collapsed",
            horizontal=True,
        )

    subjects = db.list_subjects()
    subject_ids = [int(item["id"]) for item in subjects]
    if not subject_ids:
        seed_demo_data(force=False)
        subjects = db.list_subjects()
        subject_ids = [int(item["id"]) for item in subjects]
    if st.session_state.get("selected_subject_id") not in subject_ids:
        st.session_state["selected_subject_id"] = subject_ids[0]
    selector_revision = int(
        st.session_state.get("subject_selector_revision", 0)
    )
    selector_key = f"subject_selector_{selector_revision}"
    selected_subject = int(st.session_state["selected_subject_id"])

    with subject_col:
        current_subject_id = st.selectbox(
            "当前科目",
            subject_ids,
            index=subject_ids.index(selected_subject),
            format_func=lambda value: next(
                item["name"]
                for item in subjects
                if int(item["id"]) == int(value)
            ),
            key=selector_key,
            label_visibility="collapsed",
            help="当前科目",
            on_change=lambda key=selector_key: st.session_state.__setitem__(
                "selected_subject_id",
                int(st.session_state[key]),
            ),
        )
        current_subject_id = int(current_subject_id)
        st.session_state["selected_subject_id"] = current_subject_id

    with action_col:
        with st.popover("＋ 科目", use_container_width=True):
            with st.form("create_subject_form"):
                subject_name = st.text_input(
                    "科目名称",
                    placeholder="例如：云计算、数据结构",
                )
                subject_description = st.text_input(
                    "科目说明（可选）",
                    placeholder="例如：课程资料与个人笔记",
                )
                create_subject = st.form_submit_button(
                    "创建并切换",
                    type="primary",
                    use_container_width=True,
                )
            if create_subject:
                try:
                    new_id = db.add_subject(
                        subject_name,
                        subject_description,
                    )
                    st.session_state["selected_subject_id"] = new_id
                    st.session_state["subject_selector_revision"] = (
                        selector_revision + 1
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

if page == HOME_PAGE:
    with st.container(key="home_hero"):
        st.markdown(
            '<div class="home-copy">'
            '<div class="home-kicker">资料知识树 · 笔记语义校验</div>'
            '<div class="home-title-row">'
            '<h1 class="home-title">知衡</h1>'
            '<div class="home-vertical">'
            '<span class="home-seal">学</span><b>学习工作台</b></div>'
            "</div>"
            '<div class="home-divider"><span></span>'
            "<b>ZHIHENG · LEARNING WORKBENCH</b>"
            "</div>"
            '<p class="home-subtitle">把每一页资料，读成一片会生长的知识森林</p>'
            "</div>",
            unsafe_allow_html=True,
        )
        cta_left, cta_mid, cta_right = st.columns([1.0, 1.85, 1.0])
        with cta_mid:
            st.button(
                "生成知识树",
                key="home_generate_tree",
                type="primary",
                on_click=_enter_generate_tree,
                use_container_width=True,
            )
elif page == "资料校验与知识树":
    render_unified_workspace()
elif page == "笔记本":
    render_notebook_page()
elif page == "智能练习与学习成长":
    render_practice_page(
        int(current_subject_id),
        semantic_service_factory=get_semantic_service,
    )
elif page == "资料中心":
    render_materials_center_page()
else:
    render_review_page()
