from __future__ import annotations

import uuid
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz
from docx import Document
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER

from .config import RUNTIME_DIR, ensure_directories
from .ocr import ocr_image_bytes


TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv"}
WORD_SUFFIXES = {".docx", ".doc"}
PDF_SUFFIXES = {".pdf"}
SLIDE_SUFFIXES = {".pptx"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _read_docx(data: bytes) -> str:
    document = Document(BytesIO(data))
    parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _read_doc_via_office(data: bytes) -> str:
    """Convert legacy .doc to .docx through WPS/Word COM, then parse it."""
    try:
        import pythoncom
        import win32com.client
    except ImportError as exc:
        raise ValueError(
            "当前环境缺少Word/WPS转换组件，请将旧版.doc另存为.docx或PDF。"
        ) from exc

    ensure_directories()
    convert_dir = RUNTIME_DIR / "office_convert"
    convert_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    input_path = convert_dir / f"{token}.doc"
    output_path = convert_dir / f"{token}.docx"
    input_path.write_bytes(data)

    pythoncom.CoInitialize()
    last_error: Exception | None = None
    try:
        for prog_id in ("KWPS.Application", "Word.Application"):
            app = None
            document = None
            try:
                app = win32com.client.DispatchEx(prog_id)
                app.Visible = False
                app.DisplayAlerts = 0
                try:
                    app.AutomationSecurity = 3
                except Exception:
                    pass
                document = app.Documents.Open(
                    str(input_path), ReadOnly=True, AddToRecentFiles=False
                )
                # 16 = wdFormatXMLDocument (.docx)
                document.SaveAs2(str(output_path), FileFormat=16)
                document.Close(False)
                document = None
                app.Quit()
                app = None
                if output_path.exists():
                    return _read_docx(output_path.read_bytes())
            except Exception as exc:
                last_error = exc
                try:
                    if document is not None:
                        document.Close(False)
                except Exception:
                    pass
                try:
                    if app is not None:
                        app.Quit()
                except Exception:
                    pass
        if last_error:
            raise ValueError(
                f"旧版.doc自动转换失败，请用WPS/Word另存为.docx或PDF后上传：{last_error}"
            )
        raise ValueError("旧版.doc自动转换失败，请另存为.docx或PDF。")
    finally:
        pythoncom.CoUninitialize()
        input_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)


EMU_PER_INCH = 914400.0


def _inches(value: Any) -> float:
    try:
        return round(float(value) / EMU_PER_INCH, 3)
    except (TypeError, ValueError):
        return 0.0


def _page_sort_key(block: dict[str, Any]) -> tuple[float, float, int]:
    # Bucket nearby tops so two-column slides stay in a stable reading order.
    return (
        round(float(block.get("top") or 0.0) / 0.18),
        float(block.get("left") or 0.0),
        int(block.get("order") or 0),
    )


def _serialize_structured_pages(
    pages: list[dict[str, Any]],
) -> str:
    """Serialize structured page blocks without flattening a slide to one line."""
    output: list[str] = []
    for page in pages:
        lines = [f"第{page.get('page', 0)}页"]
        title = str(page.get("title") or "").strip()
        if title:
            lines.append(f"【页面标题】{title}")
        for block in page.get("blocks") or []:
            kind = str(block.get("kind") or "body")
            text = str(block.get("text") or "").strip()
            if kind == "title":
                continue
            if kind == "bullet":
                items = block.get("items") or []
                lines.append("【项目列表】")
                for item in items:
                    level = max(0, int(item.get("level") or 0))
                    lines.append("  " * level + "- " + str(item.get("text") or ""))
                continue
            if kind == "table":
                lines.append("【表格】")
                for row in block.get("rows") or []:
                    lines.append(" | ".join(str(cell) for cell in row))
                continue
            label = {
                "body": "正文",
                "image_ocr": "图片文字识别",
                "notes": "演讲者备注",
                "chart": "图表",
            }.get(kind, "正文")
            if text:
                lines.append(f"【{label}】{text}")
        output.append("\n".join(lines))
    return "\n\n".join(output)


def _read_pdf(data: bytes) -> tuple[str, list[dict[str, Any]]]:
    pdf = fitz.open(stream=data, filetype="pdf")
    structured_pages: list[dict[str, Any]] = []
    try:
        for page_number, page in enumerate(pdf, start=1):
            pdf_blocks = [
                block
                for block in page.get_text("blocks")
                if len(block) >= 5 and str(block[4]).strip()
            ]
            page_text_raw = "\n".join(
                str(block[4]).strip()
                for block in pdf_blocks
                if str(block[4]).strip()
            )
            compact_text = re.sub(r"\s+", "", page_text_raw)
            meaningful_text_layer = (
                len(compact_text) >= 20
                or (
                    len(compact_text) >= 6
                    and len(re.findall(r"[\u4e00-\u9fffA-Za-z]", compact_text))
                    >= 4
                )
                or compact_text in {
                    "谢谢",
                    "谢谢观看",
                    "感谢聆听",
                }
            )
            if meaningful_text_layer:
                blocks: list[dict[str, Any]] = []
                for order, block in enumerate(pdf_blocks, start=1):
                    cleaned_lines = "\n".join(
                        _clean_ocr_line(line)
                        for line in str(block[4]).splitlines()
                    )
                    text = reflow_wrapped_text(cleaned_lines)
                    if not text:
                        continue
                    blocks.append(
                        {
                            "id": f"p{page_number}_b{order}",
                            "order": order,
                            "kind": "body",
                            "text": text,
                            "source": "PDF文本层",
                            "confidence": 1.0,
                            "left": round(float(block[0]) / 72.0, 3),
                            "top": round(float(block[1]) / 72.0, 3),
                            "width": round(
                                (float(block[2]) - float(block[0])) / 72.0,
                                3,
                            ),
                            "height": round(
                                (float(block[3]) - float(block[1])) / 72.0,
                                3,
                            ),
                            "needs_review": False,
                        }
                    )
                blocks.sort(key=_page_sort_key)
                title = ""
                if blocks:
                    first = blocks[0]
                    if (
                        float(first.get("top") or 0.0) <= 1.8
                        and len(str(first.get("text") or "")) <= 90
                    ):
                        first["kind"] = "title"
                        title = str(first.get("text") or "").splitlines()[0]
                structured_pages.append(
                    {
                        "page": page_number,
                        "title": title,
                        "source": "PDF文本层",
                        "confidence": 1.0,
                        "needs_review": False,
                        "blocks": blocks,
                        "block_count": len(blocks),
                        "has_image_ocr": False,
                    }
                )
                continue

            # Scanned PDF pages fall back to OCR.
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image_bytes = pixmap.tobytes("png")
            ocr_text, ocr_meta = ocr_image_bytes(
                image_bytes,
                profile="document",
            )
            if not ocr_text.strip():
                continue
            confidences = [
                float(item.get("confidence", 0.0)) for item in ocr_meta
            ]
            average_confidence = (
                sum(confidences) / len(confidences) if confidences else 0.0
            )
            blocks: list[dict[str, Any]] = []
            for order, item in enumerate(ocr_meta, start=1):
                text = _clean_ocr_line(str(item.get("text") or ""))
                if not text:
                    continue
                box = item.get("box") or []
                try:
                    xs = [float(point[0]) for point in box]
                    ys = [float(point[1]) for point in box]
                except Exception:
                    xs, ys = [], []
                blocks.append(
                    {
                        "id": f"p{page_number}_b{order}",
                        "order": order,
                        "kind": "body",
                        "text": text,
                        "source": "PDF页面文字识别",
                        "confidence": round(
                            float(item.get("confidence", 0.0)), 4
                        ),
                        "left": round(min(xs) / 72.0, 3) if xs else 0.0,
                        "top": round(min(ys) / 72.0, 3) if ys else 0.0,
                        "width": round((max(xs) - min(xs)) / 72.0, 3)
                        if xs
                        else 0.0,
                        "height": round((max(ys) - min(ys)) / 72.0, 3)
                        if ys
                        else 0.0,
                        "needs_review": float(item.get("confidence", 0.0)) < 0.72,
                    }
                )
            blocks.sort(key=_page_sort_key)
            title = ""
            if blocks:
                first = blocks[0]
                first_text = str(first.get("text") or "").strip()
                if (
                    len(first_text) <= 80
                    and not re.search(r"[。！？.!?]$", first_text)
                ):
                    first["kind"] = "title"
                    title = first_text
            structured_pages.append(
                {
                    "page": page_number,
                    "title": title,
                    "source": "PDF页面文字识别",
                    "confidence": round(average_confidence, 4),
                    "needs_review": average_confidence < 0.72,
                    "blocks": blocks,
                    "block_count": len(blocks),
                    "has_image_ocr": True,
                }
            )
    finally:
        pdf.close()
    return _serialize_structured_pages(structured_pages), structured_pages


def reflow_wrapped_text(text: str) -> str:
    """Repair PDF/PPT manual line wrapping while preserving paragraph breaks."""
    raw_lines = [line.strip() for line in str(text or "").splitlines()]
    paragraphs: list[str] = []
    buffer = ""
    for line in raw_lines:
        if not line:
            if buffer:
                paragraphs.append(buffer)
                buffer = ""
            continue
        if buffer and not re.search(r"[。！？；;.!?]$", buffer):
            separator = (
                " "
                if re.search(r"[A-Za-z0-9]$", buffer)
                and re.match(r"^[A-Za-z0-9]", line)
                else ""
            )
            buffer += separator + line
        else:
            if buffer:
                paragraphs.append(buffer)
            buffer = line
        if re.search(r"[。！？；;.!?]$", line):
            paragraphs.append(buffer)
            buffer = ""
    if buffer:
        paragraphs.append(buffer)
    return "\n".join(
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in paragraphs
        if paragraph.strip()
    )


def _clean_ocr_line(text: str) -> str:
    value = re.sub(
        r"^\s*(?:[l•·\-–]|[Øø○●▪▫])\s*",
        "",
        str(text or ""),
    ).strip()
    value = re.sub(r"^[npl](?=[\u4e00-\u9fff])", "", value).strip()
    return re.sub(r"\s+", " ", value)


def _is_title_shape(shape: Any) -> bool:
    try:
        if not getattr(shape, "is_placeholder", False):
            return False
        value = shape.placeholder_format.type
        return value in {
            PP_PLACEHOLDER.TITLE,
            PP_PLACEHOLDER.CENTER_TITLE,
            PP_PLACEHOLDER.VERTICAL_TITLE,
        }
    except Exception:
        return False


def _is_body_shape(shape: Any) -> bool:
    try:
        if not getattr(shape, "is_placeholder", False):
            return False
        return shape.placeholder_format.type in {
            PP_PLACEHOLDER.BODY,
            PP_PLACEHOLDER.OBJECT,
            PP_PLACEHOLDER.VERTICAL_BODY,
            PP_PLACEHOLDER.VERTICAL_OBJECT,
        }
    except Exception:
        return False


def _paragraph_is_bullet(paragraph: Any) -> bool:
    try:
        if int(getattr(paragraph, "level", 0) or 0) > 0:
            return True
        ppr = paragraph._p.pPr
        if ppr is None:
            return False
        return ppr.find(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}buChar"
        ) is not None or ppr.find(
            "{http://schemas.openxmlformats.org/drawingml/2006/main}buAutoNum"
        ) is not None
    except Exception:
        return False


def _shape_position(
    shape: Any,
    offset_left: float = 0.0,
    offset_top: float = 0.0,
) -> dict[str, float]:
    left = _inches(getattr(shape, "left", 0)) + offset_left
    top = _inches(getattr(shape, "top", 0)) + offset_top
    return {
        "left": round(left, 3),
        "top": round(top, 3),
        "width": _inches(getattr(shape, "width", 0)),
        "height": _inches(getattr(shape, "height", 0)),
    }


def _collect_ppt_blocks(
    shapes: Any,
    *,
    page_number: int,
    start_order: int = 0,
    offset_left: float = 0.0,
    offset_top: float = 0.0,
    group_path: str = "",
) -> tuple[list[dict[str, Any]], int]:
    blocks: list[dict[str, Any]] = []
    order = start_order
    for shape in shapes:
        order += 1
        position = _shape_position(shape, offset_left, offset_top)
        shape_type = getattr(shape, "shape_type", None)

        if shape_type == MSO_SHAPE_TYPE.GROUP or hasattr(shape, "shapes"):
            child_blocks, order = _collect_ppt_blocks(
                shape.shapes,
                page_number=page_number,
                start_order=order,
                offset_left=position["left"],
                offset_top=position["top"],
                group_path=f"{group_path}/g{order}" if group_path else f"g{order}",
            )
            blocks.extend(child_blocks)
            continue

        if getattr(shape, "has_text_frame", False):
            title_shape = _is_title_shape(shape)
            paragraphs: list[dict[str, Any]] = []
            for paragraph in shape.text_frame.paragraphs:
                text = str(paragraph.text or "").strip()
                if not text:
                    continue
                level = max(0, int(getattr(paragraph, "level", 0) or 0))
                paragraphs.append(
                    {
                        "text": text,
                        "level": level,
                        "is_bullet": _paragraph_is_bullet(paragraph),
                    }
                )
            if paragraphs:
                if title_shape:
                    kind = "title"
                elif (
                    any(
                        item["level"] > 0 or item["is_bullet"]
                        for item in paragraphs
                    )
                    or _is_body_shape(shape)
                ):
                    kind = "bullet"
                else:
                    kind = "body"
                blocks.append(
                    {
                        "id": f"p{page_number}_b{order}",
                        "order": order,
                        "shape_id": int(getattr(shape, "shape_id", 0) or 0),
                        "shape_name": str(getattr(shape, "name", "") or ""),
                        "kind": kind,
                        "text": "\n".join(
                            item["text"] for item in paragraphs
                        ),
                        "items": paragraphs,
                        "paragraph_count": len(paragraphs),
                        "source": "PPT原生文本",
                        "confidence": 1.0,
                        "needs_review": False,
                        "group_path": group_path,
                        **position,
                    }
                )
                continue

        if getattr(shape, "has_table", False):
            rows = [
                [cell.text.strip() for cell in row.cells]
                for row in shape.table.rows
            ]
            rows = [row for row in rows if any(row)]
            if rows:
                blocks.append(
                    {
                        "id": f"p{page_number}_b{order}",
                        "order": order,
                        "shape_id": int(getattr(shape, "shape_id", 0) or 0),
                        "kind": "table",
                        "text": "\n".join(" | ".join(row) for row in rows),
                        "rows": rows,
                        "source": "PPT表格",
                        "confidence": 1.0,
                        "needs_review": False,
                        "group_path": group_path,
                        **position,
                    }
                )
                continue

        if getattr(shape, "has_chart", False):
            chart = shape.chart
            chart_title = ""
            try:
                if chart.has_title and chart.chart_title.has_text_frame:
                    chart_title = chart.chart_title.text_frame.text.strip()
            except Exception:
                chart_title = ""
            blocks.append(
                {
                    "id": f"p{page_number}_b{order}",
                    "order": order,
                    "shape_id": int(getattr(shape, "shape_id", 0) or 0),
                    "kind": "chart",
                    "text": chart_title or "图表（未提取到标题）",
                    "source": "PPT图表",
                    "confidence": 1.0,
                    "needs_review": not bool(chart_title),
                    "group_path": group_path,
                    **position,
                }
            )
            continue

        if hasattr(shape, "image"):
            try:
                image_blob = shape.image.blob
                ocr_text, ocr_meta = ocr_image_bytes(
                    image_blob,
                    profile="document",
                )
            except Exception:
                continue
            ocr_text = reflow_wrapped_text(ocr_text)
            confidences = [
                float(item.get("confidence", 0.0)) for item in ocr_meta
            ]
            average_confidence = (
                sum(confidences) / len(confidences) if confidences else 0.0
            )
            if ocr_text and (
                average_confidence >= 0.35
                or len(re.findall(r"[\u4e00-\u9fff]", ocr_text)) >= 4
            ):
                blocks.append(
                    {
                        "id": f"p{page_number}_b{order}",
                        "order": order,
                        "shape_id": int(getattr(shape, "shape_id", 0) or 0),
                        "kind": "image_ocr",
                        "text": ocr_text,
                        "ocr_lines": ocr_meta,
                        "source": "PPT图片文字识别",
                        "confidence": round(average_confidence, 4),
                        "needs_review": average_confidence < 0.72,
                        "group_path": group_path,
                        **position,
                    }
                )
    return blocks, order


def _collect_ppt_text(shapes) -> list[str]:
    """Compatibility helper: return native text blocks in shape order."""
    blocks, _ = _collect_ppt_blocks(shapes, page_number=0)
    return [
        str(block.get("text") or "")
        for block in blocks
        if str(block.get("text") or "").strip()
    ]


def _read_pptx(data: bytes) -> tuple[str, list[dict[str, Any]]]:
    presentation = Presentation(BytesIO(data))
    structured_pages: list[dict[str, Any]] = []
    for page_number, slide in enumerate(presentation.slides, start=1):
        blocks, order = _collect_ppt_blocks(
            slide.shapes, page_number=page_number
        )

        if slide.has_notes_slide:
            notes_frame = slide.notes_slide.notes_text_frame
            notes = (
                reflow_wrapped_text(notes_frame.text)
                if notes_frame is not None
                else ""
            )
            if notes:
                order += 1
                blocks.append(
                    {
                        "id": f"p{page_number}_notes",
                        "order": order,
                        "kind": "notes",
                        "text": notes,
                        "source": "PPT演讲者备注",
                        "confidence": 1.0,
                        "needs_review": False,
                        "left": 0.0,
                        "top": 9999.0,
                        "width": 0.0,
                        "height": 0.0,
                    }
                )

        # Sort native/body/image blocks visually; notes are always last.
        title_blocks = [b for b in blocks if b["kind"] == "title"]
        notes_blocks = [b for b in blocks if b["kind"] == "notes"]
        other_blocks = [
            b for b in blocks if b["kind"] not in {"title", "notes"}
        ]
        other_blocks.sort(key=_page_sort_key)
        ordered_blocks = title_blocks + other_blocks + notes_blocks

        page_title = ""
        if title_blocks:
            page_title = str(title_blocks[0].get("text") or "").splitlines()[0]
        elif other_blocks:
            candidate = other_blocks[0]
            candidate_text = str(candidate.get("text") or "").strip()
            if (
                float(candidate.get("top") or 0.0) <= 1.7
                and 2 <= len(candidate_text) <= 80
                and not re.search(r"[。！？.!?]$", candidate_text)
                and candidate.get("kind") in {"body", "bullet"}
            ):
                candidate["kind"] = "title"
                page_title = candidate_text.splitlines()[0]
                ordered_blocks = [candidate] + [
                    b for b in ordered_blocks if b is not candidate
                ]

        native_count = sum(
            1 for b in ordered_blocks if b["source"].startswith("PPT原生")
        )
        image_ocr_count = sum(
            1 for b in ordered_blocks if b["kind"] == "image_ocr"
        )
        if native_count and image_ocr_count:
            source_kind = "PPT原生文本＋图片文字识别"
        elif image_ocr_count:
            source_kind = "PPT图片文字识别"
        else:
            source_kind = "PPT原生文本与表格"
        confidences = [
            float(b.get("confidence", 1.0))
            for b in ordered_blocks
            if b.get("kind") != "notes"
        ]
        average_confidence = (
            sum(confidences) / len(confidences) if confidences else 1.0
        )
        structured_pages.append(
            {
                "page": page_number,
                "title": page_title,
                "source": source_kind,
                "confidence": round(average_confidence, 4),
                "needs_review": any(
                    bool(b.get("needs_review")) for b in ordered_blocks
                ),
                "blocks": ordered_blocks,
                "block_count": len(ordered_blocks),
                "native_block_count": native_count,
                "image_ocr_count": image_ocr_count,
                "has_image_ocr": image_ocr_count > 0,
            }
        )
    return _serialize_structured_pages(structured_pages), structured_pages


def extract_file_text(filename: str, data: bytes) -> tuple[str, str, list[dict[str, Any]]]:
    """Return (text, source_type, metadata) for a supported uploaded file."""
    suffix = Path(filename).suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return _decode_text(data), "文本文件", []
    if suffix in WORD_SUFFIXES:
        if suffix == ".doc":
            return _read_doc_via_office(data), "旧版Word自动转换", []
        return _read_docx(data), "Word文档", []
    if suffix in PDF_SUFFIXES:
        text, meta = _read_pdf(data)
        return text, "PDF", meta
    if suffix in SLIDE_SUFFIXES:
        text, meta = _read_pptx(data)
        return text, "PPT演示文稿", meta
    if suffix == ".ppt":
        raise ValueError("暂不支持旧版.ppt格式，请另存为.pptx或PDF后上传。")
    if suffix in IMAGE_SUFFIXES:
        text, meta = ocr_image_bytes(data)
        return text, "图片文字识别", meta
    raise ValueError(f"暂不支持的文件类型：{suffix or '未知'}")


def read_text_file(path: Path) -> str:
    return _decode_text(path.read_bytes())
