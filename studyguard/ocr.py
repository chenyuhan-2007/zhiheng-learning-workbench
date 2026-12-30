from __future__ import annotations

import difflib
import re
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps


_ENGINE = None
REVIEW_CONFIDENCE = 0.72
DOMAIN_OCR_CORRECTIONS = (
    ("不可能事牛", "不可能事件"),
    ("随机事牛", "随机事件"),
    ("必然事牛", "必然事件"),
    ("牛然事牛", "必然事件"),
    ("牛然发生", "必然发生"),
    ("事牛", "事件"),
    ("概率的定义", "概率的定义"),
    ("概牵", "概率"),
    ("概季", "概率"),
    ("根率", "概率"),
    ("频牵", "频率"),
    ("频季", "频率"),
    ("互孕", "互斥"),
    ("称三为", "称之为"),
    ("非负性么理", "非负性公理"),
    ("非灸性", "非负性"),
    ("么理化定义", "公理化定义"),
    ("拉事件", "差事件"),
    ("描马", "描写"),
    ("描鸟", "描写"),
    ("描乌", "描写"),
    ("借景打", "借景抒情"),
    ("借景情", "借景抒情"),
    ("托物志", "托物言志"),
    ("托物音志", "托物言志"),
    ("托物离理", "托物寓理"),
    ("借典打情", "借典抒情"),
    ("鉴质", "鉴赏"),
    ("动静估合", "动静结合"),
    ("静态相互储合", "静态相互结合"),
    ("奥出", "突出"),
    ("直打", "直抒"),
    ("下随机", "随机"),
    ("时印", "时而"),
    ("时币", "时而"),
    ("柔件下", "条件下"),
    ("足移大", "足够大"),
    ("相同系件", "相同条件"),
    ("为3研究", "为了研究"),
    ("知随这个", "知道这个"),
    ("统和运为", "统称为"),
    ("称为少然事件", "称为必然事件"),
    ("称2为少然事件", "称Ω为必然事件"),
    ("大然要", "必然要"),
    ("大然导致", "必然导致"),
    ("女然导致", "必然导致"),
    ("示称事件", "亦称事件"),
    ("同时成乏", "同时成立"),
    ("适事件", "逆事件"),
    ("包全在", "包含在"),
    ("称动为", "称它为"),
    ("包台", "包含"),
    ("不包在", "不包含在"),
    ("A牙B", "A∩B"),
    ("称其并为和", "称其为和"),
    ("称其开为和", "称其为和"),
    ("用W表示", "用ω表示"),
    ("点W", "点ω"),
    ("点w", "点ω"),
    ("样本空间2", "样本空间Ω"),
    ("空间2作为", "空间Ω作为"),
    ("用2表示", "用Ω表示"),
    ("记为亚", "记为∅"),
    ("把巫", "把∅"),
    ("AB=更", "A∩B=∅"),
)


def _get_engine():
    global _ENGINE
    if _ENGINE is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError(
                "未安装OCR组件。请执行：pip install rapidocr_onnxruntime"
            ) from exc
        _ENGINE = RapidOCR()
    return _ENGINE


def _to_bgr(image: Image.Image) -> np.ndarray:
    return np.asarray(image)[:, :, ::-1].copy()


def _document_crop_box(
    image: Image.Image,
) -> tuple[int, int, int, int] | None:
    """Remove dark phone-screenshot bars around a bright document page.

    We only crop when a dark border band is actually present. Bright desks,
    white margins and ordinary photographed pages keep the complete frame, so
    this cannot silently discard content from a normal photo.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = gray.shape
    if height < 200 or width < 200:
        return None
    row_mean = gray.mean(axis=1)
    row_bright = (gray > 70).mean(axis=1)
    active_rows = np.where(
        (row_mean > 65) & (row_bright > 0.30)
    )[0]
    if not len(active_rows):
        return None
    top = int(active_rows[0])
    bottom = int(active_rows[-1]) + 1

    col_mean = gray.mean(axis=0)
    col_bright = (gray > 70).mean(axis=0)
    active_cols = np.where(
        (col_mean > 65) & (col_bright > 0.20)
    )[0]
    left = int(active_cols[0]) if len(active_cols) else 0
    right = int(active_cols[-1]) + 1 if len(active_cols) else width

    top_dark = top > 0 and float(row_mean[:top].mean()) < 55
    bottom_dark = (
        bottom < height
        and float(row_mean[bottom:].mean()) < 55
    )
    left_dark = left > 0 and float(col_mean[:left].mean()) < 55
    right_dark = (
        right < width
        and float(col_mean[right:].mean()) < 55
    )
    vertical_saved = 1.0 - (bottom - top) / height
    horizontal_saved = 1.0 - (right - left) / width
    if not (
        (top_dark or bottom_dark) and vertical_saved >= 0.08
    ) and not (
        (left_dark or right_dark) and horizontal_saved >= 0.08
    ):
        return None
    margin = max(8, int(min(width, height) * 0.012))
    return (
        max(0, left - margin),
        max(0, top - margin),
        min(width, right + margin),
        min(height, bottom + margin),
    )


def _resize_for_ocr(
    image: Image.Image,
    *,
    target_long_edge: int = 2400,
) -> Image.Image:
    long_edge = max(image.size)
    if long_edge >= target_long_edge:
        return image
    scale = min(2.8, target_long_edge / max(long_edge, 1))
    if scale <= 1.05:
        return image
    return image.resize(
        (
            max(1, int(image.width * scale)),
            max(1, int(image.height * scale)),
        ),
        Image.Resampling.LANCZOS,
    )


def _variants(
    image: Image.Image,
    *,
    crop_box_override: tuple[int, int, int, int] | None = None,
    force_enhanced: bool = False,
) -> list[
    tuple[
        str,
        Image.Image,
        tuple[int, int, int, int],
    ]
]:
    """Build complementary OCR passes without replacing the original image."""
    width, height = image.size
    full_box = (0, 0, width, height)
    variants: list[
        tuple[
            str,
            Image.Image,
            tuple[int, int, int, int],
        ]
    ] = [("原图", image, full_box)]

    crop_box = crop_box_override or _document_crop_box(image)
    cropped: Image.Image | None = None
    if crop_box is not None:
        cropped = image.crop(crop_box)
        # The screenshot's long edge may come from black bars. Scale according
        # to the actual paper crop instead.
        variants.append(
            (
                "裁纸放大",
                _resize_for_ocr(cropped),
                crop_box,
            )
        )
    else:
        resized = _resize_for_ocr(image)
        if resized is not image:
            variants.append(("放大", resized, full_box))

    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if float(gray.std()) < 55 or force_enhanced:
        base = cropped if cropped is not None else image
        source_box = crop_box if cropped is not None else full_box
        enhanced = ImageOps.autocontrast(base, cutoff=2)
        enhanced = enhanced.filter(
            ImageFilter.UnsharpMask(
                radius=1.2,
                percent=125,
                threshold=3,
            )
        )
        enhanced = _resize_for_ocr(enhanced)
        variants.append(("增强", enhanced, source_box))
    return variants


def _model_crop_box(
    image_size: tuple[int, int],
    lines: list[dict[str, Any]],
) -> tuple[int, int, int, int] | None:
    """Use the OCR model's own text boxes to locate the dense document body.

    Phone screenshots often contain a few isolated status-bar texts above a
    dense page of notes. Grouping detected boxes by vertical whitespace lets
    the model crop to the largest coherent text region. Isolated UI strings
    outside that region are excluded from fusion.
    """
    if len(lines) < 8:
        return None
    width, height = image_size
    ordered = sorted(lines, key=lambda item: item["top"])
    heights = [
        max(item["bottom"] - item["top"], 1.0)
        for item in ordered
    ]
    median_height = float(np.median(heights))
    gap_limit = max(median_height * 3.0, height * 0.045)
    clusters: list[list[dict[str, Any]]] = [[ordered[0]]]
    for item in ordered[1:]:
        previous_bottom = max(
            entry["bottom"] for entry in clusters[-1]
        )
        if item["top"] - previous_bottom >= gap_limit:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    def cluster_score(cluster: list[dict[str, Any]]) -> tuple[int, int]:
        return (
            sum(len(_normalised_text(item["text"])) for item in cluster),
            len(cluster),
        )

    selected = max(clusters, key=cluster_score)
    if len(selected) < 5:
        return None
    total_chars = cluster_score(selected)[0]
    if total_chars < 40:
        return None

    # A phone photo may include a narrow strip of the neighbouring page.
    # Those lines are vertically aligned with the main page, so Y grouping
    # alone cannot remove them. Find a large horizontal gap in line starts and
    # keep the dominant page unless both sides contain a substantial share
    # (which would indicate a real two-column layout).
    horizontal_limit: int | None = None
    ordered_left = sorted(
        (float(item["left"]), index)
        for index, item in enumerate(selected)
    )
    best_split: tuple[float, int] | None = None
    for position in range(len(ordered_left) - 1):
        current_left = ordered_left[position][0]
        next_left = ordered_left[position + 1][0]
        gap = next_left - current_left
        left_count = position + 1
        right_count = len(ordered_left) - left_count
        if (
            gap >= width * 0.10
            and left_count >= max(5, int(len(selected) * 0.62))
            and right_count >= 2
        ):
            if best_split is None or gap > best_split[0]:
                best_split = (gap, position)
    if best_split is not None:
        split_position = best_split[1]
        boundary_x = ordered_left[split_position + 1][0]
        selected = [
            item
            for item in selected
            if float(item["left"]) < boundary_x
        ]
        horizontal_limit = max(1, int(boundary_x - width * 0.008))

    left = min(float(item["left"]) for item in selected)
    top = min(float(item["top"]) for item in selected)
    right = max(float(item["right"]) for item in selected)
    bottom = max(float(item["bottom"]) for item in selected)
    margin_x = max(20.0, width * 0.035)
    margin_y = max(28.0, height * 0.025)
    box = (
        max(0, int(left - margin_x)),
        max(0, int(top - margin_y)),
        min(
            width,
            horizontal_limit
            if horizontal_limit is not None
            else int(right + margin_x),
        ),
        min(height, int(bottom + margin_y)),
    )
    crop_area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
    if crop_area / max(width * height, 1) > 0.94:
        return None
    return box


def _run_pass(
    image: Image.Image,
    *,
    original_size: tuple[int, int],
    pass_name: str,
    source_box: tuple[int, int, int, int] | None = None,
    detection_options: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    engine = _get_engine()
    result, _ = engine(_to_bgr(image), **(detection_options or {}))
    original_width, original_height = original_size
    if source_box is None:
        source_box = (0, 0, original_width, original_height)
    source_left, source_top, source_right, source_bottom = source_box
    scale_x = (
        max(source_right - source_left, 1) / max(image.width, 1)
    )
    scale_y = (
        max(source_bottom - source_top, 1) / max(image.height, 1)
    )
    lines: list[dict[str, Any]] = []
    for item in result or []:
        box, text, score = item[0], str(item[1]).strip(), float(item[2])
        if not text:
            continue
        normalised_box = [
            [
                round(
                    source_left + float(point[0]) * scale_x,
                    1,
                ),
                round(
                    source_top + float(point[1]) * scale_y,
                    1,
                ),
            ]
            for point in box
        ]
        xs = [point[0] for point in normalised_box]
        ys = [point[1] for point in normalised_box]
        lines.append(
            {
                "text": text,
                "confidence": round(score, 4),
                "box": normalised_box,
                "left": float(min(xs)),
                "right": float(max(xs)),
                "top": float(min(ys)),
                "bottom": float(max(ys)),
                "pass_name": pass_name,
            }
        )
    return lines


def _line_crop_variants(
    crop: np.ndarray,
    *,
    pass_names: tuple[str, str, str],
) -> list[tuple[str, np.ndarray]]:
    """Create recogniser-only variants for one cropped handwritten line."""
    import cv2

    original_name, enhanced_name, clean_name = pass_names
    height, width = crop.shape[:2]
    scale = max(1.0, 48.0 / max(height, 1))
    scale = min(scale, 2.4)
    if scale > 1.05:
        resized = cv2.resize(
            crop,
            (
                max(1, int(width * scale)),
                max(1, int(height * scale)),
            ),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        resized = crop.copy()

    # Contrast/colour enhancement: preserve yellow/red highlights while making
    # pencil strokes and light ink easier for the recogniser to separate.
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )
    enhanced_l = clahe.apply(lightness)
    enhanced = cv2.cvtColor(
        cv2.merge((enhanced_l, channel_a, channel_b)),
        cv2.COLOR_LAB2BGR,
    )
    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    enhanced = cv2.addWeighted(
        enhanced, 1.35, blurred, -0.35, 0
    )

    # Illumination normalisation. Division by a blurred background removes
    # shadows and uneven phone lighting without binarising every stroke, which
    # is safer for connected handwriting.
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    background_size = max(5, (min(gray.shape[:2]) // 2) * 2 + 1)
    background = cv2.GaussianBlur(
        gray,
        (background_size, background_size),
        0,
    )
    normalised = cv2.divide(
        gray,
        background,
        scale=255,
    )
    clean_gray = cv2.createCLAHE(
        clipLimit=2.2,
        tileGridSize=(8, 8),
    ).apply(normalised)
    clean_gray = cv2.addWeighted(
        clean_gray,
        1.45,
        cv2.GaussianBlur(clean_gray, (0, 0), 1.0),
        -0.45,
        0,
    )
    clean = cv2.cvtColor(clean_gray, cv2.COLOR_GRAY2BGR)
    return [
        (original_name, resized),
        (enhanced_name, enhanced),
        (clean_name, clean),
    ]


def _refine_lines_with_crop_recognition(
    image: Image.Image,
    lines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Re-recognise every final line from its own perspective-correct crop.

    Whole-page OCR still sends many narrow lines in one batch. Cropping each
    line and trying contrast/illumination variants gives the same local model
    a cleaner input, while majority agreement prevents one bad variant from
    replacing the whole-page result.
    """
    if not lines:
        return lines
    engine = _get_engine()
    bgr = _to_bgr(image)
    boxes = [
        np.asarray(line["box"], dtype=np.float32)
        for line in lines
    ]
    try:
        crops = engine.get_crop_img_list(bgr, boxes)
    except Exception:
        return lines
    if len(crops) != len(lines):
        return lines

    variant_names = (
        "行裁原图",
        "行裁增强",
        "行裁净化",
    )
    variant_batches: list[list[np.ndarray]] = [
        [] for _ in variant_names
    ]
    for crop in crops:
        for index, (_name, variant) in enumerate(
            _line_crop_variants(
                crop,
                pass_names=variant_names,
            )
        ):
            variant_batches[index].append(variant)

    recognitions: list[list[tuple[str, float]]] = [
        [(str(line.get("text") or ""), float(line.get("confidence") or 0.0))]
        for line in lines
    ]
    for name, batch in zip(variant_names, variant_batches):
        if not batch:
            continue
        try:
            result, _ = engine.text_recognizer(batch)
        except Exception:
            continue
        for index, item in enumerate(result or []):
            if index >= len(lines):
                break
            text = str(item[0] or "").strip()
            score = float(item[1] or 0.0)
            if text:
                recognitions[index].append((text, score, name))

    refined: list[dict[str, Any]] = []
    for line, candidates in zip(lines, recognitions):
        normalized_candidates = [
            {
                "text": item[0],
                "confidence": float(item[1]),
                "pass_name": (
                    item[2] if len(item) > 2 else "整页融合"
                ),
            }
            for item in candidates
        ]
        text, confidence, alternatives, disagreement = (
            _choose_cluster_text(normalized_candidates)
        )
        existing_alternatives = list(
            line.get("alternatives") or []
        )
        merged_alternatives = list(
            dict.fromkeys(existing_alternatives + alternatives)
        )
        refined.append(
            {
                **line,
                "text": text,
                "confidence": round(
                    max(
                        confidence,
                        float(line.get("confidence") or 0.0)
                        if text == line.get("text")
                        else confidence,
                    ),
                    4,
                ),
                "pass_count": int(
                    line.get("pass_count") or 1
                )
                + len(variant_names),
                "alternatives": merged_alternatives[:3],
                "needs_review": bool(
                    confidence < REVIEW_CONFIDENCE
                    or disagreement
                    or line.get("needs_review")
                ),
            }
        )
    return refined


def _intersection_area(
    left: dict[str, Any], right: dict[str, Any]
) -> tuple[float, float]:
    width = max(
        0.0,
        min(left["right"], right["right"])
        - max(left["left"], right["left"]),
    )
    height = max(
        0.0,
        min(left["bottom"], right["bottom"])
        - max(left["top"], right["top"]),
    )
    intersection = width * height
    left_area = max(
        (left["right"] - left["left"]) * (left["bottom"] - left["top"]),
        1e-6,
    )
    right_area = max(
        (right["right"] - right["left"]) * (right["bottom"] - right["top"]),
        1e-6,
    )
    return intersection, min(left_area, right_area)


def _same_box(left: dict[str, Any], right: dict[str, Any]) -> bool:
    intersection, smaller_area = _intersection_area(left, right)
    union = max(
        (left["right"] - left["left"]) * (left["bottom"] - left["top"])
        + (right["right"] - right["left"]) * (right["bottom"] - right["top"])
        - intersection,
        1e-6,
    )
    iou = intersection / union
    overlap = intersection / smaller_area
    left_center = (left["top"] + left["bottom"]) / 2.0
    right_center = (right["top"] + right["bottom"]) / 2.0
    row_distance = abs(left_center - right_center)
    height = max(
        left["bottom"] - left["top"],
        right["bottom"] - right["top"],
        1.0,
    )
    return iou >= 0.20 or (
        overlap >= 0.55 and row_distance <= height * 0.55
    )


def _normalised_text(text: str) -> str:
    return re.sub(r"[\W_]+", "", str(text or "").lower())


def _normalise_domain_terms(text: str) -> str:
    """Correct only high-precision, ambiguous STEM handwriting confusions."""
    value = str(text or "")
    for wrong, correct in DOMAIN_OCR_CORRECTIONS:
        if wrong != correct:
            value = value.replace(wrong, correct)
    return value


def _looks_like_math_context(text: str) -> bool:
    value = str(text or "")
    if re.search(
        r"[=∪∩⊂⊃∈∉±]|"
        r"\b(?:PIA|PLA|WES|FN)\b|"
        r"(?<![A-Za-z])[A-Z][UNCOD][A-Z](?![A-Za-z])",
        value,
    ):
        return True
    ascii_symbols = len(
        re.findall(r"[A-Za-z0-9=+\-()/]", value)
    )
    return (
        "=" in value
        and ascii_symbols >= max(2, len(value) // 5)
    )


def _normalise_math_symbols(text: str) -> str:
    """Normalise high-confidence set/probability notation from OCR text."""
    value = str(text or "")
    if not _looks_like_math_context(value):
        return value
    replacements = (
        ("WES", "ω∈S"),
        ("wES", "ω∈S"),
        ("w±S", "ω∉S"),
        ("W±S", "ω∉S"),
        ("PIA", "P(A)"),
        ("PLA", "P(A)"),
        ("P[A]", "P(A)"),
        ("FN(", "F_N("),
        ("F N(", "F_N("),
        ("F_N(A)", "F_N(A)"),
    )
    for wrong, correct in replacements:
        value = value.replace(wrong, correct)
    value = re.sub(
        r"(?<![A-Za-z])([A-Z])\s*U\s*([A-Z])(?![A-Za-z])",
        r"\1∪\2",
        value,
    )
    value = re.sub(
        r"(?<![A-Za-z])([A-Z])\s*N\s*([A-Z])(?![A-Za-z])",
        r"\1∩\2",
        value,
    )
    value = re.sub(
        r"(?<![A-Za-z])([A-Z])\s*O\s*([A-Z])(?![A-Za-z])",
        r"\1∩\2",
        value,
    )
    value = re.sub(
        r"(?<![A-Za-z])([A-Z])\s*C\s*([A-Z])(?![A-Za-z])",
        r"\1⊂\2",
        value,
    )
    value = re.sub(
        r"(?<![A-Za-z])([A-Z])\s*D\s*([A-Z])(?![A-Za-z])",
        r"\1⊃\2",
        value,
    )
    value = value.replace("AtB", "A+B")
    return value


def _normalise_recognised_text(text: str) -> str:
    return _normalise_math_symbols(
        _normalise_domain_terms(text)
    )


def _text_agreement(left: str, right: str) -> float:
    a, b = _normalised_text(left), _normalised_text(right)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _choose_cluster_text(
    cluster: list[dict[str, Any]]
) -> tuple[str, float, list[str], bool]:
    """Choose a line transcription using agreement across OCR passes."""
    buckets: list[dict[str, Any]] = []
    for candidate in cluster:
        matched: dict[str, Any] | None = None
        for bucket in buckets:
            if _text_agreement(bucket["text"], candidate["text"]) >= 0.78:
                matched = bucket
                break
        if matched is None:
            buckets.append(
                {
                    "text": candidate["text"],
                    "items": [candidate],
                }
            )
        else:
            previous = list(matched["items"])
            matched["items"].append(candidate)
            if (
                len(candidate["text"]) > len(matched["text"])
                and float(candidate["confidence"])
                >= max(float(item["confidence"]) for item in previous) - 0.08
            ):
                matched["text"] = candidate["text"]

    def bucket_score(bucket: dict[str, Any]) -> tuple[float, int, float]:
        items = bucket["items"]
        # Pick the transcription best supported by the other near-identical
        # candidates. Confidence breaks ties; length is only a tiny prior.
        bucket["text"] = max(
            items,
            key=lambda item: (
                sum(
                    _text_agreement(
                        item["text"], other["text"]
                    )
                    for other in items
                    if other is not item
                )
                + float(item["confidence"]) * 0.5
                + min(
                    len(_normalised_text(item["text"])), 32
                )
                * 0.01,
                float(item["confidence"]),
                len(item["text"]),
            ),
        )["text"]
        max_confidence = max(float(item["confidence"]) for item in items)
        agreement = len({item["pass_name"] for item in items})
        length_bonus = min(len(_normalised_text(bucket["text"])), 32) * 0.01
        # Agreement and confidence dominate length, preventing a verbose OCR
        # hallucination from replacing a shorter, consistent transcription.
        return (
            agreement * 1.6 + max_confidence * 1.5 + length_bonus,
            len(_normalised_text(bucket["text"])),
            max_confidence,
        )

    selected = max(buckets, key=bucket_score)
    selected_conf = max(
        float(item["confidence"]) for item in selected["items"]
    )
    agreement = len({item["pass_name"] for item in selected["items"]})
    fused_confidence = min(
        0.995,
        selected_conf + max(agreement - 1, 0) * 0.04,
    )
    alternatives = [
        bucket["text"] for bucket in buckets if bucket is not selected
    ]
    disagreement = any(
        _text_agreement(selected["text"], alternative) < 0.84
        for alternative in alternatives
    )
    return selected["text"], fused_confidence, alternatives, disagreement


def _fuse_passes(passes: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Fuse OCR passes at text-box level and union boxes missed by one pass."""
    clusters: list[list[dict[str, Any]]] = []
    for pass_lines in passes:
        for candidate in pass_lines:
            target: list[dict[str, Any]] | None = None
            for cluster in clusters:
                if any(
                    existing["pass_name"] == candidate["pass_name"]
                    for existing in cluster
                ):
                    continue
                if any(
                    _same_box(candidate, existing) for existing in cluster
                ):
                    target = cluster
                    break
            if target is None:
                clusters.append([candidate])
            else:
                target.append(candidate)

    fused: list[dict[str, Any]] = []
    for cluster in clusters:
        text, confidence, alternatives, disagreement = (
            _choose_cluster_text(cluster)
        )
        representative = max(
            cluster,
            key=lambda item: (
                _text_agreement(item["text"], text),
                float(item["confidence"]),
                len(item["text"]),
            ),
        )
        needs_review = (
            confidence < REVIEW_CONFIDENCE
            or disagreement
            or (
                len(cluster) == 1
                and float(representative["confidence"]) < 0.82
            )
        )
        fused.append(
            {
                "text": text,
                "confidence": round(confidence, 4),
                "box": representative["box"],
                "left": representative["left"],
                "right": representative["right"],
                "top": representative["top"],
                "bottom": representative["bottom"],
                "pass_count": len(
                    {item["pass_name"] for item in cluster}
                ),
                "alternatives": list(dict.fromkeys(alternatives))[:3],
                "needs_review": bool(needs_review),
            }
        )
    return fused


def _drop_short_low_confidence_noise(
    lines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop isolated short OCR hallucinations without removing real headings."""
    kept: list[dict[str, Any]] = []
    for line in lines:
        text = str(line.get("text") or "").strip()
        confidence = float(line.get("confidence") or 0.0)
        core_length = len(_normalised_text(text))
        if confidence < 0.60 and core_length <= 6:
            continue
        if confidence < 0.48 and core_length <= 12:
            continue
        kept.append(line)
    return kept


def _reading_key(lines: list[dict[str, Any]], page_height: float):
    heights = [
        line["bottom"] - line["top"]
        for line in lines
        if line["bottom"] > line["top"]
    ]
    band = max(
        12.0,
        (float(np.median(heights)) if heights else page_height * 0.02) * 0.9,
    )

    def key(index: int) -> tuple[int, float]:
        line = lines[index]
        return (int(round(line["top"] / band)), line["left"])

    return key


def _xy_cut(
    indices: list[int],
    lines: list[dict[str, Any]],
    page_width: float,
    page_height: float,
    depth: int = 0,
) -> list[int]:
    """Recover reading order for two-column notes and separated text blocks."""
    if len(indices) <= 2 or depth > 8:
        return sorted(indices, key=_reading_key(lines, page_height))

    def gaps(axis: str) -> list[tuple[float, float, float]]:
        spans = []
        for index in indices:
            start = (
                lines[index]["left"]
                if axis == "x"
                else lines[index]["top"]
            )
            end = (
                lines[index]["right"]
                if axis == "x"
                else lines[index]["bottom"]
            )
            spans.append((start, end, index))
        spans.sort()
        found: list[tuple[float, float, float]] = []
        far_right = spans[0][1]
        for start, end, _index in spans[1:]:
            if start - far_right > 0:
                found.append((start - far_right, far_right, start))
            far_right = max(far_right, end)
        return found

    x_gaps = gaps("x")
    y_gaps = gaps("y")
    best_x = max(x_gaps, default=(0.0, 0.0, 0.0))
    best_y = max(y_gaps, default=(0.0, 0.0, 0.0))
    x_ok = best_x[0] >= max(page_width * 0.012, 8)
    y_ok = best_y[0] >= max(page_height * 0.012, 8)
    if not x_ok and not y_ok:
        return sorted(indices, key=_reading_key(lines, page_height))

    use_x = x_ok
    split = best_x if use_x else best_y
    key_start = "left" if use_x else "top"
    key_end = "right" if use_x else "bottom"
    boundary = (split[1] + split[2]) / 2.0
    first = [i for i in indices if lines[i][key_end] <= boundary]
    second = [i for i in indices if lines[i][key_start] >= boundary]
    rest = [i for i in indices if i not in first and i not in second]
    if use_x:
        first = first + [
            i for i in rest if lines[i]["left"] < boundary
        ]
        second = second + [
            i for i in rest if lines[i]["left"] >= boundary
        ]
    else:
        first = first + [
            i for i in rest if lines[i]["top"] < boundary
        ]
        second = second + [
            i for i in rest if lines[i]["top"] >= boundary
        ]

    if not first or not second or (
        use_x and (len(first) < 2 or len(second) < 2)
    ):
        if use_x and y_ok:
            # Retry as a horizontal split without changing the original lines.
            boundary = (best_y[1] + best_y[2]) / 2.0
            first = [
                i for i in indices if lines[i]["bottom"] <= boundary
            ]
            second = [
                i for i in indices if lines[i]["top"] >= boundary
            ]
            rest = [
                i for i in indices if i not in first and i not in second
            ]
            first = first + [
                i for i in rest if lines[i]["top"] < boundary
            ]
            second = second + [
                i for i in rest if lines[i]["top"] >= boundary
            ]
            if first and second:
                return _xy_cut(
                    first, lines, page_width, page_height, depth + 1
                ) + _xy_cut(
                    second, lines, page_width, page_height, depth + 1
                )
        return sorted(
            indices, key=_reading_key(lines, page_height)
        )
    return _xy_cut(
        first, lines, page_width, page_height, depth + 1
    ) + _xy_cut(
        second, lines, page_width, page_height, depth + 1
    )


def _finalize_ocr_result(
    lines: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    lines.sort(
        key=lambda line: (
            float(line["top"]),
            float(line["left"]),
        )
    )
    metadata = [
        {
            "text": _normalise_recognised_text(line["text"]),
            "confidence": line["confidence"],
            "box": line["box"],
            "pass_count": line.get("pass_count", 1),
            "alternatives": line.get("alternatives", []),
            "needs_review": bool(line.get("needs_review")),
        }
        for line in lines
    ]
    from .layout import rebuild_text as rebuild_ocr_layout

    return rebuild_ocr_layout(metadata), metadata


def ocr_image_bytes(
    image_bytes: bytes,
    *,
    profile: str = "accurate",
) -> tuple[str, list[dict[str, Any]]]:
    """Run Chinese OCR with multi-pass fusion and layout-aware reading order."""
    image = Image.open(BytesIO(image_bytes))
    image = ImageOps.exif_transpose(image).convert("RGB")
    original_size = image.size
    initial_lines = _run_pass(
        image,
        original_size=original_size,
        pass_name="原图",
        source_box=(0, 0, original_size[0], original_size[1]),
    )
    model_crop = _model_crop_box(original_size, initial_lines)
    initial_confidence = (
        sum(float(item["confidence"]) for item in initial_lines)
        / len(initial_lines)
        if initial_lines
        else 0.0
    )
    # PPT/PDF images are normally clean printed slides. One OCR pass is
    # sufficient when the result is already high confidence; this avoids
    # multiplying page processing time by whole-page and line-level passes.
    if (
        profile == "document"
        and len(initial_lines) >= 3
        and initial_confidence >= 0.78
    ):
        return _finalize_ocr_result(initial_lines)
    if model_crop is not None:
        # Keep the model's own outside status-bar detections out of fusion.
        # Expand by a small tolerance so a border line touching the crop is
        # still retained.
        tolerance_x = original_size[0] * 0.004
        tolerance_y = original_size[1] * 0.015
        initial_lines = [
            line
            for line in initial_lines
            if (
                line["right"] >= model_crop[0] - tolerance_x
                and line["left"] <= model_crop[2] + tolerance_x
                and line["bottom"] >= model_crop[1] - tolerance_y
                and line["top"] <= model_crop[3] + tolerance_y
            )
        ]

    passes = [initial_lines] if initial_lines else []
    for tag, variant, source_box in _variants(
        image,
        crop_box_override=model_crop,
        force_enhanced=bool(
            model_crop is not None
            and initial_confidence < 0.82
        ),
    ):
        if tag == "原图":
            continue
        pass_lines = _run_pass(
            variant,
            original_size=original_size,
            pass_name=tag,
            source_box=source_box,
            detection_options=(
                {
                    "box_thresh": 0.35,
                    "unclip_ratio": 1.8,
                    "text_score": 0.35,
                }
                if tag == "增强"
                else None
            ),
        )
        if pass_lines:
            passes.append(pass_lines)
    passes = [lines for lines in passes if lines]
    if not passes:
        return "", []

    lines = _fuse_passes(passes)
    if profile != "document" or initial_confidence < 0.58:
        lines = _refine_lines_with_crop_recognition(
            image,
            lines,
        )
    lines = _drop_short_low_confidence_noise(lines)
    return _finalize_ocr_result(lines)
