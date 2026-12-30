from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard.ocr import ocr_image_bytes


RAW_DIR = ROOT / "data" / "handwritten_notes" / "raw"
OUT_DIR = ROOT / "data" / "handwritten_notes" / "ocr"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    page_rows: list[dict[str, object]] = []
    annotation_rows: list[dict[str, object]] = []
    images = sorted(
        path
        for path in RAW_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    for index, image_path in enumerate(images, start=1):
        text, metadata = ocr_image_bytes(image_path.read_bytes())
        confidences = [
            float(item.get("confidence", 0.0)) for item in metadata
        ]
        average_confidence = (
            sum(confidences) / len(confidences) if confidences else 0.0
        )
        low_confidence_count = sum(
            confidence < 0.75 for confidence in confidences
        )
        page_id = image_path.stem
        (OUT_DIR / f"{page_id}.txt").write_text(text, encoding="utf-8")
        (OUT_DIR / f"{page_id}.json").write_text(
            json.dumps(
                {
                    "image": image_path.name,
                    "average_confidence": round(average_confidence, 4),
                    "low_confidence_count": low_confidence_count,
                    "lines": metadata,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        page_rows.append(
            {
                "page_id": page_id,
                "image": image_path.name,
                "line_count": len(metadata),
                "average_confidence": round(average_confidence, 4),
                "low_confidence_lines": low_confidence_count,
                "status": "待人工校对",
            }
        )
        for line_index, item in enumerate(metadata, start=1):
            line_text = str(item.get("text") or "").strip()
            if len(line_text) < 6:
                continue
            annotation_rows.append(
                {
                    "group_id": f"handwrite_{page_id}_L{line_index:02d}",
                    "textbook": "",
                    "note": line_text,
                    "label": "",
                    "diff_type": "",
                    "split": "",
                    "augmentation": f"真实手写笔记-{image_path.stem}",
                    "source_page": image_path.name,
                    "ocr_confidence": round(
                        float(item.get("confidence", 0.0)), 4
                    ),
                    "reviewed": "否",
                }
            )

    with (OUT_DIR / "ocr_pages.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "page_id",
                "image",
                "line_count",
                "average_confidence",
                "low_confidence_lines",
                "status",
            ],
        )
        writer.writeheader()
        writer.writerows(page_rows)

    with (OUT_DIR / "annotation_template.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "group_id",
                "textbook",
                "note",
                "label",
                "diff_type",
                "split",
                "augmentation",
                "source_page",
                "ocr_confidence",
                "reviewed",
            ],
        )
        writer.writeheader()
        writer.writerows(annotation_rows)

    print(f"已处理 {len(page_rows)} 张照片，生成 {len(annotation_rows)} 条待校对行。")


if __name__ == "__main__":
    main()
