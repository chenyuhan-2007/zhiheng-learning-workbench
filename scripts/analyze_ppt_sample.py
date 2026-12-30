from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard.data_io import extract_file_text
from studyguard.knowledge import extract_knowledge_from_structure


def main() -> None:
    parser = argparse.ArgumentParser(
        description="检查PPT/类PPT课件的逐页结构和知识候选"
    )
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
    )
    args = parser.parse_args()

    text, source_type, pages = extract_file_text(
        args.file.name, args.file.read_bytes()
    )
    candidates = extract_knowledge_from_structure(pages)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.file.stem
    structure_path = args.output_dir / f"{stem}_structure.json"
    candidates_path = args.output_dir / f"{stem}_knowledge_candidates.csv"
    structure_path.write_text(
        json.dumps(
            {
                "file": str(args.file),
                "source_type": source_type,
                "page_count": len(pages),
                "pages": pages,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(candidates).to_csv(
        candidates_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(
        json.dumps(
            {
                "source_type": source_type,
                "page_count": len(pages),
                "candidate_count": len(candidates),
                "structure_path": str(structure_path),
                "candidates_path": str(candidates_path),
                "first_pages": [
                    {
                        "page": page["page"],
                        "title": page.get("title"),
                        "block_count": page.get("block_count"),
                    }
                    for page in pages[:5]
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
