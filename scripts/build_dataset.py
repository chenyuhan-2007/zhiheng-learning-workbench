import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studyguard.config import PAIRS_PATH
from studyguard.dataset import write_pairs_csv


if __name__ == "__main__":
    frame = write_pairs_csv()
    print(f"已生成 {PAIRS_PATH}，共 {len(frame)} 条样本。")
    print(frame.groupby(["split", "label"]).size().to_string())
