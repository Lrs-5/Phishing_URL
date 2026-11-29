"""Download the public Kaggle dataset using kagglehub (Kaggle account may be required)."""
from pathlib import Path
import shutil
import sys

DATASET = "taruntiwarihp/phishing-site-urls"
ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "raw"

try:
    import kagglehub
except ImportError:
    raise SystemExit("Install dependencies first: pip install -r requirements.txt")

print(f"Downloading Kaggle dataset: {DATASET}")
source = Path(kagglehub.dataset_download(DATASET))
DEST.mkdir(parents=True, exist_ok=True)
csvs = list(source.rglob("*.csv"))
if not csvs:
    raise SystemExit(f"No CSV file found in downloaded dataset directory: {source}")
for item in csvs:
    target = DEST / item.name
    shutil.copy2(item, target)
    print(f"Copied: {target}")
print("Dataset download complete. Next run: python train.py")
