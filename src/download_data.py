"""
Download the COVID-19 chest X-ray dataset from Kaggle into data/raw/.

Usage (from the project root):

    python src/download_data.py

The dataset is fetched with `kagglehub`. If Kaggle asks for credentials,
create an API token (Kaggle -> Settings -> API -> Create New Token) and
place the downloaded kaggle.json in:

    Windows:      C:\\Users\\<you>\\.kaggle\\kaggle.json
    macOS/Linux:  ~/.kaggle/kaggle.json

Alternatively, download the ZIP manually from
https://www.kaggle.com/datasets/sid321axn/covid-cxr-image-dataset-research
and extract it into data/raw/.
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASS_FOLDERS, DATA_DIR, KAGGLE_DATASET  # noqa: E402
from data import find_class_root, count_images  # noqa: E402


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    existing = find_class_root(DATA_DIR)
    if existing is not None:
        print(f"Dataset already present in {existing}")
        print(count_images(existing))
        return

    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run: pip install -r requirements.txt")

    print(f"Downloading '{KAGGLE_DATASET}' from Kaggle ...")
    cache_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))

    source = find_class_root(cache_path)
    if source is None:
        sys.exit(f"Could not find the folders {CLASS_FOLDERS} inside {cache_path}")

    target = DATA_DIR / source.name
    print(f"Copying images to {target} ...")
    shutil.copytree(source, target, dirs_exist_ok=True)

    print("Done. Images per class:")
    for folder, n in count_images(target).items():
        print(f"  {folder:<7} {n}")


if __name__ == "__main__":
    main()
