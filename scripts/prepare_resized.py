from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image

from src.config import DATA_DIR, OUTPUTS_DIR, PROJECT_DIR

RESIZED_DIR = PROJECT_DIR / "data" / "resized_224"


def resize_one(rel_path: str):
    src = DATA_DIR / rel_path
    dst = RESIZED_DIR / rel_path
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im.convert("RGB").resize((224, 224), Image.BILINEAR).save(dst, quality=95)


def main():
    df = pd.read_csv(OUTPUTS_DIR / "splits.csv")
    paths = df["rel_path"].tolist()
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(resize_one, paths))
    print("Pre-resized", len(paths), "images into", RESIZED_DIR)


if __name__ == "__main__":
    main()
