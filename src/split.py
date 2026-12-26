import hashlib
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DATA_DIR, OUTPUTS_DIR, SEED

LABEL_MAP = {
    "normal": "good",
    "corrosão": "rust",
    "good": "good",
    "rust": "rust",
    "missing-cap": "missing-cap",
    "bird-nest": "bird-nest",
}

PHOTO_RE = re.compile(r"(\d{2}-\d{2}-(\d{4})_DJI_\d+)")


def collect_original_images(data_dir: Path) -> pd.DataFrame:
    rows = []
    for label_dir in sorted(data_dir.glob("*/*/*")):
        if not label_dir.is_dir():
            continue
        component = label_dir.parts[-3]
        raw_label = label_dir.parts[-1]
        label = LABEL_MAP.get(raw_label, raw_label)

        jpg_files = sorted(label_dir.glob("*.jpg"))
        stems = {p.stem for p in jpg_files}

        for img_path in jpg_files:
            parts = img_path.stem.rsplit("_", 1)
            is_aug = len(parts) == 2 and parts[1].isdigit() and parts[0] in stems
            if is_aug:
                continue

            match = PHOTO_RE.search(img_path.name)
            photo_id = match.group(1) if match else img_path.stem
            year = match.group(2) if match else "unknown"
            md5 = hashlib.md5(img_path.read_bytes()).hexdigest()

            rows.append({
                "rel_path": img_path.relative_to(data_dir).as_posix(),
                "component": component,
                "label": label,
                "photo_id": photo_id,
                "year": year,
                "md5": md5,
            })

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["md5"]).reset_index(drop=True)
    return df


def make_splits(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    strat_key = df["component"] + "__" + df["label"]
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)

    df["split"] = ""
    for fold, (_, val_idx) in enumerate(splitter.split(df, strat_key, groups=df["photo_id"])):
        if fold < 14:
            df.loc[val_idx, "split"] = "train"
        elif fold < 17:
            df.loc[val_idx, "split"] = "val"
        else:
            df.loc[val_idx, "split"] = "test"

    return df.drop(columns=["md5"])


def main():
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = collect_original_images(DATA_DIR)
    df = make_splits(df)

    out_path = OUTPUTS_DIR / "splits.csv"
    df.to_csv(out_path, index=False)

    print("Saved:", out_path)
    print("Total images:", len(df))
    print(df["split"].value_counts())

    train_photos = set(df[df["split"] == "train"]["photo_id"])
    val_photos = set(df[df["split"] == "val"]["photo_id"])
    test_photos = set(df[df["split"] == "test"]["photo_id"])
    print("Overlap train/val:", len(train_photos & val_photos))
    print("Overlap train/test:", len(train_photos & test_photos))
    print("Overlap val/test:", len(val_photos & test_photos))


if __name__ == "__main__":
    main()
