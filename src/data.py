from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src.config import DATA_DIR, OUTPUTS_DIR, PROJECT_DIR, SEED

RESIZED_224_DIR = PROJECT_DIR / "data" / "resized_224"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class AddGaussianNoise:
    def __init__(self, std: float = 0.2):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)


class ApplyGaussianBlur:
    def __init__(self, radius: float = 3.0):
        self.radius = radius

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.filter(ImageFilter.GaussianBlur(radius=self.radius))


def build_transforms(
    img_size: int = 224,
    augment: bool = False,
    noise_std: float = 0.0,
    blur_radius: float = 0.0,
):
    train_ops = [transforms.Resize((img_size, img_size))]
    if blur_radius > 0:
        train_ops.append(ApplyGaussianBlur(blur_radius))
    if augment:
        train_ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ])
    train_ops.append(transforms.ToTensor())
    if noise_std > 0:
        train_ops.append(AddGaussianNoise(noise_std))
    train_ops.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))

    eval_ops = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


class InsPLADDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path, label_to_idx: dict, transform=None):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.data_dir / row["rel_path"]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = self.label_to_idx[row["label"]]
        return img, target


def load_split_dataframes(
    component: str | None = None,
    train_fraction: float = 1.0,
    label_noise: float = 0.0,
    seed: int = SEED,
):
    df = pd.read_csv(OUTPUTS_DIR / "splits.csv")
    if component is not None:
        df = df[df["component"] == component].reset_index(drop=True)

    classes = sorted(df["label"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if 0.0 < train_fraction < 1.0:
        train_df, _ = train_test_split(
            train_df,
            train_size=train_fraction,
            stratify=train_df["label"],
            random_state=seed,
        )
        train_df = train_df.reset_index(drop=True)

    if label_noise > 0.0:
        rng = np.random.default_rng(seed)
        n_flip = int(len(train_df) * label_noise)
        flip_indices = rng.choice(len(train_df), size=n_flip, replace=False)
        for i in flip_indices:
            current = train_df.loc[i, "label"]
            others = [c for c in classes if c != current]
            train_df.loc[i, "label"] = rng.choice(others)

    return train_df, val_df, test_df, classes, label_to_idx


def compute_class_weights(train_df: pd.DataFrame, classes: list[str]) -> torch.Tensor:
    counts = train_df["label"].value_counts()
    total = len(train_df)
    n_classes = len(classes)
    weights = [total / (n_classes * counts[c]) for c in classes]
    return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    component: str | None = None,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    augment: bool = False,
    oversample: bool = False,
    train_fraction: float = 1.0,
    noise_std: float = 0.0,
    blur_radius: float = 0.0,
    label_noise: float = 0.0,
    seed: int = SEED,
):
    train_df, val_df, test_df, classes, label_to_idx = load_split_dataframes(
        component=component,
        train_fraction=train_fraction,
        label_noise=label_noise,
        seed=seed,
    )

    train_tf, eval_tf = build_transforms(
        img_size=img_size,
        augment=augment,
        noise_std=noise_std,
        blur_radius=blur_radius,
    )

    img_root = RESIZED_224_DIR if (img_size <= 224 and RESIZED_224_DIR.exists()) else DATA_DIR
    train_ds = InsPLADDataset(train_df, img_root, label_to_idx, transform=train_tf)
    val_ds = InsPLADDataset(val_df, img_root, label_to_idx, transform=eval_tf)
    test_ds = InsPLADDataset(test_df, img_root, label_to_idx, transform=eval_tf)

    persist = num_workers > 0
    if oversample:
        counts = train_df["label"].value_counts().to_dict()
        sample_weights = [1.0 / counts[lbl] for lbl in train_df["label"]]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=persist,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=persist,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persist,
    )

    class_weights = compute_class_weights(train_df, classes)
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "classes": classes,
        "class_weights": class_weights,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }
