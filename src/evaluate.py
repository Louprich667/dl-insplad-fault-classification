import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)

from src.config import DATA_DIR, OUTPUTS_DIR, RESULTS_DIR, SEED
from src.data import get_dataloaders
from src.models import build_model
from src.utils import get_device, save_json, set_seed


def compute_metrics(y_true, y_pred, classes: list[str]) -> dict:
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_f1 = f1_score(
        y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1": float(macro_f1),
        "per_class_f1": {c: float(v) for c, v in zip(classes, per_class_f1)},
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []
    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.tolist())
        all_probs.extend(probs.cpu().tolist())
    return np.array(all_targets), np.array(all_preds), np.array(all_probs)


def plot_confusion_matrix(cm, classes: list[str], title: str, out_path: Path):
    import matplotlib.pyplot as plt

    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    thresh = cm_arr.max() / 2.0 if cm_arr.max() > 0 else 0.5
    for i in range(len(classes)):
        for j in range(len(classes)):
            color = "white" if cm_arr[i, j] > thresh else "black"
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_misclassified(df: pd.DataFrame, y_true, y_pred, classes: list[str], out_path: Path, max_per_class: int = 3):
    import matplotlib.pyplot as plt

    wrong_idx = np.where(y_true != y_pred)[0]
    chosen = []
    for cls_idx in range(len(classes)):
        cls_wrong = [i for i in wrong_idx if y_true[i] == cls_idx]
        chosen.extend(cls_wrong[:max_per_class])

    if not chosen:
        return

    n_cols = 4
    n_rows = int(np.ceil(len(chosen) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows))
    axes = np.atleast_2d(axes)

    for ax in axes.flat:
        ax.axis("off")

    for k, idx in enumerate(chosen):
        ax = axes.flat[k]
        row = df.iloc[idx]
        img = Image.open(DATA_DIR / row["rel_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(
            f"Réel: {classes[y_true[idx]]}\nPrédit: {classes[y_pred[idx]]}\n({row['component']})",
            fontsize=8,
        )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_run(run_dir: Path, split_name: str = "test"):
    with open(run_dir / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", SEED))
    device = get_device()

    data = get_dataloaders(
        component=cfg.get("component"),
        img_size=cfg.get("img_size", 224),
        batch_size=cfg.get("batch_size", 32),
        num_workers=cfg.get("num_workers", 2),
        seed=cfg.get("seed", SEED),
    )

    classes = data["classes"]
    loader = data[f"{split_name}_loader"]
    split_df = data[f"{split_name}_df"]

    model = build_model(
        name=cfg["model"],
        num_classes=len(classes),
        img_size=cfg.get("img_size", 224),
        dropout=cfg.get("dropout", 0.0),
    ).to(device)
    state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)

    y_true, y_pred, _ = predict_loader(model, loader, device)
    metrics = compute_metrics(y_true, y_pred, classes)
    metrics["run_name"] = cfg["name"]
    metrics["model"] = cfg["model"]
    metrics["split"] = split_name

    save_json(metrics, run_dir / f"metrics_{split_name}.json")
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        classes,
        f"{cfg['name']} ({split_name})",
        RESULTS_DIR / f"cm_{cfg['name']}_{split_name}.png",
    )
    return metrics, split_df, y_true, y_pred, classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    args = parser.parse_args()

    metrics, _, _, _, _ = evaluate_run(Path(args.run_dir), split_name=args.split)
    print(metrics["run_name"], "|", args.split, "| macro_f1:", round(metrics["macro_f1"], 4), "| bal_acc:", round(metrics["balanced_accuracy"], 4), "| acc:", round(metrics["accuracy"], 4))


if __name__ == "__main__":
    main()
