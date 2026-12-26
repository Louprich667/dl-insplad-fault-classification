import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.config import OUTPUTS_DIR, SEED
from src.data import get_dataloaders
from src.evaluate import compute_metrics, predict_loader
from src.models import build_model, count_parameters
from src.utils import get_device, save_json, set_seed


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, all_targets, all_preds


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)

        total_loss += loss.item() * images.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, all_targets, all_preds


def run_experiment(cfg: dict) -> dict:
    seed = cfg.get("seed", SEED)
    set_seed(seed)
    device = get_device()

    run_dir = OUTPUTS_DIR / "runs" / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    data = get_dataloaders(
        component=cfg.get("component"),
        img_size=cfg.get("img_size", 224),
        batch_size=cfg.get("batch_size", 32),
        num_workers=cfg.get("num_workers", 2),
        augment=cfg.get("augment", False),
        oversample=cfg.get("oversample", False),
        train_fraction=cfg.get("train_fraction", 1.0),
        noise_std=cfg.get("noise_std", 0.0),
        blur_radius=cfg.get("blur_radius", 0.0),
        label_noise=cfg.get("label_noise", 0.0),
        seed=seed,
    )

    classes = data["classes"]
    model = build_model(
        name=cfg["model"],
        num_classes=len(classes),
        img_size=cfg.get("img_size", 224),
        dropout=cfg.get("dropout", 0.0),
    ).to(device)

    total_params, trainable_params = count_parameters(model)

    if cfg.get("weighted_loss", False):
        criterion = nn.CrossEntropyLoss(weight=data["class_weights"].to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.get("lr", 1e-3),
        weight_decay=cfg.get("weight_decay", 0.0),
    )

    epochs = cfg.get("epochs", 15)
    patience = cfg.get("patience", None)
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history = []

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_true, tr_pred = train_one_epoch(
            model, data["train_loader"], criterion, optimizer, device
        )
        va_loss, va_true, va_pred = evaluate_loss(
            model, data["val_loader"], criterion, device
        )

        tr_m = compute_metrics(tr_true, tr_pred, classes)
        va_m = compute_metrics(va_true, va_pred, classes)

        row = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "train_acc": tr_m["accuracy"],
            "val_acc": va_m["accuracy"],
            "train_bal_acc": tr_m["balanced_accuracy"],
            "val_bal_acc": va_m["balanced_accuracy"],
            "train_macro_f1": tr_m["macro_f1"],
            "val_macro_f1": va_m["macro_f1"],
        }
        history.append(row)

        print(
            f"[{cfg['name']}] Ep {epoch:02d}/{epochs} | "
            f"loss {tr_loss:.3f}/{va_loss:.3f} | "
            f"f1 {tr_m['macro_f1']:.3f}/{va_m['macro_f1']:.3f} | "
            f"bal_acc {va_m['balanced_accuracy']:.3f}"
        )

        if va_m["macro_f1"] > best_val_f1:
            best_val_f1 = va_m["macro_f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), run_dir / "best_model.pt")
        else:
            epochs_no_improve += 1

        if patience is not None and epochs_no_improve >= patience:
            print(f"[{cfg['name']}] Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - start_time

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    best_state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    y_true, y_pred, _ = predict_loader(model, data["val_loader"], device)
    best_val_metrics = compute_metrics(y_true, y_pred, classes)

    summary = {
        "name": cfg["name"],
        "group": cfg.get("group", "other"),
        "model": cfg["model"],
        "component": cfg.get("component") or "all",
        "img_size": cfg.get("img_size", 224),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "train_samples": len(data["train_df"]),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_time_sec": round(elapsed, 2),
        "val_accuracy": best_val_metrics["accuracy"],
        "val_balanced_accuracy": best_val_metrics["balanced_accuracy"],
        "val_macro_f1": best_val_metrics["macro_f1"],
        "val_per_class_f1": best_val_metrics["per_class_f1"],
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "final_train_macro_f1": history[-1]["train_macro_f1"],
        "final_val_macro_f1": history[-1]["val_macro_f1"],
    }
    save_json(summary, run_dir / "summary.json")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    summary = run_experiment(cfg)
    print(
        f"DONE {summary['name']} | best_ep={summary['best_epoch']} | "
        f"val_macro_f1={summary['val_macro_f1']:.4f} | "
        f"val_bal_acc={summary['val_balanced_accuracy']:.4f} | "
        f"time={summary['train_time_sec']}s"
    )


if __name__ == "__main__":
    main()
