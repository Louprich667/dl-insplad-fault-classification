import numpy as np

from src.config import OUTPUTS_DIR
from src.data import load_split_dataframes
from src.evaluate import compute_metrics
from src.utils import save_json


def main():
    train_df, val_df, test_df, classes, label_to_idx = load_split_dataframes(component=None)
    majority_label = train_df["label"].value_counts().idxmax()
    maj_idx = label_to_idx[majority_label]

    val_true = np.array([label_to_idx[c] for c in val_df["label"]])
    val_pred = np.full_like(val_true, maj_idx)
    val_metrics = compute_metrics(val_true, val_pred, classes)

    test_true = np.array([label_to_idx[c] for c in test_df["label"]])
    test_pred = np.full_like(test_true, maj_idx)
    test_metrics = compute_metrics(test_true, test_pred, classes)

    out = {
        "majority_class": majority_label,
        "val": val_metrics,
        "test": test_metrics,
    }
    save_json(out, OUTPUTS_DIR / "trivial_baseline.json")
    print(
        "Trivial baseline (", majority_label, ") | val acc:",
        round(val_metrics["accuracy"], 4),
        "| val macro_f1:",
        round(val_metrics["macro_f1"], 4),
        "| val bal_acc:",
        round(val_metrics["balanced_accuracy"], 4),
    )


if __name__ == "__main__":
    main()
