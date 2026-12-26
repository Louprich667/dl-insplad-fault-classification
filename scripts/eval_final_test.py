import json

from src.config import OUTPUTS_DIR, RESULTS_DIR
from src.evaluate import evaluate_run, plot_misclassified
from src.utils import save_json

SELECTED_RUNS = [
    "02_arch_mlp",
    "03_arch_cnn",
    "04_arch_resnet18_frozen",
    "05_arch_resnet18_finetune",
    "09_reg_augment",
    "25_imb_resnet_weighted",
]


def main():
    with open(OUTPUTS_DIR / "trivial_baseline.json", "r", encoding="utf-8") as f:
        trivial = json.load(f)

    results = [
        {
            "run_name": "00_trivial_baseline",
            "model": "majority_class",
            "accuracy": trivial["test"]["accuracy"],
            "balanced_accuracy": trivial["test"]["balanced_accuracy"],
            "macro_f1": trivial["test"]["macro_f1"],
            "per_class_f1": trivial["test"]["per_class_f1"],
        }
    ]

    for name in SELECTED_RUNS:
        run_dir = OUTPUTS_DIR / "runs" / name
        metrics, split_df, y_true, y_pred, classes = evaluate_run(run_dir, split_name="test")
        results.append(
            {
                "run_name": name,
                "model": metrics["model"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "per_class_f1": metrics["per_class_f1"],
            }
        )
        print(
            f"TEST {name:28s} | acc={metrics['accuracy']:.4f} | "
            f"bal_acc={metrics['balanced_accuracy']:.4f} | macro_f1={metrics['macro_f1']:.4f} | "
            f"per_class={ {k: round(v, 3) for k, v in metrics['per_class_f1'].items()} }"
        )
        if name == "09_reg_augment":
            plot_misclassified(
                split_df,
                y_true,
                y_pred,
                classes,
                RESULTS_DIR / "test_misclassified_best.png",
                max_per_class=4,
            )

    save_json({"test_results": results}, OUTPUTS_DIR / "final_test_results.json")


if __name__ == "__main__":
    main()
