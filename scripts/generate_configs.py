import yaml

from src.config import CONFIGS_DIR

BASE = {
    "component": None,
    "img_size": 224,
    "batch_size": 32,
    "num_workers": 0,
    "epochs": 8,
    "lr": 0.001,
    "weight_decay": 0.0,
    "dropout": 0.0,
    "augment": False,
    "weighted_loss": False,
    "oversample": False,
    "train_fraction": 1.0,
    "noise_std": 0.0,
    "blur_radius": 0.0,
    "label_noise": 0.0,
    "patience": 4,
    "seed": 42,
}

EXPERIMENTS = [
    {"name": "02_arch_mlp", "group": "architectures", "model": "mlp", "lr": 0.0001, "epochs": 12, "patience": 5},
    {"name": "03_arch_cnn", "group": "architectures", "model": "cnn", "lr": 0.001, "epochs": 12, "patience": 5},
    {"name": "04_arch_resnet18_frozen", "group": "architectures", "model": "resnet18_frozen", "lr": 0.001, "epochs": 12, "patience": 5},
    {"name": "05_arch_resnet18_finetune", "group": "architectures", "model": "resnet18_finetune", "lr": 0.0001, "epochs": 12, "patience": 5},
    {"name": "06_reg_none", "group": "regularization", "model": "resnet18_finetune", "lr": 0.0001, "epochs": 8, "patience": None},
    {"name": "07_reg_dropout", "group": "regularization", "model": "resnet18_finetune", "lr": 0.0001, "epochs": 8, "patience": None, "dropout": 0.5},
    {"name": "08_reg_weight_decay", "group": "regularization", "model": "resnet18_finetune", "lr": 0.0001, "epochs": 8, "patience": None, "weight_decay": 0.01},
    {"name": "09_reg_augment", "group": "regularization", "model": "resnet18_finetune", "lr": 0.0001, "epochs": 8, "patience": None, "augment": True},
    {"name": "10_reg_combined", "group": "regularization", "model": "resnet18_finetune", "lr": 0.0001, "epochs": 8, "patience": 4, "dropout": 0.3, "weight_decay": 0.001, "augment": True},
    {"name": "11_size_cnn_10", "group": "data_size", "model": "cnn", "lr": 0.001, "train_fraction": 0.10},
    {"name": "12_size_cnn_25", "group": "data_size", "model": "cnn", "lr": 0.001, "train_fraction": 0.25},
    {"name": "13_size_cnn_50", "group": "data_size", "model": "cnn", "lr": 0.001, "train_fraction": 0.50},
    {"name": "14_size_resnet_10", "group": "data_size", "model": "resnet18_finetune", "lr": 0.0001, "train_fraction": 0.10},
    {"name": "15_size_resnet_25", "group": "data_size", "model": "resnet18_finetune", "lr": 0.0001, "train_fraction": 0.25},
    {"name": "16_size_resnet_50", "group": "data_size", "model": "resnet18_finetune", "lr": 0.0001, "train_fraction": 0.50},
    {"name": "17_qual_noise", "group": "data_quality", "model": "resnet18_finetune", "lr": 0.0001, "noise_std": 0.25},
    {"name": "18_qual_blur", "group": "data_quality", "model": "resnet18_finetune", "lr": 0.0001, "blur_radius": 3.0},
    {"name": "19_qual_res64", "group": "data_quality", "model": "resnet18_finetune", "lr": 0.0001, "img_size": 64},
    {"name": "20_qual_res128", "group": "data_quality", "model": "resnet18_finetune", "lr": 0.0001, "img_size": 128},
    {"name": "21_qual_labelnoise10", "group": "data_quality", "model": "resnet18_finetune", "lr": 0.0001, "label_noise": 0.10},
    {"name": "22_qual_labelnoise30", "group": "data_quality", "model": "resnet18_finetune", "lr": 0.0001, "label_noise": 0.30},
    {"name": "23_imb_cnn_weighted", "group": "imbalance", "model": "cnn", "lr": 0.001, "weighted_loss": True},
    {"name": "24_imb_cnn_oversample", "group": "imbalance", "model": "cnn", "lr": 0.001, "oversample": True},
    {"name": "25_imb_resnet_weighted", "group": "imbalance", "model": "resnet18_finetune", "lr": 0.0001, "weighted_loss": True},
    {"name": "26_imb_resnet_oversample", "group": "imbalance", "model": "resnet18_finetune", "lr": 0.0001, "oversample": True},
]


def main():
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    for exp in EXPERIMENTS:
        cfg = dict(BASE)
        cfg.update(exp)
        path = CONFIGS_DIR / f"{cfg['name']}.yaml"
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Generated {len(EXPERIMENTS)} config files in {CONFIGS_DIR}")


if __name__ == "__main__":
    main()
