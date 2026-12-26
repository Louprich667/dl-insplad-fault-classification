import matplotlib.pyplot as plt
import numpy as np

from src.config import RESULTS_DIR
from src.data import IMAGENET_MEAN, IMAGENET_STD, get_dataloaders


def main():
    data = get_dataloaders(component="glass-insulator", img_size=224, batch_size=8, num_workers=0, augment=True)
    images, targets = next(iter(data["train_loader"]))
    classes = data["classes"]

    mean = np.array(IMAGENET_MEAN).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD).reshape(1, 1, 3)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i, ax in enumerate(axes.flat):
        img = images[i].permute(1, 2, 0).numpy()
        img = np.clip(img * std + mean, 0.0, 1.0)
        ax.imshow(img)
        ax.set_title(classes[targets[i].item()])
        ax.axis("off")

    plt.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "sample_batch.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Batch shape:", tuple(images.shape), "| targets:", targets.tolist(), "| saved:", out)


if __name__ == "__main__":
    main()
