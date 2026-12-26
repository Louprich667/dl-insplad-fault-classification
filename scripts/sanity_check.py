import math

import torch
import torch.nn as nn

from src.config import OUTPUTS_DIR, SEED
from src.data import get_dataloaders
from src.models import SimpleCNN
from src.utils import get_device, save_json, set_seed


def main():
    set_seed(SEED)
    device = get_device()
    data = get_dataloaders(component="glass-insulator", img_size=224, batch_size=16, num_workers=0)
    images, targets = next(iter(data["train_loader"]))
    images = images.to(device)
    targets = targets.to(device)

    model = SimpleCNN(num_classes=len(data["classes"])).to(device)
    criterion = nn.CrossEntropyLoss()

    model.eval()
    with torch.no_grad():
        init_loss = criterion(model(images), targets).item()

    expected_loss = math.log(len(data["classes"]))
    print(f"Initial loss: {init_loss:.4f} (expected ~ln({len(data['classes'])}) = {expected_loss:.4f})")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for step in range(1, 101):
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        if step in (1, 25, 50, 100):
            acc = (logits.argmax(dim=1) == targets).float().mean().item()
            print(f"Overfit step {step:3d} | loss={loss.item():.4f} | acc={acc:.3f}")

    final_acc = (model(images).argmax(dim=1) == targets).float().mean().item()
    save_json(
        {
            "component": "glass-insulator",
            "initial_loss": round(init_loss, 4),
            "expected_initial_loss": round(expected_loss, 4),
            "overfit_final_loss": round(loss.item(), 4),
            "overfit_final_acc": round(final_acc, 4),
        },
        OUTPUTS_DIR / "sanity_overfit.json",
    )


if __name__ == "__main__":
    main()
