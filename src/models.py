import torch.nn as nn
from torchvision import models


class SimpleMLP(nn.Module):
    def __init__(self, num_classes: int, img_size: int = 224, dropout: float = 0.0):
        super().__init__()
        in_features = 3 * img_size * img_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_resnet18(num_classes: int, freeze_backbone: bool = False, dropout: float = 0.0) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(name: str, num_classes: int, img_size: int = 224, dropout: float = 0.0) -> nn.Module:
    if name == "mlp":
        return SimpleMLP(num_classes=num_classes, img_size=img_size, dropout=dropout)
    if name == "cnn":
        return SimpleCNN(num_classes=num_classes, dropout=dropout)
    if name == "resnet18_frozen":
        return build_resnet18(num_classes=num_classes, freeze_backbone=True, dropout=dropout)
    if name == "resnet18_finetune":
        return build_resnet18(num_classes=num_classes, freeze_backbone=False, dropout=dropout)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
