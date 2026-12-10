from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor, nn

from nn_char_guesser.data import CLASSES, NUM_CLASSES


class CharCNN(nn.Module):
    """Two conv blocks and a small classifier. Input (n, 1, 28, 28), output
    one raw score (logit) per class."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.features(x))


class Checkpoint(TypedDict):
    classes: str
    state_dict: dict[str, Tensor]


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_model(model: CharCNN, path: Path) -> None:
    ckpt: Checkpoint = {"classes": CLASSES, "state_dict": model.state_dict()}
    torch.save(ckpt, path)


def load_model(path: Path, device: torch.device | None = None) -> CharCNN:
    ckpt: Checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["classes"] != CLASSES:
        raise ValueError(f"{path} was trained for different classes")
    model = CharCNN()
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device or pick_device()).eval()


@torch.no_grad()
def predict_logits(model: CharCNN, x: Tensor, batch_size: int = 2048) -> Tensor:
    """Logits (n, NUM_CLASSES) on the CPU for preprocessed images x."""
    device = next(model.parameters()).device
    out = [
        model(x[i : i + batch_size].to(device)).cpu()
        for i in range(0, len(x), batch_size)
    ]
    return torch.cat(out)
