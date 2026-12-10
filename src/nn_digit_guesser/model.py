from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor, nn

from nn_digit_guesser.data import Image, Label

NUM_INPUTS = 64
NUM_CLASSES = 10


class MLP(nn.Module):
    """A multi-layer perceptron with ReLU hidden layers and linear output."""

    def __init__(self, input_size: int, layer_sizes: Sequence[int]) -> None:
        super().__init__()
        sizes = [input_size] + list(layer_sizes)
        self.sizes: list[int] = sizes
        self.layers = nn.ModuleList(
            nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)


type Scores = list[float]


class ModelFile(TypedDict):
    """The checkpoint layout written by save_model and read by load_model."""

    layer_sizes: list[int]
    state_dict: dict[str, Tensor]


def layer_sizes(model: MLP) -> list[int]:
    """Input size followed by the output size of every layer."""
    return list(model.sizes)


def new_model(hidden_layers: Sequence[int] = (16, 16)) -> MLP:
    """64 pixels in -> hidden ReLU layers -> one score per digit out."""
    return MLP(NUM_INPUTS, list(hidden_layers) + [NUM_CLASSES])


def scores(model: MLP, image: Image) -> Scores:
    """The model's raw score for each digit 0..9 as plain floats."""
    with torch.no_grad():
        return model(torch.tensor(image)).tolist()


def predict(model: MLP, image: Image) -> Label:
    with torch.no_grad():
        return int(torch.tensor(scores(model, image)).argmax())


def accuracy(model: MLP, images: Sequence[Image], labels: Sequence[Label]) -> float:
    with torch.no_grad():
        preds = model(torch.tensor(images)).argmax(dim=1)
    return (preds == torch.tensor(labels)).float().mean().item()


def save_model(model: MLP, path: Path | str = "model.pt") -> None:
    """Write the layer sizes and the state dict (weights and biases) with torch.save."""
    data: ModelFile = {
        "layer_sizes": layer_sizes(model),
        "state_dict": model.state_dict(),
    }
    torch.save(data, path)


def load_model(path: Path | str = "model.pt") -> MLP:
    """Rebuild an MLP with the saved layer sizes and load the weights into it."""
    data: ModelFile = torch.load(path, map_location="cpu", weights_only=True)
    sizes = data["layer_sizes"]
    model = MLP(sizes[0], sizes[1:])
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model
