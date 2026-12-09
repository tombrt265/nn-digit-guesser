import json
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

from nn_digit_guesser.data import Image, Label
from nn_digit_guesser.micrograd.nn import MLP

NUM_INPUTS = 64
NUM_CLASSES = 10

# One raw score per digit 0..9; the highest one is the guess.
type Scores = list[float]


class ModelFile(TypedDict):
    """The JSON layout written by save_model and read by load_model."""

    layer_sizes: list[int]
    parameters: list[float]


def new_model(hidden_layers: Sequence[int] = (16, 16)) -> MLP:
    """64 pixels in -> hidden ReLU layers -> one score per digit out."""
    return MLP(NUM_INPUTS, list(hidden_layers) + [NUM_CLASSES])


def scores(model: MLP, image: Image) -> Scores:
    """The model's raw score for each digit 0..9 as plain floats."""
    return [s.data for s in model(image)]


def predict(model: MLP, image: Image) -> Label:
    s = scores(model, image)
    return max(range(NUM_CLASSES), key=lambda j: s[j])


def accuracy(model: MLP, images: Sequence[Image], labels: Sequence[Label]) -> float:
    correct = sum(predict(model, x) == y for x, y in zip(images, labels))
    return correct / len(labels)


def layer_sizes(model: MLP) -> list[int]:
    """[64, 16, 16, 10] for the default model."""
    return [len(model.layers[0].neurons[0].w)] + [len(l.neurons) for l in model.layers]


def save_model(model: MLP, path: Path | str = "model.json") -> None:
    """Write the layer sizes and every weight and bias to a JSON file."""
    data: ModelFile = {
        "layer_sizes": layer_sizes(model),
        "parameters": [p.data for p in model.parameters()],
    }
    with open(path, "w") as f:
        json.dump(data, f)


def load_model(path: Path | str = "model.json") -> MLP:
    """Rebuild an MLP with the saved layer sizes and copy the weights in."""
    with open(path) as f:
        data: ModelFile = json.load(f)
    sizes = data["layer_sizes"]
    model = MLP(sizes[0], sizes[1:])
    params = model.parameters()
    if len(params) != len(data["parameters"]):
        raise ValueError(
            f"{path} has {len(data['parameters'])} parameters, "
            f"but a {sizes} network needs {len(params)}"
        )
    for p, value in zip(params, data["parameters"]):
        p.data = value
    return model
