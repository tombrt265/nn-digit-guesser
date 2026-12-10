from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_digits

DATA_DIR = Path("data")
TRAIN_FILE = DATA_DIR / "train.npz"
TEST_FILE = DATA_DIR / "test.npz"

# A flattened 8x8 image: 64 pixels, row by row, values 0..16 (white..black).
type Image = list[float]
# The digit an image shows, 0..9.
type Label = int


def prepare_split(
    test_fraction: float = 0.2, seed: int = 1337, data_dir: Path | str = DATA_DIR
) -> tuple[int, int]:
    """Load the 8x8 digits from scikit-learn, shuffle them, split them into
    a training and a test set and save both to data_dir.

    Returns (number of training images, number of test images).
    """
    digits = load_digits()  # typed by typings/sklearn, see there
    images: NDArray[np.float64] = digits.images.astype(float) / 16  # shape (1797, 8, 8) values 0.0 .. 1.0
    labels: NDArray[np.int_] = digits.target  # shape (1797,), values 0..9

    order: NDArray[np.int_] = np.random.RandomState(seed).permutation(len(labels))
    images, labels = images[order], labels[order]
    k = int(len(labels) * (1 - test_fraction))

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez(data_dir / TRAIN_FILE.name, images=images[:k], labels=labels[:k])
    np.savez(data_dir / TEST_FILE.name, images=images[k:], labels=labels[k:])
    return k, len(labels) - k


def load_split(path: Path | str) -> tuple[list[Image], list[Label]]:
    """Load a split saved by prepare_split as model-ready Python lists:
    images flattened to 64 floats that are between 0.0 and 1.0, labels as ints."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run `guesser load` first")
    with np.load(path) as f:
        images: NDArray[np.int_] = f["images"]  # shape (n, 8, 8)
        labels: NDArray[np.int_] = f["labels"]  # shape (n,)
    flat: list[Image] = images.reshape(len(images), 64).astype(float).tolist()
    label_list: list[Label] = labels.tolist()
    return flat, label_list


def ascii_lines(image: Image) -> list[str]:
    """A flattened 8x8 image as 8 lines of ASCII art, two characters per
    pixel. Pixel values are 0.0 .. 1.0, i.e. the scikit-learn 0..16 / 16."""
    # Pairs of characters from light (0..2) to dark (15..16).
    ramp = ["..", "::", "==", "**", "##", "€€", "%%", "@@"]
    lines: list[str] = []
    for row in range(8):
        pixels = image[row * 8 : (row + 1) * 8]
        line = ""
        for v in pixels:
            level = round(v * 16)  # 0..16
            line += ramp[min(max((level - 1) // 2, 0), len(ramp) - 1)]
        lines.append(line)
    return lines


def show_image(image: Image) -> None:
    """Print a flattened 8x8 image as ASCII art."""
    for line in ascii_lines(image):
        print(line)


def read_drawing(path: Path | str) -> Image:
    """Read a hand-drawn digit from a text file: 8 lines of 8 characters.
    A space or '.' is an empty pixel (0) and any other character is a
    dark one (1)."""
    lines = Path(path).read_text().splitlines()
    lines = (lines + [""] * 8)[:8]
    image: Image = []
    for line in lines:
        for ch in line.ljust(8)[:8]:
            image.append(0.0 if ch in " ." else 1.0)
    return image
