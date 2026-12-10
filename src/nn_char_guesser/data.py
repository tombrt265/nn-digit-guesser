import shutil
from pathlib import Path

import torch
from torch import Tensor
from torchvision import datasets

DATA_DIR = Path("data")
SPLITS = ("train", "test")

# EMNIST "balanced": 47 classes, index = label. Some letters share a class
# with their upper-case form (c, i, j, k, l, m, o, p, s, u, v, w, x, y, z).
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
NUM_CLASSES = len(CLASSES)
IMAGE_SIZE = 28


def split_file(split: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / f"{split}.pt"


def download(data_dir: Path = DATA_DIR) -> dict[str, int]:
    """Fetch EMNIST balanced, fix its orientation and store each split as one
    uint8 tensor file. Returns the number of images per split."""
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = data_dir / "raw"
    counts: dict[str, int] = {}
    try:
        for split in SPLITS:
            ds = datasets.EMNIST(
                str(raw), split="balanced", train=split == "train", download=True
            )
            # torchvision stores the images transposed.
            images = ds.data.transpose(1, 2).contiguous()  # (n, 28, 28) uint8
            torch.save(
                {"images": images, "labels": ds.targets}, split_file(split, data_dir)
            )
            counts[split] = len(images)
    finally:
        shutil.rmtree(raw, ignore_errors=True)
    return counts


def load_split(split: str, data_dir: Path = DATA_DIR) -> tuple[Tensor, Tensor]:
    """(images uint8 (n, 28, 28), labels int64 (n,))."""
    path = split_file(split, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run `charguesser download` first")
    data = torch.load(path, weights_only=True)
    return data["images"], data["labels"]


def preprocess(images: Tensor) -> Tensor:
    """uint8 (n, 28, 28) -> float (n, 1, 28, 28), 0.0 (background) .. 1.0 (ink).

    This is the single entry point for model input, so reading handwriting from
    a photo later only has to produce a 28x28 uint8 array, white ink on black.
    """
    return images.float().div(255).unsqueeze(1)


def ascii_lines(image: Tensor) -> list[str]:
    """A (28, 28) uint8 image as 28 lines of text, two characters per pixel."""
    ramp = " .:-=+*#%@"
    return [
        "".join(ramp[int(v) * (len(ramp) - 1) // 255] * 2 for v in row)
        for row in image.tolist()
    ]
