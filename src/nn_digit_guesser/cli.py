import random
from pathlib import Path
from typing import Annotated

import typer

from nn_digit_guesser.browse import browse as browse_images
from nn_digit_guesser.browse import view as view_images
from nn_digit_guesser.data import (
    DATA_DIR,
    TEST_FILE,
    TRAIN_FILE,
    Image,
    Label,
    load_split,
    prepare_split,
    read_drawing,
)
from nn_digit_guesser.evaluate import evaluate, guess
from nn_digit_guesser.micrograd.nn import MLP
from nn_digit_guesser.model import load_model, predict, save_model
from nn_digit_guesser.train import train as train_model

app = typer.Typer(
    help="Train a micrograd neural network to guess handwritten 8x8 digits.",
    no_args_is_help=True,
)

ModelPath = Annotated[Path, typer.Option("--model", "-m", help="Model file.")]


def _load(path: Path) -> tuple[list[Image], list[Label]]:
    try:
        return load_split(path)
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)


def _model(path: Path) -> MLP:
    if not path.exists():
        typer.echo(f"{path} not found, run `guesser train` first", err=True)
        raise typer.Exit(1)
    return load_model(path)


@app.command()
def load(
    test_fraction: Annotated[
        float,
        typer.Option(min=0.05, max=0.95, help="Share of images kept for testing."),
    ] = 0.2,
    seed: Annotated[
        int, typer.Option(help="Seed for the shuffle before splitting.")
    ] = 1337,
    data_dir: Annotated[
        Path, typer.Option(help="Where to write the split.")
    ] = DATA_DIR,
) -> None:
    """Load the digits data set and split it into a training and a test set."""
    n_train, n_test = prepare_split(test_fraction, seed, data_dir)
    typer.echo(f"wrote {n_train} training images to {data_dir / TRAIN_FILE.name}")
    typer.echo(f"wrote {n_test} test images to {data_dir / TEST_FILE.name}")


@app.command()
def view(
    split: Annotated[
        str,
        typer.Argument(help="Which set to look at: train or test."),
    ] = "train",
    digit: Annotated[
        int | None,
        typer.Option("--digit", "-d", min=0, max=9, help="Only show this digit."),
    ] = None,
    start: Annotated[
        int, typer.Option("--start", "-s", min=0, help="Image to start at.")
    ] = 0,
    shuffle: Annotated[
        bool, typer.Option(help="Show the images in random order.")
    ] = False,
) -> None:
    """Look through the training or test images and their labels, no model needed."""
    files = {"train": TRAIN_FILE, "test": TEST_FILE}
    if split not in files:
        typer.echo("split must be train or test", err=True)
        raise typer.Exit(1)
    images, labels = _load(files[split])
    if start >= len(images):
        typer.echo(f"start must be below {len(images)}", err=True)
        raise typer.Exit(1)
    order = list(range(start, len(images)))
    if digit is not None:
        order = [i for i in order if labels[i] == digit]
    if shuffle:
        random.shuffle(order)
    view_images(images, labels, order, split)


@app.command()
def train(
    model_path: ModelPath = Path("model.json"),
    epochs: Annotated[int, typer.Option(min=1)] = 10,
    batch_size: Annotated[int, typer.Option(min=1)] = 32,
    learning_rate: Annotated[float, typer.Option(help="Starting learning rate.")] = 0.1,
    final_learning_rate: Annotated[
        float, typer.Option(help="Learning rate at the end.")
    ] = 0.01,
    hidden: Annotated[
        list[int] | None,
        typer.Option(
            help="Hidden layer size, repeat for more layers (default: 16 16)."
        ),
    ] = None,
    seed: Annotated[int, typer.Option()] = 1337,
) -> None:
    """Train a new model on the training set and save it."""
    hidden_layers = hidden or [16, 16]
    train_images, train_labels = _load(TRAIN_FILE)
    test_images, test_labels = _load(TEST_FILE)
    model = train_model(
        train_images,
        train_labels,
        test_images,
        test_labels,
        hidden_layers=hidden_layers,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        final_learning_rate=final_learning_rate,
        seed=seed,
    )
    save_model(model, model_path)
    typer.echo(f"saved model to {model_path}")


@app.command("eval")
def eval_(
    model_path: ModelPath = Path("model.json"),
    mistakes: Annotated[int, typer.Option(help="How many wrong guesses to show.")] = 3,
) -> None:
    """Measure the saved model's accuracy on the test set."""
    model = _model(model_path)
    images, labels = _load(TEST_FILE)
    evaluate(model, images, labels, show_mistakes=mistakes)


@app.command()
def test(
    model_path: ModelPath = Path("model.json"),
    index: Annotated[
        int | None,
        typer.Option("--index", "-i", help="Test image to use (default: random)."),
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option(
            "--file",
            "-f",
            exists=True,
            help="Your own drawing: 8 lines of 8 characters, ' ' or '.' empty, "
            "anything else dark.",
        ),
    ] = None,
) -> None:
    """Let the saved model guess one digit and show how sure it is."""
    model = _model(model_path)
    if file is not None:
        guess(model, read_drawing(file))
        return

    images, labels = _load(TEST_FILE)
    if index is None:
        index = random.randrange(len(images))
    elif not 0 <= index < len(images):
        typer.echo(f"index must be between 0 and {len(images) - 1}", err=True)
        raise typer.Exit(1)
    typer.echo(f"test image {index}:")
    guess(model, images[index], labels[index])


@app.command()
def browse(
    model_path: ModelPath = Path("model.json"),
    start: Annotated[
        int, typer.Option("--start", "-s", min=0, help="Test image to start at.")
    ] = 0,
    shuffle: Annotated[
        bool, typer.Option(help="Go through the test set in random order.")
    ] = False,
    mistakes_only: Annotated[
        bool, typer.Option("--mistakes", help="Only show images the model gets wrong.")
    ] = False,
) -> None:
    """Step through the test set one image at a time: the image, the true
    label, the model's chance for every digit and whether it was right."""
    model = _model(model_path)
    images, labels = _load(TEST_FILE)
    if start >= len(images):
        typer.echo(f"start must be below {len(images)}", err=True)
        raise typer.Exit(1)
    order = list(range(start, len(images)))
    if mistakes_only:
        order = [i for i in order if predict(model, images[i]) != labels[i]]
    if shuffle:
        random.shuffle(order)
    browse_images(model, images, labels, order)


if __name__ == "__main__":
    app()
