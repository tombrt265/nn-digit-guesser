from pathlib import Path
from typing import Annotated

import typer

from nn_char_guesser.data import DATA_DIR
from nn_char_guesser.data import download as download_emnist
from nn_char_guesser.evaluate import evaluate, show_guess
from nn_char_guesser.train import train as train_model

app = typer.Typer(
    help="Train a neural network to recognise handwritten characters (EMNIST).",
    no_args_is_help=True,
)

ModelPath = Annotated[Path, typer.Option("--model", "-m", help="Model file.")]
DEFAULT_MODEL = Path("model.pt")


def _need(path: Path) -> Path:
    if not path.exists():
        typer.echo(f"{path} not found, run `charguesser train` first", err=True)
        raise typer.Exit(1)
    return path


@app.command()
def download() -> None:
    """Download EMNIST (balanced, 47 classes) into data/."""
    counts = download_emnist()
    for split, n in counts.items():
        typer.echo(f"{split}: {n:,} images in {DATA_DIR / (split + '.pt')}")


@app.command()
def train(
    model: ModelPath = DEFAULT_MODEL,
    epochs: Annotated[int, typer.Option(min=1)] = 10,
    batch_size: Annotated[int, typer.Option(min=1)] = 128,
    learning_rate: Annotated[
        float, typer.Option("--lr", help="Peak learning rate.")
    ] = 1e-3,
    seed: int = 1337,
) -> None:
    """Train a new model and save it."""
    try:
        train_model(model, epochs, batch_size, learning_rate, seed)
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)


@app.command("eval")
def eval_(
    model: ModelPath = DEFAULT_MODEL,
    worst: Annotated[
        int, typer.Option(help="How many hardest characters to list.")
    ] = 8,
    confusions: Annotated[int, typer.Option(help="How many mix-ups to list.")] = 10,
) -> None:
    """Measure accuracy on the test set and show where the model struggles."""
    try:
        evaluate(_need(model), worst, confusions)
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)


@app.command()
def guess(
    model: ModelPath = DEFAULT_MODEL,
    index: Annotated[
        int | None, typer.Option("--index", "-i", help="Test image (default: random).")
    ] = None,
    top: Annotated[int, typer.Option(min=1, help="How many guesses to show.")] = 5,
    seed: Annotated[int | None, typer.Option(help="Seed for the random pick.")] = None,
) -> None:
    """Let the model guess one test image."""
    try:
        show_guess(_need(model), index, top, seed)
    except FileNotFoundError as e:
        typer.echo(e, err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
