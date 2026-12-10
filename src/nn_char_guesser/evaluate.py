from collections import Counter
from pathlib import Path

import torch
import typer

from nn_char_guesser.data import (
    CLASSES,
    NUM_CLASSES,
    ascii_lines,
    load_split,
    preprocess,
)
from nn_char_guesser.model import load_model, predict_logits


def evaluate(model_path: Path, worst: int, confusions: int) -> None:
    """Print test accuracy, the hardest classes and the most common mix-ups."""
    model = load_model(model_path)
    images, labels = load_split("test")
    preds = predict_logits(model, preprocess(images)).argmax(1)

    acc = (preds == labels).float().mean()
    typer.echo(
        f"test accuracy: {acc:.1%} ({int((preds == labels).sum())}/{len(labels)})"
    )

    per_class = [
        (CLASSES[c], (preds[labels == c] == c).float().mean().item())
        for c in range(NUM_CLASSES)
    ]
    typer.echo(f"\nhardest {worst} characters:")
    for ch, a in sorted(per_class, key=lambda t: t[1])[:worst]:
        typer.echo(f"  {ch}  {a:.0%}")

    wrong = Counter(
        (CLASSES[t], CLASSES[p])
        for t, p in zip(labels.tolist(), preds.tolist())
        if t != p
    )
    typer.echo("\nmost common mix-ups (true -> guessed):")
    for (t, p), n in wrong.most_common(confusions):
        typer.echo(f"  {t} -> {p}  {n}x")


def show_guess(model_path: Path, index: int | None, top: int, seed: int | None) -> None:
    """Show one test image and the model's top guesses."""
    model = load_model(model_path)
    images, labels = load_split("test")
    if index is None:
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        index = int(torch.randint(len(images), (1,), generator=gen))
    elif not 0 <= index < len(images):
        typer.echo(f"index must be between 0 and {len(images) - 1}", err=True)
        raise typer.Exit(1)

    probs = predict_logits(model, preprocess(images[index : index + 1])).softmax(1)[0]
    chances, classes = probs.topk(top)
    truth = int(labels[index])

    typer.echo(f"test image {index}:")
    for line in ascii_lines(images[index]):
        typer.echo("  " + line)
    typer.echo()
    for chance, c in zip(chances.tolist(), classes.tolist()):
        bar = "█" * round(chance * 30)
        mark = "  <- truth" if c == truth else ""
        typer.echo(f"  {CLASSES[c]}  {bar:<30} {chance:6.1%}{mark}")
    verdict = "right" if int(classes[0]) == truth else "wrong"
    typer.echo(
        f"\nguess: {CLASSES[int(classes[0])]}  truth: {CLASSES[truth]}  ({verdict})"
    )
