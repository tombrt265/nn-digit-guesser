import math
from collections.abc import Callable, Sequence

import typer

from nn_digit_guesser.data import Image, Label
from nn_digit_guesser.micrograd.nn import MLP
from nn_digit_guesser.model import NUM_CLASSES, Scores, scores

BAR_WIDTH = 30


def softmax(s: Scores) -> list[float]:
    """Turn raw scores into chances that add up to 1.

    The model was trained with a hinge loss, not cross-entropy, so these are
    not calibrated probabilities: they show how the scores compare, nothing more.
    """
    top = max(s)
    exps = [math.exp(v - top) for v in s]
    total = sum(exps)
    return [e / total for e in exps]


def _image_lines(image: Image) -> list[str]:
    """The 8x8 image in a box, two characters per pixel."""
    lines = ["┌" + "─" * 16 + "┐"]
    for row in range(8):
        pixels = image[row * 8 : (row + 1) * 8]
        lines.append("│" + "".join("██" if v else "  " for v in pixels) + "│")
    lines.append("└" + "─" * 16 + "┘")
    return lines


def _chance_lines(chances: list[float], guess: Label, label: Label) -> list[str]:
    """One bar per digit: green for the true digit, red for a wrong guess."""
    lines: list[str] = []
    for d in range(NUM_CLASSES):
        filled = round(chances[d] * BAR_WIDTH)
        bar = "█" * filled + "·" * (BAR_WIDTH - filled)
        if d == label:
            color = typer.colors.GREEN
        elif d == guess:
            color = typer.colors.RED
        else:
            color = typer.colors.BRIGHT_BLACK
        marks = []
        if d == guess:
            marks.append("guess")
        if d == label:
            marks.append("truth")
        tag = f"  ← {' & '.join(marks)}" if marks else ""
        lines.append(
            f"{d}  {typer.style(bar, fg=color)} {chances[d]:6.1%}"
            + typer.style(tag, bold=True)
        )
    return lines


def _render(
    model: MLP,
    images: Sequence[Image],
    labels: Sequence[Label],
    index: int,
    position: int,
    total: int,
    seen: dict[int, bool],
) -> None:
    image, label = images[index], labels[index]
    s = scores(model, image)
    chances = softmax(s)
    guess = max(range(NUM_CLASSES), key=lambda j: s[j])
    correct = guess == label
    seen[index] = correct

    _clear()
    typer.secho(
        f" test image {index}  ({position + 1}/{total}) ", bold=True, reverse=True
    )
    typer.echo()

    left = _image_lines(image)
    right = _chance_lines(chances, guess, label)
    # Image on the left, bars on the right, centred against each other.
    pad = (len(left) - len(right)) // 2
    right = [""] * pad + right + [""] * (len(left) - len(right) - pad)
    for l, r in zip(left, right):
        typer.echo(f"  {l}    {r}")

    typer.echo()
    typer.echo(f"  correct label: {typer.style(str(label), bold=True)}")
    typer.echo(f"  model guessed: {typer.style(str(guess), bold=True)}")
    if correct:
        typer.secho("  ✔ correct", fg=typer.colors.GREEN, bold=True)
    else:
        typer.secho("  ✘ wrong", fg=typer.colors.RED, bold=True)

    right_so_far = sum(seen.values())
    typer.echo()
    typer.secho(
        f"  seen {len(seen)}, right {right_so_far} ({right_so_far / len(seen):.0%})",
        dim=True,
    )
    typer.secho(KEYS_HELP, dim=True)


KEYS_HELP = "  [any key / →] next   [p / ←] previous   [q] quit"


def _clear() -> None:
    typer.echo("\x1b[2J\x1b[H", nl=False)


def _step_through(order: Sequence[int], render: Callable[[int, int], None]) -> None:
    """Call render(index, position) for order[position], one key press at a
    time, until the user quits or steps past the last image."""
    position = 0
    while True:
        render(order[position], position)
        key = typer.getchar()
        if key in ("q", "Q", "\x03", "\x1b"):  # q, Ctrl-C, Esc
            return
        if key in ("p", "P", "b", "B", "\x1b[D"):  # also the left arrow
            position = max(position - 1, 0)
        elif position == len(order) - 1:
            return
        else:
            position += 1


def browse(
    model: MLP,
    images: Sequence[Image],
    labels: Sequence[Label],
    order: Sequence[int],
) -> None:
    """Step through the test images in the given order, one per key press."""
    if not order:
        typer.echo("no images to show")
        return
    seen: dict[int, bool] = {}
    _step_through(
        order,
        lambda i, pos: _render(model, images, labels, i, pos, len(order), seen),
    )

    right = sum(seen.values())
    typer.echo()
    typer.echo(f"done: {right}/{len(seen)} right ({right / len(seen):.1%})")


def view(
    images: Sequence[Image],
    labels: Sequence[Label],
    order: Sequence[int],
    split_name: str,
) -> None:
    """Step through a data set without a model: just each image and its label."""
    if not order:
        typer.echo("no images to show")
        return

    counts = [0] * NUM_CLASSES
    for y in labels:
        counts[y] += 1
    summary = "  ".join(f"{d}:{counts[d]}" for d in range(NUM_CLASSES))

    def render(index: int, position: int) -> None:
        _clear()
        typer.secho(
            f" {split_name} image {index}  ({position + 1}/{len(order)}) ",
            bold=True,
            reverse=True,
        )
        typer.echo()
        image_lines = _image_lines(images[index])
        middle = len(image_lines) // 2
        for row, line in enumerate(image_lines):
            label = ""
            if row == middle - 1:
                label = "label"
            elif row == middle:
                label = typer.style(
                    f"  {labels[index]}", bold=True, fg=typer.colors.GREEN
                )
            typer.echo(f"  {line}    {label}")
        typer.echo()
        typer.secho(f"  images per digit in {split_name}: {summary}", dim=True)
        typer.secho(KEYS_HELP, dim=True)

    _step_through(order, render)
