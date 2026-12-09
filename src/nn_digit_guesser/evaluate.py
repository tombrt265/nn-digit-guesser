from collections.abc import Sequence

from nn_digit_guesser.data import Image, Label, show_image
from nn_digit_guesser.micrograd.nn import MLP
from nn_digit_guesser.model import NUM_CLASSES, predict, scores


def evaluate(
    model: MLP,
    images: Sequence[Image],
    labels: Sequence[Label],
    show_mistakes: int = 3,
) -> None:
    """Print accuracy, a confusion matrix and a few wrong guesses."""
    predictions = [predict(model, x) for x in images]
    correct = sum(p == y for p, y in zip(predictions, labels))
    print(f"test accuracy: {correct}/{len(labels)} = {correct / len(labels):.1%}")

    # confusion matrix: rows = true digit, columns = predicted digit
    confusion: list[list[int]] = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for p, y in zip(predictions, labels):
        confusion[y][p] += 1
    print("\ntrue \\ predicted " + " ".join(f"{d:3}" for d in range(NUM_CLASSES)))
    for d in range(NUM_CLASSES):
        print(f"{d:>17} " + " ".join(f"{n:3}" for n in confusion[d]))

    mistakes = [i for i, (p, y) in enumerate(zip(predictions, labels)) if p != y]
    for i in mistakes[:show_mistakes]:
        print(f"\nwas {labels[i]}, guessed {predictions[i]}:")
        show_image(images[i])


def guess(model: MLP, image: Image, label: Label | None = None) -> None:
    """Show one image, the model's score for every digit and its guess."""
    show_image(image)
    s = scores(model, image)
    best = max(range(NUM_CLASSES), key=lambda j: s[j])
    print()
    for d in range(NUM_CLASSES):
        marker = "  <- guess" if d == best else ""
        print(f"  {d}: {s[d]:7.3f}{marker}")
    print(f"\nguess: {best}")
    if label is not None:
        print(f"truth: {label}  ({'right' if best == label else 'wrong'})")
