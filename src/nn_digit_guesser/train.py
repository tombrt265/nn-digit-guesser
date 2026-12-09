import random
from collections.abc import Sequence

from nn_digit_guesser.data import Image, Label
from nn_digit_guesser.micrograd.engine import Value
from nn_digit_guesser.micrograd.nn import MLP
from nn_digit_guesser.model import accuracy, new_model


def multiclass_hinge_loss(scores: Sequence[Value], label: Label) -> Value:
    """SVM loss for 10 classes: the correct digit's score should beat every
    other digit's score by a margin of at least 1."""
    correct = scores[label]
    # Value(0.0) as the start keeps the result a Value (plain sum() starts at 0).
    return sum(
        ((1 + s - correct).relu() for j, s in enumerate(scores) if j != label),
        Value(0.0),
    )


def train(
    training_images: Sequence[Image],
    training_labels: Sequence[Label],
    test_images: Sequence[Image] | None = None,
    test_labels: Sequence[Label] | None = None,
    hidden_layers: Sequence[int] = (16, 16),
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 0.1,
    final_learning_rate: float = 0.01,
    seed: int = 1337,
) -> MLP:
    """Train a new model with mini-batch SGD and return it.

    The learning rate falls linearly from learning_rate to final_learning_rate.
    If a test set is given, its accuracy is printed after every epoch.
    """
    random.seed(seed)
    model = new_model(hidden_layers)
    print(f"parameters: {len(model.parameters())}")

    steps_per_epoch = len(training_labels) // batch_size
    total_steps = epochs * steps_per_epoch
    step = 0
    for epoch in range(epochs):
        idx = list(range(len(training_labels)))
        random.shuffle(idx)
        for b in range(steps_per_epoch):
            batch = idx[b * batch_size : (b + 1) * batch_size]

            losses: list[Value] = [
                multiclass_hinge_loss(model(training_images[i]), training_labels[i])
                for i in batch
            ]
            loss: Value = sum(losses, Value(0.0)) * (1.0 / len(losses))

            model.zero_grad()
            loss.backward()

            lr = (
                learning_rate
                - (learning_rate - final_learning_rate) * step / total_steps
            )
            for p in model.parameters():
                p.data -= lr * p.grad
            step += 1

            if b % 10 == 0:
                print(f"epoch {epoch} step {b}/{steps_per_epoch} loss {loss.data:.4f}")

        if test_images is not None and test_labels is not None:
            print(
                f"epoch {epoch} done: test accuracy "
                f"{accuracy(model, test_images, test_labels):.1%}"
            )

    print(
        f"final train accuracy {accuracy(model, training_images, training_labels):.1%}"
    )
    return model
