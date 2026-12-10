from collections.abc import Sequence

import torch
from torch import nn

from nn_digit_guesser.data import Image, Label
from nn_digit_guesser.model import MLP, NUM_CLASSES, accuracy, new_model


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
    torch.manual_seed(seed)
    model = new_model(hidden_layers)
    print(f"parameters: {sum(p.numel() for p in model.parameters())}")

    x = torch.tensor(training_images)
    y = torch.tensor(training_labels)

    steps_per_epoch = len(training_labels) // batch_size
    total_steps = epochs * steps_per_epoch

    loss_fn = nn.MultiMarginLoss(margin=1.0)
    opt = torch.optim.SGD(model.parameters(), lr=learning_rate)
    sched = torch.optim.lr_scheduler.LinearLR(
        opt,
        start_factor=1.0,
        end_factor=final_learning_rate / learning_rate,
        total_iters=total_steps,
    )

    for epoch in range(epochs):
        perm = torch.randperm(len(y))
        for b in range(steps_per_epoch):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            loss = loss_fn(model(x[idx]), y[idx]) * NUM_CLASSES

            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()

            if b % 10 == 0:
                print(
                    f"epoch {epoch} step {b}/{steps_per_epoch} loss {loss.item():.4f}"
                )

        if test_images is not None and test_labels is not None:
            print(
                f"epoch {epoch} done: test accuracy "
                f"{accuracy(model, test_images, test_labels):.1%}"
            )

    print(
        f"final train accuracy {accuracy(model, training_images, training_labels):.1%}"
    )
    return model
