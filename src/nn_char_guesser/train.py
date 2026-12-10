from pathlib import Path

import torch
import typer
from torch import nn

from nn_char_guesser.data import load_split, preprocess
from nn_char_guesser.model import CharCNN, pick_device, predict_logits, save_model


def train(
    model_path: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> None:
    """Train with Adam and a cosine learning-rate decay, print test accuracy
    after every epoch and save the final model (not the best-on-test one, so
    the test set stays an honest estimate)."""
    torch.manual_seed(seed)
    device = pick_device()
    train_images, train_labels = load_split("train")
    test_images, test_labels = load_split("test")
    x = preprocess(train_images).to(device)
    y = train_labels.to(device)
    x_test = preprocess(test_images)

    model = CharCNN().to(device)
    params = sum(p.numel() for p in model.parameters())
    typer.echo(f"device {device}, {params:,} parameters, {len(y):,} training images")

    steps_per_epoch = len(y) // batch_size
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(y), device=device)
        total = 0.0
        for b in range(steps_per_epoch):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            loss = loss_fn(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        model.eval()
        acc = (predict_logits(model, x_test).argmax(1) == test_labels).float().mean()
        typer.echo(
            f"epoch {epoch}/{epochs}  loss {total / steps_per_epoch:.4f}  "
            f"test accuracy {acc:.1%}"
        )

    save_model(model, model_path)
    typer.echo(f"saved model to {model_path}")
