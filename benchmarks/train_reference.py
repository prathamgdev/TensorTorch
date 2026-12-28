import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from examples.data_utils import load_dataset
from examples.plotting import plot_history


def build_model(name, rng):
    if name == "mnist":
        model = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
    else:
        model = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1568, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                fan_in = int(np.prod(layer.weight.shape[1:]))
                bound = np.sqrt(6.0 / fan_in)

                weights = rng.uniform(
                    -bound,
                    bound,
                    size=tuple(layer.weight.shape),
                ).astype(np.float32)

                layer.weight.copy_(torch.from_numpy(weights))

                if layer.bias is not None:
                    layer.bias.zero_()

    return model


def run_epoch(
    model, x, y, batch_size,
    optimizer=None, rng=None, augment=False,
):
    training = optimizer is not None

    model.train(training)

    indices = (
        rng.permutation(len(y))
        if rng is not None
        else np.arange(len(y))
    )

    total_loss = 0.0
    total_correct = 0

    with torch.set_grad_enabled(training):
        for start in range(0, len(y), batch_size):
            batch = indices[start:start + batch_size]

            images = x[batch]

            if training and augment and rng is not None:
                mask = rng.random(len(batch)) < 0.5
                images[mask] = images[mask, :, :, ::-1]

            inputs = torch.from_numpy(images)
            targets = torch.from_numpy(y[batch])

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)

            loss = nn.functional.cross_entropy(
                logits, targets
            )

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(batch)

            total_correct += int(
                (logits.argmax(dim=1) == targets).sum().item()
            )

    return total_loss / len(y), total_correct / len(y)


def train_reference(name):
    config = json.loads(
        Path(f"results/{name}_summary.json").read_text()
    )

    seed = config["seed"]
    epochs = config["epochs"]
    batch_size = config["batch_size"]
    augment = config.get("augmentation", False)

    torch.manual_seed(seed)

    train, val, test = load_dataset(name, seed=seed)

    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test

    if name == "mnist":
        x_train = x_train.reshape(-1, 784)
        x_val = x_val.reshape(-1, 784)
        x_test = x_test.reshape(-1, 784)

    rng = np.random.default_rng(seed)

    model = build_model(name, rng)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
    )

    prefix = f"{name}_pytorch"
    history = []

    best_accuracy = -1.0
    best_epoch = 0
    best_state = None

    print(f"\nTraining PyTorch reference: {name}", flush=True)

    start_time = time.perf_counter()

    with Path(f"results/{prefix}_metrics.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "epoch_seconds",
        ])

        for epoch in range(1, epochs + 1):
            start = time.perf_counter()

            train_loss, train_acc = run_epoch(
                model, x_train, y_train,
                batch_size, optimizer, rng, augment,
            )

            val_loss, val_acc = run_epoch(
                model, x_val, y_val, batch_size
            )

            elapsed = time.perf_counter() - start

            record = [
                epoch, train_loss, train_acc,
                val_loss, val_acc, elapsed,
            ]

            history.append(record)
            writer.writerow(record)
            f.flush()

            if val_acc > best_accuracy:
                best_accuracy = val_acc
                best_epoch = epoch

                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }

                torch.save(
                    best_state,
                    f"checkpoints/{prefix}_best.pt",
                )

            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"Train acc: {train_acc:.2%} | "
                f"Val acc: {val_acc:.2%} | "
                f"Time: {elapsed:.2f}s",
                flush=True,
            )

    training_seconds = time.perf_counter() - start_time

    assert best_state is not None

    model.load_state_dict(best_state)

    test_loss, test_acc = run_epoch(
        model, x_test, y_test, batch_size
    )

    summary = {
        "dataset": name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "training_seconds": training_seconds,
        "tensortorch_test_accuracy": config["test_accuracy"],
        "accuracy_difference_percentage_points": (
            test_acc - config["test_accuracy"]
        ) * 100,
        "threads": torch.get_num_threads(),
    }

    Path(f"results/{prefix}_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    plot_history(
        history,
        Path(f"results/{prefix}_curves.png"),
        f"PyTorch {name}",
    )

    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--threads", type=int, default=4)

    parser.add_argument(
        "--model",
        choices=["mnist", "fashion_mnist", "both"],
        default="both",
    )

    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    names = (
        ["mnist", "fashion_mnist"]
        if args.model == "both"
        else [args.model]
    )

    for name in names:
        train_reference(name)


if __name__ == "__main__":
    main()
