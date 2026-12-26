import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from tensortorch.nn import (
    Conv2D,
    MaxPool2D,
    Flatten,
    Linear,
    ReLU,
    Sequential,
    CrossEntropyLoss,
)
from tensortorch.optim import Adam

from data_utils import load_dataset
from training import run_epoch
from plotting import plot_history


def build_model(rng):
    return Sequential(
        Conv2D(1, 16, 3, padding=1, rng=rng),
        ReLU(),
        MaxPool2D(2),

        Conv2D(16, 32, 3, padding=1, rng=rng),
        ReLU(),
        MaxPool2D(2),

        Flatten(),
        Linear(32 * 7 * 7, 128, rng=rng),
        ReLU(),
        Linear(128, 10, rng=rng),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("Epochs and batch size must be positive")

    print("Loading Fashion-MNIST...", flush=True)

    train, val, test = load_dataset(
        "fashion_mnist", seed=args.seed
    )

    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test

    rng = np.random.default_rng(args.seed)

    model = build_model(rng)
    optimizer = Adam(model.parameters(), lr=args.lr)
    criterion = CrossEntropyLoss()

    results = Path("results")
    results.mkdir(exist_ok=True)

    checkpoints = Path("checkpoints")
    checkpoints.mkdir(exist_ok=True)

    history = []
    best_state = None
    best_accuracy = -1.0
    best_epoch = 0

    parameter_count = sum(
        p.data.size for p in model.parameters()
    )

    print("Train samples:", len(y_train))
    print("Validation samples:", len(y_val))
    print("Test samples:", len(y_test))
    print("Parameters:", parameter_count)
    print("Augmentation:", not args.no_augment)

    start_time = time.perf_counter()

    with (results / "fashion_mnist_metrics.csv").open(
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

        for epoch in range(1, args.epochs + 1):
            print(f"\nStarting epoch {epoch}/{args.epochs}")

            epoch_start = time.perf_counter()

            train_loss, train_acc = run_epoch(
                model, criterion,
                x_train, y_train,
                args.batch_size,
                optimizer=optimizer,
                rng=rng,
                augment=not args.no_augment,
                log_every=100,
            )

            val_loss, val_acc = run_epoch(
                model, criterion,
                x_val, y_val,
                args.batch_size,
            )

            elapsed = time.perf_counter() - epoch_start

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

                best_state = [
                    p.data.copy()
                    for p in model.parameters()
                ]

                np.savez_compressed(
                    checkpoints / "fashion_mnist_best.npz",
                    *best_state,
                )

            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train acc: {train_acc:.2%} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val acc: {val_acc:.2%} | "
                f"Time: {elapsed:.2f}s",
                flush=True,
            )

            plot_history(
                history,
                results / "fashion_mnist_curves.png",
                "Fashion-MNIST",
            )

    training_seconds = time.perf_counter() - start_time

    assert best_state is not None

    for param, saved in zip(
        model.parameters(), best_state
    ):
        param.data[...] = saved

    test_loss, test_acc = run_epoch(
        model, criterion,
        x_test, y_test,
        args.batch_size,
    )

    summary = {
        "architecture": "Conv16-Conv32-Linear128-Linear10",
        "parameters": parameter_count,
        "optimizer": "Adam",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "augmentation": not args.no_augment,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "training_seconds": training_seconds,
    }

    (results / "fashion_mnist_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nFinal Results")
    print("Best epoch:", best_epoch)
    print(f"Test accuracy: {test_acc:.2%}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Training time: {training_seconds:.2f}s")
    print("Target achieved:", test_acc >= 0.90)


if __name__ == "__main__":
    main()
