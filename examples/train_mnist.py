import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from tensortorch.nn import Linear, ReLU, Sequential, CrossEntropyLoss
from tensortorch.optim import Adam

from data_utils import load_dataset
from training import run_epoch


def plot_history(history, path):
    data = np.asarray(history)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(data[:, 0], data[:, 1], label="Train")
    axes[0].plot(data[:, 0], data[:, 3], label="Validation")
    axes[0].set_title("MNIST Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend()

    axes[1].plot(data[:, 0], data[:, 2] * 100, label="Train")
    axes[1].plot(data[:, 0], data[:, 4] * 100, label="Validation")
    axes[1].set_title("MNIST Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("Epochs and batch size must be positive")

    print("Loading MNIST...", flush=True)

    train, val, test = load_dataset("mnist", seed=args.seed)

    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test

    x_train = x_train.reshape(-1, 784)
    x_val = x_val.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)

    rng = np.random.default_rng(args.seed)

    model = Sequential(
        Linear(784, 256, rng=rng),
        ReLU(),
        Linear(256, 128, rng=rng),
        ReLU(),
        Linear(128, 10, rng=rng),
    )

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

    print("Train samples:", len(y_train))
    print("Validation samples:", len(y_val))
    print("Test samples:", len(y_test))
    print("Parameters:", sum(p.data.size for p in model.parameters()))

    start_time = time.perf_counter()

    with (results / "mnist_metrics.csv").open(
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
            epoch_start = time.perf_counter()

            train_loss, train_acc = run_epoch(
                model, criterion,
                x_train, y_train,
                args.batch_size, optimizer, rng,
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

            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train acc: {train_acc:.2%} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val acc: {val_acc:.2%} | "
                f"Time: {elapsed:.2f}s",
                flush=True,
            )

    training_seconds = time.perf_counter() - start_time

    assert best_state is not None

    for param, saved in zip(model.parameters(), best_state):
        param.data[...] = saved

    np.savez_compressed(
        checkpoints / "mnist_best.npz", *best_state
    )

    test_loss, test_acc = run_epoch(
        model, criterion,
        x_test, y_test,
        args.batch_size,
    )

    summary = {
        "architecture": [784, 256, 128, 10],
        "optimizer": "Adam",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "training_seconds": training_seconds,
    }

    (results / "mnist_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    plot_history(history, results / "mnist_curves.png")

    print("\nFinal Results")
    print("Best epoch:", best_epoch)
    print(f"Test accuracy: {test_acc:.2%}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Training time: {training_seconds:.2f}s")
    print("Target achieved:", test_acc >= 0.97)


if __name__ == "__main__":
    main()
