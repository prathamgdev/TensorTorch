import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

results = Path("results")

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

colors = ["#2563eb", "#94a3b8"]

def plot_accuracy():
    names = ["mnist", "fashion_mnist"]
    labels = ["MNIST", "Fashion-MNIST"]

    tt = []
    pt = []

    for name in names:
        a = json.loads(
            (results / f"{name}_summary.json").read_text()
        )

        b = json.loads(
            (results / f"{name}_pytorch_summary.json").read_text()
        )

        tt.append(a["test_accuracy"] * 100)
        pt.append(b["test_accuracy"] * 100)

    positions = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(8, 5))

    a = ax.bar(
        positions - 0.18, tt, 0.34,
        label="TensorTorch", color=colors[0],
    )

    b = ax.bar(
        positions + 0.18, pt, 0.34,
        label="PyTorch", color=colors[1],
    )

    ax.bar_label(a, fmt="%.2f%%", padding=3)
    ax.bar_label(b, fmt="%.2f%%", padding=3)

    ax.set_xticks(positions, labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Independent Training Accuracy Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(results / "accuracy_comparison.png", dpi=200)
    plt.close(fig)

def plot_speed():
    report = json.loads(
        (results / "pytorch_benchmark.json").read_text()
    )

    metrics = [
        "inference_ms",
        "forward_loss_ms",
        "backward_ms",
        "optimizer_ms",
        "training_step_ms",
    ]

    labels = [
        "Inference",
        "Forward + loss",
        "Backward",
        "Optimizer",
        "Training step",
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5),
        layout="constrained",
    )

    positions = np.arange(len(metrics))

    for ax, benchmark in zip(axes, report["benchmarks"]):
        times = benchmark["median_times_ms"]

        tt = [times["tensortorch"][m] for m in metrics]
        pt = [times["pytorch"][m] for m in metrics]

        a = ax.barh(
            positions - 0.18, tt, 0.34,
            label="TensorTorch", color=colors[0],
        )

        b = ax.barh(
            positions + 0.18, pt, 0.34,
            label="PyTorch", color=colors[1],
        )

        ax.bar_label(a, fmt="%.2f", padding=3, fontsize=8)
        ax.bar_label(b, fmt="%.2f", padding=3, fontsize=8)

        ax.set_yticks(positions, labels)
        ax.invert_yaxis()

        ax.set_xlim(0, max(tt + pt) * 1.25)
        ax.set_xlabel("Median time (ms)")

        ax.set_title(
            f"{benchmark['dataset'].upper()} | "
            f"Batch {benchmark['batch_size']}"
        )

        ax.legend()
        ax.grid(axis="x", alpha=0.2)

    fig.suptitle("CPU Performance Benchmark — 4 Threads")

    fig.savefig(
        results / "benchmark_performance.png",
        dpi=200,
    )

    plt.close(fig)

def plot_xor():
    data = np.genfromtxt(
        results / "xor_metrics.csv",
        delimiter=",",
        names=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(
        data["epoch"], data["loss"],
        color=colors[0],
    )

    axes[0].set_title("XOR Training Loss")
    axes[0].set_ylabel("Cross-entropy")

    axes[1].plot(
        data["epoch"],
        data["accuracy"] * 100,
        color=colors[0],
    )

    axes[1].set_title("XOR Training Accuracy")
    axes[1].set_ylabel("Accuracy (%)")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(results / "xor_curves.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    plot_accuracy()
    plot_speed()
    plot_xor()

    print("Final evaluation charts generated.")
