import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_history(history, path, dataset):
    data = np.asarray(history)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(data[:, 0], data[:, 1], label="Train")
    axes[0].plot(data[:, 0], data[:, 3], label="Validation")
    axes[0].set_title(f"{dataset} Loss")
    axes[0].set_ylabel("Cross-entropy")

    axes[1].plot(data[:, 0], data[:, 2] * 100, label="Train")
    axes[1].plot(data[:, 0], data[:, 4] * 100, label="Validation")
    axes[1].set_title(f"{dataset} Accuracy")
    axes[1].set_ylabel("Accuracy (%)")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
