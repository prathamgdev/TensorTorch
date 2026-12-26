import csv
from pathlib import Path

import numpy as np

from tensortorch import Tensor
from tensortorch.nn import Linear, ReLU, Sequential, CrossEntropyLoss
from tensortorch.optim import Adam


def main():
    x = Tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    targets = np.array([0, 1, 1, 0])

    rng = np.random.default_rng(42)

    model = Sequential(
        Linear(2, 16, rng=rng),
        ReLU(),
        Linear(16, 2, rng=rng),
    )

    optimizer = Adam(model.parameters(), lr=0.03)
    criterion = CrossEntropyLoss()

    history = []
    epochs = 300

    for epoch in range(epochs + 1):
        logits = model(x)
        loss = criterion(logits, targets)

        predictions = np.argmax(logits.data, axis=1)
        accuracy = np.mean(predictions == targets)

        history.append(
            [epoch, loss.data.item(), float(accuracy)]
        )

        if epoch % 50 == 0:
            print(
                f"Epoch {epoch:3d} | "
                f"Loss: {loss.data.item():.6f} | "
                f"Accuracy: {accuracy:.2%}"
            )

        if epoch == epochs:
            break

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("Predictions:", predictions)
    print("Targets:", targets)

    results = Path("results")
    results.mkdir(exist_ok=True)

    with (results / "xor_metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "accuracy"])
        writer.writerows(history)


if __name__ == "__main__":
    main()
