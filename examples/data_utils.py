import numpy as np
from torchvision.datasets import MNIST, FashionMNIST


def load_dataset(name="mnist", seed=42, validation_size=5000):
    datasets = {
        "mnist": MNIST,
        "fashion_mnist": FashionMNIST,
    }

    dataset_class = datasets[name]

    train = dataset_class(
        root="data", train=True, download=True
    )
    test = dataset_class(
        root="data", train=False, download=True
    )

    x = train.data.numpy().astype(np.float32) / 255.0
    y = train.targets.numpy().astype(np.int64)

    x_test = test.data.numpy().astype(np.float32) / 255.0
    y_test = test.targets.numpy().astype(np.int64)

    x = x[:, None, :, :]
    x_test = x_test[:, None, :, :]

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))

    val_idx = indices[:validation_size]
    train_idx = indices[validation_size:]

    return (
        (x[train_idx], y[train_idx]),
        (x[val_idx], y[val_idx]),
        (x_test, y_test),
    )
