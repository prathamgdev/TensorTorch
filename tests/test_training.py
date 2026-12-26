import numpy as np
import pytest

from tensortorch import Tensor
from tensortorch.nn import Linear, ReLU, Sequential, CrossEntropyLoss
from tensortorch.optim import SGD, Adam


@pytest.mark.parametrize("optimizer_class", [SGD, Adam])
def test_classifier_training(optimizer_class):
    x = Tensor([[-2, -1], [-1, -2], [1, 2], [2, 1]])
    targets = np.array([0, 0, 1, 1])

    model = Linear(2, 2, rng=np.random.default_rng(7))
    optimizer = optimizer_class(model.parameters(), lr=0.1)
    criterion = CrossEntropyLoss()

    initial_loss = criterion(model(x), targets).data.item()

    for _ in range(100):
        optimizer.zero_grad()
        loss = criterion(model(x), targets)
        loss.backward()
        optimizer.step()

    logits = model(x)
    final_loss = criterion(logits, targets).data.item()

    predictions = np.argmax(logits.data, axis=1)

    assert final_loss < initial_loss
    assert final_loss < 0.15

    np.testing.assert_array_equal(predictions, targets)


def test_xor_training():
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

    for _ in range(300):
        optimizer.zero_grad()
        loss = criterion(model(x), targets)
        loss.backward()
        optimizer.step()

    logits = model(x)
    final_loss = criterion(logits, targets).data.item()

    predictions = np.argmax(logits.data, axis=1)

    assert final_loss < 0.05

    np.testing.assert_array_equal(predictions, targets)
