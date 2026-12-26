import numpy as np

from tensortorch import Tensor
from tensortorch.nn import Linear, ReLU, Sequential


def test_relu_forward():
    x = Tensor([-2, -1, 0, 1, 2])

    np.testing.assert_allclose(
        ReLU()(x).data, [0, 0, 0, 1, 2]
    )


def test_relu_backward():
    x = Tensor([-2, 0, 3], requires_grad=True)

    ReLU()(x).backward([2, 4, 6])

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [0, 0, 6])


def test_relu_without_grad():
    x = Tensor([-1, 2, 3])

    assert not ReLU()(x).requires_grad


def test_sequential_shape():
    model = Sequential(
        Linear(4, 8),
        ReLU(),
        Linear(8, 3),
    )

    x = Tensor(np.ones((5, 4)))

    assert model(x).shape == (5, 3)


def test_sequential_parameters():
    model = Sequential(
        Linear(4, 8),
        ReLU(),
        Linear(8, 3),
    )

    assert len(model.parameters()) == 4
    assert sum(p.data.size for p in model.parameters()) == 67


def test_shared_layer():
    layer = Linear(3, 3)
    model = Sequential(layer, ReLU(), layer)

    assert len(model.parameters()) == 2


def test_sequential_backward():
    first = Linear(2, 2, bias=False)
    second = Linear(2, 1, bias=False)

    first.weight.data[...] = [[1, 0], [0, 1]]
    second.weight.data[...] = [[2, 3]]

    model = Sequential(first, ReLU(), second)

    x = Tensor([[-1, 2], [3, -4]], requires_grad=True)

    y = model(x)
    y.sum().backward()

    np.testing.assert_allclose(y.data, [[6], [6]])

    assert x.grad is not None
    assert first.weight.grad is not None
    assert second.weight.grad is not None

    np.testing.assert_allclose(x.grad, [[0, 3], [2, 0]])

    np.testing.assert_allclose(
        first.weight.grad, [[6, -8], [-3, 6]]
    )

    np.testing.assert_allclose(
        second.weight.grad, [[3, 2]]
    )


def test_empty_sequential():
    x = Tensor([1, 2, 3])

    assert Sequential()(x) is x
