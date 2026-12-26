import numpy as np
import pytest

from tensortorch import Tensor
from tensortorch.nn import Linear


def test_linear_output_shape():
    layer = Linear(4, 3)
    x = Tensor(np.ones((5, 4)))

    assert layer(x).shape == (5, 3)


def test_linear_parameter_shapes():
    layer = Linear(4, 3)

    assert layer.weight.shape == (3, 4)
    assert layer.bias is not None
    assert layer.bias.shape == (3,)
    assert len(layer.parameters()) == 2


def test_linear_forward():
    layer = Linear(2, 2)
    layer.weight.data[...] = [[2, 1], [-1, 3]]

    assert layer.bias is not None
    layer.bias.data[...] = [1, 2]

    x = Tensor([[1, 2], [3, 4]])

    np.testing.assert_allclose(
        layer(x).data, [[5, 7], [11, 11]]
    )


def test_linear_backward():
    layer = Linear(2, 3)
    layer.weight.data[...] = [[1, 2], [3, 4], [5, 6]]

    x = Tensor([[1, 2], [3, 4]], requires_grad=True)

    layer(x).sum().backward()

    assert x.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias is not None
    assert layer.bias.grad is not None

    np.testing.assert_allclose(
        x.grad, [[9, 12], [9, 12]]
    )
    np.testing.assert_allclose(
        layer.weight.grad, [[4, 6], [4, 6], [4, 6]]
    )
    np.testing.assert_allclose(
        layer.bias.grad, [2, 2, 2]
    )


def test_linear_without_bias():
    layer = Linear(4, 3, bias=False)

    assert layer.bias is None
    assert len(layer.parameters()) == 1
    assert layer(Tensor(np.ones((2, 4)))).shape == (2, 3)


def test_reproducible_initialization():
    a = Linear(4, 3, rng=np.random.default_rng(42))
    b = Linear(4, 3, rng=np.random.default_rng(42))

    np.testing.assert_array_equal(
        a.weight.data, b.weight.data
    )


def test_invalid_input_shape():
    layer = Linear(4, 3)

    with pytest.raises(ValueError):
        layer(Tensor(np.ones((2, 5))))


def test_invalid_feature_dimensions():
    with pytest.raises(ValueError):
        Linear(0, 3)
