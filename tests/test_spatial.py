import numpy as np
import pytest

from tensortorch import Tensor
from tensortorch.nn import Conv2D, MaxPool2D, Flatten
from tensortorch.spatial import im2col, col2im


def assert_gradient(tensor, expected):
    grad = tensor.grad

    assert grad is not None
    assert grad.shape == tensor.shape

    np.testing.assert_allclose(
        grad, expected, rtol=1e-7, atol=1e-9
    )


def test_im2col_overlap():
    x = np.ones((1, 1, 3, 3))

    columns, oh, ow = im2col(
        x, (2, 2), (1, 1), (0, 0)
    )

    assert columns.shape == (4, 4)

    result = col2im(
        columns, x.shape,
        (2, 2), (1, 1), (0, 0), oh, ow,
    )

    np.testing.assert_allclose(
        result, [[[[1, 2, 1], [2, 4, 2], [1, 2, 1]]]]
    )


def test_conv_forward_backward():
    x = Tensor(
        [[[[1, 2, 3], [4, 5, 6], [7, 8, 9]]]],
        requires_grad=True,
    )
    w = Tensor(
        np.ones((1, 1, 2, 2)),
        requires_grad=True,
    )

    y = x.conv2d(w)
    y.sum().backward()

    np.testing.assert_allclose(
        y.data, [[[[12, 16], [24, 28]]]]
    )

    assert_gradient(
        x, [[[[1, 2, 1], [2, 4, 2], [1, 2, 1]]]]
    )

    assert_gradient(
        w, [[[[12, 16], [24, 28]]]]
    )


def test_conv_bias():
    layer = Conv2D(1, 2, 3, stride=2, padding=1)

    layer.weight.data.fill(0)

    assert layer.bias is not None
    layer.bias.data[...] = [1, 2]

    x = Tensor(np.ones((2, 1, 5, 5)))
    y = layer(x)

    assert y.shape == (2, 2, 3, 3)

    expected = np.broadcast_to(
        np.array([1, 2]).reshape(1, 2, 1, 1),
        y.shape,
    )

    np.testing.assert_allclose(y.data, expected)

    y.sum().backward()

    assert_gradient(layer.bias, [18, 18])


def test_conv_pytorch_parity():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(42)

    x_data = rng.normal(size=(2, 2, 5, 6))
    w_data = rng.normal(size=(3, 2, 3, 2))
    b_data = rng.normal(size=3)

    x = Tensor(x_data, True, dtype=np.float64)
    w = Tensor(w_data, True, dtype=np.float64)
    b = Tensor(b_data, True, dtype=np.float64)

    tx = torch.tensor(x_data, requires_grad=True)
    tw = torch.tensor(w_data, requires_grad=True)
    tb = torch.tensor(b_data, requires_grad=True)

    y = x.conv2d(
        w, stride=(2, 1), padding=(1, 0)
    ) + b.reshape(1, -1, 1, 1)

    reference = torch.nn.functional.conv2d(
        tx, tw, tb, stride=(2, 1), padding=(1, 0)
    )

    grad = rng.normal(size=y.shape)

    y.backward(grad)
    reference.backward(torch.tensor(grad))

    np.testing.assert_allclose(
        y.data, reference.detach().numpy(),
        rtol=1e-9, atol=1e-10,
    )

    for actual, expected in [(x, tx), (w, tw), (b, tb)]:
        assert expected.grad is not None
        assert_gradient(actual, expected.grad.numpy())


def test_max_pool_forward_backward():
    x = Tensor(
        [[[[1, 4, 2, 3],
           [5, 0, 6, 1],
           [7, 8, 9, 2],
           [3, 4, 5, 6]]]],
        requires_grad=True,
    )

    y = MaxPool2D(2)(x)

    np.testing.assert_allclose(
        y.data, [[[[5, 6], [8, 9]]]]
    )

    y.backward([[[[1, 2], [3, 4]]]])

    assert_gradient(
        x,
        [[[[0, 0, 0, 0],
           [1, 0, 2, 0],
           [0, 3, 4, 0],
           [0, 0, 0, 0]]]],
    )


def test_max_pool_overlap():
    x = Tensor(
        [[[[1, 2, 3], [4, 10, 5], [6, 7, 8]]]],
        requires_grad=True,
    )

    MaxPool2D(2, stride=1)(x).sum().backward()

    assert_gradient(
        x, [[[[0, 0, 0], [0, 4, 0], [0, 0, 0]]]]
    )


def test_max_pool_tie():
    x = Tensor(
        np.ones((1, 1, 2, 2)),
        requires_grad=True,
    )

    MaxPool2D(2)(x).sum().backward()

    assert_gradient(x, [[[[1, 0], [0, 0]]]])


def test_max_pool_pytorch_parity():
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(42)
    data = rng.normal(size=(2, 3, 5, 6))

    x = Tensor(data, True, dtype=np.float64)
    tx = torch.tensor(data, requires_grad=True)

    y = x.max_pool2d((2, 3), stride=1)

    reference = torch.nn.functional.max_pool2d(
        tx, (2, 3), stride=1
    )

    grad = rng.normal(size=y.shape)

    y.backward(grad)
    reference.backward(torch.tensor(grad))

    np.testing.assert_allclose(
        y.data, reference.detach().numpy()
    )

    assert tx.grad is not None
    assert_gradient(x, tx.grad.numpy())


def test_flatten():
    x = Tensor(
        np.arange(24).reshape(2, 3, 4),
        requires_grad=True,
    )

    y = Flatten()(x)

    assert y.shape == (2, 12)

    y.sum().backward()

    assert_gradient(x, np.ones((2, 3, 4)))


def test_invalid_spatial_dimensions():
    with pytest.raises(ValueError):
        Conv2D(1, 2, 0)

    with pytest.raises(ValueError):
        MaxPool2D(3)(Tensor(np.ones((1, 1, 2, 2))))
