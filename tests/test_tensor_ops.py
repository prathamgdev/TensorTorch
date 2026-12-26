import numpy as np

from tensortorch import Tensor


def assert_gradient(tensor, expected):
    grad = tensor.grad

    assert grad is not None
    assert grad.shape == tensor.shape

    np.testing.assert_allclose(grad, expected)


def test_sum():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)

    y = x.sum()
    y.backward()

    assert y.data.item() == 21
    assert_gradient(x, np.ones((2, 3)))


def test_sum_axis():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)

    y = x.sum(axis=0)
    y.backward([1, 2, 3])

    np.testing.assert_allclose(y.data, [5, 7, 9])
    assert_gradient(x, [[1, 2, 3], [1, 2, 3]])


def test_sum_multiple_axes():
    x = Tensor(np.ones((2, 3, 4)), requires_grad=True)

    y = x.sum(axis=(0, 2))
    y.backward([1, 2, 3])

    expected = np.broadcast_to(
        np.array([1, 2, 3]).reshape(1, 3, 1),
        (2, 3, 4),
    )

    assert_gradient(x, expected)


def test_sum_keepdims():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)

    y = x.sum(axis=-1, keepdims=True)
    y.backward([[2], [3]])

    assert y.shape == (2, 1)
    assert_gradient(x, [[2, 2, 2], [3, 3, 3]])


def test_mean():
    x = Tensor([1, 2, 3, 4], requires_grad=True)

    y = x.mean()
    y.backward()

    assert y.data.item() == 2.5
    assert_gradient(x, [0.25, 0.25, 0.25, 0.25])


def test_mean_axis():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)

    y = x.mean(axis=1)
    y.backward([3, 6])

    np.testing.assert_allclose(y.data, [2, 5])
    assert_gradient(x, [[1, 1, 1], [2, 2, 2]])


def test_reshape():
    x = Tensor([[1, 2, 3], [4, 5, 6]], requires_grad=True)

    y = x.reshape(3, 2)
    y.backward([[1, 2], [3, 4], [5, 6]])

    assert y.shape == (3, 2)
    assert_gradient(x, [[1, 2, 3], [4, 5, 6]])


def test_transpose():
    x = Tensor(np.ones((2, 3, 4)), requires_grad=True)

    y = x.transpose(1, -1, 0)

    grad = np.arange(24).reshape(3, 4, 2)
    y.backward(grad)

    assert y.shape == (3, 4, 2)
    assert_gradient(x, grad.transpose(2, 0, 1))


def test_exp():
    x = Tensor([0, 1], requires_grad=True)

    y = x.exp()
    y.backward([1, 2])

    np.testing.assert_allclose(y.data, [1, np.e])
    assert_gradient(x, [1, 2 * np.e])


def test_log():
    x = Tensor([1, 2, 4], requires_grad=True)

    y = x.log()
    y.backward([1, 2, 4])

    np.testing.assert_allclose(y.data, np.log([1, 2, 4]))
    assert_gradient(x, [1, 1, 1])