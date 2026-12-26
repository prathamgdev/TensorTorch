import numpy as np

from tensortorch import Tensor


def assert_gradient(tensor, expected):
    grad = tensor.grad

    assert grad is not None
    assert grad.shape == tensor.shape

    np.testing.assert_allclose(grad, expected)


def test_broadcast_addition():
    a = Tensor(
        [[1, 2, 3], [4, 5, 6]],
        requires_grad=True,
    )
    b = Tensor([10, 20, 30], requires_grad=True)

    y = a + b
    y.backward(np.ones((2, 3)))

    assert_gradient(a, [[1, 1, 1], [1, 1, 1]])
    assert_gradient(b, [2, 2, 2])


def test_broadcast_multiplication():
    a = Tensor(
        [[1, 2, 3], [4, 5, 6]],
        requires_grad=True,
    )
    b = Tensor([2, 3, 4], requires_grad=True)

    y = a * b
    y.backward(np.ones((2, 3)))

    assert_gradient(a, [[2, 3, 4], [2, 3, 4]])
    assert_gradient(b, [5, 7, 9])


def test_scalar_broadcasting():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor([1, 2, 3], requires_grad=True)

    y = a * b
    y.backward([2, 3, 4])

    assert_gradient(a, 20.0)
    assert_gradient(b, [4, 6, 8])


def test_row_column_broadcasting():
    a = Tensor([[1], [2]], requires_grad=True)
    b = Tensor([3, 4, 5], requires_grad=True)

    y = a + b
    y.backward([[1, 2, 3], [4, 5, 6]])

    assert_gradient(a, [[6], [15]])
    assert_gradient(b, [5, 7, 9])


def test_multidimensional_broadcasting():
    a = Tensor(np.ones((2, 1, 3)), requires_grad=True)
    b = Tensor(np.ones((1, 4, 1)), requires_grad=True)

    y = a + b
    y.backward(np.ones((2, 4, 3)))

    assert_gradient(a, np.full((2, 1, 3), 4))
    assert_gradient(b, np.full((1, 4, 1), 6))


def test_broadcast_division():
    a = Tensor([[2, 4], [6, 8]], requires_grad=True)
    b = Tensor([2, 4], requires_grad=True)

    y = a / b
    y.backward(np.ones((2, 2)))

    assert_gradient(a, [[0.5, 0.25], [0.5, 0.25]])
    assert_gradient(b, [-2.0, -0.75])


def test_broadcast_subtraction():
    a = Tensor(
        [[1, 2, 3], [4, 5, 6]],
        requires_grad=True,
    )
    b = Tensor([1, 2, 3], requires_grad=True)

    y = a - b
    y.backward(np.ones((2, 3)))

    assert_gradient(a, np.ones((2, 3)))
    assert_gradient(b, [-2, -2, -2])


def test_broadcast_gradient_accumulation():
    a = Tensor([[1, 2], [3, 4]], requires_grad=True)
    b = Tensor([2, 3], requires_grad=True)

    y = a * b + a
    y.backward(np.ones((2, 2)))

    assert_gradient(a, [[3, 4], [3, 4]])
    assert_gradient(b, [4, 6])