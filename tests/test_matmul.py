import numpy as np

from tensortorch import Tensor


def assert_gradient(tensor, expected):
    grad = tensor.grad

    assert grad is not None
    assert grad.shape == tensor.shape

    np.testing.assert_allclose(grad, expected)


def test_matrix_multiplication():
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5, 6], [7, 8]])

    y = a @ b

    np.testing.assert_allclose(
        y.data, [[19, 22], [43, 50]]
    )


def test_matrix_gradients():
    a = Tensor([[1, 2], [3, 4]], requires_grad=True)
    b = Tensor([[5, 6], [7, 8]], requires_grad=True)

    y = a @ b
    y.backward(np.ones((2, 2)))

    assert_gradient(a, [[11, 15], [11, 15]])
    assert_gradient(b, [[4, 4], [6, 6]])


def test_vector_dot_product():
    a = Tensor([1, 2, 3], requires_grad=True)
    b = Tensor([4, 5, 6], requires_grad=True)

    y = a @ b
    y.backward()

    assert y.data.item() == 32

    assert_gradient(a, [4, 5, 6])
    assert_gradient(b, [1, 2, 3])


def test_matrix_vector():
    a = Tensor(
        [[1, 2, 3], [4, 5, 6]],
        requires_grad=True,
    )
    b = Tensor([2, 3, 4], requires_grad=True)

    y = a @ b
    y.backward([1, 2])

    np.testing.assert_allclose(y.data, [20, 47])

    assert_gradient(a, [[2, 3, 4], [4, 6, 8]])
    assert_gradient(b, [9, 12, 15])


def test_vector_matrix():
    a = Tensor([1, 2], requires_grad=True)
    b = Tensor(
        [[1, 2, 3], [4, 5, 6]],
        requires_grad=True,
    )

    y = a @ b
    y.backward([1, 2, 3])

    np.testing.assert_allclose(y.data, [9, 12, 15])

    assert_gradient(a, [14, 32])
    assert_gradient(b, [[1, 2, 3], [2, 4, 6]])


def test_batched_matmul():
    a = Tensor(
        np.ones((2, 3, 4)), requires_grad=True
    )
    b = Tensor(
        np.ones((4, 5)), requires_grad=True
    )

    y = a @ b
    y.backward(np.ones((2, 3, 5)))

    assert y.shape == (2, 3, 5)

    assert_gradient(a, np.full((2, 3, 4), 5))
    assert_gradient(b, np.full((4, 5), 6))


def test_batched_broadcasting():
    a = Tensor(
        np.ones((2, 1, 3, 4)), requires_grad=True
    )
    b = Tensor(
        np.ones((1, 5, 4, 2)), requires_grad=True
    )

    y = a @ b
    y.backward(np.ones((2, 5, 3, 2)))

    assert y.shape == (2, 5, 3, 2)

    assert_gradient(a, np.full((2, 1, 3, 4), 10))
    assert_gradient(b, np.full((1, 5, 4, 2), 6))


def test_batched_matrix_vector():
    a = Tensor(
        np.ones((2, 3, 4)), requires_grad=True
    )
    b = Tensor(
        np.ones(4), requires_grad=True
    )

    y = a @ b
    y.backward(np.ones((2, 3)))

    assert_gradient(a, np.ones((2, 3, 4)))
    assert_gradient(b, np.full(4, 6))