import numpy as np

from tensortorch import Tensor


def test_addition():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])

    np.testing.assert_allclose((a + b).data, [5, 7, 9])


def test_multiplication():
    a = Tensor([1, 2, 3])
    b = Tensor([4, 5, 6])

    np.testing.assert_allclose((a * b).data, [4, 10, 18])


def test_subtraction():
    a = Tensor([4, 5, 6])
    b = Tensor([1, 2, 3])

    np.testing.assert_allclose((a - b).data, [3, 3, 3])


def test_division():
    a = Tensor([4, 8, 12])

    np.testing.assert_allclose((a / 2).data, [2, 4, 6])


def test_power():
    a = Tensor([1, 2, 3])

    np.testing.assert_allclose((a**2).data, [1, 4, 9])


def test_negation():
    a = Tensor([1, 2, 3])

    np.testing.assert_allclose((-a).data, [-1, -2, -3])


def test_reverse_operations():
    a = Tensor([1, 2, 4])

    np.testing.assert_allclose((2 + a).data, [3, 4, 6])
    np.testing.assert_allclose((2 * a).data, [2, 4, 8])
    np.testing.assert_allclose((2 - a).data, [1, 0, -2])
    np.testing.assert_allclose((4 / a).data, [4, 2, 1])


def test_graph_tracking():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0)
    c = a * b

    assert c.requires_grad
    assert c._prev == (a, b)


def test_dtype_preservation():
    a = Tensor([1, 2, 3], dtype=np.float64)

    assert (a * 2).dtype == np.float64