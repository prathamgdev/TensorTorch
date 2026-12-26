import numpy as np
import pytest

from tensortorch import Tensor


def test_scalar_gradient():
    x = Tensor(3.0, requires_grad=True)
    y = x**2

    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, 6.0)


def test_chain_rule():
    x = Tensor(2.0, requires_grad=True)
    y = (x * 3 + 1)**2

    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, 42.0)


def test_gradient_accumulation():
    x = Tensor(3.0, requires_grad=True)
    y = x * x + 2 * x

    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, 8.0)


def test_multiple_tensors():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(5.0, requires_grad=True)

    y = a * b
    y.backward()

    assert a.grad is not None
    assert b.grad is not None

    np.testing.assert_allclose(a.grad, 5.0)
    np.testing.assert_allclose(b.grad, 2.0)


def test_constant_tensor():
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(5.0)

    y = a * b
    y.backward()

    assert a.grad is not None
    np.testing.assert_allclose(a.grad, 5.0)
    assert b.grad is None


def test_vector_gradient():
    x = Tensor([1, 2, 3], requires_grad=True)
    y = x**2

    y.backward([1, 1, 1])

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, [2, 4, 6])


def test_repeated_backward():
    x = Tensor(3.0, requires_grad=True)
    a = x * x
    y = a + a

    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, 12.0)

    y.backward()

    assert x.grad is not None
    np.testing.assert_allclose(x.grad, 24.0)

    x.zero_grad()
    assert x.grad is None


def test_missing_gradient():
    x = Tensor([1, 2, 3], requires_grad=True)
    y = x**2

    with pytest.raises(ValueError):
        y.backward()


def test_invalid_gradient_shape():
    x = Tensor([1, 2, 3], requires_grad=True)

    with pytest.raises(ValueError):
        x.backward([1, 2])


def test_backward_without_requires_grad():
    x = Tensor(3.0)

    with pytest.raises(RuntimeError):
        x.backward()