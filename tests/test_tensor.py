import numpy as np

from tensortorch import Tensor


def test_scalar_tensor():
    x = Tensor(5.0)

    assert x.shape == ()
    assert x.ndim == 0
    assert x.data.item() == 5.0


def test_vector_tensor():
    x = Tensor([1, 2, 3])

    assert x.shape == (3,)
    assert x.ndim == 1
    np.testing.assert_array_equal(x.data, [1, 2, 3])


def test_matrix_tensor():
    x = Tensor([[1, 2], [3, 4]])

    assert x.shape == (2, 2)
    assert x.ndim == 2


def test_requires_grad():
    x = Tensor([1, 2, 3], requires_grad=True)

    assert x.requires_grad is True
    assert x.grad is None


def test_default_dtype():
    x = Tensor([1, 2, 3])

    assert x.dtype == np.float32


def test_float64_dtype():
    x = Tensor([1, 2, 3], dtype=np.float64)

    assert x.dtype == np.float64