import numpy as np
import pytest

from tensortorch import Tensor

torch = pytest.importorskip("torch")


def check_pytorch(fn, *inputs, reference_fn=None, gradient=None):
    arrays = [
        np.array(value, dtype=np.float64)
        for value in inputs
    ]

    tensors = [
        Tensor(a, requires_grad=True, dtype=np.float64)
        for a in arrays
    ]

    references = [
        torch.tensor(a, dtype=torch.float64, requires_grad=True)
        for a in arrays
    ]

    output = fn(*tensors)

    if reference_fn is None:
        reference_fn = fn

    reference = reference_fn(*references)

    np.testing.assert_allclose(
        output.data,
        reference.detach().numpy(),
        rtol=1e-9,
        atol=1e-10,
    )

    if gradient is None:
        output.backward()
        reference.backward()
    else:
        output.backward(gradient)
        reference.backward(
            torch.tensor(gradient, dtype=torch.float64)
        )

    for tensor, ref in zip(tensors, references):
        assert tensor.grad is not None
        assert ref.grad is not None

        assert tensor.grad.shape == tuple(ref.grad.shape)

        np.testing.assert_allclose(
            tensor.grad,
            ref.grad.detach().numpy(),
            rtol=1e-9,
            atol=1e-10,
        )


def test_pytorch_scalar():
    check_pytorch(
        lambda x: x**3 + 2 * x,
        3.0,
    )


def test_pytorch_arithmetic():
    check_pytorch(
        lambda x, y: (x * y + x / y - y).sum(),
        [1.0, 2.0, 3.0],
        [2.0, 3.0, 4.0],
    )


def test_pytorch_broadcasting():
    check_pytorch(
        lambda x, y: ((x + y) * y).mean(),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [0.5, 1.5, 2.5],
    )


def test_pytorch_exp_log():
    check_pytorch(
        lambda x: (x.exp() + x.log()).sum(),
        [0.5, 1.0, 1.5],
    )


def test_pytorch_matmul():
    check_pytorch(
        lambda x, w: ((x @ w)**2).mean(),
        [[1.0, 2.0], [3.0, 4.0]],
        [[0.2, 0.5], [0.3, 0.7]],
    )


def test_pytorch_batched_matmul():
    check_pytorch(
        lambda x, w: ((x @ w)**2).sum(),
        np.arange(24).reshape(2, 3, 4) / 10,
        np.arange(20).reshape(4, 5) / 10,
    )


def test_pytorch_batched_vector():
    check_pytorch(
        lambda x, w: (x @ w).sum(),
        [1.0, 2.0, 3.0],
        np.arange(12).reshape(2, 3, 2) / 10,
    )


def test_pytorch_reduction():
    check_pytorch(
        lambda x: x.sum(axis=(0, 2)).mean(),
        np.arange(24).reshape(2, 3, 4),
        reference_fn=lambda x: x.sum(dim=(0, 2)).mean(),
    )


def test_pytorch_shape_operations():
    check_pytorch(
        lambda x: x.reshape(2, 3).T,
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        gradient=[[1, 2], [3, 4], [5, 6]],
    )


def test_pytorch_shared_graph():
    def fn(x):
        a = x * x
        return (a * a + 2 * a).sum()

    check_pytorch(fn, [0.5, 1.0, 1.5])