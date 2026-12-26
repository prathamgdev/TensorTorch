import numpy as np

from tensortorch import Tensor


def check_gradients(fn, *inputs, eps=1e-6):
    arrays = [
        np.array(value, dtype=np.float64)
        for value in inputs
    ]

    tensors = [
        Tensor(value, requires_grad=True, dtype=np.float64)
        for value in arrays
    ]

    output = fn(*tensors)

    assert output.shape == ()

    output.backward()

    for arg_index, value in enumerate(arrays):
        numerical = np.zeros_like(value)

        for index in np.ndindex(value.shape):
            plus = [array.copy() for array in arrays]
            minus = [array.copy() for array in arrays]

            plus[arg_index][index] += eps
            minus[arg_index][index] -= eps

            positive = fn(
                *[Tensor(a, dtype=np.float64) for a in plus]
            ).data.item()

            negative = fn(
                *[Tensor(a, dtype=np.float64) for a in minus]
            ).data.item()

            numerical[index] = (
                (positive - negative) / (2 * eps)
            )

        analytical = tensors[arg_index].grad

        assert analytical is not None

        np.testing.assert_allclose(
            analytical,
            numerical,
            rtol=1e-5,
            atol=1e-7,
        )


def test_gradcheck_scalar():
    check_gradients(
        lambda x: x**3 + 2 * x,
        2.0,
    )


def test_gradcheck_arithmetic():
    check_gradients(
        lambda x, y: (x * y + x / y + x - y).sum(),
        [1.2, 2.3, 3.4],
        [2.1, 1.5, 3.2],
    )


def test_gradcheck_broadcasting():
    check_gradients(
        lambda x, y: ((x + y) * y).mean(),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [0.5, 1.5, 2.5],
    )


def test_gradcheck_exp_log_power():
    check_gradients(
        lambda x: (x.exp() + x.log() + x**3).sum(),
        [0.5, 1.0, 1.5],
    )


def test_gradcheck_matmul():
    check_gradients(
        lambda x, w: ((x @ w)**2).mean(),
        [[1.0, 2.0], [3.0, 4.0]],
        [[0.2, 0.5], [0.3, 0.7]],
    )


def test_gradcheck_batched_matmul():
    check_gradients(
        lambda x, w: ((x @ w)**2).sum(),
        np.arange(8).reshape(2, 2, 2) / 10,
        [[0.2, 0.5], [0.3, 0.7]],
    )


def test_gradcheck_shape_operations():
    weights = np.array(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    )

    check_gradients(
        lambda x: (
            x.reshape(2, 3).transpose(1, 0) * weights
        ).mean(),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )


def test_gradcheck_shared_graph():
    def fn(x):
        a = x * x
        return (a * a + 2 * a).sum()

    check_gradients(fn, [0.5, 1.0, 1.5])