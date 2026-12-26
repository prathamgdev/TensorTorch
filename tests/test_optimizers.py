import numpy as np
import pytest

from tensortorch.nn import Parameter
from tensortorch.optim import SGD, Adam


def test_sgd_update():
    p = Parameter([2.0, -1.0])
    optimizer = SGD([p], lr=0.1)

    (p**2).sum().backward()
    optimizer.step()

    np.testing.assert_allclose(
        p.data, [1.6, -0.8], rtol=1e-6
    )


def test_sgd_momentum():
    p = Parameter(1.0)
    optimizer = SGD([p], lr=0.1, momentum=0.9)

    (p * 2).backward()
    optimizer.step()
    optimizer.zero_grad()

    (p * 2).backward()
    optimizer.step()

    np.testing.assert_allclose(p.data, 0.42, rtol=1e-6)


def test_zero_grad():
    p = Parameter(3.0)
    optimizer = SGD([p])

    (p**2).backward()

    assert p.grad is not None

    optimizer.zero_grad()

    assert p.grad is None


@pytest.mark.parametrize("optimizer_class", [SGD, Adam])
def test_skip_missing_gradient(optimizer_class):
    p = Parameter(2.0)
    optimizer = optimizer_class([p])

    optimizer.step()

    assert p.data.item() == 2.0


def test_adam_first_step():
    p = Parameter([1.0, -2.0])
    optimizer = Adam([p], lr=0.1)

    (p**2).sum().backward()
    optimizer.step()

    np.testing.assert_allclose(
        p.data, [0.9, -1.9], rtol=1e-6
    )


def test_adam_multiple_steps():
    p = Parameter(2.0, dtype=np.float64)
    optimizer = Adam([p], lr=0.1)

    expected = 2.0
    m = 0.0
    v = 0.0

    for t, grad in enumerate([2.0, -1.0, 3.0], start=1):
        optimizer.zero_grad()

        (p * grad).backward()
        optimizer.step()

        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2

        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - 0.999**t)

        expected -= 0.1 * m_hat / (np.sqrt(v_hat) + 1e-8)

        np.testing.assert_allclose(
            p.data, expected, rtol=1e-9
        )


def test_adam_independent_parameter_steps():
    a = Parameter(2.0)
    b = Parameter(5.0)

    optimizer = Adam([a, b], lr=0.1)

    (a * 2).backward()
    optimizer.step()
    optimizer.zero_grad()

    (b * 3).backward()
    optimizer.step()

    np.testing.assert_allclose(b.data, 4.9, rtol=1e-6)


def test_duplicate_parameter():
    p = Parameter(2.0)
    optimizer = SGD([p, p], lr=0.1)

    (p**2).backward()
    optimizer.step()

    np.testing.assert_allclose(p.data, 1.6, rtol=1e-6)


def test_invalid_hyperparameters():
    p = Parameter(1.0)

    with pytest.raises(ValueError):
        SGD([p], lr=-0.1)

    with pytest.raises(ValueError):
        SGD([p], momentum=1.5)

    with pytest.raises(ValueError):
        Adam([p], betas=(1.5, 0.999))

    with pytest.raises(ValueError):
        Adam([p], eps=0)
