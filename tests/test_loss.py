import numpy as np
import pytest

from tensortorch import Tensor
from tensortorch.nn import Softmax, CrossEntropyLoss
from tensortorch.nn.functional import cross_entropy, softmax


def test_softmax_probabilities():
    x = Tensor([[1, 2, 3], [4, 5, 6]])

    y = Softmax()(x)

    np.testing.assert_allclose(
        y.data.sum(axis=1), [1, 1], rtol=1e-6
    )


def test_softmax_stability():
    x = Tensor([1000, 1001, 1002])

    y = softmax(x)

    assert np.all(np.isfinite(y.data))
    np.testing.assert_allclose(y.data.sum(), 1.0, rtol=1e-6)


def test_softmax_backward():
    x = Tensor([0, 0, 0], requires_grad=True)

    softmax(x).backward([1, 2, 4])

    assert x.grad is not None

    np.testing.assert_allclose(
        x.grad,
        [-4 / 9, -1 / 9, 5 / 9],
        rtol=1e-6,
        atol=1e-7,
    )


def test_softmax_axis():
    x = Tensor([[1, 2], [3, 4]])

    y = softmax(x, axis=0)

    np.testing.assert_allclose(
        y.data.sum(axis=0), [1, 1], rtol=1e-6
    )


def test_cross_entropy_uniform():
    logits = Tensor(np.zeros((2, 3)))

    loss = CrossEntropyLoss()(logits, [0, 2])

    np.testing.assert_allclose(
        loss.data, np.log(3), rtol=1e-6
    )


def test_cross_entropy_backward():
    logits = Tensor(
        np.zeros((2, 3)), requires_grad=True
    )

    loss = cross_entropy(logits, [0, 2])
    loss.backward()

    assert logits.grad is not None

    np.testing.assert_allclose(
        logits.grad,
        [
            [-1 / 3, 1 / 6, 1 / 6],
            [1 / 6, 1 / 6, -1 / 3],
        ],
        rtol=1e-6,
    )


def test_cross_entropy_large_logits():
    logits = Tensor(
        [[1000, -1000]], requires_grad=True
    )

    loss = cross_entropy(logits, [1])
    loss.backward()

    assert np.isfinite(loss.data)
    assert logits.grad is not None

    np.testing.assert_allclose(loss.data, 2000.0)
    np.testing.assert_allclose(logits.grad, [[1, -1]])


@pytest.mark.parametrize(
    "targets",
    [[0], [-1, 0], [3, 0], [0.0, 1.0]],
)
def test_invalid_targets(targets):
    logits = Tensor(np.zeros((2, 3)))

    with pytest.raises(ValueError):
        cross_entropy(logits, targets)


def test_pytorch_cross_entropy():
    torch = pytest.importorskip("torch")

    data = [[1.2, 2.3, 0.5], [3.1, 0.4, 2.0]]
    targets = [2, 0]

    logits = Tensor(
        data, requires_grad=True, dtype=np.float64
    )

    reference = torch.tensor(
        data,
        dtype=torch.float64,
        requires_grad=True,
    )

    loss = cross_entropy(logits, targets)
    loss.backward()

    ref_loss = torch.nn.functional.cross_entropy(
        reference, torch.tensor(targets, dtype=torch.long)
    )
    ref_loss.backward()

    assert logits.grad is not None
    assert reference.grad is not None

    np.testing.assert_allclose(
        loss.data, ref_loss.detach().numpy(), rtol=1e-9
    )

    np.testing.assert_allclose(
        logits.grad,
        reference.grad.detach().numpy(),
        rtol=1e-9,
        atol=1e-10,
    )
