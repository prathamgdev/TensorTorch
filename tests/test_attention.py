import numpy as np
import pytest

from tensortorch import Tensor
from tensortorch.nn import MultiHeadSelfAttention


def test_attention_shape():
    model = MultiHeadSelfAttention(8, 2)
    x = Tensor(np.ones((2, 5, 8)))

    assert model(x).shape == (2, 5, 8)
    assert len(model.parameters()) == 8
    assert sum(p.data.size for p in model.parameters()) == 288


def test_attention_weights():
    model = MultiHeadSelfAttention(8, 2)
    x = Tensor(np.ones((2, 5, 8)))

    weights = model.attention_weights(x)

    assert weights.shape == (2, 2, 5, 5)

    np.testing.assert_allclose(
        weights.data.sum(axis=-1),
        np.ones((2, 2, 5)),
        rtol=1e-6,
    )


def test_causal_mask():
    model = MultiHeadSelfAttention(8, 2, causal=True)
    x = Tensor(np.ones((1, 4, 8)))

    weights = model.attention_weights(x)

    mask = np.triu(np.ones((4, 4), dtype=bool), k=1)

    assert np.all(weights.data[..., mask] == 0)


def test_future_token_invariance():
    rng = np.random.default_rng(42)

    model = MultiHeadSelfAttention(8, 2, causal=True, rng=rng)

    data = rng.normal(size=(1, 4, 8))
    modified = data.copy()
    modified[:, -1, :] += 10

    a = model(Tensor(data))
    b = model(Tensor(modified))

    np.testing.assert_allclose(
        a.data[:, :3],
        b.data[:, :3],
        rtol=1e-6,
        atol=1e-6,
    )


def test_attention_gradients():
    rng = np.random.default_rng(42)
    model = MultiHeadSelfAttention(8, 2, rng=rng)

    x = Tensor(
        rng.normal(size=(2, 4, 8)),
        requires_grad=True,
    )

    (model(x)**2).mean().backward()

    assert x.grad is not None
    assert np.all(np.isfinite(x.grad))

    for param in model.parameters():
        assert param.grad is not None
        assert param.grad.shape == param.shape
        assert np.all(np.isfinite(param.grad))


def test_invalid_attention_dimensions():
    with pytest.raises(ValueError):
        MultiHeadSelfAttention(10, 3)


@pytest.mark.parametrize("causal", [False, True])
def test_pytorch_attention_parity(causal):
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(42)
    dim = 8
    heads = 2

    model = MultiHeadSelfAttention(
        dim, heads,
        causal=causal,
        dtype=np.float64,
        rng=rng,
    )

    reference = torch.nn.MultiheadAttention(
        dim,
        heads,
        batch_first=True,
        dtype=torch.float64,
    )

    projections = [
        model.q_proj,
        model.k_proj,
        model.v_proj,
    ]

    weights = np.concatenate(
        [p.weight.data for p in projections], axis=0
    )

    biases = []

    for p in projections:
        assert p.bias is not None
        biases.append(p.bias.data)

    assert model.out_proj.bias is not None
    assert reference.in_proj_weight is not None
    assert reference.in_proj_bias is not None
    assert reference.out_proj.bias is not None

    with torch.no_grad():
        reference.in_proj_weight.copy_(torch.tensor(weights))
        reference.in_proj_bias.copy_(
            torch.tensor(np.concatenate(biases))
        )

        reference.out_proj.weight.copy_(
            torch.tensor(model.out_proj.weight.data)
        )
        reference.out_proj.bias.copy_(
            torch.tensor(model.out_proj.bias.data)
        )

    data = rng.normal(size=(2, 4, dim))

    x = Tensor(data, requires_grad=True, dtype=np.float64)
    tx = torch.tensor(data, requires_grad=True)

    mask = (
        torch.triu(
            torch.ones(4, 4, dtype=torch.bool),
            diagonal=1,
        )
        if causal else None
    )

    y = model(x)
    ref, _ = reference(tx, tx, tx, attn_mask=mask)

    grad = rng.normal(size=y.shape)

    y.backward(grad)
    ref.backward(torch.tensor(grad))

    assert x.grad is not None
    assert tx.grad is not None

    np.testing.assert_allclose(
        y.data, ref.detach().numpy(),
        rtol=1e-8, atol=1e-9,
    )

    np.testing.assert_allclose(
        x.grad, tx.grad.numpy(),
        rtol=1e-8, atol=1e-9,
    )
