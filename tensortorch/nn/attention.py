import numpy as np
from numpy.typing import DTypeLike

from ..tensor import Tensor
from .linear import Linear
from .module import Module


class MultiHeadSelfAttention(Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        causal: bool = False,
        dtype: DTypeLike = np.float32,
        rng: np.random.Generator | None = None,
    ):
        if (
            embed_dim <= 0
            or num_heads <= 0
            or embed_dim % num_heads != 0
        ):
            raise ValueError("Invalid attention dimensions")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal

        rng = rng if rng is not None else np.random.default_rng()

        self.q_proj = Linear(embed_dim, embed_dim, dtype=dtype, rng=rng)
        self.k_proj = Linear(embed_dim, embed_dim, dtype=dtype, rng=rng)
        self.v_proj = Linear(embed_dim, embed_dim, dtype=dtype, rng=rng)
        self.out_proj = Linear(embed_dim, embed_dim, dtype=dtype, rng=rng)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, seq, _ = x.shape

        return x.reshape(
            batch, seq, self.num_heads, self.head_dim
        ).transpose(0, 2, 1, 3)

    def attention_weights(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.embed_dim:
            raise ValueError("Expected shape (batch, sequence, embedding)")

        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))

        scores = (
            q @ k.transpose(0, 1, 3, 2)
        ) / np.sqrt(self.head_dim)

        if self.causal:
            seq = x.shape[1]

            mask = np.triu(
                np.ones((seq, seq), dtype=bool), k=1
            )

            scores = scores + np.where(mask, -np.inf, 0.0)

        return scores.softmax(axis=-1)

    def forward(self, x: Tensor) -> Tensor:
        weights = self.attention_weights(x)
        values = self._split_heads(self.v_proj(x))

        context = weights @ values

        batch, seq, _ = x.shape

        context = context.transpose(
            0, 2, 1, 3
        ).reshape(batch, seq, self.embed_dim)

        return self.out_proj(context)
