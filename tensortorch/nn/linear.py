import numpy as np
from numpy.typing import DTypeLike

from ..tensor import Tensor
from .module import Module
from .parameter import Parameter


class Linear(Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        dtype: DTypeLike = np.float32,
        rng: np.random.Generator | None = None,
    ):
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Feature dimensions must be positive")

        self.in_features = in_features
        self.out_features = out_features

        rng = rng if rng is not None else np.random.default_rng()
        bound = np.sqrt(6.0 / in_features)

        self.weight = Parameter(
            rng.uniform(
                -bound,
                bound,
                size=(out_features, in_features),
            ),
            dtype=dtype,
        )

        self.bias = (
            Parameter(np.zeros(out_features), dtype=dtype)
            if bias
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError("Invalid input feature dimension")

        out = x @ self.weight.T

        if self.bias is not None:
            out = out + self.bias

        return out
