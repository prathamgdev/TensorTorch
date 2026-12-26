from ..tensor import Tensor
from .module import Module


class Flatten(Module):
    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2:
            raise ValueError("Flatten requires a batch dimension")

        return x.reshape(x.shape[0], -1)
