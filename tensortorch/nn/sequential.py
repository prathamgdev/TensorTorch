from ..tensor import Tensor
from .module import Module


class Sequential(Module):
    def __init__(self, *layers: Module):
        self.layers = layers

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)

        return x
