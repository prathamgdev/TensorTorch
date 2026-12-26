from ..tensor import Tensor
from ..spatial import pair
from .module import Module


class MaxPool2D(Module):
    def __init__(self, kernel_size, stride=None):
        self.kernel_size = pair(kernel_size, "kernel size")

        self.stride = pair(
            kernel_size if stride is None else stride,
            "stride",
        )

    def forward(self, x: Tensor) -> Tensor:
        return x.max_pool2d(self.kernel_size, self.stride)
