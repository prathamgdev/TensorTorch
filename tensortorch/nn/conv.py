import numpy as np
from numpy.typing import DTypeLike

from ..tensor import Tensor
from ..spatial import pair
from .module import Module
from .parameter import Parameter


class Conv2D(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        bias: bool = True,
        dtype: DTypeLike = np.float32,
        rng: np.random.Generator | None = None,
    ):
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("Channel dimensions must be positive")

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel_size = pair(kernel_size, "kernel size")
        self.stride = pair(stride, "stride")
        self.padding = pair(padding, "padding", minimum=0)

        kh, kw = self.kernel_size
        fan_in = in_channels * kh * kw

        rng = rng if rng is not None else np.random.default_rng()
        bound = np.sqrt(6.0 / fan_in)

        self.weight = Parameter(
            rng.uniform(
                -bound,
                bound,
                size=(out_channels, in_channels, kh, kw),
            ),
            dtype=dtype,
        )

        self.bias = (
            Parameter(np.zeros(out_channels), dtype=dtype)
            if bias else None
        )

    def forward(self, x: Tensor) -> Tensor:
        out = x.conv2d(
            self.weight,
            stride=self.stride,
            padding=self.padding,
        )

        if self.bias is not None:
            out = out + self.bias.reshape(1, -1, 1, 1)

        return out
