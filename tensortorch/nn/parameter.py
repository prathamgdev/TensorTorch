import numpy as np
from numpy.typing import DTypeLike

from ..tensor import Tensor


class Parameter(Tensor):
    def __init__(
        self,
        data,
        requires_grad: bool = True,
        dtype: DTypeLike = np.float32,
    ):
        super().__init__(
            data,
            requires_grad=requires_grad,
            dtype=dtype,
        )