from collections.abc import Iterable

import numpy as np

from ..tensor import Tensor


class Optimizer:
    def __init__(self, parameters: Iterable[Tensor], lr: float):
        self.params = list(dict.fromkeys(parameters))

        if not self.params:
            raise ValueError("Optimizer requires parameters")

        if not np.isfinite(lr) or lr < 0:
            raise ValueError("Invalid learning rate")

        self.lr = lr

    def zero_grad(self):
        for param in self.params:
            param.zero_grad()

    def step(self):
        raise NotImplementedError
