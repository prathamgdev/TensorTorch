import numpy as np

from ..tensor import Tensor
from .optimizer import Optimizer


class SGD(Optimizer):
    def __init__(self, parameters, lr: float = 0.01,
                 momentum: float = 0.0):
        super().__init__(parameters, lr)

        if not 0 <= momentum < 1:
            raise ValueError("Momentum must be in [0, 1)")

        self.momentum = momentum
        self._velocity: dict[Tensor, np.ndarray] = {}

    def step(self):
        for param in self.params:
            grad = param.grad

            if grad is None or not param.requires_grad:
                continue

            if self.momentum:
                velocity = self._velocity.get(param)

                if velocity is None:
                    velocity = grad.copy()
                else:
                    velocity = self.momentum * velocity + grad

                self._velocity[param] = velocity
                grad = velocity

            param.data[...] -= self.lr * grad
