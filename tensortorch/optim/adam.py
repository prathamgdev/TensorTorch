import numpy as np

from ..tensor import Tensor
from .optimizer import Optimizer


class Adam(Optimizer):
    def __init__(
        self,
        parameters,
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ):
        super().__init__(parameters, lr)

        if not all(0 <= beta < 1 for beta in betas):
            raise ValueError("Betas must be in [0, 1)")

        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("Epsilon must be positive")

        self.beta1, self.beta2 = betas
        self.eps = eps

        self._state: dict[
            Tensor, tuple[np.ndarray, np.ndarray, int]
        ] = {}

    def step(self):
        for param in self.params:
            grad = param.grad

            if grad is None or not param.requires_grad:
                continue

            state = self._state.get(param)

            if state is None:
                m = np.zeros_like(param.data)
                v = np.zeros_like(param.data)
                t = 0
            else:
                m, v, t = state

            t += 1

            m = self.beta1 * m + (1 - self.beta1) * grad
            v = self.beta2 * v + (1 - self.beta2) * grad**2

            m_hat = m / (1 - self.beta1**t)
            v_hat = v / (1 - self.beta2**t)

            param.data[...] -= (
                self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            )

            self._state[param] = (m, v, t)
