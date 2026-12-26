from typing import Callable
from .autograd import backward
import numpy as np
from numpy.typing import DTypeLike


class Tensor:
    def __init__(
        self,
        data,
        requires_grad: bool = False,
        dtype: DTypeLike = np.float32,
    ):
        self.data = np.array(data, dtype=dtype)
        self.requires_grad = requires_grad
        self.grad:np.ndarray | None=None
        self._prev: tuple[Tensor, ...] = ()
        self._backward: Callable = lambda grad: ()

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype


    def backward(self, gradient=None):
        backward(self, gradient)

    def zero_grad(self):
        self.grad = None

    def __repr__(self):
        return (
            f"Tensor({self.data}, "
            f"requires_grad={self.requires_grad})"
        )

    def _as_tensor(self, other):
        if isinstance(other, Tensor):
            return other

        return Tensor(other, dtype=self.dtype)

    @staticmethod
    def _result(data, parents, backward):
        data = np.asarray(data)
        requires_grad = any(p.requires_grad for p in parents)

        out = Tensor(data, requires_grad, dtype=data.dtype)

        if requires_grad:
            out._prev = parents
            out._backward = backward

        return out

    def __add__(self, other):
        other = self._as_tensor(other)

        return self._result(
            self.data + other.data,
            (self, other),
            lambda grad: (grad, grad),
        )

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = self._as_tensor(other)

        return self._result(
            self.data * other.data,
            (self, other),
            lambda grad: (
                grad * other.data,
                grad * self.data,
            ),
        )

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-self._as_tensor(other))

    def __rsub__(self, other):
        return self._as_tensor(other) - self

    def __truediv__(self, other):
        other = self._as_tensor(other)

        return self._result(
            self.data / other.data,
            (self, other),
            lambda grad: (
                grad / other.data,
                -grad * self.data / other.data**2,
            ),
        )

    def __rtruediv__(self, other):
        return self._as_tensor(other) / self

    def __pow__(self, exponent):
        return self._result(
            self.data**exponent,
            (self,),
            lambda grad: (
                np.zeros_like(self.data)
                if exponent == 0
                else grad * exponent * self.data**(exponent - 1),
            ),
        )