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

    def __matmul__(self, other):
        other = self._as_tensor(other)

        a = self.data
        b = other.data
        data = np.matmul(a, b)

        def backward(grad):
            left = a[np.newaxis, :] if a.ndim == 1 else a
            right = b[:, np.newaxis] if b.ndim == 1 else b

            if a.ndim == 1 and b.ndim == 1:
                grad = np.asarray(grad).reshape(1, 1)
            elif a.ndim == 1:
                grad = np.expand_dims(grad, axis=-2)
            elif b.ndim == 1:
                grad = np.expand_dims(grad, axis=-1)

            grad_a = np.matmul(
                grad, np.swapaxes(right, -1, -2)
            )
            grad_b = np.matmul(
                np.swapaxes(left, -1, -2), grad
            )

            if a.ndim == 1:
                grad_a = np.squeeze(grad_a, axis=-2)

            if b.ndim == 1:
                grad_b = np.squeeze(grad_b, axis=-1)

            return grad_a, grad_b

        return self._result(data, (self, other), backward)

    def matmul(self, other):
        return self @ other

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


    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ):
        data = self.data.sum(axis=axis, keepdims=keepdims)

        def backward(grad):
            if axis is not None and not keepdims and self.ndim:
                grad = np.expand_dims(grad, axis=axis)

            return (np.broadcast_to(grad, self.shape),)

        return self._result(data, (self,), backward)

    def mean(
        self,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ):
        if axis is None:
            count = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            count = int(np.prod([self.shape[i] for i in axes]))

        return self.sum(axis=axis, keepdims=keepdims) / count

    def reshape(self, *shape):
        return self._result(
            self.data.reshape(*shape),
            (self,),
            lambda grad: (grad.reshape(self.shape),),
        )

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])

        if not axes:
            axes = tuple(reversed(range(self.ndim)))

        data = np.transpose(self.data, axes)
        normalized = tuple(axis % self.ndim for axis in axes)
        inverse = tuple(np.argsort(normalized))

        return self._result(
            data,
            (self,),
            lambda grad: (np.transpose(grad, inverse),),
        )

    @property
    def T(self):
        return self.transpose()

    def exp(self):
        data = np.exp(self.data)

        return self._result(
            data,
            (self,),
            lambda grad: (grad * data,),
        )

    def log(self):
        return self._result(
            np.log(self.data),
            (self,),
            lambda grad: (grad / self.data,),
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
    def relu(self):
        data = np.maximum(self.data, 0)
        mask = self.data > 0

        return self._result(
            data,
            (self,),
            lambda grad: (grad * mask,),
        )

    def log_softmax(self, axis: int = -1):
        shifted = self.data - np.max(
            self.data, axis=axis, keepdims=True
        )

        exp_shifted = np.exp(shifted)
        normalizer = exp_shifted.sum(axis=axis, keepdims=True)

        data = shifted - np.log(normalizer)
        probs = exp_shifted / normalizer

        def backward(grad):
            return (
                grad - probs * grad.sum(axis=axis, keepdims=True),
            )

        return self._result(data, (self,), backward)

    def softmax(self, axis: int = -1):
        return self.log_softmax(axis).exp()
