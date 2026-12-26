from typing import Callable
from .autograd import backward
import numpy as np
from numpy.typing import DTypeLike
from .grad_mode import is_grad_enabled
from .spatial import im2col, col2im, pair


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
        requires_grad = is_grad_enabled() and any(
    p.requires_grad for p in parents
)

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

    def conv2d(self, weight, stride=1, padding=0):
        weight = self._as_tensor(weight)

        if self.ndim != 4 or weight.ndim != 4:
            raise ValueError("Conv2D requires NCHW tensors")

        if self.shape[1] != weight.shape[1]:
            raise ValueError("Input channel mismatch")

        if 0 in weight.shape:
            raise ValueError("Invalid convolution weight shape")

        stride = pair(stride, "stride")
        padding = pair(padding, "padding", minimum=0)

        n = self.shape[0]
        out_channels = weight.shape[0]
        kernel = weight.shape[2:]

        columns, oh, ow = im2col(
            self.data, kernel, stride, padding
        )

        flat_weight = weight.data.reshape(out_channels, -1)

        data = (columns @ flat_weight.T).reshape(
            n, oh, ow, out_channels
        ).transpose(0, 3, 1, 2)

        def backward(grad):
            grad_output = grad.transpose(
                0, 2, 3, 1
            ).reshape(-1, out_channels)

            grad_input = None
            grad_weight = None

            if self.requires_grad:
                grad_columns = grad_output @ flat_weight

                grad_input = col2im(
                    grad_columns,
                    self.shape,
                    kernel,
                    stride,
                    padding,
                    oh,
                    ow,
                )

            if weight.requires_grad:
                grad_weight = (
                    grad_output.T @ columns
                ).reshape(weight.shape)

            return grad_input, grad_weight

        return self._result(
            data, (self, weight), backward
        )

    def max_pool2d(self, kernel_size, stride=None):
        if self.ndim != 4:
            raise ValueError("MaxPool2D requires NCHW tensors")

        kh, kw = pair(kernel_size, "kernel size")
        sh, sw = pair(
            kernel_size if stride is None else stride,
            "stride",
        )

        n, c, h, w = self.shape

        if kh > h or kw > w:
            raise ValueError("Pooling kernel exceeds input dimensions")

        windows = np.lib.stride_tricks.sliding_window_view(
            self.data, (kh, kw), axis=(2, 3)
        )

        windows = windows[:, :, ::sh, ::sw, :, :]

        oh, ow = windows.shape[2:4]

        flat = windows.reshape(n, c, oh, ow, kh * kw)
        indices = np.argmax(flat, axis=-1)

        data = np.take_along_axis(
            flat, indices[..., None], axis=-1
        )[..., 0]

        def backward(grad):
            result = np.zeros_like(self.data)

            for i in range(kh):
                for j in range(kw):
                    result[
                        :, :,
                        i:i + oh * sh:sh,
                        j:j + ow * sw:sw,
                    ] += grad * (indices == i * kw + j)

            return (result,)

        return self._result(data, (self,), backward)
