import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def pair(value, name, minimum=1):
    if isinstance(value, (int, np.integer)):
        value = (value, value)
    else:
        value = tuple(value)

    if len(value) != 2 or any(
        not isinstance(v, (int, np.integer)) or v < minimum
        for v in value
    ):
        raise ValueError(f"Invalid {name}")

    return int(value[0]), int(value[1])


def im2col(x, kernel, stride, padding):
    n, c, h, w = x.shape
    kh, kw = kernel
    sh, sw = stride
    ph, pw = padding

    padded = np.pad(
        x,
        ((0, 0), (0, 0), (ph, ph), (pw, pw)),
    ) if ph or pw else x

    if kh > h + 2 * ph or kw > w + 2 * pw:
        raise ValueError("Kernel exceeds input dimensions")

    windows = sliding_window_view(
        padded, (kh, kw), axis=(2, 3)
    )

    windows = windows[:, :, ::sh, ::sw, :, :]

    oh, ow = windows.shape[2:4]

    columns = np.ascontiguousarray(
        windows.transpose(0, 2, 3, 1, 4, 5)
    ).reshape(n * oh * ow, c * kh * kw)

    return columns, oh, ow


def col2im(columns, shape, kernel, stride, padding, oh, ow):
    n, c, h, w = shape
    kh, kw = kernel
    sh, sw = stride
    ph, pw = padding

    patches = columns.reshape(
        n, oh, ow, c, kh, kw
    ).transpose(0, 3, 1, 2, 4, 5)

    result = np.zeros(
        (n, c, h + 2 * ph, w + 2 * pw),
        dtype=columns.dtype,
    )

    for i in range(kh):
        for j in range(kw):
            result[
                :, :,
                i:i + oh * sh:sh,
                j:j + ow * sw:sw,
            ] += patches[..., i, j]

    return result[:, :, ph:ph + h, pw:pw + w]
