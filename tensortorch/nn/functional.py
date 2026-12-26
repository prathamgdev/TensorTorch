import numpy as np

from ..tensor import Tensor


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    return x.softmax(axis)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    return x.log_softmax(axis)


def cross_entropy(logits: Tensor, targets) -> Tensor:
    targets = np.asarray(targets)

    if logits.ndim != 2 or 0 in logits.shape:
        raise ValueError("Logits must have shape (batch, classes)")

    batch_size, num_classes = logits.shape

    if targets.shape != (batch_size,):
        raise ValueError("Invalid target shape")

    if not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Targets must contain integer class indices")

    if np.any(targets < 0) or np.any(targets >= num_classes):
        raise ValueError("Target class index out of range")

    one_hot = np.zeros(logits.shape, dtype=logits.dtype)
    one_hot[np.arange(batch_size), targets] = 1

    log_probs = log_softmax(logits, axis=1)

    return -(log_probs * one_hot).sum(axis=1).mean()
