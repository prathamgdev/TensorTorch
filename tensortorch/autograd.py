import numpy as np


def topological_sort(root):
    order = []
    visited = set()
    stack = [(root, False)]

    while stack:
        node, expanded = stack.pop()

        if expanded:
            order.append(node)
            continue

        if node in visited:
            continue

        visited.add(node)
        stack.append((node, True))

        for parent in node._prev:
            if parent.requires_grad:
                stack.append((parent, False))

    return order


def sum_to_shape(grad, shape):
    grad = np.asarray(grad)

    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad.reshape(shape)


def backward(output, gradient=None):
    if not output.requires_grad:
        raise RuntimeError("Tensor does not require gradients")

    if gradient is None:
        if output.data.size != 1:
            raise ValueError("Gradient required for non-scalar output")

        gradient = np.ones_like(output.data)
    else:
        gradient = np.asarray(gradient, dtype=output.dtype)

        if gradient.shape != output.shape:
            raise ValueError("Gradient shape must match tensor shape")

    gradients = {output: gradient}

    for node in reversed(topological_sort(output)):
        grad = gradients.pop(node, None)

        if grad is None:
            continue

        if not node._prev:
            if node.grad is None:
                node.grad = grad.copy()
            else:
                node.grad += grad

            continue

        for parent, parent_grad in zip(
            node._prev, node._backward(grad)
        ):
            if not parent.requires_grad:
                continue

            parent_grad = np.asarray(
                parent_grad, dtype=parent.dtype
            )

            parent_grad = sum_to_shape(
                parent_grad, parent.shape
            )

            if parent in gradients:
                gradients[parent] = (
                    gradients[parent] + parent_grad
                )
            else:
                gradients[parent] = parent_grad