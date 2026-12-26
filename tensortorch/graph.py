import json
from collections import Counter

from .tensor import Tensor


def trace(output: Tensor):
    nodes = []
    edges = []
    visited = set()
    stack = [(output, False)]

    while stack:
        node, expanded = stack.pop()

        if expanded:
            nodes.append(node)
            continue

        if node in visited:
            continue

        visited.add(node)
        stack.append((node, True))

        for parent in node._prev:
            edges.append((parent, node))
            stack.append((parent, False))

    return nodes, edges


def operation_name(node):
    if not node._prev:
        return type(node).__name__

    name = (
        node._backward.__qualname__
        .split(".<locals>")[0]
        .rsplit(".", 1)[-1]
    )

    names = {
        "__add__": "Add",
        "__mul__": "Multiply",
        "__pow__": "Power",
        "__truediv__": "Divide",
        "__matmul__": "MatMul",
        "relu": "ReLU",
        "conv2d": "Conv2D",
        "max_pool2d": "MaxPool2D",
        "log_softmax": "LogSoftmax",
    }

    return names.get(name, name)


def node_label(node):
    lines = [operation_name(node), f"Shape: {node.shape}"]

    if node.data.size == 1:
        lines.append(f"Value: {node.data.item():.4g}")

    grad = node.grad

    if grad is not None and grad.size == 1:
        lines.append(f"Grad: {grad.item():.4g}")

    return "\n".join(lines)


def to_dot(output: Tensor) -> str:
    nodes, edges = trace(output)

    ids = {
        node: f"n{i}"
        for i, node in enumerate(nodes)
    }

    lines = [
        "digraph TensorTorch {",
        "  rankdir=LR;",
        "  node [shape=box, style=rounded];",
    ]

    for node in nodes:
        label = json.dumps(node_label(node))

        lines.append(
            f"  {ids[node]} [label={label}];"
        )

    for (source, target), count in Counter(edges).items():
        label = f' [label="{count}"]' if count > 1 else ""

        lines.append(
            f"  {ids[source]} -> {ids[target]}{label};"
        )

    lines.append("}")

    return "\n".join(lines)
