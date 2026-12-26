from tensortorch import Tensor, no_grad
from tensortorch.graph import trace, to_dot


def test_shared_parent_trace():
    x = Tensor(3.0, requires_grad=True)
    y = x * x

    nodes, edges = trace(y)

    assert nodes == [x, y]
    assert edges == [(x, y), (x, y)]


def test_constant_trace():
    x = Tensor(3.0, requires_grad=True)
    y = x + 2

    nodes, edges = trace(y)

    assert len(nodes) == 3
    assert len(edges) == 2


def test_dot_export():
    x = Tensor(3.0, requires_grad=True)
    y = x * x
    y.backward()

    dot = to_dot(y)

    assert "digraph TensorTorch" in dot
    assert "Multiply" in dot
    assert "Grad: 6" in dot


def test_no_grad_trace():
    x = Tensor(3.0, requires_grad=True)

    with no_grad():
        y = x * 2

    nodes, edges = trace(y)

    assert nodes == [y]
    assert not edges
