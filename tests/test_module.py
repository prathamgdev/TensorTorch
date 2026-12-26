import numpy as np

from tensortorch import Tensor
from tensortorch.nn import Module, Parameter


class Scale(Module):
    def __init__(self, value):
        self.weight = Parameter(value)
        self.constant = Tensor(1.0)

    def forward(self, x):
        return x * self.weight


def test_parameter():
    p = Parameter([1, 2, 3])

    assert isinstance(p, Tensor)
    assert p.requires_grad
    assert p.dtype == np.float32


def test_frozen_parameter():
    p = Parameter(2.0, requires_grad=False)

    assert not p.requires_grad


def test_module_parameters():
    model = Scale(2.0)

    params = model.parameters()

    assert len(params) == 1
    assert params[0] is model.weight


def test_module_forward():
    model = Scale(3.0)
    x = Tensor([1, 2, 3])

    y = model(x)

    np.testing.assert_allclose(y.data, [3, 6, 9])

def test_nested_modules():
    class NestedModel(Module):
        def __init__(self):
            self.layers = [Scale(2.0), Scale(3.0)]

    model = NestedModel()
    params = model.parameters()

    assert len(params) == 2

def test_shared_parameter():
    class SharedScale(Scale):
        def __init__(self):
            super().__init__(2.0)
            self.shared = self.weight

    model = SharedScale()

    assert len(model.parameters()) == 1

def test_module_zero_grad():
    model = Scale(3.0)
    x = Tensor(2.0)

    y = model(x)
    y.backward()

    assert model.weight.grad is not None

    np.testing.assert_allclose(model.weight.grad, 2.0)

    model.zero_grad()

    assert model.weight.grad is None