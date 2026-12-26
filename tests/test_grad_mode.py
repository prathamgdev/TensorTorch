from tensortorch import Tensor, no_grad


def test_no_grad():
    x = Tensor(3.0, requires_grad=True)

    with no_grad():
        y = x * 2

    assert not y.requires_grad
    assert len(y._prev) == 0


def test_grad_mode_restored():
    x = Tensor(3.0, requires_grad=True)

    with no_grad():
        with no_grad():
            assert not (x * 2).requires_grad

        assert not (x * 3).requires_grad

    assert (x * 4).requires_grad
