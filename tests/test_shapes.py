"""Every gradient has the shape of its parameter (plan section 3.5)."""
import pytest

from nn.init import init_params
from nn.model import loss_and_grads, n_params


def test_param_count_synthetic():
    # p = 22m + 1 for d = 20, k = 1
    for m in (1, 16, 512):
        assert n_params(d=20, m=m, k=1) == 22 * m + 1


@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_grad_shapes_match_params(tiny_problem, rng, activation):
    p = tiny_problem
    params = init_params(p["d"], p["m"], p["k"], activation, rng)
    assert params["W1"].shape == (p["m"], p["d"])
    assert params["W2"].shape == (p["k"], p["m"])
    _, grads = loss_and_grads(params, p["X"], p["Y"], p["task"], activation, weight_decay=1e-3)
    assert set(grads) == set(params)
    for name in params:
        assert grads[name].shape == params[name].shape
        assert grads[name].dtype == params[name].dtype == "float64"
