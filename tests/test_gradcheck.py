"""Finite-difference gradient check (plan section 3.4). Gate for hour 6 of Day 1."""
import numpy as np
import pytest

from nn.gradcheck import (check_gradients, min_abs_preactivation, relative_error,
                          too_close_to_kink)
from nn.init import init_params
from nn.model import loss_and_grads
from nn.planted_bugs import BUGS, buggy_loss_and_grads

TOL = 1e-7
N_DRAWS = 20


@pytest.mark.parametrize("weight_decay", [0.0, 1e-2])
def test_gradcheck_tanh(tiny_problem, rng, weight_decay):
    p = tiny_problem
    for _ in range(N_DRAWS):
        params = init_params(p["d"], p["m"], p["k"], "tanh", rng)
        fn = lambda q: loss_and_grads(q, p["X"], p["Y"], p["task"], "tanh", weight_decay)
        report = check_gradients(fn, params, step=1e-5, tol=TOL)
        assert report["passed"], report


def test_gradcheck_relu_away_from_kinks(tiny_problem, rng):
    p = tiny_problem
    max_draws = 2000
    accepted = rejected = 0
    while accepted < N_DRAWS and accepted + rejected < max_draws:
        params = init_params(p["d"], p["m"], p["k"], "relu", rng)
        A = p["X"] @ params["W1"].T + params["b1"]
        if too_close_to_kink(A, 1e-3):
            rejected += 1
            continue
        assert min_abs_preactivation(params, p["X"]) >= 1e-3
        accepted += 1
        for wd in (0.0, 1e-2):
            fn = lambda q: loss_and_grads(q, p["X"], p["Y"], p["task"], "relu", wd)
            report = check_gradients(fn, params, step=1e-5, tol=TOL)
            assert report["passed"], (wd, report)
    assert accepted == N_DRAWS, f"only {accepted} draws accepted ({rejected} rejected)"
    print(f"{p['task']}: relu draws rejected near kinks: {rejected}")


@pytest.mark.parametrize("bug", BUGS)
def test_planted_bug_is_detected(tiny_problem, rng, bug):
    p = tiny_problem
    if bug == "transposed_W2" and p["k"] != p["m"]:
        pytest.skip("transposed_W2 is only shape-valid when k == m")
    params = init_params(p["d"], p["m"], p["k"], "tanh", rng)

    def fn(q, bug=bug):
        return buggy_loss_and_grads(q, p["X"], p["Y"], p["task"], "tanh",
                                    weight_decay=1e-2, bug=bug)

    report = check_gradients(fn, params, step=1e-5, tol=TOL)
    assert not report["passed"], (bug, report)

    # sanity: the same harness with no bug passes
    clean = check_gradients(lambda q: fn(q, bug=None), params, step=1e-5, tol=TOL)
    assert clean["passed"], clean


@pytest.mark.parametrize("task,k", [("regression", 1), ("classification", 3)])
@pytest.mark.parametrize("activation", ["tanh", "relu"])
def test_matches_pytorch_autograd(task, k, activation):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(123)
    n, d, m, lam = 6, 5, 4, 1e-2
    X = rng.standard_normal((n, d))
    Y = (rng.standard_normal((n, k)) if task == "regression"
         else np.eye(k)[rng.integers(0, k, size=n)])
    params = init_params(d, m, k, activation, rng)
    params["b1"] = 0.1 * rng.standard_normal(m)   # non-trivial biases
    params["b2"] = 0.1 * rng.standard_normal(k)

    loss, grads = loss_and_grads(params, X, Y, task, activation, lam)

    t = {name: torch.tensor(v, dtype=torch.float64, requires_grad=True)
         for name, v in params.items()}
    Xt = torch.tensor(X, dtype=torch.float64)
    Yt = torch.tensor(Y, dtype=torch.float64)
    A = Xt @ t["W1"].T + t["b1"]
    H = torch.tanh(A) if activation == "tanh" else torch.relu(A)
    Z = H @ t["W2"].T + t["b2"]
    if task == "regression":
        data = 0.5 * ((Z - Yt) ** 2).sum() / n
    else:
        data = -(Yt * torch.log_softmax(Z, dim=1)).sum() / n
    total = data + 0.5 * lam * ((t["W1"] ** 2).sum() + (t["W2"] ** 2).sum())
    total.backward()

    assert abs(float(total.detach()) - loss) < 1e-12 * max(1.0, abs(loss))
    torch_grads = {name: v.grad.numpy() for name, v in t.items()}
    assert relative_error(grads, torch_grads) < 1e-10
    for name in params:
        assert relative_error(grads[name], torch_grads[name]) < 1e-10, name
