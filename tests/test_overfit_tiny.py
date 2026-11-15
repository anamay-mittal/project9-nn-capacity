"""Training sanity checks on a 10-point dataset (plan section 3.5)."""
import numpy as np
import pytest

from nn.init import init_linear, init_params
from nn.model import forward, loss_and_grads
from nn.optim import train

N, D = 10, 5


def _data(task, seed, k=3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    if task == "regression":
        return X, rng.standard_normal((N, 1)), 1, rng
    labels = rng.integers(0, k, size=N)
    return X, np.eye(k)[labels], k, rng


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_loss_decreases_under_full_batch_gd(task):
    X, Y, k, rng = _data(task, 1)
    params = init_params(D, 8, k, "tanh", rng)
    hist = train(params, X, Y, task, "tanh", weight_decay=0.0, lr=0.01, momentum=0.0,
                 batch_size=None, max_epochs=200, rng=rng, stop_on_convergence=False)
    losses = np.array(hist["train_loss"])
    assert len(losses) == 201
    assert np.all(np.diff(losses) <= 1e-12), np.max(np.diff(losses))
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_width_64_memorizes_10_points(task):
    X, Y, k, rng = _data(task, 2)
    params = init_params(D, 64, k, "tanh", rng)
    hist = train(params, X, Y, task, "tanh", weight_decay=0.0, lr=0.05, momentum=0.9,
                 batch_size=None, max_epochs=3000, rng=rng, stop_on_convergence=False)
    final = hist["train_loss"][-1]
    if task == "regression":
        assert final < 1e-6, final
    else:
        Z, _ = forward(params, X, "tanh")
        assert np.all(Z.argmax(axis=1) == Y.argmax(axis=1))
        assert final < 1e-2, final


def test_zero_hidden_layer_matches_ridge():
    rng = np.random.default_rng(3)
    n, d, lam = 30, 3, 0.1
    X = rng.standard_normal((n, d)) + 1.0          # nonzero mean exercises the bias
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.7 + 0.1 * rng.standard_normal(n)
    Y = y.reshape(n, 1)

    xbar, ybar = X.mean(axis=0), y.mean()
    Xc, yc = X - xbar, y - ybar
    w = np.linalg.solve(Xc.T @ Xc / n + lam * np.eye(d), Xc.T @ yc / n)
    b = ybar - xbar @ w

    star = {"W2": w.reshape(1, d).copy(), "b2": np.array([b])}
    _, g = loss_and_grads(star, X, Y, "regression", weight_decay=lam)
    gnorm = np.sqrt(sum(np.sum(v ** 2) for v in g.values()))
    assert gnorm < 1e-10, gnorm

    params = init_linear(d, 1)
    hist = train(params, X, Y, "regression", weight_decay=lam, lr=0.1, momentum=0.0,
                 batch_size=None, max_epochs=20000, stop_on_convergence=False)
    assert hist["grad_norm"][-1] < 1e-9, hist["grad_norm"][-1]
    np.testing.assert_allclose(params["W2"].ravel(), w, atol=1e-6)
    np.testing.assert_allclose(params["b2"], [b], atol=1e-6)
