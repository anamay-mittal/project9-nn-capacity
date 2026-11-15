"""One-hidden-layer network: forward pass, loss and backpropagation. Owner: M1.

NumPy only. Arrays keep the dtype of the parameters (float64 everywhere in the
project; float32 is used only by the gradient-check precision study).

Shapes, for a batch X of shape (n, d):
    W1 (m, d), b1 (m,), W2 (k, m), b2 (k,)
    A = X W1^T + b1,   H = phi(A),   Z = H W2^T + b2

Parameters are a dict {"W1", "b1", "W2", "b2"}; gradients use the same keys.
A dict with only {"W2", "b2"} (W2 of shape (k, d)) is the zero-hidden-layer
model Z = X W2^T + b2, i.e. ridge or logistic regression through the same code.

Losses (both are mean negative log-likelihoods):
    task="regression":      (1 / 2n) * sum of squared errors   (Y has shape (n, k))
    task="classification":  cross-entropy on softmax(Z)        (Y is one-hot, (n, k))
Weight decay adds (lam / 2) * (||W1||^2 + ||W2||^2). Biases are not penalized.

Backward pass (plan section 3.2), with Yhat = Z or softmax(Z):
    Delta2 = (Yhat - Y) / n
    dW2 = Delta2^T H + lam * W2          db2 = Delta2^T 1
    Delta1 = (Delta2 W2) * phi'(A)
    dW1 = Delta1^T X + lam * W1          db1 = Delta1^T 1
"""
import numpy as np

ACTIVATIONS = ("tanh", "relu")
TASKS = ("regression", "classification")


def n_params(d, m, k):
    """Parameter count p = m(d + 1) + k(m + 1)."""
    return m * (d + 1) + k * (m + 1)


def act(A, kind):
    """Return phi(A) for kind in ACTIVATIONS."""
    if kind == "tanh":
        return np.tanh(A)
    if kind == "relu":
        return np.maximum(A, 0)
    raise ValueError(f"unknown activation {kind!r}")


def act_grad(A, kind):
    """Return phi'(A), elementwise. ReLU uses 0 at the kink."""
    if kind == "tanh":
        return 1 - np.tanh(A) ** 2
    if kind == "relu":
        return (A > 0).astype(A.dtype)
    raise ValueError(f"unknown activation {kind!r}")


def log_softmax(Z):
    """Row-wise log-softmax using the log-sum-exp trick."""
    shifted = Z - Z.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def forward(params, X, activation="tanh"):
    """Return (Z, cache). cache holds A and H for the backward pass."""
    if "W1" in params:
        A = X @ params["W1"].T + params["b1"]
        H = act(A, activation)
    else:  # zero hidden layers: the "hidden" representation is the input
        A, H = None, X
    Z = H @ params["W2"].T + params["b2"]
    return Z, {"A": A, "H": H}


def predict(params, X, task, activation="tanh"):
    """Return Z for regression, class probabilities for classification."""
    Z, _ = forward(params, X, activation)
    if task == "regression":
        return Z
    if task == "classification":
        return np.exp(log_softmax(Z))
    raise ValueError(f"unknown task {task!r}")


def _data_loss_and_yhat(Z, Y, task):
    n = Z.shape[0]
    if task == "regression":
        return 0.5 * np.sum((Z - Y) ** 2) / n, Z
    if task == "classification":
        logp = log_softmax(Z)
        return -np.sum(Y * logp) / n, np.exp(logp)
    raise ValueError(f"unknown task {task!r}")


def _penalty(params, weight_decay):
    if weight_decay == 0.0:
        return 0.0
    sq = sum(np.sum(params[name] ** 2) for name in ("W1", "W2") if name in params)
    return 0.5 * weight_decay * sq


def _as_2d(Y, n):
    return Y.reshape(n, -1) if Y.ndim == 1 else Y


def loss_and_grads(params, X, Y, task, activation="tanh", weight_decay=0.0):
    """Return (loss, grads).

    This is the ONLY place gradients are computed. The training loop, the
    gradient check and the zero-hidden-layer path all call it.
    """
    n = X.shape[0]
    Y = _as_2d(Y, n)
    Z, cache = forward(params, X, activation)
    data_loss, Yhat = _data_loss_and_yhat(Z, Y, task)
    loss = data_loss + _penalty(params, weight_decay)

    W2 = params["W2"]
    delta2 = (Yhat - Y) / n                                   # (n, k)
    grads = {
        "W2": delta2.T @ cache["H"] + weight_decay * W2,      # (k, m)
        "b2": delta2.sum(axis=0),                             # (k,)
    }
    if "W1" in params:
        delta1 = (delta2 @ W2) * act_grad(cache["A"], activation)   # (n, m)
        grads["W1"] = delta1.T @ X + weight_decay * params["W1"]    # (m, d)
        grads["b1"] = delta1.sum(axis=0)                            # (m,)
    return loss, grads


def loss_only(params, X, Y, task, activation="tanh", weight_decay=0.0):
    """Loss without gradients, for evaluation and finite differences."""
    Y = _as_2d(Y, X.shape[0])
    Z, _ = forward(params, X, activation)
    return _data_loss_and_yhat(Z, Y, task)[0] + _penalty(params, weight_decay)
