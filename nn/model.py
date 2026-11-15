"""One-hidden-layer network: forward pass, loss and backpropagation. Owner: M1.

NumPy only, float64 throughout (plan section 3.3).

Shapes, for a batch X of shape (n, d):
    W1 (m, d), b1 (m,), W2 (k, m), b2 (k,)
    A = X W1^T + b1,   H = phi(A),   Z = H W2^T + b2

Parameters are a dict {"W1", "b1", "W2", "b2"}; gradients use the same keys.

Losses (both are mean negative log-likelihoods):
    task="regression":      0.5 * mean squared error      (Y has shape (n, k))
    task="classification":  cross-entropy on softmax(Z)   (Y is one-hot, shape (n, k))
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


def activation(A, kind):
    """Return phi(A) for kind in ACTIVATIONS."""
    raise NotImplementedError("M1: activation")


def activation_grad(A, kind):
    """Return phi'(A), elementwise."""
    raise NotImplementedError("M1: activation_grad")


def log_softmax(Z):
    """Row-wise log-softmax using the log-sum-exp trick."""
    raise NotImplementedError("M1: log_softmax")


def forward(params, X, activation="tanh"):
    """Return (Z, cache). cache holds A and H for the backward pass."""
    raise NotImplementedError("M1: forward")


def predict(params, X, task, activation="tanh"):
    """Return Z for regression, class probabilities for classification."""
    raise NotImplementedError("M1: predict")


def loss_and_grads(params, X, Y, task, activation="tanh", weight_decay=0.0):
    """Return (loss, grads).

    This is the ONLY place gradients are computed. The training loop, the
    gradient check and the baselines' zero-hidden-layer path all call it.
    """
    raise NotImplementedError("M1: loss_and_grads")


def loss_only(params, X, Y, task, activation="tanh", weight_decay=0.0):
    """Loss without gradients, for evaluation and finite differences."""
    raise NotImplementedError("M1: loss_only")
