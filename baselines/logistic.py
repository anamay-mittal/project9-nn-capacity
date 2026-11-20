"""Multinomial logistic regression with L2 penalty: linear baseline for
Fashion-MNIST. Owner: M2.

Same splits, preprocessing and seeds as the network; penalty chosen on validation.
Also trained by the shared optimizer under the common budget (plan section 7.1).
"""
import numpy as np


def fit(X, Y, lam, **optim_kwargs):
    """Return (W, b)."""
    from nn.init import init_linear
    from nn.optim import train
    params = init_linear(X.shape[1], Y.shape[1])
    train(params, X, Y, "classification", weight_decay=lam, **optim_kwargs)
    return params["W2"], params["b2"]


def predict_proba(W, b, X):
    from nn.model import log_softmax
    return np.exp(log_softmax(X @ W.T + b))
