"""Multinomial logistic regression with L2 penalty: linear baseline for
Fashion-MNIST. Owner: M2.

Same splits, preprocessing and seeds as the network; penalty chosen on validation.
Also trained by the shared optimizer under the common budget (plan section 7.1).
"""
import numpy as np


def fit(X, Y, lam, **optim_kwargs):
    """Return (W, b)."""
    raise NotImplementedError("M2: logistic.fit")


def predict_proba(W, b, X):
    raise NotImplementedError("M2: logistic.predict_proba")
