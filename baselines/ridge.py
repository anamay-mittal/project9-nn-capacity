"""Closed-form ridge regression: linear baseline for the synthetic task. Owner: M2.

Same splits, standardization and seeds as the network; penalty chosen on validation.
The intercept is not penalized.
"""
import numpy as np


def fit(X, y, lam):
    """Return (w, b)."""
    raise NotImplementedError("M2: ridge.fit")


def predict(w, b, X):
    raise NotImplementedError("M2: ridge.predict")
