"""Closed-form ridge regression: linear baseline for the synthetic task. Owner: M2.

Same splits, standardization and seeds as the network; penalty chosen on validation.
The intercept is not penalized.
"""
import numpy as np


def fit(X, y, lam):
    """Return (w, b)."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if lam < 0:
        raise ValueError("Ridge penalty must be nonnegative")
    xm, ym = X.mean(axis=0), y.mean(axis=0)
    Xc, yc = X - xm, y - ym
    if lam == 0:
        w = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    else:
        w = np.linalg.solve(Xc.T @ Xc / len(X) + lam * np.eye(X.shape[1]), Xc.T @ yc / len(X))
    return w, ym - xm @ w


def predict(w, b, X):
    return X @ w + b
