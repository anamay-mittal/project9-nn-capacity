"""Parameter initialization. Owner: M1.

Glorot uniform for tanh, He normal for ReLU, zero biases (plan section 2.2).
`scale` multiplies the initial weights; it is the control for diagnostic case D3.
"""
import numpy as np


def init_params(d, m, k, activation="tanh", rng=None, scale=1.0):
    """Return {"W1": (m, d), "b1": (m,), "W2": (k, m), "b2": (k,)} in float64.

    rng is a numpy Generator seeded from the init seed (never the data seed).
    """
    raise NotImplementedError("M1: init_params")
