"""Parameter initialization. Owner: M1.

Glorot uniform for tanh, He normal for ReLU, zero biases (plan section 2.2).
`scale` multiplies the initial weights; it is the control for diagnostic case D3.
"""
import numpy as np


def _weights(fan_out, fan_in, activation, rng):
    if activation == "tanh":      # Glorot uniform
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return rng.uniform(-limit, limit, size=(fan_out, fan_in))
    if activation == "relu":      # He normal
        return rng.standard_normal((fan_out, fan_in)) * np.sqrt(2.0 / fan_in)
    raise ValueError(f"unknown activation {activation!r}")


def init_params(d, m, k, activation="tanh", rng=None, scale=1.0):
    """Return {"W1": (m, d), "b1": (m,), "W2": (k, m), "b2": (k,)} in float64.

    rng is a numpy Generator seeded from the init seed (never the data seed).
    W1 is drawn before W2, so a given seed always gives the same network.
    """
    rng = np.random.default_rng() if rng is None else rng
    return {
        "W1": scale * _weights(m, d, activation, rng),
        "b1": np.zeros(m),
        "W2": scale * _weights(k, m, activation, rng),
        "b2": np.zeros(k),
    }


def init_linear(d, k):
    """Zero-initialized zero-hidden-layer model {"W2": (k, d), "b2": (k,)}."""
    return {"W2": np.zeros((k, d)), "b2": np.zeros(k)}
