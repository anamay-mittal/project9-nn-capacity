"""Teacher-student regression task. Owner: M2.

x ~ N(0, I) in d = 20 dimensions; y = f*(x) + noise, where f* is a fixed random
teacher with 16 tanh hidden units. Noise variance is set so Var(f*) / noise = 10.
The teacher is generated once, saved to disk and never changed.

Sizes: train n in {100, 300, 1000, 3000, 10000}; validation 1,000 fresh samples;
test 20,000 fresh samples, written once and read only by test_eval.py.
"""
import numpy as np
from pathlib import Path

from nn.init import init_params
from nn.model import predict

D = 20
TEACHER_WIDTH = 16
SNR = 10.0


def make_teacher(seed):
    """Create and return the teacher parameters and the noise variance."""
    params = init_params(D, TEACHER_WIDTH, 1, "tanh", np.random.default_rng(seed))
    calibration = np.random.default_rng(np.random.SeedSequence([seed, 991])).standard_normal((50000, D))
    signal_variance = float(np.var(predict(params, calibration, "regression")))
    return dict(params=params, noise_variance=signal_variance / SNR,
                signal_variance=signal_variance, seed=int(seed))


def load_teacher(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(params={key: saved[key].copy() for key in ("W1", "b1", "W2", "b2")},
                    noise_variance=float(saved["noise_variance"]),
                    signal_variance=float(saved["signal_variance"]), seed=int(saved["seed"]))


def ensure_teacher(path="data/teacher.npz", seed=2026):
    path = Path(path)
    if path.exists():
        teacher = load_teacher(path)
        if teacher["seed"] != seed:
            raise ValueError("Saved teacher seed differs; use the fixed project teacher")
        return teacher
    teacher = make_teacher(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **teacher["params"], **{k: v for k, v in teacher.items() if k != "params"})
    return teacher


def sample(teacher, n, rng, noise=True):
    """Return (X, y) with X of shape (n, D) and y of shape (n, 1)."""
    # Separate streams preserve both X and noise prefixes as n changes.
    x_seed, noise_seed = rng.integers(0, 2**63 - 1, size=2)
    X = np.random.default_rng(x_seed).standard_normal((n, D))
    y = predict(teacher["params"], X, "regression")
    if noise:
        y = y + np.sqrt(teacher["noise_variance"]) * np.random.default_rng(noise_seed).standard_normal((n, 1))
    return X, y


def train_val_split(teacher, n, data_seed, n_val=1000):
    """Return X_train, y_train, X_val, y_val for one data seed. Never the test set."""
    if n <= 0 or n_val <= 0:
        raise ValueError("Split sizes must be positive")
    train_rng = np.random.default_rng(np.random.SeedSequence([data_seed, 101]))
    val_rng = np.random.default_rng(np.random.SeedSequence([data_seed, 102]))
    X, y = sample(teacher, n, train_rng)
    Xv, yv = sample(teacher, n_val, val_rng)
    return X, y, Xv, yv
