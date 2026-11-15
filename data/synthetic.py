"""Teacher-student regression task. Owner: M2.

x ~ N(0, I) in d = 20 dimensions; y = f*(x) + noise, where f* is a fixed random
teacher with 16 tanh hidden units. Noise variance is set so Var(f*) / noise = 10.
The teacher is generated once, saved to disk and never changed.

Sizes: train n in {100, 300, 1000, 3000, 10000}; validation 1,000 fresh samples;
test 20,000 fresh samples, written once and read only by test_eval.py.
"""
import numpy as np

D = 20
TEACHER_WIDTH = 16
SNR = 10.0


def make_teacher(seed):
    """Create and return the teacher parameters and the noise variance."""
    raise NotImplementedError("M2: make_teacher")


def load_teacher(path):
    raise NotImplementedError("M2: load_teacher")


def sample(teacher, n, rng, noise=True):
    """Return (X, y) with X of shape (n, D) and y of shape (n, 1)."""
    raise NotImplementedError("M2: sample")


def train_val_split(teacher, n, data_seed, n_val=1000):
    """Return X_train, y_train, X_val, y_val for one data seed. Never the test set."""
    raise NotImplementedError("M2: train_val_split")
