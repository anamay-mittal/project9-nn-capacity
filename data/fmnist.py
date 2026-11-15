"""Fashion-MNIST loading, standardization, PCA and splits. Owner: M2.

Standardize, then reduce to 64 PCA components. Both are fitted on the training
split only. Train n in {300, 1000, 3000, 10000}; validation is 5,000 images held
out from the official training set; the official 10,000 test images are read
only by test_eval.py.

Raw files are downloaded to data/raw/ (git-ignored).
"""
import numpy as np

N_COMPONENTS = 64
N_CLASSES = 10
N_VAL = 5000


def load_raw(split):
    """Return (images, labels) for split in {"train", "test"}."""
    raise NotImplementedError("M2: load_raw")


def fit_preprocessor(X_train, n_components=N_COMPONENTS):
    """Fit standardization + PCA on the training split; return a transform."""
    raise NotImplementedError("M2: fit_preprocessor")


def train_val_split(n, data_seed, n_val=N_VAL):
    """Return X_train, Y_train (one-hot), X_val, Y_val for one data seed."""
    raise NotImplementedError("M2: train_val_split")
