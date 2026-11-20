"""Fashion-MNIST loading, standardization, PCA and splits. Owner: M2.

Standardize, then reduce to 64 PCA components. Both are fitted on the training
split only. Train n in {300, 1000, 3000, 10000}; validation is 5,000 images held
out from the official training set; the official 10,000 test images are read
only by test_eval.py.

Raw files are downloaded to data/raw/ (git-ignored).
"""
import numpy as np
from functools import lru_cache
import gzip
import hashlib
from pathlib import Path
import struct
import urllib.request

N_COMPONENTS = 64
N_CLASSES = 10
N_VAL = 5000
RAW_DIR = Path("data/raw/fashion-mnist")
CACHE_DIR = Path("data/cache")
SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def _download(name):
    path = RAW_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".download")
        urllib.request.urlretrieve(SOURCE + name, temporary)
        temporary.replace(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Fashion-MNIST checksum mismatch: {path}")
    return path


def _idx(path):
    with gzip.open(path, "rb") as stream:
        magic = struct.unpack(">I", stream.read(4))[0]
        if magic not in (2049, 2051):
            raise ValueError("Unexpected IDX magic")
        ndim = magic & 255
        shape = struct.unpack(">" + "I" * ndim, stream.read(4 * ndim))
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape).copy()


@lru_cache(maxsize=2)
def load_raw(split, allow_test=False):
    """Return (images, labels) for split in {"train", "test"}."""
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    if split == "test" and not allow_test:
        raise PermissionError("Only test_eval.py may load the official test split")
    prefix = "train" if split == "train" else "t10k"
    X = _idx(_download(prefix + "-images-idx3-ubyte.gz")).reshape(-1, 784)
    y = _idx(_download(prefix + "-labels-idx1-ubyte.gz"))
    return X, y


def fit_preprocessor(X_train, n_components=N_COMPONENTS):
    """Fit standardization + PCA on the training split; return a transform."""
    X = np.asarray(X_train, dtype=np.float64) / 255.0
    if not 0 < n_components <= min(X.shape):
        raise ValueError("PCA components exceed training matrix rank bound")
    mean, scale = X.mean(axis=0), X.std(axis=0)
    scale[scale < 1e-12] = 1
    centered = (X - mean) / scale
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    # Resolve singular-vector sign ambiguity for deterministic serialized preprocessing.
    components = vt[:n_components].copy()
    for row in components:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    return dict(mean=mean, scale=scale, components=components)


def transform(preprocessor, X):
    X = np.asarray(X, dtype=np.float64) / 255.0
    return ((X - preprocessor["mean"]) / preprocessor["scale"]) @ preprocessor["components"].T


def split_bundle(n, data_seed, n_val=N_VAL, n_components=N_COMPONENTS):
    """Cache train-fitted PCA, transformed train/val arrays and split indices."""
    path = CACHE_DIR / f"fmnist_v1_n{n}_d{data_seed}_v{n_val}_p{n_components}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return {key: saved[key].copy() for key in saved.files}
    X, labels = load_raw("train")
    if n <= 0 or n_val <= 0 or n + n_val > len(X):
        raise ValueError("Invalid Fashion-MNIST split sizes")
    order = np.random.default_rng(np.random.SeedSequence([data_seed, 201])).permutation(len(X))
    val_ids, train_ids = order[:n_val], order[n_val:n_val + n]
    prep = fit_preprocessor(X[train_ids], n_components)
    bundle = dict(X=transform(prep, X[train_ids]), Y=np.eye(N_CLASSES)[labels[train_ids]],
                  Xv=transform(prep, X[val_ids]), Yv=np.eye(N_CLASSES)[labels[val_ids]],
                  train_indices=train_ids, val_indices=val_ids, **prep)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **bundle)
    return bundle


def train_val_split(n, data_seed, n_val=N_VAL):
    """Return X_train, Y_train (one-hot), X_val, Y_val for one data seed."""
    bundle = split_bundle(n, data_seed, n_val)
    return tuple(bundle[key] for key in ("X", "Y", "Xv", "Yv"))
