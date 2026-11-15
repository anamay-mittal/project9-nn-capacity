"""Reusable finite-difference gradient checker. Owner: M1.

Works on any function  params -> (loss, grads)  where params and grads are
dicts of NumPy arrays with the same keys. Example:

    fn = lambda p: loss_and_grads(p, X, Y, "regression", "tanh", 1e-3)
    report = check_gradients(fn, params)
    assert report["passed"], report["worst"]

Protocol (plan section 3.4):
    - small network: d = 5, m = 3, n = 4; k = 1 (regression) and k = 3 (classification)
    - central differences on every parameter, step 1e-5
    - relative error = ||g_a - g_n|| / (||g_a|| + ||g_n||), pass below 1e-7
    - 20 random parameter draws, with and without weight decay
    - ReLU: reject draws where any |pre-activation| < kink threshold; report how many
    - sensitivity: plant a known bug (nn/planted_bugs.py) and confirm the check fails

The reliability study behind these defaults is experiments/gradcheck_study.py;
the one-page recipe is docs/gradcheck_recipe.md.
"""
import numpy as np

DEFAULT_STEP = 1e-5
DEFAULT_TOL = 1e-7
DEFAULT_KINK_THRESHOLD = 1e-3


def _flat(g):
    if isinstance(g, dict):
        return np.concatenate([np.asarray(g[k], dtype=np.float64).ravel() for k in sorted(g)])
    return np.asarray(g, dtype=np.float64).ravel()


def relative_error(g_analytic, g_numeric):
    """||g_a - g_n|| / (||g_a|| + ||g_n||). Accepts arrays or dicts of arrays.
    Returns 0 when both gradients are exactly zero."""
    a, b = _flat(g_analytic), _flat(g_numeric)
    denom = np.linalg.norm(a) + np.linalg.norm(b)
    return 0.0 if denom == 0 else float(np.linalg.norm(a - b) / denom)


def numerical_grads(loss_fn, params, step=DEFAULT_STEP, scheme="central"):
    """Finite-difference gradient of loss_fn(params) for every entry of every
    array in params. scheme is "central" or "forward".

    Entries are perturbed in place and restored, in the dtype of the parameter
    (so a float32 parameter really takes a float32 step). Returns float64.
    """
    if scheme not in ("central", "forward"):
        raise ValueError(f"unknown scheme {scheme!r}")
    base = float(loss_fn(params)) if scheme == "forward" else None
    out = {}
    for name, p in params.items():
        g = np.zeros(p.shape, dtype=np.float64)
        for idx in np.ndindex(p.shape):
            orig = p[idx]
            p[idx] = orig + step
            plus = float(loss_fn(params))
            if scheme == "central":
                p[idx] = orig - step
                minus = float(loss_fn(params))
                g[idx] = (plus - minus) / (2 * step)
            else:
                g[idx] = (plus - base) / step
            p[idx] = orig
        out[name] = g
    return out


def check_gradients(loss_and_grads_fn, params, step=DEFAULT_STEP, tol=DEFAULT_TOL,
                    scheme="central"):
    """Check any function params -> (loss, grads).

    Returns a dict:
        passed      True if the overall AND every per-parameter relative error < tol
        rel_error   overall relative error (all parameters stacked)
        per_param   {name: relative error}
        worst       the single entry with the largest |analytic - numeric|:
                    {"param", "index", "analytic", "numeric", "abs_diff"}
        step, tol, scheme
    """
    _, analytic = loss_and_grads_fn(params)
    numeric = numerical_grads(lambda q: loss_and_grads_fn(q)[0], params, step, scheme)

    per_param = {name: relative_error(analytic[name], numeric[name]) for name in params}
    overall = relative_error(analytic, numeric)

    worst = None
    for name in params:
        diff = np.abs(np.asarray(analytic[name], dtype=np.float64) - numeric[name])
        idx = np.unravel_index(np.argmax(diff), diff.shape)
        if worst is None or diff[idx] > worst["abs_diff"]:
            worst = {"param": name, "index": tuple(int(i) for i in idx),
                     "analytic": float(analytic[name][idx]),
                     "numeric": float(numeric[name][idx]),
                     "abs_diff": float(diff[idx])}

    return {
        "passed": bool(overall < tol and all(e < tol for e in per_param.values())),
        "rel_error": overall,
        "per_param": per_param,
        "worst": worst,
        "step": step, "tol": tol, "scheme": scheme,
    }


def min_abs_preactivation(params, X):
    """Smallest |pre-activation| of the hidden layer over the batch."""
    A = X @ params["W1"].T + params["b1"]
    return float(np.min(np.abs(A)))


def too_close_to_kink(pre_activations, threshold=DEFAULT_KINK_THRESHOLD):
    """ReLU rejection rule: True if any |pre-activation| is below threshold.
    A finite difference that straddles the kink at 0 is not a derivative."""
    return bool(np.min(np.abs(pre_activations)) < threshold)
