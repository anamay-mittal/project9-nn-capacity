"""Deliberately wrong backward passes, for testing the gradient checker. Owner: M1.

NEVER use this for training. It exists so the sensitivity test and study P4
(plan section 3.6) can confirm that the checker catches realistic bugs. The
loss is always correct; only the gradients are wrong.
"""
import numpy as np

from nn.model import _as_2d, _data_loss_and_yhat, _penalty, act_grad, forward

BUGS = (
    "missing_phi_prime",       # Delta1 = Delta2 W2, without the phi'(A) factor
    "missing_1_over_n",        # Delta2 = Yhat - Y, not divided by n
    "dropped_weight_decay",    # lam * W terms left out of the gradients
    "transposed_W2",           # Delta1 uses W2^T (only shape-valid when k == m)
    "output_not_minus_target", # Delta2 = Yhat / n, target not subtracted
)


def buggy_loss_and_grads(params, X, Y, task, activation="tanh", weight_decay=0.0, bug=None):
    """Same contract as nn.model.loss_and_grads, with one planted bug.
    bug=None reproduces the correct gradients."""
    if bug is not None and bug not in BUGS:
        raise ValueError(f"unknown bug {bug!r}")
    n = X.shape[0]
    Y = _as_2d(Y, n)
    Z, cache = forward(params, X, activation)
    data_loss, Yhat = _data_loss_and_yhat(Z, Y, task)
    loss = data_loss + _penalty(params, weight_decay)

    W1, W2 = params["W1"], params["W2"]
    lam = 0.0 if bug == "dropped_weight_decay" else weight_decay

    if bug == "output_not_minus_target":
        delta2 = Yhat / n
    elif bug == "missing_1_over_n":
        delta2 = Yhat - Y
    else:
        delta2 = (Yhat - Y) / n

    if bug == "transposed_W2":
        if W2.shape[0] != W2.shape[1]:
            raise ValueError("transposed_W2 is only shape-valid when k == m")
        back = delta2 @ W2.T
    else:
        back = delta2 @ W2

    delta1 = back if bug == "missing_phi_prime" else back * act_grad(cache["A"], activation)

    grads = {
        "W1": delta1.T @ X + lam * W1,
        "b1": delta1.sum(axis=0),
        "W2": delta2.T @ cache["H"] + lam * W2,
        "b2": delta2.sum(axis=0),
    }
    return loss, grads
