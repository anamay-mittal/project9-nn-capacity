"""Reusable finite-difference gradient checker. Owner: M1.

Protocol (plan section 3.4):
    - small network: d = 5, m = 3, n = 4; k = 1 (regression) and k = 3 (classification)
    - central differences on every parameter, step 1e-5
    - relative error = ||g_a - g_n|| / (||g_a|| + ||g_n||), pass below 1e-7
    - 20 random parameter draws, with and without weight decay
    - ReLU: reject draws where any |pre-activation| < kink threshold; report how many
    - sensitivity: plant a known bug and confirm the check fails

Reliability study (plan section 3.6):
    P1  error against step size, 1e-1 down to 1e-12, forward vs central
    P2  the same in float32 and float64
    P3  error against the smallest |pre-activation| (ReLU kink distance)
    P4  five planted bugs: missing phi', missing 1/n, dropped weight decay,
        transposed W2 in the backward pass, softmax output not reduced by the target
"""
import numpy as np


def relative_error(g_analytic, g_numeric):
    """||g_a - g_n|| / (||g_a|| + ||g_n||)."""
    raise NotImplementedError("M1: relative_error")


def numerical_grads(loss_fn, params, step=1e-5, scheme="central"):
    """Finite-difference gradient of loss_fn(params) for every entry of every
    array in params. scheme is "central" or "forward"."""
    raise NotImplementedError("M1: numerical_grads")


def check_gradients(loss_and_grads_fn, params, step=1e-5, tol=1e-7, scheme="central"):
    """Check any function params -> (loss, grads).

    Returns a dict with: passed, relative error per parameter and overall, and
    the worst single entry (parameter name, index, analytic, numeric).
    """
    raise NotImplementedError("M1: check_gradients")


def too_close_to_kink(pre_activations, threshold=1e-3):
    """ReLU rejection rule. The threshold is revisited by study P3."""
    raise NotImplementedError("M1: too_close_to_kink")
