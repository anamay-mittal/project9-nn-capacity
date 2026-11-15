"""Finite-difference gradient check (plan section 3.4). Gate for hour 6 of Day 1."""
import pytest

from nn.gradcheck import check_gradients
from nn.init import init_params
from nn.model import loss_and_grads

TOL = 1e-7
N_DRAWS = 20


@pytest.mark.parametrize("weight_decay", [0.0, 1e-2])
def test_gradcheck_tanh(tiny_problem, rng, weight_decay):
    p = tiny_problem
    for _ in range(N_DRAWS):
        params = init_params(p["d"], p["m"], p["k"], "tanh", rng)
        fn = lambda q: loss_and_grads(q, p["X"], p["Y"], p["task"], "tanh", weight_decay)
        report = check_gradients(fn, params, step=1e-5, tol=TOL)
        assert report["passed"], report


def test_gradcheck_relu_away_from_kinks():
    # TODO(M1): 20 draws, reject any with |pre-activation| < threshold, count rejections.
    raise NotImplementedError("M1: ReLU gradient check")


def test_planted_bug_is_detected():
    # TODO(M1): drop the phi' factor in a copy of the backward pass and assert the
    # check FAILS. Extend to the five bugs of study P4.
    raise NotImplementedError("M1: planted-bug sensitivity test")


def test_matches_pytorch_autograd():
    pytest.importorskip("torch")
    # TODO(M1): one independent cross-check against autograd.
    raise NotImplementedError("M1: autograd cross-check")
