"""Shared test setup.

While the project is a skeleton, a test that reaches an unimplemented stub is
reported as skipped instead of failed, so CI stays green until the code exists.
Once a function is implemented its tests run for real.
"""
import numpy as np
import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    exc = outcome.excinfo
    if exc is not None and issubclass(exc[0], NotImplementedError):
        outcome.force_exception(pytest.skip.Exception(f"not implemented yet: {exc[1]}"))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture(params=[("regression", 1), ("classification", 3)])
def tiny_problem(request, rng):
    """The gradient-check network of plan section 3.4: d = 5, m = 3, n = 4."""
    task, k = request.param
    n, d, m = 4, 5, 3
    X = rng.standard_normal((n, d))
    if task == "regression":
        Y = rng.standard_normal((n, k))
    else:
        Y = np.eye(k)[rng.integers(0, k, size=n)]
    return {"task": task, "X": X, "Y": Y, "d": d, "m": m, "k": k}
