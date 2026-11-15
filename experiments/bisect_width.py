"""Measure the memorization threshold m*(n). Owner: M5 (plan section 8.2).

For each n, train on fully random targets (rho = 1) at the maximum budget and
bisect over widths on a log grid. A width passes if enough runs fit the training
set (12 of 15 in the full plan, 5 of 6 in the two-day plan). "Fits" means 100%
training accuracy, or training MSE below 1% of the target variance (section 6.3).

m*(n) is the smallest passing width; its uncertainty is the bracket between the
last failing and the first passing width.
"""


def fits_training_set(result, task):
    raise NotImplementedError("M5: fits_training_set")


def bisect(n, base_config, pass_rule=(5, 6)):
    """Return (last_failing_width, first_passing_width)."""
    raise NotImplementedError("M5: bisect")
