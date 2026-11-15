"""Statistics for the whole report. Owner: M4 (plan section 9).

The unit of replication is the data seed: average the init seeds within each
data seed first, then compute intervals over the data-seed means.
"""
import numpy as np


def data_seed_means(values, data_seeds):
    """Average runs within each data seed; return one mean per data seed."""
    raise NotImplementedError("M4: data_seed_means")


def t_interval(means, level=0.95):
    """t-interval over data-seed means. Return (mean, low, high)."""
    raise NotImplementedError("M4: t_interval")


def paired_difference(means_a, means_b, level=0.95):
    """Paired difference per data seed between two arms that share seeds.
    Return (mean_diff, low, high). 'Real' only if the interval excludes zero."""
    raise NotImplementedError("M4: paired_difference")


def spreads(values, data_seeds, init_seeds):
    """Return (between-data-seed spread, within-data-seed init spread)."""
    raise NotImplementedError("M4: spreads")


def bootstrap_interval(stat_fn, per_seed_data, n_boot=2000, level=0.95, rng=None):
    """Bootstrap over data seeds, for derived quantities (crossover n, m*(n))."""
    raise NotImplementedError("M4: bootstrap_interval")
