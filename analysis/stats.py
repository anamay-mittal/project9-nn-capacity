"""Report statistics; independent data seeds, rather than initializations, are replications."""
import numpy as np
from scipy.stats import t


def _vector(values, name):
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not len(result) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a nonempty finite one-dimensional array")
    return result


def data_seed_means(values, data_seeds):
    values = _vector(values, "values")
    seeds = np.asarray(data_seeds)
    if seeds.ndim != 1 or len(seeds) != len(values):
        raise ValueError("One data seed is required per value")
    return np.array([values[seeds == seed].mean() for seed in np.unique(seeds)])


def t_interval(means, level=0.95):
    values = _vector(means, "data-seed means")
    if len(values) < 2 or not 0 < level < 1:
        raise ValueError("A t interval needs at least two data seeds and 0 < level < 1")
    mean = float(values.mean())
    half = float(t.ppf((1 + level) / 2, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def paired_difference(means_a, means_b, level=0.95):
    if isinstance(means_a, dict) or isinstance(means_b, dict):
        if not isinstance(means_a, dict) or not isinstance(means_b, dict) or means_a.keys() != means_b.keys():
            raise ValueError("Paired comparisons need identical data-seed labels")
        keys = sorted(means_a)
        means_a, means_b = [means_a[k] for k in keys], [means_b[k] for k in keys]
    a, b = _vector(means_a, "means_a"), _vector(means_b, "means_b")
    if a.shape != b.shape:
        raise ValueError("Paired data-seed arrays must have identical shapes")
    return t_interval(a - b, level)


def spreads(values, data_seeds, init_seeds):
    values = _vector(values, "values")
    data, init = np.asarray(data_seeds), np.asarray(init_seeds)
    if data.ndim != 1 or init.ndim != 1 or len(data) != len(values) or len(init) != len(values):
        raise ValueError("Every value needs a data and initialization seed")
    if len(set(zip(data.tolist(), init.tolist()))) != len(values):
        raise ValueError("Duplicate data/initialization seed pair")
    groups = {str(d): values[data == d] for d in np.unique(data)}
    means = {d: float(v.mean()) for d, v in groups.items()}
    within = [float(v.var(ddof=1)) for v in groups.values() if len(v) > 1]
    return dict(between_data_sd=float(np.std(list(means.values()), ddof=1)) if len(means) > 1 else None,
                within_init_sd=float(np.sqrt(np.mean(within))) if within else None,
                data_seed_means=means, n_data=len(means), init_counts={d: len(v) for d, v in groups.items()})


def bootstrap_interval(stat_fn, per_seed_data, n_boot=2000, level=0.95, rng=None):
    data = np.asarray(per_seed_data)
    if data.ndim == 0 or len(data) < 2 or n_boot < 2 or not 0 < level < 1:
        raise ValueError("Bootstrap needs at least two data seeds, two resamples and 0 < level < 1")
    rng = np.random.default_rng(rng)
    estimates = np.array([stat_fn(data[rng.integers(0, len(data), len(data))]) for _ in range(n_boot)], dtype=float)
    if estimates.ndim != 1 or not np.all(np.isfinite(estimates)):
        raise ValueError("Bootstrap statistic must return a finite scalar")
    low, high = np.quantile(estimates, [(1-level)/2, (1+level)/2])
    return float(stat_fn(data)), float(low), float(high)
