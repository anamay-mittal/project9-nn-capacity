"""Expand a sweep config into single runs and execute them. Owner: M2.

Usage:  python -m experiments.sweep experiments/configs/<sweep>.yaml

A sweep config lists values for some keys (width, n, weight_decay, rho, seeds...).
Every combination becomes one call to experiments.run.run. Runs whose results
file already exists are skipped, so a sweep can be resumed and split across
machines.
"""


def expand(sweep_config):
    """Return the list of single-run configs."""
    raise NotImplementedError("M2: expand")


def main(argv=None):
    raise NotImplementedError("M2: sweep main")


if __name__ == "__main__":
    main()
