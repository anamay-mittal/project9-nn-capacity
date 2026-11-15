"""Run one configuration and write one results file. Owner: M2.

Usage:  python -m experiments.run experiments/configs/example.yaml

One config in, one JSON out (docs/results_format.md). The results file holds the
config, the git commit, both seeds, per-epoch curves and final metrics. This
script must not be able to read the test sets.
"""
import sys

import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(config):
    """Train one model and return the results dict."""
    raise NotImplementedError("M2: run")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        sys.exit("usage: python -m experiments.run <config.yaml>")
    run(load_config(argv[0]))


if __name__ == "__main__":
    main()
