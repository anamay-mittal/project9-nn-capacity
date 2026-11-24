"""M5 memorization-threshold search (Section 8).

The search uses a finite, logarithmically spaced width grid. It visits grid
points in bisection order, then checks every remaining point so a non-monotone
empirical pass pattern cannot produce a false global minimum. Runs are stored
through the shared M2 runner in a dedicated results namespace.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from experiments.capacity import config_id
from experiments.run import run
from nn.optim import training_madds

DEFAULT_WIDTH_GRID = (1, 4, 16, 32, 64, 256)
DATA_SEEDS = (0, 1, 2)
INIT_SEEDS = (0, 1)


def fits_training_set(result, task):
    """Return whether a successful run met the project's training-fit rule.

    Prefer the runner's epoch-by-epoch ``fit_epoch`` decision, which uses the
    randomized training targets. If that field is unavailable, accept an
    explicitly recorded training metric plus target variance for regression.
    A failed/diverged run, absent fit evidence, or a budget-capped run without
    an observed fit is a failure for the empirical pass count.
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be classification or regression")
    if not isinstance(result, dict) or result.get("status") != "ok":
        return False
    final = result.get("final") or {}
    if final.get("fit_epoch") is not None:
        return True
    if task == "classification":
        accuracy = final.get("train_accuracy", final.get("train_metric"))
        return accuracy is not None and float(accuracy) >= 1.0
    mse = final.get("train_mse", final.get("train_metric"))
    target_variance = result.get("target_variance", final.get("train_target_variance"))
    if mse is None or target_variance is None:
        return False
    return float(mse) < 0.01 * float(target_variance)


def _validate_base(n, base_config, pass_rule):
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("n must be a positive integer")
    if n not in (100, 300, 1000):
        raise ValueError("Section 8 is locked to n in {100, 300, 1000}")
    if tuple(pass_rule) != (5, 6):
        raise ValueError("the reduced scope locks pass_rule=(5, 6)")
    for key in ("task", "lr"):
        if key not in base_config:
            raise ValueError(f"base_config requires {key}")
    if base_config.get("max_epochs") is not None and base_config["max_epochs"] <= 0:
        raise ValueError("max_epochs must be positive when set")
    if base_config.get("budget_madds") is None:
        raise ValueError("base_config requires the M2-approved budget_madds ceiling")
    if not isinstance(base_config.get("lr_by_width"), dict):
        raise ValueError("base_config requires a frozen exact-width lr_by_width map")


def _bisection_order(widths):
    """Yield indices in binary-search order over a sorted finite grid."""
    pending = [(0, len(widths) - 1)]
    seen = set()
    while pending:
        lo, hi = pending.pop(0)
        if lo > hi:
            continue
        mid = (lo + hi) // 2
        if mid not in seen:
            seen.add(mid)
            yield mid
        if lo <= mid - 1:
            pending.append((lo, mid - 1))
        if mid + 1 <= hi:
            pending.append((mid + 1, hi))


def _run_config(base_config, n, width, data_seed, init_seed, experiment):
    config = {k: v for k, v in base_config.items()
              if k not in ("data_seeds", "init_seeds", "lr_by_width")}
    lr_by_width = base_config["lr_by_width"]
    lr = lr_by_width.get(str(width), lr_by_width.get(width))
    if lr is None:
        raise ValueError(f"No frozen learning rate supplied for width {width}")
    max_epochs = base_config.get("max_epochs")
    if max_epochs is None:
        d, k = (20, 1) if base_config["task"] == "synthetic" else (64, 10)
        initial_madds, epoch_madds = training_madds(n, d, k, width, 64)
        max_epochs = max(1, (int(base_config["budget_madds"]) - initial_madds) // epoch_madds)
    config.update(experiment=experiment, n=int(n), width=int(width), rho=1.0,
                  lr=float(lr),
                  max_epochs=int(max_epochs),
                  data_seed=int(data_seed), init_seed=int(init_seed),
                  activation="tanh", weight_decay=0.0, random_features=False,
                  early_stopping=False, stopping="budget")
    return config


def bisect(n, base_config, pass_rule=(5, 6), *, widths=None,
           results_dir="results/m5", runner=None):
    """Measure the passing-width bracket for one training size.

    ``base_config`` is the shared runner config template and must include the
    M2-approved ``budget_madds`` ceiling. Widths default to the six widths with
    frozen synthetic M3 learning rates.
    Existing exact-config results are resumed by the runner; no other results
    directory is read or changed. An optional ``runner(config, results_dir)``
    supports deterministic unit fixtures.
    """
    _validate_base(n, base_config, pass_rule)
    provided_widths = tuple(DEFAULT_WIDTH_GRID if widths is None else widths)
    widths = tuple(sorted(set(provided_widths)))
    if not widths or any(not isinstance(w, int) or isinstance(w, bool) or w <= 0 for w in widths):
        raise ValueError("widths must be positive integers")
    if len(widths) != len(provided_widths):
        raise ValueError("widths must be unique")
    data_seeds = tuple(base_config.get("data_seeds", DATA_SEEDS))
    init_seeds = tuple(base_config.get("init_seeds", INIT_SEEDS))
    if data_seeds != DATA_SEEDS or init_seeds != INIT_SEEDS:
        raise ValueError("Section 8 requires data seeds [0,1,2] and init seeds [0,1]")
    expected_pairs = set(itertools.product(data_seeds, init_seeds))
    if len(expected_pairs) != 6:
        raise ValueError("the reduced scope requires 3 data seeds x 2 init seeds")
    task = "regression" if base_config["task"] == "synthetic" else "classification"
    if base_config["task"] not in ("synthetic", "fmnist"):
        raise ValueError("task must be synthetic or fmnist")
    experiment = f"M5_H1_n{n}"
    invoke = run if runner is None else runner
    records = {}
    # Binary-search visitation, followed by a complete finite-grid audit.
    visit_order = list(_bisection_order(widths))
    for index in range(len(widths)):
        if index not in visit_order:
            visit_order.append(index)
    for index in visit_order:
        width = widths[index]
        current = []
        for data_seed, init_seed in sorted(expected_pairs):
            config = _run_config(base_config, n, width, data_seed, init_seed, experiment)
            record = invoke(config, results_dir)
            if not isinstance(record, dict):
                raise ValueError("runner must return one result record per seed pair")
            if record.get("config") != config:
                raise ValueError("runner returned a result for a different configuration")
            current.append(record)
        pairs = [(r.get("data_seed"), r.get("init_seed")) for r in current]
        if len(pairs) != len(set(pairs)) or set(pairs) != expected_pairs:
            raise ValueError(f"incomplete or duplicate seed grid at width {width}")
        passed = sum(fits_training_set(r, task) for r in current)
        records[width] = dict(width=width, runs=current, total=len(current),
                              fit=passed, failed=sum(r.get("status") == "failed" for r in current),
                              diverged=sum(r.get("status") == "diverged" for r in current),
                              capped=sum(r.get("stop_reason") == "max_budget" for r in current),
                              passes=passed >= pass_rule[0])

    passing = [w for w in widths if records[w]["passes"]]
    first_passing = passing[0] if passing else None
    below = [w for w in widths if first_passing is None or w < first_passing]
    last_failing = max(below) if below else None
    pass_pattern = [records[w]["passes"] for w in widths]
    non_monotonic = any(pass_pattern[i] and not pass_pattern[i + 1]
                        for i in range(len(pass_pattern) - 1))
    if first_passing is None:
        bracket_status = "no_passing_width_in_grid"
    elif last_failing is None:
        bracket_status = "below_grid"
    else:
        bracket_status = "bracketed"
    payload = dict(
        n=n, task=base_config["task"], fit_task=task, rho=1.0,
        pass_rule={"minimum_fits": pass_rule[0], "total_runs": pass_rule[1]},
        widths=list(widths), tested_widths=list(widths),
        last_failing_width=last_failing, first_passing_width=first_passing,
        threshold_bracket=([last_failing, first_passing]
                           if last_failing is not None and first_passing is not None else None),
        threshold_uncertainty=(first_passing - last_failing
                               if last_failing is not None and first_passing is not None else None),
        bracket_status=bracket_status, non_monotonic=non_monotonic,
        empirical_minimum=first_passing,
        counts={str(w): {k: records[w][k] for k in
                         ("fit", "failed", "diverged", "capped", "total", "passes")}
                for w in widths},
        seed_pairs=[{"data_seed": d, "init_seed": i} for d, i in sorted(expected_pairs)],
        frozen_learning_rates={str(w): float(base_config["lr_by_width"].get(
            str(w), base_config["lr_by_width"].get(w))) for w in widths},
        base_config={k: v for k, v in base_config.items()
                     if k not in ("data_seeds", "init_seeds", "lr_by_width")},
        runs=[dict(config_id=config_id(r["config"]),
                   source_file=str(Path(results_dir) / experiment / f"{config_id(r['config'])}.json"),
                   status=r.get("status"), stop_reason=r.get("stop_reason"),
                   data_seed=r.get("data_seed"), init_seed=r.get("init_seed"),
                   epochs=r.get("epochs"), madds=r.get("madds"),
                   fit_epoch=(r.get("final") or {}).get("fit_epoch"))
              for w in widths for r in records[w]["runs"]],
        method="binary visitation on a finite log grid, then full-grid audit",
        note=("The bracket is the adjacent tested grid interval; it does not claim an exact continuous threshold."
              if bracket_status == "bracketed" else "The tested grid does not bracket a threshold."))
    payload["grid_sha256"] = hashlib.sha256(
        json.dumps({"n": n, "widths": widths, "seeds": sorted(expected_pairs),
                    "base_config": payload["base_config"]}, sort_keys=True).encode()).hexdigest()
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON config template with M2 budget")
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 300, 1000])
    parser.add_argument("--widths", nargs="+", type=int, default=list(DEFAULT_WIDTH_GRID))
    parser.add_argument("--results", default="results/m5")
    parser.add_argument("--output", required=True, help="new JSON summary file; refuses overwrite")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite M5 summary: {output}")
    base = json.loads(Path(args.config).read_text(encoding="utf-8"))
    summaries = [bisect(n, base, widths=args.widths, results_dir=args.results) for n in args.sizes]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"thresholds": summaries}, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
