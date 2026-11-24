"""M5 summaries and figures for Part 4 and Section 8.

All aggregations treat data seeds as the independent units: initialization
repeats are averaged within data seed before across-data summaries are formed.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_results(*roots, experiments=None):
    records = []
    for root in roots:
        for path in sorted(Path(root).rglob("*.json")):
            if experiments is not None and path.parent.name not in experiments:
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and "config" in payload and "final" in payload:
                payload = dict(payload)
                payload["_source"] = str(path)
                records.append(payload)
    return records


def _value(record, split, measure):
    if split == "test":
        result = record.get("test")
        if not isinstance(result, dict) or measure not in result:
            raise ValueError(f"Test metric {measure!r} absent in {record.get('_source', 'record')}")
        return float(result[measure])
    final = record.get("final") or {}
    key = f"{split}_{measure}"
    if key not in final:
        raise ValueError(f"Metric {key!r} absent in {record.get('_source', 'record')}")
    return float(final[key])


def summarize(records, *, split, measure):
    """Aggregate init seeds within data seeds; expose counts and variability."""
    seen = set()
    grouped = defaultdict(list)
    failed = 0
    for record in records:
        pair = (record.get("data_seed"), record.get("init_seed"))
        if pair in seen:
            raise ValueError(f"Duplicate seed pair {pair}")
        seen.add(pair)
        if record.get("status") != "ok":
            failed += 1
            continue
        grouped[pair[0]].append((pair[1], _value(record, split, measure)))
    data_means = {str(seed): float(np.mean([v for _, v in sorted(values)]))
                  for seed, values in grouped.items()}
    means = np.array(list(data_means.values()), dtype=float)
    init_spreads = [float(np.std([v for _, v in values], ddof=1))
                    for values in grouped.values() if len(values) > 1]
    return dict(mean=float(np.mean(means)) if len(means) else None,
                data_sd=float(np.std(means, ddof=1)) if len(means) > 1 else None,
                init_sd=float(np.mean(init_spreads)) if init_spreads else 0.0,
                data_seed_means=data_means, n_data=len(data_means),
                n_runs=len(records), n_success=len(records) - failed, failed=failed)


def summarize_record_values(records, value_getter):
    by_seed = defaultdict(list)
    for record in records:
        value = value_getter(record)
        if record.get("status") == "ok" and value is not None:
            by_seed[record["data_seed"]].append((record["init_seed"], float(value)))
    means = {str(seed): float(np.mean([value for _, value in sorted(values)]))
             for seed, values in by_seed.items()}
    values = np.array(list(means.values()), dtype=float)
    return dict(mean=float(np.mean(values)) if len(values) else None,
                data_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                data_seed_means=means, n_data=len(means))


def part4_groups(records):
    groups = defaultdict(list)
    for record in records:
        c = record.get("config", {})
        experiment = c.get("experiment")
        if (experiment == "M5_H1_n1000" and c.get("task") == "synthetic"
                and c.get("n") == 1000 and c.get("rho", 0) == 1):
            # The E4.1 synthetic width sweep and H1's n=1000 grid share these
            # exact runs; keep the original raw experiment IDs in their files.
            experiment = "E4.1"
        if experiment not in ("E4.1", "E4.2"):
            continue
        key = (experiment, c.get("task"), c.get("n"), c.get("width"),
               float(c.get("rho", 0)))
        groups[key].append(record)
    return groups


def validate_part4_coverage(records, *, tasks=None):
    """Require the reduced E4.1 width sweep and E4.2 rho cells, six pairs each."""
    groups = part4_groups(records)
    if tasks is None:
        tasks = sorted({key[1] for key in groups})
    expected_pairs = {(d, i) for d in (0, 1, 2) for i in (0, 1)}
    requirements = [("E4.1", "synthetic", 1000, width, 1.0)
                    for width in (1, 4, 16, 64, 256)]
    requirements += [("E4.2", "fmnist", 1000, 256, rho) for rho in (0.0, 0.5, 1.0)]
    for key in requirements:
        if key not in groups:
            raise ValueError(f"Missing Part 4 group {key}")
        pairs = {(r.get("data_seed"), r.get("init_seed")) for r in groups[key]}
        if len(pairs) != len(groups[key]) or pairs != expected_pairs:
            raise ValueError(f"Incomplete/duplicate Part 4 seed grid for group={key}")
    return True


def part4_summary(records, split="val", evaluation_measure=None):
    rows = []
    groups = part4_groups(records)
    for (experiment, task, n, width, rho), runs in sorted(groups.items()):
        measure = (evaluation_measure or {}).get(task) if isinstance(evaluation_measure, dict) else None
        measure = measure or ("mse" if task == "synthetic" else "cross_entropy")
        row = dict(experiment=experiment, task=task, n=n, width=width, rho=rho,
                   evaluation=summarize(runs, split=split, measure=measure),
                   training=summarize(runs, split="train", measure=measure))
        fit_epochs = [r["final"].get("fit_epoch") for r in runs
                      if r.get("status") == "ok" and r.get("final", {}).get("fit_epoch") is not None]
        fit_epoch_summary = summarize_record_values(runs, lambda r: (r.get("final") or {}).get("fit_epoch"))
        fit_time_summary = summarize_record_values(runs, lambda r: r.get("fit_elapsed_seconds"))
        row.update(fit_count=len(fit_epochs), fit_epoch_mean=(float(np.mean(fit_epochs)) if fit_epochs else None),
                   fit_epoch_data_sd=fit_epoch_summary["data_sd"],
                   fit_epoch_data_seed_means=fit_epoch_summary["data_seed_means"],
                   fit_seconds_mean=fit_time_summary["mean"],
                   fit_seconds_data_sd=fit_time_summary["data_sd"],
                   fit_seconds_data_seed_means=fit_time_summary["data_seed_means"],
                   fit_seconds_count=sum(r.get("status") == "ok" and r.get("fit_elapsed_seconds") is not None
                                         for r in runs),
                   max_budget_count=sum(r.get("stop_reason") == "max_budget" for r in runs),
                   diverged_count=sum(r.get("status") == "diverged" for r in runs),
                   failed_count=sum(r.get("status") == "failed" for r in runs))
        rows.append(row)
    return rows


def threshold_midpoint(threshold):
    bracket = threshold.get("threshold_bracket")
    if not bracket or len(bracket) != 2 or min(bracket) <= 0:
        return None
    return math.sqrt(float(bracket[0]) * float(bracket[1]))


def h1_summary(thresholds, theoretical_slope=1 / 22):
    points = []
    for item in thresholds:
        bracket = item.get("threshold_bracket")
        if not bracket:
            continue
        lo, hi = map(float, bracket)
        points.append(dict(n=int(item["n"]), low=lo, high=hi, midpoint=(lo + hi) / 2))
    if len(points) < 2:
        raise ValueError("H1 requires at least two bracketed thresholds")
    ns = np.array([p["n"] for p in points], dtype=float)
    mid = np.array([p["midpoint"] for p in points], dtype=float)
    slope = float(np.dot(ns, mid) / np.dot(ns, ns))
    # Bracket-end slopes quantify interval uncertainty from width resolution.
    low_slope = float(np.dot(ns, [p["low"] for p in points]) / np.dot(ns, ns))
    high_slope = float(np.dot(ns, [p["high"] for p in points]) / np.dot(ns, ns))
    return dict(points=points, estimated_slope=slope,
                bracket_slope=[low_slope, high_slope], theoretical_slope=theoretical_slope,
                slope_ratio=slope / theoretical_slope,
                interpretation="coarse bracket comparison; three n values do not establish asymptotic linearity")


def h2_rows(records, thresholds, split="test", experiments=("M3_H2",)):
    if split not in ("test", "val"):
        raise ValueError("split must be test or val")
    by_n = {int(t["n"]): t for t in thresholds}
    rows = []
    seen = set()
    for record in records:
        c = record.get("config", {})
        if (c.get("task") != "synthetic" or c.get("experiment") not in experiments
                or c.get("baseline") or c.get("random_features", False)
                or c.get("model", "network") != "network"
                or c.get("rho", 0) != 0):
            continue
        n, width = int(c["n"]), int(c["width"])
        pair = (n, width, record.get("data_seed"), record.get("init_seed"))
        if pair in seen:
            raise ValueError(f"Duplicate H2 seed pair {pair}")
        seen.add(pair)
        if record.get("status") != "ok":
            continue
        if n not in by_n or threshold_midpoint(by_n[n]) is None:
            continue
        measure = "mse"
        error = _value(record, split, measure)
        bracket = by_n[n]["threshold_bracket"]
        threshold = threshold_midpoint(by_n[n])
        rows.append(dict(n=n, width=width, normalized_width=width / threshold,
                         normalized_width_low=width / float(bracket[1]),
                         normalized_width_high=width / float(bracket[0]),
                         error=error, split=split,
                         data_seed=record.get("data_seed"), init_seed=record.get("init_seed"),
                         status=record.get("status"), source=record.get("_source")))
    return rows


def h2_exploratory_summary(records, thresholds):
    """Summarize existing true-target E2.1 validation sweeps without test data."""
    rows = h2_rows(records, thresholds, split="val", experiments=("E2.1",))
    if not rows:
        return dict(status="pending", reason="No eligible E2.1 validation widths")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["n"], row["width"])].append(row)
    expected_pairs = {(d, i) for d in (0, 1, 2) for i in (0, 1)}
    summaries = []
    for (n, width), point_rows in sorted(grouped.items()):
        pairs = {(r["data_seed"], r["init_seed"]) for r in point_rows}
        if pairs != expected_pairs or len(point_rows) != 6:
            raise ValueError(f"Incomplete E2.1 exploratory seed grid at n={n}, width={width}")
        records_for_summary = [dict(status="ok", data_seed=r["data_seed"],
                                    init_seed=r["init_seed"],
                                    final={"val_mse": r["error"]}) for r in point_rows]
        summaries.append(dict(
            n=n, width=width, normalized_width=point_rows[0]["normalized_width"],
            normalized_width_range=[point_rows[0]["normalized_width_low"],
                                    point_rows[0]["normalized_width_high"]],
            runs=len(point_rows),
            validation_mse=summarize(records_for_summary, split="val", measure="mse")))
    covered_ns = sorted({row["n"] for row in summaries})
    available_widths = {str(n): [s["width"] for s in summaries if s["n"] == n]
                        for n in covered_ns}
    return dict(status="exploratory_partial" if covered_ns != [100, 300, 1000] else "exploratory",
                split="validation", source_experiment="M3 E2.1",
                covered_training_sizes=covered_ns,
                missing_training_sizes=sorted(set((100, 300, 1000)) - set(covered_ns)),
                widths_by_n=available_widths, summaries=summaries,
                interpretation=("Exploratory validation evidence only; it does not establish a test-error peak or "
                                "a general relationship across training sizes."),
                test_metrics_used=False)


def _save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to save to {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def plot_f7(records, output_dir="report/figures", split="val"):
    """True versus randomized Part 4 training/evaluation loss by width."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = part4_groups(records)
    true_groups = defaultdict(list)
    for record in records:
        c = record.get("config", {})
        if c.get("task") in ("synthetic", "fmnist") and c.get("experiment") == "E2.1" \
                and c.get("n") == 1000 and c.get("rho", 0) == 0 and not c.get("random_features", False) \
                and not c.get("baseline") and c.get("model", "network") == "network":
            if any(key[0] == "E4.1" and key[1] == c["task"] for key in groups):
                true_groups[(c["task"], c["width"])].append(record)
    randomized_tasks = {key[1] for key in groups if key[0] == "E4.1"}
    task_groups = sorted(randomized_tasks)
    if not task_groups:
        raise ValueError("No M5 E4.1 results")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = []
    for task in task_groups:
        measure = "mse" if task == "synthetic" else "cross_entropy"
        series = [("true labels", width, 0.0, runs)
                  for (current_task, width), runs in sorted(true_groups.items()) if current_task == task]
        series += [("random labels", key[3], key[4], runs)
                   for key, runs in sorted(groups.items()) if key[0] == "E4.1" and key[1] == task]
        for label, width, rho, runs in series:
            for panel, split_name in zip(axes, ("train", split)):
                stats = summarize(runs, split=split_name, measure=measure)
                panel.errorbar([width], [stats["mean"]], yerr=[stats["data_sd"] or 0],
                    label=f"{task}: {label}" if width == min(
                    [w for (t, w) in true_groups if t == task] +
                    [k[3] for k in groups if k[0] == "E4.1" and k[1] == task]) else None,
                    marker="o" if label == "true labels" else "s", capsize=2)
                rows.append(dict(experiment="E2.1" if label == "true labels" else "E4.1",
                                 task=task, n=1000, width=width, rho=rho,
                                 split=split_name, measure=measure, **stats))
    for ax, label in zip(axes, ("Training", "Clean-label validation" if split == "val" else "Test")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Hidden-layer width m")
        ax.set_ylabel("MSE" if len(task_groups) == 1 and task_groups[0] == "synthetic" else "Cross-entropy")
        ax.set_title(f"{label} loss")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    prefix = "PRELIMINARY — " if split == "val" else ""
    fig.suptitle(prefix + "F7: true versus fully randomized targets\n"
                 "Error bars: ±1 SD across data-seed means (init seeds averaged first)")
    fig.tight_layout()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    suffix = "val" if split == "val" else "test"
    fig.savefig(output / f"F7_{suffix}.png", dpi=160)
    plt.close(fig)
    _save_csv(output / f"F7_{suffix}.csv", rows)
    return output / f"F7_{suffix}.png"


def plot_f8(records, output_dir="report/figures", split="val"):
    """Time to fit (when recorded) and clean-label validation performance vs ρ."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    validate_part4_coverage(records)
    rows = part4_summary(records, split=split,
                         evaluation_measure={"fmnist": "accuracy"})
    rows = [r for r in rows if r["experiment"] == "E4.2"]
    if not rows:
        raise ValueError("No M5 E4.2 results")
    tasks = sorted({r["task"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for task in tasks:
        current = sorted((r for r in rows if r["task"] == task), key=lambda r: r["rho"])
        fit_rows = [r for r in current if r["fit_seconds_mean"] is not None]
        if fit_rows:
            axes[0].errorbar([r["rho"] for r in fit_rows], [r["fit_seconds_mean"] for r in fit_rows],
                             yerr=[r["fit_seconds_data_sd"] or 0 for r in fit_rows],
                             fmt="o-", capsize=2, label=task)
        axes[1].errorbar([r["rho"] for r in current],
                         [r["evaluation"]["mean"] for r in current],
                         yerr=[r["evaluation"]["data_sd"] or 0 for r in current],
                         fmt="o-", capsize=2, label=task)
    axes[0].set_xlabel("Randomized target fraction ρ")
    axes[0].set_ylabel("Time to first fit (seconds)")
    axes[0].set_title("Time to fit (missing values omitted)")
    axes[1].set_xlabel("Randomized target fraction ρ")
    axes[1].set_ylabel("Clean-label validation MSE" if tasks == ["synthetic"] else
                       "Clean-label validation accuracy" if tasks == ["fmnist"] else
                       "Clean-label validation metric")
    axes[1].set_title("Generalization to unmodified validation targets")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    prefix = "PRELIMINARY — " if split == "val" else ""
    fig.suptitle(prefix + "F8: memorization and generalization by randomization level")
    fig.tight_layout()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    suffix = "val" if split == "val" else "test"
    fig.savefig(output / f"F8_{suffix}.png", dpi=160)
    plt.close(fig)
    _save_json(output / f"F8_{suffix}.json", {"split": split, "groups": rows,
                                             "time_to_fit_note": "Only recorded fit_elapsed_seconds values are plotted; absent means unavailable."})
    return output / f"F8_{suffix}.png"


def plot_f11(thresholds, output_dir="report/figures"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = h1_summary(thresholds)
    points = summary["points"]
    ns = np.array([p["n"] for p in points])
    mids = np.array([p["midpoint"] for p in points])
    lows = np.array([p["low"] for p in points])
    highs = np.array([p["high"] for p in points])
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.errorbar(ns, mids, yerr=[mids - lows, highs - mids], fmt="o", capsize=4,
                label="Measured bracket midpoint and bracket")
    line_x = np.linspace(0, max(ns) * 1.05, 100)
    ax.plot(line_x, line_x / 22, "--", label=r"Parameter count: $m=n/22$")
    ax.plot(line_x, summary["estimated_slope"] * line_x, ":",
            label=f"Through-origin estimate: {summary['estimated_slope']:.4g} n")
    ax.set_xlabel("Training-set size n")
    ax.set_ylabel("Memorization width m*(n)")
    ax.set_title("F11: threshold versus sample size")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "F11.png", dpi=160)
    plt.close(fig)
    _save_csv(output / "F11.csv", points)
    _save_json(output / "F11_h1.json", summary)
    return output / "F11.png"


def plot_f12(records, thresholds, output_dir="report/figures", split="test",
             experiments=("M3_H2",), exploratory=False):
    rows = h2_rows(records, thresholds, split=split, experiments=experiments)
    if not rows:
        raise ValueError("No supported H2 width-sweep results")
    pairs = defaultdict(set)
    for row in rows:
        pairs[row["n"], row["width"]].add((row["data_seed"], row["init_seed"]))
    expected_pairs = {(d, i) for d in (0, 1, 2) for i in (0, 1)}
    if any(len(seed_pairs) != 6 for seed_pairs in pairs.values()):
        raise ValueError("H2 dense sweep has incomplete six-run seed coverage")
    if any(seed_pairs != expected_pairs for seed_pairs in pairs.values()):
        raise ValueError("H2 dense sweep seed pairs differ from the locked 3 x 2 grid")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.8))
    for n in sorted({key[0] for key in pairs}):
        current = [r for r in rows if r["n"] == n]
        grouped = defaultdict(list)
        for row in current:
            grouped[row["width"]].append(row)
        xs, ys, sds = [], [], []
        for width, point_rows in sorted(grouped.items()):
            summary_records = []
            for row in point_rows:
                metric_payload = ({"test": {"mse": row["error"]}} if split == "test"
                                  else {"final": {"val_mse": row["error"]}})
                summary_records.append(dict(status="ok", data_seed=row["data_seed"],
                                            init_seed=row["init_seed"], **metric_payload))
            stats = summarize(summary_records,
                              split=split, measure="mse")
            xs.append(point_rows[0]["normalized_width"])
            ys.append(stats["mean"])
            sds.append(stats["data_sd"] or 0)
        order = np.argsort(xs)
        x, y, sd = np.asarray(xs)[order], np.asarray(ys)[order], np.asarray(sds)[order]
        xlow = np.array([grouped[w][0]["normalized_width_low"] for w in sorted(grouped)])[order]
        xhigh = np.array([grouped[w][0]["normalized_width_high"] for w in sorted(grouped)])[order]
        ax.errorbar(x, y, xerr=[x - xlow, xhigh - x], fmt="o-", capsize=2, label=f"n={n}")
        ax.fill_between(x, y - sd, y + sd, alpha=.15)
    ax.set_xscale("log")
    ax.set_xlabel("Normalized width m / m*(n)")
    ax.set_ylabel("Validation MSE" if split == "val" else "Test MSE")
    title = "Exploratory F12: validation error around the memorization threshold" if exploratory else \
            "F12: generalization around the memorization threshold"
    ax.set_title(title)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    suffix = "val" if split == "val" else "test"
    fig.savefig(output / f"F12_{suffix}.png", dpi=160)
    plt.close(fig)
    _save_csv(output / f"F12_{suffix}.csv", rows)
    return output / f"F12_{suffix}.png"


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m5-results", default="results/m5")
    parser.add_argument("--m3-results", default="results/m3_complete")
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--figures", default="report/figures")
    parser.add_argument("--report", default="report/m5_summary.json")
    args = parser.parse_args(argv)
    thresholds_payload = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    thresholds = thresholds_payload.get("thresholds", thresholds_payload)
    if isinstance(thresholds, dict):
        thresholds = [thresholds]
    m5_records = read_results(args.m5_results, experiments={"M5_H1_n1000", "E4.2"})
    m3_records = read_results(args.m3_results, experiments={"E2.1", "M3_H2"})
    f7 = plot_f7(m5_records + m3_records, args.figures, split="val")
    f8 = plot_f8(m5_records, args.figures, split="val")
    f11 = plot_f11(thresholds, args.figures)
    h1 = h1_summary(thresholds)
    h2_exploratory = h2_exploratory_summary(m3_records, thresholds)
    _save_json("analysis/m5_h2_exploratory.json", h2_exploratory)
    exploratory_figure = None
    if h2_exploratory["status"] != "pending":
        exploratory_figure = plot_f12(m3_records, thresholds, args.figures, split="val",
                                      experiments=("E2.1",), exploratory=True)
    h2_status = {"status": "pending", "reason": "M3_H2 dense sweep or scored test metrics unavailable"}
    try:
        f12 = plot_f12(m3_records, thresholds, args.figures, split="test")
        h2_status = {"status": "complete", "figure": str(f12)}
    except ValueError as exc:
        f12 = None
        h2_status["reason"] = str(exc)
    payload = dict(
        part4_split="validation", part4=part4_summary(m5_records, split="val"),
        thresholds=thresholds, h1=h1, h2=h2_status,
        h2_exploratory=h2_exploratory,
        figures={"F7": str(f7), "F8": str(f8), "F11": str(f11),
                 "F12": str(f12) if f12 else None,
                 "F12_validation_exploratory": str(exploratory_figure) if exploratory_figure else None},
        test_access="Exploratory F12 uses validation metrics only; test-based F12 consumes only already-scored M3_H2 records after the gate.")
    _save_json(args.report, payload)
    print(json.dumps({"report": args.report, "figures": payload["figures"], "H2": h2_status}, indent=2))


if __name__ == "__main__":
    main()
