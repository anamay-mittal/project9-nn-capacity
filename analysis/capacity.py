"""M3 figures and seed-aware summaries from result JSON; never loads datasets."""
import argparse
import csv
import json
from pathlib import Path
import textwrap

import numpy as np

from experiments.capacity import read_results


def model_name(config):
    name = config.get("baseline", config.get("model", "network"))
    if config.get("random_features", False):
        return "random_features"
    aliases = {"ridge": "linear", "logistic": "linear", "mean": "constant", "majority": "constant"}
    name = aliases.get(name, name)
    if name not in ("network", "linear", "random_features", "constant"):
        raise ValueError(f"Unknown model/baseline: {name}")
    return name


def metric(record, split, measure):
    if split == "test":
        values = record.get("test")
        if not isinstance(values, dict):
            raise ValueError("Test metrics absent: ask M2 to evaluate frozen selections; use --split val for previews")
        value = values.get(measure)
        if value is None:
            raise ValueError(f"Test evaluation must provide '{measure}'")
    else:
        values = record["final"]
        value = values.get(f"{split}_{measure}")
        if value is None and measure in ("mse", "accuracy"):
            value = values.get(f"{split}_metric")
        if value is None and measure == "cross_entropy":
            # A regularized linear baseline's objective includes its penalty.
            if record["config"].get("weight_decay", 0) == 0:
                value = values.get(f"{split}_loss")
        if value is None:
            raise ValueError(f"Missing {split} {measure}; metrics must be unpenalized")
    if not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"Nonfinite {split} {measure}")
    if measure == "accuracy" and not 0 <= value <= 1:
        raise ValueError("Accuracy must be a fraction in [0,1]")
    return float(value)


def summarize(records, split, measure):
    """Average init seeds first. Bands use sample SD of data-seed means, not CI."""
    if not records:
        raise ValueError("No records to summarize")
    seen, by_data, valid_pairs = set(), {}, []
    within = []
    for record in records:
        config = record["config"]
        pair = (config["data_seed"], config["init_seed"])
        if pair in seen:
            raise ValueError(f"Duplicate seed pair {pair}; mixed configs or duplicate result files")
        seen.add(pair)
        if record.get("status") != "ok":
            continue
        by_data.setdefault(pair[0], []).append(metric(record, split, measure))
        valid_pairs.append(list(pair))
    if not by_data:
        raise ValueError("All runs failed; no metric can be plotted")
    means = {str(seed): float(np.mean(values)) for seed, values in sorted(by_data.items())}
    for values in by_data.values():
        if len(values) > 1:
            within.append(float(np.var(values, ddof=1)))
    return dict(mean=float(np.mean(list(means.values()))),
                data_sd=float(np.std(list(means.values()), ddof=1)) if len(means) > 1 else None,
                init_sd=float(np.sqrt(np.mean(within))) if within else None,
                data_seed_means=means, n_data=len(means),
                init_counts={str(seed): len(values) for seed, values in sorted(by_data.items())},
                valid_seed_pairs=sorted(valid_pairs),
                total_runs=len(records), failed=sum(r.get("status") != "ok" for r in records),
                converged=sum(r.get("status") == "ok" and r.get("stop_reason") == "converged" for r in records),
                max_budget=sum(r.get("stop_reason") == "max_budget" for r in records))


def _part2(records):
    return [r for r in records if r["config"].get("experiment") in ("E2.1", "E2.2")
            and (model_name(r["config"]) in ("linear", "constant")
                 or r["config"].get("weight_decay", 0) == 0)
            and not r["config"].get("early_stopping", False)
            and r["config"].get("rho", 0) == 0]


def _noise_variance(records):
    values = []
    for r in records:
        value = r.get("noise_variance", (r.get("test") or {}).get("noise_variance"))
        if value is not None:
            values.append(float(value))
    if not values or any(not np.isfinite(v) or v < 0 for v in values):
        raise ValueError("Synthetic results need noise_variance to draw the known MSE floor")
    if not np.allclose(values, values[0], rtol=1e-10, atol=1e-12):
        raise ValueError("Mixed synthetic noise variances; use results from one fixed teacher")
    return values[0]


def _check_design(records):
    """Catch accidental pooling of different activations, budgets, or protocols."""
    for key in ("activation", "stopping", "max_epochs", "budget_madds", "batch_size", "momentum", "optimizer", "init_scale"):
        values = {r["config"].get(key) for r in records if model_name(r["config"]) == "network"}
        if len(values) > 1:
            raise ValueError(f"Mixed Part 2 {key}: {values}; use a separate results directory")
    rates = {}
    for record in records:
        c = record["config"]
        if model_name(c) == "network":
            rates.setdefault(c["width"], set()).add(c["lr"])
    if any(len(values) > 1 for values in rates.values()):
        raise ValueError("Learning rate changed across n/seeds for the same task/width")


def _save_table(rows, path):
    columns = ("task", "model", "x", "split", "measure", "mean", "data_sd", "init_sd",
               "n_data", "init_counts", "total_runs", "failed", "converged", "max_budget")
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, init_counts=json.dumps(row["init_counts"], sort_keys=True)))


def _check_coverage(grouped, kind):
    """Final two-day figures require all planned cells and all six attempts."""
    from experiments.capacity import load_spec
    spec = load_spec()
    expected_x = set(spec["widths"] if kind == "F2" else spec["synthetic_sizes"])
    expected_pairs = {(d, i) for d in spec["data_seeds"] for i in spec["init_seeds"]}
    for model in ("network", "random_features", "linear"):
        xs = {x for name, x in grouped if name == model}
        required = {0} if kind == "F2" and model == "linear" else expected_x
        if not required <= xs:
            raise ValueError(f"Incomplete {model} {kind} grid: missing {sorted(required - xs)}")
    for (model, x), records in grouped.items():
        pairs = [(r["config"]["data_seed"], r["config"]["init_seed"]) for r in records]
        if len(pairs) != len(set(pairs)):
            raise ValueError(f"Duplicate seed pairs in {model}, x={x}")
        if set(pairs) != expected_pairs:
            raise ValueError(f"Incomplete seed grid in {model}, x={x}; expected 3 data x 2 init attempts")


def plot_capacity(kind, results_dir="results", output_dir="report/figures", split="test", allow_partial=False):
    """F2: both tasks vs width; F3: synthetic vs n, reusing the E2.1 shared cell."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if kind not in ("F2", "F3") or split not in ("test", "val"):
        raise ValueError("Use F2/F3 and test/val")
    all_records = _part2(read_results(results_dir))
    panels = [("synthetic", "mse")]
    if kind == "F2":
        panels += [("fmnist", "accuracy"), ("fmnist", "cross_entropy")]
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5), squeeze=False)
    rows, notes = [], []
    colors = {"network": "#2463b5", "random_features": "#df8430", "linear": "#43814e", "constant": "#777777"}
    try:
        for ax, (task, measure) in zip(axes[0], panels):
            records = [r for r in all_records if r["config"]["task"] == task
                       and (r["config"]["n"] == 1000 if kind == "F2" else
                            (model_name(r["config"]) in ("linear", "constant") or r["config"]["width"] == 64))]
            if not records:
                if not allow_partial:
                    raise ValueError(f"No {task} results for {kind}")
                ax.text(0.5, 0.5, f"{task}: no results", ha="center", transform=ax.transAxes)
                continue
            _check_design(records)
            present = {model_name(r["config"]) for r in records}
            missing = {"network", "linear", "random_features"} - present
            if missing and not allow_partial:
                raise ValueError(f"Missing {task} baselines/models: {sorted(missing)}")
            grouped = {}
            for record in records:
                config = record["config"]
                name = model_name(config)
                x = config["width"] if kind == "F2" else config["n"]
                if kind == "F2" and name in ("linear", "constant"):
                    x = 0  # horizontal reference; one result per seed, independent of width
                grouped.setdefault((name, x), []).append(record)
            if not allow_partial:
                _check_coverage(grouped, kind)
            for name in sorted(present):
                points = sorted((x, rs) for (model, x), rs in grouped.items() if model == name)
                for current_split in (("train", split) if kind == "F2" else (split,)):
                    summaries = [summarize(rs, current_split, measure) for _, rs in points]
                    for (x, _), summary in zip(points, summaries):
                        rows.append(dict(summary, task=task, model=name, x=x, split=current_split, measure=measure))
                    xs = np.array([x for x, _ in points])
                    ys = np.array([s["mean"] for s in summaries])
                    sd = np.array([s["data_sd"] or 0 for s in summaries])
                    if measure == "accuracy":
                        ys = 1 - ys
                    label = f"{name.replace('_', ' ')} {current_split}"
                    style = "--" if current_split == "train" else "-"
                    if kind == "F2" and name in ("linear", "constant"):
                        ax.axhline(ys[0], color=colors[name], ls=style, label=label)
                        ax.axhspan(ys[0] - sd[0], ys[0] + sd[0], color=colors[name], alpha=0.07)
                    else:
                        ax.plot(xs, ys, style, marker="o", color=colors[name], label=label)
                        ax.fill_between(xs, ys - sd, ys + sd, color=colors[name], alpha=0.1)
            if task == "synthetic":
                ax.axhline(_noise_variance(records), color="black", ls=":", label="noise variance")
                if kind == "F2":
                    ax.axvline(16, color="gray", ls=":", label="teacher width 16")
            ax.set_xscale("log")
            if kind == "F3":
                if any(row["mean"] <= 0 for row in rows):
                    raise ValueError("Log-log learning curve requires positive MSE")
                ax.set_yscale("log")
            ax.set_xlabel("hidden width m" if kind == "F2" else "training size n (m=64)")
            ax.set_ylabel("classification error (1 - accuracy)" if measure == "accuracy" else measure.replace("_", " "))
            ax.set_title(task + ("; n=1000" if kind == "F2" else ""))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
            network_runs = [r for r in records if model_name(r["config"]) == "network"]
            successful = [r for r in network_runs if r.get("status") == "ok"]
            converged = sum(r.get("stop_reason") == "converged" for r in successful)
            capped = sum(r.get("stop_reason") == "max_budget" for r in network_runs)
            failed = len(network_runs) - len(successful)
            network = next((r["config"] for r in records if model_name(r["config"]) == "network"), {})
            note = (f"{task}: activation={network.get('activation')}, network lambda=0, "
                    f"max_epochs={network.get('max_epochs')}, MAdd ceiling={network.get('budget_madds')}, "
                    f"stopping={network.get('stopping')}; "
                    f"network converged {converged}/{len(network_runs)}, max-budget {capped}/{len(network_runs)}, failed {failed}/{len(network_runs)}")
            if note not in notes:
                notes.append(note)
            if missing:
                notes.append(f"{task}: missing {', '.join(sorted(missing))}")
        if not rows:
            raise ValueError("No usable Part 2 results; scientific figures have not been generated")
        prefix = "PRELIMINARY — " if split == "val" or allow_partial else ""
        fig.suptitle(prefix + kind + (": capacity vs width" if kind == "F2" else ": learning curve"))
        seed_counts = sorted({(r["n_data"], tuple(sorted(r["init_counts"].values()))) for r in rows})
        notes.insert(0, "Bands: +/-1 sample SD across data-seed means (not confidence intervals). Init seeds averaged first.")
        notes.append(f"Observed (data-seed count, init counts per seed): {seed_counts}. Per-point counts and spreads: companion CSV.")
        footer = "\n".join(textwrap.fill(note, width=int(fig.get_figwidth() * 15)) for note in notes)
        footer_lines = len(footer.splitlines())
        bottom = (0.18 + 0.14 * footer_lines) / fig.get_figheight()
        fig.text(0.01, 0.02, footer, fontsize=8, va="bottom")
        fig.tight_layout(rect=(0, bottom, 1, 0.93))
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = output / f"{kind}_{split}.png"
        fig.savefig(path, dpi=150)
        _save_table(rows, path.with_suffix(".csv"))
        return path
    finally:
        plt.close(fig)


def diagnosis_summary(results_dir="results", output="report/m3_diagnoses.json", split="val"):
    records = [r for r in read_results(results_dir)
               if r["config"].get("experiment", "").startswith(("D1_", "D5_"))]
    if not records:
        raise ValueError("No D1/D5 results")
    summaries = {}
    for experiment in sorted({r["config"]["experiment"] for r in records}):
        runs = [r for r in records if r["config"]["experiment"] == experiment]
        c = runs[0]["config"]
        for key in ("task", "n", "width", "lr", "max_epochs", "stopping", "activation"):
            if len({r["config"].get(key) for r in runs}) != 1:
                raise ValueError(f"Mixed {key} in {experiment}")
        measure = "mse" if c["task"] == "synthetic" else "cross_entropy"
        summaries[experiment] = dict(config=c, train=summarize(runs, "train", measure),
                                     evaluation=summarize(runs, split, measure))
    # Exact two-sided 95% t critical values for the project's 3 or 5 data seeds.
    critical = {1: 12.7062047364, 2: 4.30265272975, 3: 3.18244630528, 4: 2.7764451052}
    for experiment, summary in summaries.items():
        base = summaries.get(experiment[:2] + "_base")
        if base is None:
            raise ValueError(f"Missing baseline for {experiment}")
        base_c, current_c = base["config"], summary["config"]
        for key in ("lr", "activation", "optimizer", "batch_size", "momentum", "weight_decay", "rho"):
            if base_c.get(key) != current_c.get(key):
                raise ValueError(f"Confounded diagnosis: {key} differs in {experiment}")
        a, b = summary["evaluation"]["data_seed_means"], base["evaluation"]["data_seed_means"]
        if (a.keys() != b.keys()
                or summary["evaluation"]["valid_seed_pairs"] != base["evaluation"]["valid_seed_pairs"]
                or summary["evaluation"]["failed"] or base["evaluation"]["failed"]):
            raise ValueError(f"Unpaired seeds in {experiment}; do not compare incomplete groups")
        diffs = np.array([a[seed] - b[seed] for seed in sorted(a)])
        half = (critical[len(diffs) - 1] * np.std(diffs, ddof=1) / np.sqrt(len(diffs))
                if len(diffs) - 1 in critical else None)
        mean = float(np.mean(diffs))
        summary["paired_difference_from_base"] = dict(mean=mean,
            ci95=[mean - float(half), mean + float(half)] if half is not None else None,
            direction="negative means lower loss", n_data=len(diffs))
    payload = dict(split=split, cases=summaries,
                   warning="A diagnosis requires converged narrow-model evidence, interventions, and negative controls; no cause is assigned automatically.")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=("F2", "F3", "diagnoses"))
    parser.add_argument("--results", default="results")
    parser.add_argument("--output-dir", default="report/figures")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.figure == "diagnoses":
            path = diagnosis_summary(args.results, Path(args.output_dir) / f"M3_diagnoses_{args.split}.json", args.split)
        else:
            path = plot_capacity(args.figure, args.results, args.output_dir, args.split, args.allow_partial)
        print(path)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
