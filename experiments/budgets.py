"""Time and plan the synthetic M2 sweeps using training and validation data."""
import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from data.synthetic import D
from experiments.capacity import config_id, load_spec, read_results, select_learning_rates, selected_lr
from experiments.run import run
from nn.optim import training_madds
from test_eval import SELECTION_LOG, training_digest


PILOT_PATH = Path("experiments/generated/m2/pilot.json")
DESIGN_PATH = Path("docs/design_decisions.md")
GD_SELECTION_PATH = Path("analysis/m2_gd_learning_rates.json")
M3_RATES_PATH = Path("analysis/m3_learning_rates.json")
M3_BASELINES_PATH = Path("analysis/m3_baseline_selection.json")
FROZEN_PATH = Path("analysis/m2_frozen_runs.json")
BUDGET_START = "<!-- M2 compute budgets begin -->"
BUDGET_END = "<!-- M2 compute budgets end -->"
REFERENCE_EPOCHS = (50, 200)
GD_PILOT = "M2_gd_lr_pilot"


def load_m3_choices(n):
    rates = json.loads(M3_RATES_PATH.read_text(encoding="utf-8"))
    baselines = json.loads(M3_BASELINES_PATH.read_text(encoding="utf-8"))
    linear = next(choice for choice in baselines["choices"] if choice["task"] == "synthetic" and choice["n"] == n)
    return rates, linear


def measure(config, results_dir):
    result = run(config, results_dir)
    if result["status"] != "ok" or result["test"] is not None:
        raise ValueError(f"Timing run did not complete: {config} ({result.get('error') or result['status']})")
    measurement = {key: result[key] for key in ("epochs", "madds", "wall_seconds")}
    measurement["lr"] = config["lr"]
    return measurement


def pilot():
    spec = load_spec()
    n = spec["fixed_n"]
    rates, linear = load_m3_choices(n)
    base = dict(spec["common"], experiment="M2_timing_pilot", task="synthetic", n=n, stopping="budget",
                data_seed=spec["data_seeds"][0], init_seed=spec["init_seeds"][0])
    rows = []
    PILOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=PILOT_PATH.parent) as results_dir:
        for optimizer in ("sgd", "gd"):
            batch_size = base["batch_size"] if optimizer == "sgd" else None
            for width in [*sorted(spec["widths"]), None]:
                model = f"Width {width}" if width is not None else "Iterative linear"
                config = dict(base, optimizer=optimizer, width=width,
                              lr=selected_lr(rates, "synthetic", width) if width is not None else linear["lr"])
                if width is None:
                    config.update(baseline="linear", iterative_linear=True, weight_decay=linear["weight_decay"])
                initial, per_epoch = training_madds(n, D, 1, width, batch_size)
                samples = []
                for epochs in REFERENCE_EPOCHS:
                    sample = measure(dict(config, max_epochs=epochs), results_dir)
                    if sample["epochs"] != epochs or sample["madds"] != initial + epochs * per_epoch:
                        raise ValueError(f"Unexpected compute count for {model}, {optimizer}, {epochs} epochs")
                    samples.append(sample)
                    print(f"{model}, {optimizer.upper()}: {epochs} epochs, {sample['madds']:,} MAdds, "
                          f"{sample['wall_seconds']:.3f} s", flush=True)
                rows.append(dict(model=model, width=width, optimizer=optimizer, initial_madds=initial,
                                 epoch_madds=per_epoch, samples=samples))
        ridge = measure(dict(base, baseline="linear", width=None, lr=linear["lr"],
                             weight_decay=linear["weight_decay"], max_epochs=1), results_dir)
    data = dict(n=n, seed_pairs=len(spec["data_seeds"]) * len(spec["init_seeds"]),
                measured_utc=datetime.now(timezone.utc).isoformat(), rows=rows, ridge=ridge)
    PILOT_PATH.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved timings to {PILOT_PATH}")
    return data


def projected_seconds(samples, epochs):
    short, long = samples
    short_time, long_time = short["wall_seconds"], long["wall_seconds"]
    slope = max(0, long_time - short_time) / (long["epochs"] - short["epochs"])
    if epochs <= long["epochs"]:
        return short_time + max(0, epochs - short["epochs"]) * slope
    return max(short_time, long_time) + (epochs - long["epochs"]) * max(slope, long_time / long["epochs"])


def budget_summary(data, low_epochs, high_epochs):
    reference = max((row for row in data["rows"] if row["optimizer"] == "sgd" and row["width"] is not None),
                    key=lambda row: row["width"])
    low, high = [reference["initial_madds"] + epochs * reference["epoch_madds"]
                 for epochs in (low_epochs, high_epochs)]
    lines = [f"Synthetic regression, n = {data['n']:,}. Pilot measured {data['measured_utc']}.", "",
             f"Low ceiling **{low:,} MAdds** and high ceiling **{high:,} MAdds** "
             f"correspond to {low_epochs} and {high_epochs} SGD epochs at width {reference['width']}.", "",
             "Projected epochs include the initial gradient cost. SGD charges two full-dataset gradient "
             "equivalents per epoch. Full-batch GD charges one and can stop earlier if it converges.", "",
             "| Model | Optimizer | Low epochs | High epochs |",
             "|---|---|---:|---:|"]
    grid_seconds = data["ridge"]["wall_seconds"]
    for row in data["rows"]:
        caps = (low, high) if row["optimizer"] == "sgd" else (high,)
        epochs = [(cap - row["initial_madds"]) // row["epoch_madds"] for cap in caps]
        grid_seconds += sum(projected_seconds(row["samples"], count) for count in epochs)
        low_count = f"{epochs[0]:,}" if len(epochs) == 2 else "n/a"
        lines.append(f"| {row['model']} | {row['optimizer'].upper()} | {low_count} | {epochs[-1]:,} |")
    seed_pairs = data["seed_pairs"]
    lines += ["", f"Estimated serial grid time **{grid_seconds * seed_pairs / 60:.1f} minutes** "
                   f"for {seed_pairs} seed pairs per configuration, including closed-form ridge. "
                   "The estimate projects from 50- and 200-epoch timings, assumes GD reaches the cap, "
                   "and excludes separate learning-rate tuning."]
    return "\n".join(lines)


def record_budgets(summary):
    text = DESIGN_PATH.read_text(encoding="utf-8")
    block = f"{BUDGET_START}\n## M2 compute budgets\n\n{summary}\n{BUDGET_END}"
    before, marker, rest = text.partition(BUDGET_START)
    if marker:
        _, marker, after = rest.partition(BUDGET_END)
        if not marker:
            raise ValueError(f"Missing M2 budget end marker in {DESIGN_PATH}")
        updated = before + block + after
    else:
        updated = text.rstrip() + "\n\n" + block + "\n"
    DESIGN_PATH.write_text(updated, encoding="utf-8")


def recorded_ceilings():
    text = DESIGN_PATH.read_text(encoding="utf-8")
    block, end, _ = text.partition(BUDGET_START)[2].partition(BUDGET_END)
    match = re.search(r"Low ceiling \*\*([\d,]+) MAdds\*\* and high ceiling \*\*([\d,]+) MAdds\*\*", block)
    if not end or match is None:
        raise ValueError("Record the chosen ceilings first with python -m experiments.budgets estimate --record")
    low, high = (int(value.replace(",", "")) for value in match.groups())
    if not 0 < low < high:
        raise ValueError("Recorded ceilings must satisfy 0 < low < high")
    return low, high


def model_configs(spec, linear):
    base = dict(spec["common"], task="synthetic", n=spec["fixed_n"])
    networks = [dict(base, width=width, baseline="network", iterative_linear=False)
                for width in sorted(spec["widths"])]
    # Width 0 identifies the linear model for the shared LR selector.
    return networks + [dict(base, width=0, baseline="linear", iterative_linear=True,
                            weight_decay=linear["weight_decay"])]


def compute_cost(config):
    batch_size = None if config["optimizer"] == "gd" else config["batch_size"]
    return training_madds(config["n"], D, 1, config["width"] or None, batch_size)


def budget_config(model, experiment, optimizer, stopping, ceiling):
    config = dict(model, experiment=experiment, optimizer=optimizer, stopping=stopping, budget_madds=ceiling)
    if optimizer == "gd":
        config.update(batch_size=None, momentum=0.0)
    initial, per_epoch = compute_cost(config)
    max_epochs = (ceiling - initial) // per_epoch
    if max_epochs < 1:
        raise ValueError(f"Budget {ceiling:,} cannot cover one {optimizer} epoch at width {config['width']}")
    return dict(config, max_epochs=max_epochs)


def tune_gd(models, high, rates, seeds, results_dir):
    configs = [budget_config(model, GD_PILOT, "gd", "budget", high) for model in models]
    epochs = min(REFERENCE_EPOCHS[-1], *(config["max_epochs"] for config in configs))
    trials = []
    for config, lr in product(configs, rates):
        model = f"width {config['width']}" if config["width"] else "iterative linear"
        print(f"GD tuning {model}, lr={lr:g}, {epochs} epochs x {len(seeds)} seed pairs", flush=True)
        for data_seed, init_seed in seeds:
            trial = dict(config, lr=lr, max_epochs=epochs, data_seed=data_seed, init_seed=init_seed)
            result = run(trial, results_dir)
            if result["status"] == "failed":
                raise ValueError(f"GD pilot failed: {result.get('error', trial)}")
            if result["test"] is not None:
                raise ValueError("GD learning-rate tuning requires validation-only results")
            trials.append(trial)
    return select_learning_rates(trials, read_results(results_dir), experiment=GD_PILOT)


def sweep_configs(models, low, high, sgd_rates, gd_rates, linear):
    cells = []
    groups = (("M2_sgd_low", "sgd", "budget", low), ("M2_sgd_high", "sgd", "budget", high),
              ("M2_gd_convergence", "gd", "convergence", high))
    for experiment, optimizer, stopping, ceiling in groups:
        for model in models:
            width = model["width"]
            if optimizer == "gd":
                lr = selected_lr(gd_rates, "synthetic", width)
            else:
                lr = selected_lr(sgd_rates, "synthetic", width) if width else linear["lr"]
            cells.append(dict(budget_config(model, experiment, optimizer, stopping, ceiling), lr=lr))
    cells.append(dict(models[-1], experiment="M2_ridge", optimizer="closed_form", stopping="budget",
                      budget_madds=None, iterative_linear=False, max_epochs=1, lr=linear["lr"]))
    return cells


def smoke_configs(cells, widths, seed):
    sample = {("M2_sgd_low", min(widths)), ("M2_sgd_high", max(widths)), ("M2_sgd_high", 0),
              ("M2_gd_convergence", max(widths)), ("M2_gd_convergence", 0), ("M2_ridge", 0)}
    configs = []
    for cell in cells:
        if (cell["experiment"], cell["width"]) not in sample:
            continue
        config = dict(cell, data_seed=seed[0], init_seed=seed[1])
        if config["budget_madds"] is not None:
            initial, per_epoch = compute_cost(config)
            config["budget_madds"] = min(config["budget_madds"], initial + 2 * per_epoch)
            config["max_epochs"] = min(config["max_epochs"], 2)
        configs.append(config)
    return configs


def expand_seeds(cells, seeds):
    return [dict(cell, data_seed=data_seed, init_seed=init_seed)
            for cell, (data_seed, init_seed) in product(cells, seeds)]


def plan():
    low, high = recorded_ceilings()
    spec = load_spec()
    sgd_rates, linear = load_m3_choices(spec["fixed_n"])
    models = model_configs(spec, linear)
    seeds = list(product(spec["data_seeds"], spec["init_seeds"]))
    output = PILOT_PATH.parent
    gd_rates = tune_gd(models, high, spec["learning_rates"], seeds, output / "gd_tuning")
    cells = sweep_configs(models, low, high, sgd_rates, gd_rates, linear)
    full = expand_seeds(cells, seeds)
    smoke = smoke_configs(cells, spec["widths"], seeds[0])
    GD_SELECTION_PATH.write_text(json.dumps(gd_rates, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved GD learning rates to {GD_SELECTION_PATH}")
    for stage, configs in (("smoke", smoke), ("full", full)):
        path = output / f"{stage}.json"
        path.write_text(json.dumps(dict(stage=stage, configs=configs), indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(configs)} runs to {path}")


def freeze():
    low, high = recorded_ceilings()
    spec = load_spec()
    sgd_rates, linear = load_m3_choices(spec["fixed_n"])
    gd_rates = json.loads(GD_SELECTION_PATH.read_text(encoding="utf-8"))
    cells = sweep_configs(model_configs(spec, linear), low, high, sgd_rates, gd_rates, linear)
    seeds = list(product(spec["data_seeds"], spec["init_seeds"]))
    configs = expand_seeds(cells, seeds)
    planned = json.loads(PILOT_PATH.with_name("full.json").read_text(encoding="utf-8"))
    if planned["configs"] != configs:
        raise ValueError("Full sweep manifest differs from the current budget and learning-rate selections")

    runs = []
    for config in configs:
        path = Path("results/m2_budgets") / config["experiment"] / f"{config_id(config)}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["config"] != config or record["status"] not in ("ok", "failed", "diverged"):
            raise ValueError(f"Invalid training record: {path}")
        if record["test"] is not None or "test_evaluation" in record:
            raise ValueError(f"Cannot freeze after holdout evaluation: {path}")
        runs.append(dict(path=path.as_posix(), training_sha256=training_digest(record)))

    created = datetime.now(timezone.utc).isoformat()
    selections = (DESIGN_PATH, M3_RATES_PATH, M3_BASELINES_PATH, GD_SELECTION_PATH)
    payload = dict(created_utc=created, runs=runs, budget_madds=dict(low=low, high=high),
                   selection_files=[path.as_posix() for path in selections])
    log = Path(SELECTION_LOG)
    text = log.read_text(encoding="utf-8")
    start, end = "<!-- M2 frozen selections begin -->", "<!-- M2 frozen selections end -->"
    rows = [start, "## Frozen M2 budget sweep", "", f"Frozen at {created} using training and validation only.", "",
            f"Synthetic regression with n = {spec['fixed_n']:,} and {len(seeds)} seed pairs per configuration.",
            f"SGD uses two fixed ceilings of {low:,} and {high:,} MAdds. Full-batch GD checks convergence",
            f"under the {high:,}-MAdd ceiling. The linear variants share the M3 penalty {linear['weight_decay']:g}.",
            "", "| Model | SGD rate (M3) | GD rate | Mean GD validation loss |", "|---|---:|---:|---:|"]
    gd_choices = {choice["width"]: choice for choice in gd_rates["choices"]}
    for width in [*sorted(spec["widths"]), 0]:
        model = f"Width {width}" if width else "Iterative linear"
        sgd = selected_lr(sgd_rates, "synthetic", width) if width else linear["lr"]
        gd = gd_choices[width]
        rows.append(f"| {model} | {sgd:g} | {gd['lr']:g} | {gd['mean_val_loss']:.8g} |")
    rows.extend(["", f"Frozen {len(runs)} attempts, including closed-form ridge.", end])
    block = "\n".join(rows)
    before, marker, rest = text.partition(start)
    if marker:
        _, marker, after = rest.partition(end)
        if not marker:
            raise ValueError(f"Missing M2 selection end marker in {log}")
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"

    FROZEN_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    log.write_text(text, encoding="utf-8")
    print(f"Frozen {len(runs)} attempts in {FROZEN_PATH}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pilot", help="Measure training and validation timing and print candidate ceilings")
    commands.add_parser("plan", help="Tune GD on validation loss and write sweep manifests")
    commands.add_parser("freeze", help="Record M2 selections and freeze the full sweep before test evaluation")
    estimate = commands.add_parser("estimate", help="Review ceilings using the saved timing pilot")
    estimate.add_argument("--low-epochs", type=int, default=REFERENCE_EPOCHS[0])
    estimate.add_argument("--high-epochs", type=int, default=REFERENCE_EPOCHS[1])
    estimate.add_argument("--record", action="store_true", help="Write the chosen ceilings to the design decisions")
    args = parser.parse_args(argv)
    if args.command == "pilot":
        print(budget_summary(pilot(), *REFERENCE_EPOCHS))
        return
    if args.command in ("plan", "freeze"):
        try:
            (plan if args.command == "plan" else freeze)()
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return
    if not 0 < args.low_epochs < args.high_epochs:
        estimate.error("Require 0 < low epochs < high epochs")
    if not PILOT_PATH.exists():
        estimate.error("Run the timing pilot first: python -m experiments.budgets pilot")
    data = json.loads(PILOT_PATH.read_text(encoding="utf-8"))
    summary = budget_summary(data, args.low_epochs, args.high_epochs)
    print(summary)
    if args.record:
        record_budgets(summary)
        print(f"Recorded chosen ceilings in {DESIGN_PATH}")


if __name__ == "__main__":
    main()
