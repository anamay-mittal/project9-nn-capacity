"""Time the synthetic M2 runs on training and validation data, then size the budgets."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from data.synthetic import D
from experiments.capacity import load_spec, selected_lr
from experiments.run import run
from nn.optim import training_madds


PILOT_PATH = Path("experiments/generated/m2/pilot.json")
DESIGN_PATH = Path("docs/design_decisions.md")
REFERENCE_EPOCHS = (50, 200)


def measure(config, results_dir):
    result = run(config, results_dir)
    if result["status"] != "ok" or result["test"] is not None:
        raise ValueError(f"Timing run did not complete: {config} ({result.get('error') or result['status']})")
    measurement = {key: result[key] for key in ("epochs", "madds", "wall_seconds")}
    measurement["lr"] = config["lr"]
    return measurement


def pilot():
    spec = load_spec()
    rates = json.loads(Path("analysis/m3_learning_rates.json").read_text(encoding="utf-8"))
    baselines = json.loads(Path("analysis/m3_baseline_selection.json").read_text(encoding="utf-8"))
    n = spec["fixed_n"]
    linear = next(choice for choice in baselines["choices"] if choice["task"] == "synthetic" and choice["n"] == n)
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
    start, end = "<!-- M2 compute budgets begin -->", "<!-- M2 compute budgets end -->"
    text = DESIGN_PATH.read_text(encoding="utf-8")
    block = f"{start}\n## M2 compute budgets\n\n{summary}\n{end}"
    before, marker, rest = text.partition(start)
    if marker:
        _, marker, after = rest.partition(end)
        if not marker:
            raise ValueError(f"Missing M2 budget end marker in {DESIGN_PATH}")
        updated = before + block + after
    else:
        updated = text.rstrip() + "\n\n" + block + "\n"
    DESIGN_PATH.write_text(updated, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pilot", help="Measure training and validation timing and print candidate ceilings")
    estimate = commands.add_parser("estimate", help="Review ceilings using the saved timing pilot")
    estimate.add_argument("--low-epochs", type=int, default=REFERENCE_EPOCHS[0])
    estimate.add_argument("--high-epochs", type=int, default=REFERENCE_EPOCHS[1])
    estimate.add_argument("--record", action="store_true", help="Write the chosen ceilings to the design decisions")
    args = parser.parse_args(argv)
    if args.command == "pilot":
        print(budget_summary(pilot(), *REFERENCE_EPOCHS))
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
