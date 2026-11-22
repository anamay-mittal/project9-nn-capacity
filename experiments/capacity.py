"""M3 configs, validation-only LR selection, and dispatch to M2's runner.

No datasets or test metrics are opened here. See docs/m3_capacity.md.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import yaml

DEFAULT_SPEC = Path(__file__).parent / "configs" / "m3_capacity.yaml"


def load_spec(path=DEFAULT_SPEC):
    with open(path, encoding="utf-8") as stream:
        spec = yaml.safe_load(stream)
    for key in ("data_seeds", "init_seeds", "widths", "synthetic_sizes", "learning_rates", "tasks"):
        values = spec[key]
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{key} must be nonempty and contain no duplicates")
    if not set(spec["tasks"]) <= {"synthetic", "fmnist"}:
        raise ValueError("tasks must be synthetic and/or fmnist")
    for key in ("widths", "synthetic_sizes", "learning_rates"):
        if any(not np.isfinite(v) or v <= 0 for v in spec[key]):
            raise ValueError(f"{key} must contain finite positive values")
    for key in ("widths", "synthetic_sizes", "data_seeds", "init_seeds"):
        if any(not isinstance(v, int) or isinstance(v, bool) or v < (0 if "seeds" in key else 1)
               for v in spec[key]):
            raise ValueError(f"{key} must contain valid integer values")
    common = spec["common"]
    if (common["weight_decay"] != 0 or common["early_stopping"] or common["rho"] != 0
            or common["random_features"]):
        raise ValueError("M3's network configs must use true targets without regularization or frozen features")
    return spec


def config_id(config):
    """Includes LR, budget and experiment: pilot runs cannot overwrite each other."""
    encoded = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:20]


def _configs(spec, experiment, task, n, width, epochs, lr, stopping):
    if epochs <= 0:
        raise ValueError("max_epochs must be positive")
    for data_seed, init_seed in itertools.product(spec["data_seeds"], spec["init_seeds"]):
        yield dict(spec["common"], experiment=experiment, task=task, n=int(n),
                   width=int(width), lr=float(lr), max_epochs=int(epochs),
                   stopping=stopping, data_seed=data_seed, init_seed=init_seed)


def pilot_configs(spec, epochs):
    configs = []
    for task in spec["tasks"]:
        widths = sorted(set(spec["widths"] + spec["diagnostic_widths"].get(task, [])))
        for width, lr in itertools.product(widths, spec["learning_rates"]):
            configs.extend(_configs(spec, "M3_pilot", task, spec["fixed_n"], width,
                                    epochs, lr, "budget"))
    return configs


def selected_lr(selection, task, width):
    matches = [row for row in selection["choices"]
               if row["task"] == task and row["width"] == width]
    if len(matches) != 1 or not np.isfinite(matches[0]["lr"]) or matches[0]["lr"] <= 0:
        raise ValueError(f"Need exactly one frozen pilot rate for {task}, width {width}")
    return matches[0]["lr"]


def main_configs(spec, selection, epochs):
    configs = []
    for task in spec["tasks"]:
        for width in spec["widths"]:
            configs.extend(_configs(spec, "E2.1", task, spec["fixed_n"], width, epochs,
                                    selected_lr(selection, task, width), "convergence"))
    if "synthetic" in spec["tasks"]:
        for n in spec["synthetic_sizes"]:
            # The width sweep already contains this cell; analysis reuses it.
            if n == spec["fixed_n"] and spec["fixed_width"] in spec["widths"]:
                continue
            configs.extend(_configs(spec, "E2.2", "synthetic", n, spec["fixed_width"],
                                    epochs, selected_lr(selection, "synthetic", spec["fixed_width"]),
                                    "convergence"))
    return configs


def diagnostic_configs(spec, selection, epochs, extra_n=None):
    """D1/D5 interventions and controls, one seed pair shared across variants.

    Diagnostic rates are held fixed at the narrow model's pilot rate to change
    only width. Per-width pilot choices remain in use for the main sweeps.
    """
    cells = []
    if "synthetic" in spec["tasks"]:
        cells.extend(("D1", "synthetic", 10000, m, epochs, "base" if m == 4 else f"width{m}")
                     for m in (4, 16, 32))
        cells.append(("D1", "synthetic", 10000, 4, 10 * epochs, "more_steps"))
        if extra_n is not None:
            if extra_n <= 10000:
                raise ValueError("D1 more-data control needs n > 10000")
            cells.append(("D1", "synthetic", extra_n, 4, epochs, "more_data"))
    if "fmnist" in spec["tasks"]:
        cells.extend(("D5", "fmnist", spec["fixed_n"], m, epochs, label)
                     for m, label in ((2, "base"), (16, "width16")))
        cells.append(("D5", "fmnist", spec["fixed_n"], 2, 10 * epochs, "more_steps"))
    configs = []
    for case, task, n, width, budget, variant in cells:
        # Fixed epochs isolates the intervention; record whether each actually converges.
        lr = selected_lr(selection, task, 4 if case == "D1" else 2)
        configs.extend(_configs(spec, f"{case}_{variant}", task, n, width, budget, lr, "budget"))
    return configs


def dense_configs(spec, selection, epochs, widths, sizes):
    if not widths or not sizes or any(v <= 0 for v in widths + sizes):
        raise ValueError("Dense sweep needs positive widths and training sizes")
    configs = []
    for n, width in itertools.product(sorted(set(sizes)), sorted(set(widths))):
        configs.extend(_configs(spec, "M3_H2", "synthetic", n, width, epochs,
                                selected_lr(selection, "synthetic", width), "convergence"))
    return configs


def write_manifest(configs, output, stage):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if len({config_id(c) for c in configs}) != len(configs):
        raise ValueError("Duplicate configurations in manifest")
    manifest = {"stage": stage, "configs": configs}
    for config in configs:
        (output / f"{config_id(config)}.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    path = output / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def read_results(root):
    """Skip non-run JSON (e.g. F1 study); malformed JSON is an error."""
    records = []
    for path in sorted(Path(root).rglob("*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "config" in obj and "final" in obj:
            records.append(dict(obj, source=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return records


def ensure_unscored_final_results(records):
    """Protect M3's already evaluated choices from accidental reselection."""
    final = [r for r in records if r["config"]["experiment"] in ("E2.1", "E2.2")
             or r["config"]["experiment"].startswith(("D1_", "D5_"))]
    if any(r.get("test") is not None for r in final):
        raise ValueError("M3 holdout results already exist. Keep the frozen selections; "
                         "use a separate study checkout/results namespace for a new experiment.")


def select_learning_rates(expected, records, *, experiment="M3_pilot"):
    """Require every requested seed/rate attempt; failures invalidate a rate.

    Test fields are deliberately unused. Average inits within data seeds first,
    then average data seeds. Ties choose the smaller learning rate.
    """
    if not expected or any(c["experiment"] != experiment for c in expected):
        raise ValueError("Selection requires a nonempty pilot manifest")
    expected_by_id = {config_id(c): c for c in expected}
    if len(expected_by_id) != len(expected):
        raise ValueError("Duplicate pilot configs")
    indexed = {}
    for record in records:
        # Additional runner metadata in config does not affect matching.
        keys = expected[0].keys()
        actual = record["config"]
        if not all(key in actual for key in keys):
            continue
        identity = config_id({key: actual[key] for key in keys})
        if identity not in expected_by_id:
            continue
        if identity in indexed:
            raise ValueError(f"Duplicate result for pilot config {identity}")
        indexed[identity] = record
    missing = set(expected_by_id) - set(indexed)
    if missing:
        raise ValueError(f"Pilot incomplete: {len(missing)} missing run(s); no selection written")
    groups = {}
    for identity, config in expected_by_id.items():
        key = (config["task"], config["width"], config["lr"])
        groups.setdefault(key, []).append((config, indexed[identity]))
    trials = []
    for (task, width, lr), runs in sorted(groups.items()):
        by_data = {}
        valid = True
        for config, result in runs:
            value = result["final"].get("val_loss")
            # Budget pilot must finish its prescribed duration.
            ok = (result.get("status") == "ok" and result.get("epochs") == config["max_epochs"]
                  and result.get("stop_reason") == "max_budget"
                  and isinstance(value, (float, int)) and np.isfinite(value))
            valid &= ok
            if ok:
                by_data.setdefault(config["data_seed"], []).append(value)
        means = {str(seed): float(np.mean(values)) for seed, values in sorted(by_data.items())}
        trials.append(dict(task=task, width=width, lr=lr, valid=bool(valid),
                           mean_val_loss=float(np.mean(list(means.values()))) if valid else None,
                           data_seed_means=means, runs=len(runs)))
    choices = []
    for task, width in sorted({(t["task"], t["width"]) for t in trials}):
        candidates = [t for t in trials if t["task"] == task and t["width"] == width and t["valid"]]
        if not candidates:
            raise ValueError(f"All pilot rates failed for {task}, width {width}")
        best = min(candidates, key=lambda t: (t["mean_val_loss"], t["lr"]))
        choices.append({k: best[k] for k in ("task", "width", "lr", "mean_val_loss")})
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), choices=choices, trials=trials,
                pilot_configs=expected, sources=[{k: r.get(k) for k in ("source", "source_sha256", "git_commit")}
                                                 for r in indexed.values()])


def update_selection_log(selection, path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    begin, end = "<!-- M3 pilot selections begin -->", "<!-- M3 pilot selections end -->"
    rows = [begin, "## Frozen M3 learning-rate pilot", "",
            f"Selected at {selection['created_utc']}; validation only. Commit this log and the selection JSON before test evaluation.",
            "", "| Task | Width | LR | Mean validation loss |", "|---|---|---|---|"]
    rows.extend(f"| {r['task']} | {r['width']} | {r['lr']:g} | {r['mean_val_loss']:.8g} |"
                for r in selection["choices"])
    block = "\n".join(rows + [end])
    if begin in text and end in text:
        start, stop = text.index(begin), text.index(end) + len(end)
        text = text[:start] + block + text[stop:]
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")


def execute(configs):
    from experiments.run import run
    for config in configs:
        try:
            run(dict(config))
        except NotImplementedError as exc:
            raise RuntimeError("M2's shared runner/data are not implemented. Configs are ready; "
                               "finish that dependency before launching scientific runs.") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Write single-run YAMLs and a manifest; does not train")
    plan.add_argument("stage", choices=("pilot", "main", "diagnostics", "dense"))
    plan.add_argument("--spec", default=str(DEFAULT_SPEC))
    plan.add_argument("--max-epochs", type=int, required=True)
    plan.add_argument("--budget-madds", type=float, help="M2's maximum compute budget for main/dense runs")
    plan.add_argument("--selection")
    plan.add_argument("--output", required=True)
    plan.add_argument("--extra-n", type=int, help="Optional D1 more-data negative control, >10000")
    plan.add_argument("--widths", type=int, nargs="+", help="Dense sweep widths; must have pilot selections")
    plan.add_argument("--sizes", type=int, nargs="+", help="Dense sweep sizes, usually 100 300 1000")
    select = commands.add_parser("select", help="Freeze learning rates using validation only")
    select.add_argument("--manifest", required=True)
    select.add_argument("--results", default="results")
    select.add_argument("--output", default="analysis/m3_learning_rates.json")
    select.add_argument("--log", default="analysis/selection_log.md")
    run = commands.add_parser("run", help="Dispatch a manifest to M2's runner")
    run.add_argument("manifest")
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            spec = load_spec(args.spec)
            if args.budget_madds is not None:
                if (args.stage not in ("main", "dense") or not np.isfinite(args.budget_madds)
                        or args.budget_madds <= 0):
                    raise ValueError("--budget-madds must be positive and applies to main/dense only")
                spec["common"]["budget_madds"] = args.budget_madds
            if args.stage == "pilot":
                configs = pilot_configs(spec, args.max_epochs)
            else:
                if not args.selection:
                    raise ValueError("--selection is required after the pilot")
                selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
                if args.stage == "main":
                    configs = main_configs(spec, selection, args.max_epochs)
                elif args.stage == "diagnostics":
                    configs = diagnostic_configs(spec, selection, args.max_epochs, args.extra_n)
                else:
                    configs = dense_configs(spec, selection, args.max_epochs, args.widths or [], args.sizes or [])
            path = write_manifest(configs, args.output, args.stage)
            print(f"{len(configs)} configurations written to {path}")
        elif args.command == "select":
            expected = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["configs"]
            records = read_results(args.results)
            ensure_unscored_final_results(records)
            selection = select_learning_rates(expected, records)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            update_selection_log(selection, args.log)
            print(f"Selections written to {output}; commit selections and log before test evaluation.")
        else:
            execute(json.loads(Path(args.manifest).read_text(encoding="utf-8"))["configs"])
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
