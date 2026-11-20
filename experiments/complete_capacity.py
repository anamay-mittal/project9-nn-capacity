"""Reproducible M3 completion: prepare/pilot/baselines/main/freeze (no test reads)."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

from data import synthetic, fmnist
from experiments.capacity import (load_spec, pilot_configs, main_configs, diagnostic_configs,
    write_manifest, read_results, select_learning_rates, update_selection_log, selected_lr)
from test_eval import training_digest

ROOT = Path("experiments/generated/m3_complete")
RESULTS = "results/m3_complete"
PILOT_EPOCHS = 50
MAIN_EPOCHS = 1000
PENALTIES = [0., 1e-4, 1e-2, 1e-1]


def prepare():
    teacher = synthetic.ensure_teacher()
    for seed in load_spec()["data_seeds"]:
        b = fmnist.split_bundle(1000, seed)
        print(f"Fashion-MNIST seed {seed}: {b['X'].shape}, validation {b['Xv'].shape}", flush=True)
    print(f"Fixed teacher seed {teacher['seed']}, noise variance {teacher['noise_variance']}", flush=True)


def baseline_pilot_configs(spec):
    base = pilot_configs(spec, PILOT_EPOCHS)
    seeds = [(d, i) for d in spec["data_seeds"] for i in spec["init_seeds"]]
    configs = []
    for task in spec["tasks"]:
        template = next(c for c in base if c["task"] == task and c["width"] == 64)
        for n in (spec["synthetic_sizes"] if task == "synthetic" else [1000]):
            for lam in PENALTIES:
                for lr in ([.03] if task == "synthetic" else spec["learning_rates"]):
                    for d, i in seeds:
                        configs.append(dict(template, experiment="M3_baseline_pilot", baseline="linear",
                                            n=n, width=64, lr=lr, weight_decay=lam, data_seed=d, init_seed=i))
    return configs


def select_baselines(spec, records):
    expected = baseline_pilot_configs(spec)
    from experiments.capacity import config_id
    indexed = {}
    for r in records:
        if r["config"]["experiment"] != "M3_baseline_pilot":
            continue
        identity = config_id(r["config"])
        if identity in indexed:
            raise ValueError("Duplicate baseline pilot result")
        indexed[identity] = r
    groups = {}
    for c in expected:
        r = indexed.get(config_id(c))
        if r is None:
            raise ValueError("Baseline pilot incomplete")
        key = (c["task"], c["n"], c["weight_decay"], c["lr"])
        groups.setdefault(key, []).append(r)
    trials = []
    for (task, n, lam, lr), runs in groups.items():
        valid = all(r["status"] == "ok" and r["final"].get("val_loss") is not None
                    and np.isfinite(r["final"]["val_loss"]) for r in runs)
        by_data = {str(d): float(np.mean([r["final"]["val_loss"] for r in runs if r["data_seed"] == d]))
                   for d in spec["data_seeds"]} if valid else {}
        trials.append(dict(task=task, n=n, weight_decay=lam, lr=lr, valid=valid,
                           mean_val_loss=float(np.mean(list(by_data.values()))) if valid else None,
                           data_seed_means=by_data))
    choices = []
    for task, n in sorted({(c["task"], c["n"]) for c in expected}):
        eligible = [t for t in trials if t["task"] == task and t["n"] == n and t["valid"]]
        if not eligible:
            raise ValueError(f"All baseline candidates failed for {task}, n={n}")
        choices.append(min(eligible, key=lambda t: (t["mean_val_loss"], t["lr"], t["weight_decay"])))
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), choices=choices, trials=trials)


def final_configs(spec, selection, baseline_selection):
    networks = main_configs(spec, selection, MAIN_EPOCHS)
    # Include all common train-gradient checks in the ceiling. max_epochs is a second limit.
    budgets = {"synthetic": 1000 * 256 * (2 * 20 + 3) * (2 * MAIN_EPOCHS + 1),
               "fmnist": 1000 * 256 * (2 * 64 + 3 * 10) * (2 * MAIN_EPOCHS + 1)}
    for config in networks:
        config["budget_madds"] = budgets[config["task"]]
    baselines = [dict(c, random_features=True) for c in networks]
    for choice in baseline_selection["choices"]:
        task, n = choice["task"], choice["n"]
        template = next(c for c in networks if c["task"] == task and c["n"] == n and c["width"] == 64)
        for d in spec["data_seeds"]:
            for i in spec["init_seeds"]:
                base = dict(template, baseline="linear", data_seed=d, init_seed=i,
                            lr=choice["lr"], weight_decay=choice["weight_decay"])
                baselines.append(base)
                baselines.append(dict(base, baseline="constant", weight_decay=0.))
    return networks + baselines + diagnostic_configs(spec, selection, MAIN_EPOCHS, extra_n=20000)


def freeze():
    configs = json.loads((ROOT / "final" / "manifest.json").read_text())["configs"]
    from experiments.capacity import config_id
    items = []
    for config in configs:
        path = Path(RESULTS) / config["experiment"] / f"{config_id(config)}.json"
        r = json.loads(path.read_text())
        if r.get("test") is not None:
            raise ValueError("Cannot freeze after viewing test metrics")
        items.append(dict(path=str(path), training_sha256=training_digest(r)))
    payload = dict(created_utc=datetime.now(timezone.utc).isoformat(), runs=items,
                   selection_files=["analysis/m3_learning_rates.json", "analysis/m3_baseline_selection.json"],
                   pilot_epochs=PILOT_EPOCHS, max_epochs=MAIN_EPOCHS)
    Path("analysis/m3_frozen_runs.json").write_text(json.dumps(payload, indent=2) + "\n")
    log = Path("analysis/selection_log.md")
    text = log.read_text(encoding="utf-8")
    marker = "<!-- M3 baseline choices -->"
    if marker in text:
        text = text[:text.index(marker)].rstrip()
    choices = json.loads(Path("analysis/m3_baseline_selection.json").read_text())["choices"]
    rows = [marker, "## Frozen M3 baseline penalties", "", "| Task | n | Penalty | LR | Mean validation loss |",
            "|---|---|---|---|---|"]
    rows += [f"| {c['task']} | {c['n']} | {c['weight_decay']:g} | {c['lr']:g} | {c['mean_val_loss']:.8g} |" for c in choices]
    rows += ["", f"Frozen {len(items)} final runs. Pilot budget: {PILOT_EPOCHS} epochs; main cap: {MAIN_EPOCHS} epochs.",
             "Commit this log, both selection files and the frozen-run manifest before test evaluation."]
    log.write_text(text + "\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"Frozen {len(items)} attempts; commit audit inputs before test_eval.py")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "pilot", "select", "final", "freeze"))
    args = parser.parse_args(argv)
    spec = load_spec()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "pilot":
        for name, configs in (("pilot", pilot_configs(spec, PILOT_EPOCHS)),
                              ("baseline_pilot", baseline_pilot_configs(spec))):
            print(write_manifest(configs, ROOT / name, name))
    elif args.stage == "select":
        records = read_results(RESULTS)
        selection = select_learning_rates(pilot_configs(spec, PILOT_EPOCHS), records)
        baseline_selection = select_baselines(spec, records)
        for path, value in (("analysis/m3_learning_rates.json", selection),
                            ("analysis/m3_baseline_selection.json", baseline_selection)):
            Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        update_selection_log(selection, "analysis/selection_log.md")
        print(json.dumps(dict(network_rates=selection["choices"], baselines=baseline_selection["choices"]), indent=2))
    elif args.stage == "final":
        selection = json.loads(Path("analysis/m3_learning_rates.json").read_text())
        baseline_selection = json.loads(Path("analysis/m3_baseline_selection.json").read_text())
        print(write_manifest(final_configs(spec, selection, baseline_selection), ROOT / "final", "final"))
    else:
        freeze()


if __name__ == "__main__":
    main()
