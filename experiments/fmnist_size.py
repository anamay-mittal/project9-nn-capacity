"""Separate Fashion-MNIST size extension; never opens test data or changes old runs."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import yaml

from experiments.capacity import config_id, read_results, selected_lr, write_manifest
from test_eval import training_digest

DESIGN = Path("experiments/configs/m3_fmnist_size.yaml")
ROOT = Path("experiments/generated/m3_fmnist_size")
RESULTS = Path("results/m3_fmnist_size")
SELECTION = Path("analysis/m3_fmnist_size_selection.json")
FROZEN = Path("analysis/m3_fmnist_size_frozen_runs.json")
PILOT = "M3_fmnist_size_pilot"
FINAL = "M3_fmnist_size"


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_design(path=DESIGN):
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key in ("sizes", "data_seeds", "init_seeds", "baseline_learning_rates", "baseline_penalties"):
        values = spec[key]
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{key} must be nonempty and unique")
    if spec["sizes"] != [300, 1000, 3000, 10000] or spec["width"] != 64:
        raise ValueError("This extension fixes width 64 and the four preregistered sample sizes")
    if spec["data_seeds"] != [0, 1, 2] or spec["init_seeds"] != [0, 1]:
        raise ValueError("Use the preregistered three data by two initialization seeds")
    if spec["common"]["task"] != "fmnist" or spec["common"]["rho"] != 0:
        raise ValueError("This study uses true Fashion-MNIST labels")
    return spec


def source_hashes(spec):
    # Git can convert LF/CRLF on checkout; normalize text just as the runner's
    # source fingerprint does. Checkpoint hashes still use exact binary bytes.
    return {Path(path).as_posix(): hashlib.sha256(Path(path).read_text(encoding="utf-8").encode()).hexdigest()
            for path in (DESIGN, spec["network_selection"], spec["baseline_selection"])}


def configs_for(spec, experiment, n, epochs, lr, **changes):
    return [dict(spec["common"], experiment=experiment, n=n, width=spec["width"],
                 max_epochs=epochs, lr=lr, stopping="budget" if experiment == PILOT else "convergence",
                 budget_madds=None if experiment == PILOT else spec["budget_madds"],
                 data_seed=d, init_seed=i, **changes)
            for d, i in itertools.product(spec["data_seeds"], spec["init_seeds"])]


def pilot_configs(spec):
    # The n=1000 logistic choice already exists and is reused without reselection.
    configs = []
    for n, lr, penalty in itertools.product([n for n in spec["sizes"] if n != 1000],
                                           spec["baseline_learning_rates"], spec["baseline_penalties"]):
        configs += configs_for(spec, PILOT, n, spec["pilot_epochs"], lr,
                               baseline="linear", weight_decay=penalty)
    return configs


def select_baselines(spec, records):
    if any(r["config"].get("experiment") == FINAL and r.get("test") is not None for r in records):
        raise ValueError("Extension holdouts already evaluated; preserve frozen choices")
    expected = pilot_configs(spec)
    indexed = {}
    for record in records:
        if record["config"].get("experiment") != PILOT:
            continue
        identity = config_id(record["config"])
        if identity in indexed:
            raise ValueError("Duplicate extension pilot result")
        indexed[identity] = record
    trials = []
    for n, lr, penalty in itertools.product([n for n in spec["sizes"] if n != 1000],
                                           spec["baseline_learning_rates"], spec["baseline_penalties"]):
        configs = [c for c in expected if (c["n"], c["lr"], c["weight_decay"]) == (n, lr, penalty)]
        if any(config_id(c) not in indexed for c in configs):
            raise ValueError("Extension pilot incomplete; all seed/rate/penalty attempts are required")
        runs = [indexed[config_id(c)] for c in configs]
        valid = all(r["status"] == "ok" and r["final"].get("val_loss") is not None
                    and np.isfinite(r["final"]["val_loss"]) for r in runs)
        means = {str(d): float(np.mean([r["final"]["val_loss"] for r in runs
                                        if r["config"]["data_seed"] == d])) for d in spec["data_seeds"]} if valid else {}
        trials.append(dict(n=n, lr=lr, weight_decay=penalty, valid=valid, data_seed_means=means,
                           mean_val_loss=float(np.mean(list(means.values()))) if valid else None))
    prior = json.loads(Path(spec["baseline_selection"]).read_text(encoding="utf-8"))
    choices = [dict(next(c for c in prior["choices"] if c["task"] == "fmnist" and c["n"] == 1000),
                    reused_original_choice=True)]
    for n in spec["sizes"]:
        if n == 1000:
            continue
        eligible = [t for t in trials if t["n"] == n and t["valid"]]
        if not eligible:
            raise ValueError(f"All logistic candidates failed at n={n}")
        choices.append(dict(min(eligible, key=lambda t: (t["mean_val_loss"], t["lr"], t["weight_decay"])),
                            task="fmnist", reused_original_choice=False))
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), source_sha256=source_hashes(spec),
                source_hash_mode="utf8-universal-newlines",
                network_lr=selected_lr(json.loads(Path(spec["network_selection"]).read_text()), "fmnist", 64),
                choices=sorted(choices, key=lambda c: c["n"]), trials=trials)


def final_configs(spec, selection):
    if selection["source_sha256"] != source_hashes(spec):
        raise ValueError("Design or original choices changed after extension selection")
    configs = []
    for n in spec["sizes"]:
        choices = [c for c in selection["choices"] if c["n"] == n]
        if len(choices) != 1:
            raise ValueError(f"Need exactly one logistic choice at n={n}")
        choice = choices[0]
        net = configs_for(spec, FINAL, n, spec["max_epochs"], selection["network_lr"])
        configs += net
        configs += [dict(c, random_features=True) for c in net]
        configs += [dict(c, baseline="linear", lr=choice["lr"], weight_decay=choice["weight_decay"]) for c in net]
        configs += [dict(c, baseline="constant") for c in net]
    return configs


def freeze(spec, selection, results=RESULTS, output=FROZEN):
    runs = []
    fingerprints = set()
    for config in final_configs(spec, selection):
        path = Path(results) / FINAL / f"{config_id(config)}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["config"] != config or record.get("test") is not None:
            raise ValueError("Freeze requires unchanged, unscored extension configs")
        if record["status"] != "ok":
            raise ValueError(f"Final extension attempt failed; retain and inspect: {path}")
        if digest_file(record["checkpoint"]) != record["checkpoint_sha256"]:
            raise ValueError("Extension checkpoint changed")
        fingerprints.add(record["source_fingerprint"])
        runs.append(dict(path=path.as_posix(), training_sha256=training_digest(record)))
    if len(fingerprints) != 1:
        raise ValueError("Extension mixes training source versions")
    payload = dict(created_utc=datetime.now(timezone.utc).isoformat(), runs=runs,
                   selection_files=[Path(path).as_posix() for path in
                                    (DESIGN, SELECTION, spec["network_selection"], spec["baseline_selection"])],
                   source_fingerprint=next(iter(fingerprints)), exploratory_extension=True)
    Path(output).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "pilot", "select", "final", "freeze"))
    args = parser.parse_args(argv)
    spec = load_design()
    if args.stage == "prepare":
        from data.fmnist import split_bundle
        for n, d in itertools.product(spec["sizes"], spec["data_seeds"]):
            bundle = split_bundle(n, d)
            print(f"n={n}, seed={d}: train {bundle['X'].shape}; validation {bundle['Xv'].shape}", flush=True)
    elif args.stage == "pilot":
        print(write_manifest(pilot_configs(spec), ROOT / "pilot", "fmnist_size_pilot"))
    elif args.stage == "select":
        selection = select_baselines(spec, read_results(RESULTS))
        SELECTION.write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(selection["choices"], indent=2))
    else:
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        if args.stage == "final":
            print(write_manifest(final_configs(spec, selection), ROOT / "final", "fmnist_size_final"))
        else:
            print(f"Frozen {len(freeze(spec, selection)['runs'])} models; commit inputs before test evaluation")


if __name__ == "__main__":
    main()
