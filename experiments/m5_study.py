"""M5 Part 4 study planning and execution, using the shared M2 runner."""
import argparse
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.capacity import config_id
from experiments.m5_timed_run import run as run_timed

DATA_SEEDS = (0, 1, 2)
INIT_SEEDS = (0, 1)
PART4_WIDTHS = (1, 4, 16, 64, 256)
RHOS = (0.0, 0.5, 1.0)
SYNTHETIC_M2_HIGH_MADDS = 4_414_208_000
FMNIST_M3_MADDS = 80_936_448_000


def load_selection(path="analysis/m3_learning_rates.json"):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    choices = {}
    for row in payload.get("choices", []):
        key = (row["task"], int(row["width"]))
        if key in choices:
            raise ValueError(f"Duplicate frozen learning-rate choice: {key}")
        choices[key] = float(row["lr"])
    return choices


def part4_configs(selection, *, max_epochs=1000):
    """Build the reduced E4.2 Fashion-MNIST rho sweep.

    E4.1 is the synthetic width sweep and reuses the n=1000 results from the
    Section 8 search. E4.3 is deliberately excluded (M4-owned).
    """
    if max_epochs <= 0:
        raise ValueError("max_epochs must be positive")
    task, width, budget = "fmnist", 256, FMNIST_M3_MADDS
    configs = []
    lr = selection.get((task, width))
    if lr is None:
        raise ValueError(f"Missing frozen M3 learning rate for {task} width {width}; do not substitute")
    for rho, data_seed, init_seed in itertools.product(RHOS, DATA_SEEDS, INIT_SEEDS):
        configs.append(dict(
            experiment="E4.2", task=task, n=1000, width=width,
            activation="tanh", init_scale=1.0, optimizer="sgd",
            lr=lr, momentum=0.9, batch_size=64, weight_decay=0.0,
            early_stopping=False, patience=20, rho=rho,
            random_features=False, stopping="budget",
            max_epochs=max_epochs, budget_madds=budget,
            data_seed=data_seed, init_seed=init_seed))
    ids = [config_id(c) for c in configs]
    if len(ids) != len(set(ids)):
        raise ValueError("M5 Part 4 configs are not unique")
    return configs


def save_manifest(configs, path, *, refuse_overwrite=True):
    path = Path(path)
    if refuse_overwrite and path.exists():
        raise FileExistsError(f"Refusing to overwrite M5 manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    for config in configs:
        per_run = path.parent / f"{config_id(config)}.yaml"
        if refuse_overwrite and per_run.exists():
            raise FileExistsError(f"Refusing to overwrite M5 config: {per_run}")
        import yaml
        per_run.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    path.write_text(json.dumps({"stage": "M5_Part4", "configs": configs}, indent=2) + "\n",
                    encoding="utf-8")
    return path


def _run_timed_job(args):
    config, results_dir = args
    return run_timed(config, results_dir=results_dir)


def execute_manifest(manifest_path, results_dir="results/m5", *, workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    configs = manifest.get("configs")
    if not isinstance(configs, list) or not configs:
        raise ValueError("manifest must contain a nonempty configs list")
    if any(c.get("experiment") != "E4.2" or c.get("weight_decay", 0) != 0
           for c in configs):
        raise ValueError("M5 Part 4 runner only executes E4.2; E4.1 reuses H1 and E4.3 is M4-owned")
    jobs = [(config, results_dir) for config in configs]
    if workers == 1:
        results = [_run_timed_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run_timed_job, jobs))
    return dict(total=len(results), ok=sum(r.get("status") == "ok" for r in results),
                failed=sum(r.get("status") == "failed" for r in results),
                diverged=sum(r.get("status") == "diverged" for r in results),
                records=results)


def h1_base_config(selection, *, max_epochs=None):
    """H1 uses the synthetic d=20, k=1 task and only already frozen rates."""
    widths = (1, 4, 16, 32, 64, 256)
    rates = {}
    for width in widths:
        rate = selection.get(("synthetic", width))
        if rate is None:
            raise ValueError(f"Missing frozen M3 synthetic LR for width {width}")
        rates[str(width)] = rate
    return dict(task="synthetic", lr=rates["16"], lr_by_width=rates,
                activation="tanh", init_scale=1.0, optimizer="sgd",
                momentum=0.9, batch_size=64, weight_decay=0.0,
                early_stopping=False, patience=20, stopping="budget",
                max_epochs=max_epochs, budget_madds=SYNTHETIC_M2_HIGH_MADDS,
                data_seeds=list(DATA_SEEDS), init_seeds=list(INIT_SEEDS))


def h2_handoff(thresholds, selection, *, max_epochs=1000):
    """Prepare M3_H2 configs near brackets using only frozen exact-width LRs."""
    # Collect measured bracket endpoints, then select available frozen-rate
    # widths within a factor of two. This makes the dense run local to each
    # threshold while avoiding any substituted learning rate.
    available = sorted(width for (task, width) in selection if task == "synthetic")
    configs, missing = [], []
    for threshold in sorted(thresholds, key=lambda x: int(x["n"])):
        n = int(threshold["n"])
        bracket = threshold.get("threshold_bracket")
        if not bracket:
            missing.append(dict(n=n, reason="threshold is not bracketed"))
            continue
        lo, hi = map(float, bracket)
        center = (lo * hi) ** 0.5
        near = sorted(available, key=lambda w: abs(math.log(w / center)))[:4]
        near = sorted(near)
        if len(near) < 4:
            missing.append(dict(n=n, reason="fewer than four frozen-rate widths",
                                bracket=bracket, available=available))
            continue
        for width in near:
            for data_seed, init_seed in itertools.product(DATA_SEEDS, INIT_SEEDS):
                configs.append(dict(
                    experiment="M3_H2", task="synthetic", n=n, width=width,
                    activation="tanh", init_scale=1.0, optimizer="sgd",
                    lr=selection[("synthetic", width)], momentum=0.9, batch_size=64,
                    weight_decay=0.0, early_stopping=False, patience=20,
                    rho=0.0, random_features=False, stopping="convergence",
                    max_epochs=max_epochs, budget_madds=22_027_008_000,
                    data_seed=data_seed, init_seed=init_seed))
    return dict(stage="M5_to_M3_H2", configs=configs, missing=missing,
                thresholds=thresholds,
                instructions=("M3: run validation-only dense configs with the attached frozen rates; "
                              "freeze the selection before test evaluation. Do not change existing frozen selections."))


def save_h2_handoff(payload, path):
    path = Path(path)
    manifest_path = path.with_suffix(".manifest.json")
    existing = [p for p in (path, manifest_path) if p.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite H2 handoff artifact: {existing[0]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps({"stage": payload["stage"], "configs": payload["configs"]},
                                        indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path, manifest_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--selection", default="analysis/m3_learning_rates.json")
    prep.add_argument("--max-epochs", type=int, default=1000)
    prep.add_argument("--output", required=True)
    execute = commands.add_parser("run")
    execute.add_argument("manifest")
    execute.add_argument("--results", default="results/m5")
    execute.add_argument("--workers", type=int, default=1)
    h1 = commands.add_parser("prepare-h1")
    h1.add_argument("--selection", default="analysis/m3_learning_rates.json")
    h1.add_argument("--max-epochs", type=int)
    h1.add_argument("--output", required=True)
    h2 = commands.add_parser("handoff-h2")
    h2.add_argument("--selection", default="analysis/m3_learning_rates.json")
    h2.add_argument("--thresholds", required=True)
    h2.add_argument("--max-epochs", type=int, default=1000)
    h2.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        configs = part4_configs(load_selection(args.selection), max_epochs=args.max_epochs)
        print(save_manifest(configs, args.output))
    elif args.command == "run":
        summary = execute_manifest(args.manifest, args.results, workers=args.workers)
        print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
    elif args.command == "prepare-h1":
        output = Path(args.output)
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite H1 config: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(h1_base_config(load_selection(args.selection),
                                                    max_epochs=args.max_epochs),
                                     indent=2) + "\n", encoding="utf-8")
        print(output)
    else:
        payload = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
        thresholds = payload.get("thresholds", payload)
        payload = h2_handoff(thresholds, load_selection(args.selection),
                             max_epochs=args.max_epochs)
        print("\n".join(map(str, save_h2_handoff(payload, args.output))))


if __name__ == "__main__":
    main()
