"""Expand YAML grids or execute manifests; existing config results are resumed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import yaml
from experiments.run import run


def expand(sweep_config):
    if "configs" in sweep_config:
        return sweep_config["configs"]
    base = sweep_config.get("base", {})
    grid = sweep_config.get("grid", sweep_config if "base" not in sweep_config else {})
    keys = list(grid)
    values = [v if isinstance(v, list) else [v] for v in grid.values()]
    return [dict(base, **dict(zip(keys, combo))) for combo in product(*values)]


def _one(args):
    config, results_dir = args
    if config.get("track_fit_time", False):
        from experiments.m5_timed_run import run as timed_run
        result = timed_run(config, results_dir)
    else:
        result = run(config, results_dir)
    return dict(experiment=config["experiment"], task=config["task"], n=config["n"], width=config["width"],
                lr=config["lr"], data_seed=config["data_seed"], init_seed=config["init_seed"],
                status=result["status"], epochs=result["epochs"], wall_seconds=round(result["wall_seconds"], 2),
                error=result.get("error"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be positive")
    spec = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    jobs = [(c, args.results) for c in expand(spec)]
    failed = 0
    if args.workers == 1:
        for i, job in enumerate(jobs, 1):
            result = _one(job)
            failed += result["status"] == "failed"
            print(f"{i}/{len(jobs)} {json.dumps(result)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, result in enumerate(pool.map(_one, jobs), 1):
                failed += result["status"] == "failed"
                print(f"{i}/{len(jobs)} {json.dumps(result)}", flush=True)
    if failed:
        parser.exit(1, f"{failed} infrastructure failures retained in results\n")


if __name__ == "__main__":
    main()
