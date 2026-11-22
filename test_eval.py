"""The ONLY script allowed to read the test sets. Owner: M2 (test-set custodian).

Run once, after analysis/selection_log.md is committed (Day 2, hour-3 gate).
It loads the frozen selections and trained models, computes the test metrics
(excess risk for the synthetic task; accuracy and cross-entropy for
Fashion-MNIST) and adds them to the results.

It must refuse to run if the selection log has uncommitted changes.
"""
import subprocess
import sys
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

from data import synthetic, fmnist
from experiments.run import metrics

SELECTION_LOG = "analysis/selection_log.md"
DEFAULT_AUDIT = "analysis/m3_test_audit.json"


def selection_log_is_committed():
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", SELECTION_LOG],
                             capture_output=True, text=True)
    if tracked.returncode:
        return False
    out = subprocess.run(["git", "status", "--porcelain", "--", SELECTION_LOG],
                         capture_output=True, text=True, check=True).stdout
    return out.strip() == ""


def training_digest(record):
    payload = {key: value for key, value in record.items() if key not in ("test", "test_evaluation")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def require_committed(paths):
    for path in paths:
        if subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode:
            raise ValueError(f"Selection must be tracked and committed: {path}")
        status = subprocess.check_output(["git", "status", "--porcelain", "--", str(path)], text=True)
        if status.strip():
            raise ValueError(f"Commit frozen selections before test evaluation: {path}")


def evaluate(manifest_path="analysis/m3_frozen_runs.json", audit_path=DEFAULT_AUDIT):
    manifest_path = Path(manifest_path)
    audit_path = Path(audit_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require_committed([manifest_path, SELECTION_LOG, "data/teacher.npz"] + manifest["selection_files"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    # Validate every checkpoint and immutable training record before opening any holdout.
    records = []
    for item in manifest["runs"]:
        path = Path(item["path"].replace("\\", "/"))
        record = json.loads(path.read_text(encoding="utf-8"))
        if training_digest(record) != item["training_sha256"]:
            raise ValueError(f"Training result changed after selection freeze: {path}")
        if record["status"] != "ok":
            continue
        checkpoint = Path(record["checkpoint"].replace("\\", "/"))
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after training: {checkpoint}")
        records.append((path, record))
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    test_cache = {}
    teacher = None
    timestamp = datetime.now(timezone.utc).isoformat()
    for path, record in records:
        config = record["config"]
        with np.load(record["checkpoint"].replace("\\", "/"), allow_pickle=False) as saved:
            params = {key[6:]: saved[key].copy() for key in saved.files if key.startswith("param_")}
            prep = {key[5:]: saved[key].copy() for key in saved.files if key.startswith("prep_")}
        if config["task"] == "synthetic":
            if teacher is None:
                teacher = synthetic.load_teacher("data/teacher.npz")
                holdout = Path("data/holdout/synthetic_test.npz")
                holdout.parent.mkdir(parents=True, exist_ok=True)
                if not holdout.exists():
                    X, Y = synthetic.sample(teacher, 20000, np.random.default_rng(902026))
                    np.savez_compressed(holdout, X=X, Y=Y, teacher_seed=teacher["seed"])
                with np.load(holdout, allow_pickle=False) as saved:
                    if int(saved["teacher_seed"]) != teacher["seed"]:
                        raise ValueError("Holdout belongs to another teacher")
                    test_cache["synthetic"] = saved["X"].copy(), saved["Y"].copy()
            if record.get("teacher_seed") != teacher["seed"]:
                raise ValueError("Run uses another teacher")
            X, Y = test_cache["synthetic"]
            values = metrics(params, X, Y, "regression", config["activation"])
            values.update(excess_risk=values["mse"] - teacher["noise_variance"], noise_variance=teacher["noise_variance"])
        else:
            if "fmnist" not in test_cache:
                images, labels = fmnist.load_raw("test", allow_test=True)
                test_cache["fmnist"] = images, np.eye(10)[labels]
            images, Y = test_cache["fmnist"]
            key = (config["task"], config["n"], config["data_seed"])
            if key not in test_cache:
                test_cache[key] = fmnist.transform(prep, images)
            values = metrics(params, test_cache[key], Y, "classification", config["activation"])
        record["test"] = values
        record["test_evaluation"] = dict(freeze_commit=commit, timestamp_utc=timestamp)
        temporary = path.with_suffix(".test.tmp")
        temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    audit = dict(freeze_commit=commit, timestamp_utc=timestamp, runs_evaluated=len(records),
                 manifest=manifest_path.as_posix())
    if teacher is not None:
        audit["synthetic_test_size"] = len(test_cache["synthetic"][0])
        audit["synthetic_holdout_sha256"] = hashlib.sha256(Path("data/holdout/synthetic_test.npz").read_bytes()).hexdigest()
    if "fmnist" in test_cache:
        audit["fmnist_test_size"] = len(test_cache["fmnist"][0])
        audit["fashion_mnist_test_md5"] = {k: v for k, v in fmnist.CHECKSUMS.items() if k.startswith("t10k")}
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="analysis/m3_frozen_runs.json")
    parser.add_argument("--audit", default=DEFAULT_AUDIT, help="Output path for the evaluation audit JSON")
    args = parser.parse_args(argv)
    if not selection_log_is_committed():
        sys.exit(f"Refusing to open the test sets: commit {SELECTION_LOG} first.")
    try:
        print(json.dumps(evaluate(args.manifest, args.audit)))
    except (OSError, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
