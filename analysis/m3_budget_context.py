"""Read M2's frozen study as context for M3, without pooling or retuning runs."""
import json
from pathlib import Path

import numpy as np

from analysis.capacity import summarize
from test_eval import training_digest

MANIFEST = Path("analysis/m2_frozen_runs.json")
AUDIT = Path("analysis/m2_test_audit.json")
GROUPS = ("M2_sgd_low", "M2_sgd_high", "M2_gd_convergence")
WIDTHS = (1, 4, 16, 64, 256)


def paired_change(low, high, split, measure):
    before, after = summarize(low, split, measure), summarize(high, split, measure)
    if before["valid_seed_pairs"] != after["valid_seed_pairs"]:
        raise ValueError("M2 low/high comparison has unpaired seeds")
    differences = np.array([after["data_seed_means"][key] - before["data_seed_means"][key]
                            for key in sorted(before["data_seed_means"])])
    if len(differences) != 3:
        raise ValueError("M2 comparison requires three data-seed means")
    half = 4.30265272975 * differences.std(ddof=1) / np.sqrt(3)
    mean = float(differences.mean())
    return dict(mean=mean, ci95=[mean - float(half), mean + float(half)],
                before=before["mean"], after=after["mean"])


def load_context(manifest_path=MANIFEST, audit_path=AUDIT):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    groups = {}
    seen_paths = set()
    for item in manifest["runs"]:
        path = Path(item["path"].replace("\\", "/"))
        if path.resolve() in seen_paths:
            raise ValueError("Duplicate path in M2 frozen manifest")
        seen_paths.add(path.resolve())
        record = json.loads(path.read_text(encoding="utf-8"))
        if training_digest(record) != item["training_sha256"]:
            raise ValueError(f"M2 training record changed after freeze: {path}")
        if record["status"] != "ok" or not record.get("test"):
            raise ValueError(f"M2 frozen record has no successful test evaluation: {path}")
        config = record["config"]
        if config["task"] != "synthetic" or config["n"] != 1000:
            raise ValueError("M2 context must use synthetic n=1000")
        # Discard the long training curves after checking their digest.
        compact = {key: record[key] for key in ("config", "final", "test", "status", "stop_reason", "epochs", "madds")}
        groups.setdefault((config["experiment"], config["width"]), []).append(compact)
    expected = {(group, width) for group in GROUPS for width in (*WIDTHS, 0)} | {("M2_ridge", 0)}
    if set(groups) != expected or len(manifest["runs"]) != 114 or audit["runs_evaluated"] != 114:
        raise ValueError("M2 context does not contain the complete frozen 114-run design")
    expected_seeds = {(d, i) for d in range(3) for i in range(2)}
    for records in groups.values():
        pairs = [(r["config"]["data_seed"], r["config"]["init_seed"]) for r in records]
        if len(pairs) != 6 or set(pairs) != expected_seeds:
            raise ValueError("M2 context requires exactly the same six seed pairs in every cell")
    rows = []
    for width in WIDTHS:
        row = dict(width=width)
        for group in GROUPS:
            records = groups[group, width]
            row[group] = summarize(records, "test", "excess_risk")
        gd = groups["M2_gd_convergence", width]
        row["gd_converged"] = sum(r["stop_reason"] == "converged" for r in gd)
        row["gd_capped"] = sum(r["stop_reason"] == "max_budget" for r in gd)
        rows.append(row)
    low, high = groups["M2_sgd_low", 64], groups["M2_sgd_high", 64]
    for a, b in zip(sorted(low, key=lambda r: (r["config"]["data_seed"], r["config"]["init_seed"])),
                    sorted(high, key=lambda r: (r["config"]["data_seed"], r["config"]["init_seed"]))):
        for key in ("task", "n", "width", "activation", "optimizer", "lr", "momentum", "batch_size", "data_seed", "init_seed"):
            if a["config"][key] != b["config"][key]:
                raise ValueError(f"M2 width-64 budget contrast is confounded by {key}")
    gd_network_converged = sum(row["gd_converged"] for row in rows)
    return dict(source_manifest=Path(manifest_path).as_posix(), source_audit=Path(audit_path).as_posix(),
                freeze_commit=audit["freeze_commit"], evaluated_models=114,
                ceilings=manifest["budget_madds"], rows=rows,
                gd_network_converged=gd_network_converged, gd_network_total=30,
                gd_linear_converged=sum(r["stop_reason"] == "converged" for r in groups["M2_gd_convergence", 0]),
                width64_train_mse_change=paired_change(low, high, "train", "mse"),
                width64_test_excess_risk_change=paired_change(low, high, "test", "excess_risk"),
                caveat="M2 is a separate frozen study. GD also changes optimizer, momentum, rate and stopping; its means include capped runs. Original M3 results are unchanged.")
