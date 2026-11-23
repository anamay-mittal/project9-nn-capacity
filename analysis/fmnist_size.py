"""Learning curves for the separately frozen Fashion-MNIST size extension."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from analysis.capacity import model_name, summarize
from analysis.complete_capacity import number, paired, table
from experiments.capacity import config_id, read_results
from experiments.fmnist_size import (FINAL, FROZEN, RESULTS, SELECTION, final_configs, load_design)
from test_eval import training_digest

AUDIT = Path("analysis/m3_fmnist_size_test_audit.json")
SUMMARY = Path("report/m3_fmnist_size_summary.json")
REPORT = Path("report/05b_fmnist_size.md")
FIGURE = Path("report/figures/M3_FMNIST_size_test.png")
MODELS = ("network", "random_features", "linear", "constant")


def load_frozen(manifest_path=FROZEN, audit_path=AUDIT):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    spec = load_design()
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    expected = {config_id(c): c for c in final_configs(spec, selection)}
    records, seen = [], set()
    for item in manifest["runs"]:
        record = json.loads(Path(item["path"].replace("\\", "/")).read_text(encoding="utf-8"))
        identity = config_id(record["config"])
        if identity in seen or record["config"] != expected.get(identity):
            raise ValueError("Unexpected or duplicate extension design cell")
        seen.add(identity)
        if training_digest(record) != item["training_sha256"]:
            raise ValueError("Extension training digest changed after freeze")
        if record["status"] != "ok" or not record.get("test"):
            raise ValueError("Extension needs successful guarded test evaluation for every final run")
        if record.get("test_evaluation", {}).get("freeze_commit") != audit["freeze_commit"]:
            raise ValueError("Extension run and test audit have different freeze commits")
        records.append(record)
    if seen != set(expected) or audit["runs_evaluated"] != len(expected):
        raise ValueError("Incomplete frozen extension design or evaluation audit")
    return records, audit


def make_points(records):
    points = []
    for n in load_design()["sizes"]:
        point = dict(n=n)
        for model in MODELS:
            runs = [r for r in records if r["config"]["n"] == n and model_name(r["config"]) == model]
            if {(r["config"]["data_seed"], r["config"]["init_seed"]) for r in runs} != {
                    (d, i) for d in range(3) for i in range(2)} or len(runs) != 6:
                raise ValueError("Every extension model/size needs exactly the six paired seed attempts")
            cell = {split: {measure: summarize(runs, split, measure)
                            for measure in ("accuracy", "cross_entropy")} for split in ("train", "test")}
            ratios = [r["curves"]["grad_norm"][-1] / r["curves"]["grad_norm"][0]
                      for r in runs if r["curves"]["grad_norm"][0] != 0]
            cell.update(stop_reasons=dict(Counter(r["stop_reason"] for r in runs)),
                        mean_epochs=float(np.mean([r["epochs"] for r in runs])),
                        mean_madds=float(np.mean([r["madds"] for r in runs])),
                        mean_gradient_ratio=float(np.mean(ratios)) if ratios else None)
            point[model] = cell
        points.append(point)
    return points


def plot(points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    colors = {"network": "#2463b5", "random_features": "#df8430", "linear": "#43814e", "constant": "#777777"}
    labels = {"network": "Network", "random_features": "Random features", "linear": "Logistic", "constant": "Constant"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    rows = []
    try:
        for ax, measure in zip(axes, ("accuracy", "cross_entropy")):
            for model in MODELS:
                scale = 100 if measure == "accuracy" else 1
                means = np.array([p[model]["test"][measure]["mean"] * scale for p in points])
                sd = np.array([p[model]["test"][measure]["data_sd"] * scale for p in points])
                sizes = [p["n"] for p in points]
                ax.plot(sizes, means, "o-", color=colors[model], label=labels[model])
                ax.fill_between(sizes, np.maximum(0, means-sd),
                                np.minimum(100, means+sd) if measure == "accuracy" else means+sd,
                                color=colors[model], alpha=.14)
                for p in points:
                    s = p[model]["test"][measure]
                    rows.append(dict(n=p["n"], model=model, measure=measure, mean=s["mean"],
                                     data_sd=s["data_sd"], init_sd=s["init_sd"], n_data=s["n_data"],
                                     total_runs=s["total_runs"], converged=s["converged"],
                                     mean_epochs=p[model]["mean_epochs"], mean_madds=p[model]["mean_madds"]))
            ax.set_xscale("log")
            ax.set_xticks([p["n"] for p in points])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlabel("Training images n (log scale)")
            ax.set_ylabel("Test accuracy (%)" if measure == "accuracy" else "Test cross-entropy")
            if measure == "accuracy":
                ax.set_ylim(0, 100)
            ax.grid(alpha=.25)
            ax.legend(fontsize=9)
        fig.suptitle("Fashion-MNIST training-size extension, hidden width 64")
        fig.text(.5, .015, "3 data seeds × 2 initializations · bands: ±1 data-seed SD · train-fitted PCA varies with n · capped SGD",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .045, 1, .95))
        FIGURE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURE, dpi=180)
    finally:
        plt.close(fig)
    with FIGURE.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def generate():
    records, audit = load_frozen()
    points = make_points(records)
    plot(points)
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    pilot = [r for r in read_results(RESULTS) if r["config"]["experiment"] != FINAL]
    metric_rows, compute_rows, baseline_rows = [], [], []
    for point in points:
        net = point["network"]
        metric_rows.append([point["n"], number(net["train"]["accuracy"], 100), number(net["test"]["accuracy"], 100),
                            number(point["random_features"]["test"]["accuracy"], 100),
                            number(point["linear"]["test"]["accuracy"], 100),
                            number(net["test"]["cross_entropy"])])
        for model in MODELS:
            cell = point[model]
            compute_rows.append([point["n"], model, f"{cell['mean_epochs']:.1f}", f"{cell['mean_madds']/1e9:.3f}",
                                 cell["stop_reasons"].get("converged", 0), cell["stop_reasons"].get("max_budget", 0)])
        for measure in ("accuracy", "cross_entropy"):
            a = [r for r in records if r["config"]["n"] == point["n"] and model_name(r["config"]) == "network"]
            b = [r for r in records if r["config"]["n"] == point["n"] and model_name(r["config"]) == "linear"]
            diff = paired(a, b, measure)
            baseline_rows.append([point["n"], measure, f"{diff[0]:.5f}", f"[{diff[1]:.5f}, {diff[2]:.5f}]"])
    endpoint = {}
    for measure in ("accuracy", "cross_entropy"):
        endpoint[measure] = paired([r for r in records if r["config"]["n"] == 10000 and model_name(r["config"]) == "network"],
                                  [r for r in records if r["config"]["n"] == 300 and model_name(r["config"]) == "network"], measure)
    converged = sum(p["network"]["stop_reasons"].get("converged", 0) for p in points)
    payload = dict(points=points, audit=audit, final_models=len(records), pilot_attempts=len(pilot),
                   pilot_status_counts=dict(Counter(r["status"] for r in pilot)),
                   network_converged=converged, network_total=24,
                   endpoint_10000_minus_300=endpoint, network_lr=selection["network_lr"],
                   exploratory_extension=True)
    SUMMARY.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    first, last = points[0]["network"], points[-1]["network"]
    report = f"""# Additional M3 experiment: Fashion-MNIST against training size

## Measured findings

At fixed width 64, mean test accuracy changed from {100*first['test']['accuracy']['mean']:.2f}%
at n=300 to {100*last['test']['accuracy']['mean']:.2f}% at n=10000. Mean test
cross-entropy changed from {first['test']['cross_entropy']['mean']:.4f} to
{last['test']['cross_entropy']['mean']:.4f}. {converged}/24 network fits met the
strict convergence rule. These are finite-budget pipeline comparisons.

![Accuracy and cross-entropy against training size](figures/M3_FMNIST_size_test.png)

Accuracy entries are percentages; ± denotes sample SD over three data-seed
means after averaging two initializations, not a confidence interval.

""" + table(["n", "Network train accuracy", "Network test accuracy", "Random features test accuracy", "Logistic test accuracy", "Network test CE"], metric_rows) + f"""

## Design and test discipline

This is the fourth dataset/variable combination, extending E2.2 to Fashion-MNIST.
It is separate from the synthetic D1 and Fashion-MNIST D5 diagnoses.
The [design](../docs/m3_fmnist_size.md) was recorded before running this extension.
Tanh width 64, SGD momentum 0.9, batches of 64, no network regularization,
1000 maximum epochs and a common 80,936,448,000-MAdd ceiling match the original
Fashion-MNIST design. The frozen width-64 network rate **{selection['network_lr']:g}**
is reused across all sizes. Random features use that rate too, without an
independent LR pilot, which limits claims about feature learning.

The 5000 validation images are fixed within each data seed; training samples
are nested as n increases. Standardization and 64-component PCA are fitted
separately on each training sample. Each model at a given n/seed uses identical
data and preprocessing. Since preprocessing changes with n, this measures the
learning curve of the entire fitted pipeline, not a fixed representation.

Logistic penalties/rates at the three new sizes come from 360 validation-only,
50-epoch pilot attempts; n=1000 reuses its original frozen choice. There are
96 newly trained final models, including fresh n=1000 repetitions and constant
references. Pilot statuses: {payload['pilot_status_counts']}. Selections and
training digests were committed before the new evaluator run, at freeze commit
**{audit['freeze_commit']}**, and **{audit['runs_evaluated']}** models were evaluated.
The original M3 freeze, audit and raw results remain unchanged.

This user-requested extension follows inspection of the original results and
uses the same official test set. It is exploratory and supplies no independent
holdout. No extension test score selects learning rates, penalties or budgets.

## Compute and convergence

""" + table(["n", "Model", "Mean epochs", "Mean billion MAdds", "Converged / 6", "Capped / 6"], compute_rows) + """

Epoch caps and MAdd ceilings are distinct. Larger samples cost more per epoch,
so a size effect also reflects the recorded optimization limits. Constant
models use a closed-form reference and zero counted training MAdds.

## Paired comparisons

Network minus logistic regression; accuracy differences are fractions, not
percentage points. Intervals are exploratory 95% t intervals over three paired
data-seed differences (two degrees of freedom); no multiplicity adjustment.

""" + table(["n", "Measure", "Mean difference", "95% paired CI"], baseline_rows) + f"""

For the network, n=10000 minus n=300 gives accuracy difference
{endpoint['accuracy'][0]:.5f}, CI [{endpoint['accuracy'][1]:.5f}, {endpoint['accuracy'][2]:.5f}],
and CE difference {endpoint['cross_entropy'][0]:.5f}, CI
[{endpoint['cross_entropy'][1]:.5f}, {endpoint['cross_entropy'][2]:.5f}].
These are paired pipeline/sample-size contrasts, not independent test-set replications.
Four points do not establish a scaling law or monotonicity between observations.

Regenerate with `python -m analysis.fmnist_size`. Full numerical values are in
`m3_fmnist_size_summary.json`; per-point CSVs accompany the figure. Checkpoints
and PCA caches remain local; raw training curves and the audit are retained.
"""
    REPORT.write_text(report, encoding="utf-8")
    return payload


if __name__ == "__main__":
    generate()
