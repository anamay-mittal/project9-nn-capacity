"""Generate M3 report, slide data and diagnosis evidence from frozen test results."""
from collections import Counter
import json
from pathlib import Path
import numpy as np

from analysis.capacity import model_name, summarize, plot_capacity, diagnosis_summary
from experiments.capacity import read_results

ROOT = "results/m3_complete"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def number(summary, scale=1):
    return f"{summary['mean'] * scale:.4f} ± {(summary['data_sd'] or 0) * scale:.4f}"


def group(records, task, n, width, model):
    return [r for r in records if r["config"]["task"] == task and r["config"]["n"] == n
            and model_name(r["config"]) == model
            and (model in ("linear", "constant") or r["config"]["width"] == width)]


def paired(a, b, measure):
    sa, sb = summarize(a, "test", measure), summarize(b, "test", measure)
    if sa["valid_seed_pairs"] != sb["valid_seed_pairs"]:
        raise ValueError("Unpaired comparison")
    diffs = np.array([sa["data_seed_means"][key] - sb["data_seed_means"][key] for key in sa["data_seed_means"]])
    half = 4.30265272975 * np.std(diffs, ddof=1) / np.sqrt(3)
    return [float(diffs.mean()), float(diffs.mean() - half), float(diffs.mean() + half)]


def main():
    records = read_results(ROOT)
    final = [r for r in records if r["config"]["experiment"] in ("E2.1", "E2.2")]
    if any(r["status"] == "ok" and not r.get("test") for r in final):
        raise ValueError("Run the guarded test evaluator before generating final report")
    plot_capacity("F2", ROOT)
    plot_capacity("F3", ROOT)
    diagnostic_path = diagnosis_summary(ROOT, "report/figures/M3_diagnoses_test.json", "test")
    diagnostic = json.loads(diagnostic_path.read_text())
    width_data, rows_s, rows_f, rows_n, comparison_rows = {}, [], [], [], []
    for task in ("synthetic", "fmnist"):
        measure = "mse" if task == "synthetic" else "accuracy"
        models = {}
        for model in ("network", "random_features", "linear", "constant"):
            points = []
            for width in (1, 4, 16, 64, 256):
                runs = group(final, task, 1000, width, model)
                train = summarize(runs, "train", measure)
                test = summarize(runs, "test", measure)
                points.append(dict(width=width, train=train, test=test))
            models[model] = points
        width_data[task] = models
        for j, width in enumerate((1, 4, 16, 64, 256)):
            net, rf, linear = (models[m][j] for m in ("network", "random_features", "linear"))
            if task == "synthetic":
                rows_s.append([width, number(net["train"]), number(net["test"]), number(rf["test"]), number(linear["test"])])
            else:
                ce = summarize(group(final, task, 1000, width, "network"), "test", "cross_entropy")
                rows_f.append([width, number(net["train"], 100), number(net["test"], 100),
                               number(rf["test"], 100), number(linear["test"], 100), number(ce)])
            loss_measure = "mse" if task == "synthetic" else "cross_entropy"
            interval = paired(group(final, task, 1000, width, "network"), group(final, task, 1000, width, "linear"), loss_measure)
            comparison_rows.append([task, width, f"{interval[0]:.5f}", f"[{interval[1]:.5f}, {interval[2]:.5f}]"])
    learning = []
    for n in (100, 1000, 10000):
        point = dict(n=n)
        for model in ("network", "random_features", "linear"):
            point[model] = summarize(group(final, "synthetic", n, 64, model), "test", "mse")
        rows_n.append([n] + [number(point[m]) for m in ("network", "random_features", "linear")])
        learning.append(point)
    convergence_rows = []
    for task in ("synthetic", "fmnist"):
        for n in sorted({r["config"]["n"] for r in final if r["config"]["task"] == task}):
            widths = sorted({r["config"]["width"] for r in final
                             if r["config"]["task"] == task and r["config"]["n"] == n
                             and model_name(r["config"]) == "network"})
            for width in widths:
                runs = group(final, task, n, width, "network")
                counts = Counter(r["stop_reason"] for r in runs)
                convergence_rows.append([task, n, width, counts["converged"], counts["max_budget"],
                                         sum(r["status"] != "ok" for r in runs),
                                         f"{np.mean([r['epochs'] for r in runs]):.1f}"])
    diagnosis_rows, optimization_rows, diagnostic_accuracy_rows = [], [], []
    for experiment, case in diagnostic["cases"].items():
        diff = case["paired_difference_from_base"]
        ci = diff["ci95"]
        diagnosis_rows.append([experiment, number(case["train"]), number(case["evaluation"]),
                               f"{diff['mean']:.5f}", f"[{ci[0]:.5f}, {ci[1]:.5f}]" if ci else "not available"])
        runs = [r for r in records if r["config"]["experiment"] == experiment and r["status"] == "ok"]
        if experiment.startswith("D5"):
            case["accuracy"] = {split: summarize(runs, split, "accuracy") for split in ("train", "test")}
            diagnostic_accuracy_rows.append([experiment, number(case["accuracy"]["train"], 100),
                                              number(case["accuracy"]["test"], 100)])
        ratios, changes = [], []
        for r in runs:
            g, loss = r["curves"]["grad_norm"], r["curves"]["train_loss"]
            ratios.append(g[-1] / g[0])
            changes.append((loss[-51] - loss[-1]) / abs(loss[-51]))
        case["optimization_evidence"] = dict(mean_gradient_ratio=float(np.mean(ratios)),
                                             mean_50_epoch_relative_improvement=float(np.mean(changes)),
                                             stop_reasons=dict(Counter(r["stop_reason"] for r in runs)))
        optimization_rows.append([experiment, f"{np.mean(ratios):.6g}", f"{np.mean(changes):.6g}", "fixed budget"])
    diagnostic_path.write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8")
    from analysis.m3_diagnostic_curves import plot
    plot(ROOT)
    noise = next(r["noise_variance"] for r in final if r["config"]["task"] == "synthetic")
    audit = json.loads(Path("analysis/m3_test_audit.json").read_text())
    status = Counter(r["status"] for r in records)
    budget_context, budget_text = None, ""
    if Path("analysis/m2_frozen_runs.json").exists():
        from analysis.m3_budget_context import load_context
        budget_context = load_context()
        Path("report/m3_budget_context.json").write_text(json.dumps(budget_context, indent=2) + "\n", encoding="utf-8")
        budget_rows = []
        for row in budget_context["rows"]:
            own = next(p for p in width_data["synthetic"]["network"] if p["width"] == row["width"])
            budget_rows.append([row["width"], f"{own['test']['mean'] - noise:.5f}",
                                f"{row['M2_sgd_low']['mean']:.5f}", f"{row['M2_sgd_high']['mean']:.5f}",
                                f"{row['M2_gd_convergence']['mean']:.5f}", f"{row['gd_converged']}/6"])
        train_change = budget_context["width64_train_mse_change"]
        test_change = budget_context["width64_test_excess_risk_change"]
        budget_text = f"""

## Relation to M2's completed compute study

[M2's report](08_compute_budgets.md) and [F9](figures/F9_budgets.png) provide a
separate frozen study at synthetic n=1000. The following values all use test
excess risk, which subtracts the same noise variance. M3's column retains its
1000-epoch safety cap and wider MAdd ceiling; it is not an equal-spent-compute
comparison with either M2 column.

""" + table(["Width", "M3 capped SGD", "M2 low SGD", "M2 high SGD", "M2 GD (all runs)", "GD converged"], budget_rows) + f"""

M2's low and high ceilings are {budget_context['ceilings']['low']:,} and
{budget_context['ceilings']['high']:,} training MAdds. At width 64, moving from
201 to 801 SGD epochs lowered mean training MSE from {train_change['before']:.5f}
to {train_change['after']:.5f}, while mean test excess risk rose from
{test_change['before']:.5f} to {test_change['after']:.5f}. The paired high-minus-low
test-risk difference is {test_change['mean']:.5f}, with exploratory 95% t interval
[{test_change['ci95'][0]:.5f}, {test_change['ci95'][1]:.5f}] across three data-seed
means. This provides a controlled example of better training fit with worse
generalization under the same SGD learning rate. It does not select a new budget
for M3 using the test set.

Full-batch GD converged for {budget_context['gd_network_converged']}/30 network
runs and {budget_context['gd_linear_converged']}/6 iterative linear runs. The
14/36 total therefore includes linear models. All six width-4 GD runs converged,
while all GD runs at widths 16, 64 and 256 hit the cap. These results do not
retroactively establish convergence of M3's original 0/72 SGD runs. GD also
changes batching, momentum, validation-selected rate and stopping, so the
GD-versus-SGD difference cannot isolate extra optimization time alone.

The integration checks every M2 training digest before using its saved test
metrics. M2's own freeze commit is **{budget_context['freeze_commit']}**; the
M3 freeze and its original metrics remain unchanged. These are exploratory
cross-study descriptions, not pooled replications or new hyperparameter choices.
"""
    payload = dict(width=width_data, learning=learning, diagnoses=diagnostic, noise_variance=noise,
                   status_counts=dict(status), total_attempts=len(records), audit=audit)
    if budget_context is not None:
        payload["m2_budget_context"] = budget_context
    extension_text = ""
    if Path("analysis/m3_fmnist_size_test_audit.json").exists():
        from analysis.fmnist_size import generate
        extension = generate()
        payload["fmnist_learning"] = extension
        extension_rows = [[p["n"], number(p["network"]["test"]["accuracy"], 100),
                           number(p["random_features"]["test"]["accuracy"], 100),
                           number(p["linear"]["test"]["accuracy"], 100),
                           number(p["network"]["test"]["cross_entropy"])] for p in extension["points"]]
        extension_text = """

## Additional Fashion-MNIST training-size sweep

The user-requested extension completes the fourth dataset/variable combination,
at fixed width 64. It is separate from D1/D5 and from the original reduced-scope
freeze. Accuracy entries are percentages, with one data-seed SD.

![Fashion-MNIST learning curve](figures/M3_FMNIST_size_test.png)

""" + table(["n", "Network test accuracy", "Random features test accuracy", "Logistic test accuracy", "Network test CE"], extension_rows) + f"""

The [extension report](05b_fmnist_size.md) contains all train metrics, compute,
paired intervals and audit details. Its {extension['pilot_attempts']} baseline
pilot attempts and {extension['final_models']} new final models are separate
from the original 792 attempts. {extension['network_converged']}/24 extension
networks met the strict convergence rule. The original width-64 rate is reused;
new logistic choices use validation only. Training-fitted PCA changes with n.
This exploratory extension uses the previously used official test set and
does not provide an independent holdout or change the original M3 conclusions.
"""
    Path("report/m3_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    best_s = min(width_data["synthetic"]["network"], key=lambda p: p["test"]["mean"])
    best_f = max(width_data["fmnist"]["network"], key=lambda p: p["test"]["mean"])
    small, large = learning[0], learning[-1]
    main_net = [r for r in final if model_name(r["config"]) == "network"]
    net_converged = sum(r["stop_reason"] == "converged" for r in main_net)
    conclusions = [
        f"Synthetic n=1000: widening 1 to 256 changed mean train MSE {width_data['synthetic']['network'][0]['train']['mean']:.4f} to {width_data['synthetic']['network'][-1]['train']['mean']:.4f}, and mean test MSE {width_data['synthetic']['network'][0]['test']['mean']:.4f} to {width_data['synthetic']['network'][-1]['test']['mean']:.4f}.",
        f"At n=1000, the highest observed Fashion-MNIST network accuracy was {100 * best_f['test']['mean']:.2f}% at m={best_f['width']}.",
        f"Synthetic m=64: mean test MSE was {learning[0]['network']['mean']:.4f}, {learning[1]['network']['mean']:.4f}, {learning[2]['network']['mean']:.4f} at n=100, 1000, 10000; the curve was not monotonic.",
        f"{net_converged}/{len(main_net)} main network runs met both convergence conditions. Width effects are therefore budget-conditioned observations, not isolated proofs of representation capacity."]
    payload["takeaways"] = conclusions
    Path("report/m3_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    text = f"""# 5. Width and training size against baselines

## Findings

""" + "\n\n".join(conclusions) + f"""

Observed best widths describe this frozen sweep; they were not selected for deployment or used to rerun experiments after test inspection.

## Experimental design

The reduced design uses tanh widths {{1,4,16,64,256}} at n=1000 on both tasks,
and synthetic n in {{100,1000,10000}} at m=64. Every cell uses three data seeds
and two initialization/minibatch-order seeds. The shared n=1000,m=64 cell is reused.
The synthetic teacher has 16 tanh units in d=20; Fashion-MNIST uses 64 PCA
components fitted after standardization on each training sample only. Validation
sets contain 1000 synthetic samples or 5000 training images; holdouts contain
20000 synthetic samples or the official 10000 Fashion-MNIST test images.

The 50-epoch pilot selects a constant learning rate per task/width from
{{0.3,0.1,0.03,0.01,0.003}}, averaging initializations within data seeds first.
All six attempts must finish successfully for a rate to be eligible. Linear
penalties come from {{0,0.0001,0.01,0.1}}; Fashion-MNIST also tunes the baseline
learning rate. All tuning uses validation loss. Frozen choices and source hashes
are in the selection JSONs and selection log.

Main networks and random features use momentum SGD (0.9), batches of 64, no
weight decay and no early stopping. Their safety cap is 1000 epochs and they
also have task-specific common training-MAdd ceilings: 22027008000 synthetic
and 80936448000 Fashion-MNIST. A training gradient pass costs m(2d+3k) MAdds per
example; counts include the initial and per-epoch full-training gradient checks,
but exclude validation, checkpoint I/O, scalar/activation operations and test evaluation.
Reaching either ceiling is not convergence. The convergence rule requires both
less than 0.01% improvement over 50 epochs and gradient norm below 0.001 of its
initial value. The ridge baseline uses its closed-form solution; its cubic solve
cost is not represented by the training-matrix-product counter.

## Width sweep

![Train and test performance against width](figures/F2_test.png)

Synthetic MSE at n=1000; entries are mean ± sample SD over the three data-seed means.
The noise variance is **{noise:.8f}**. Excess risk equals each test MSE minus this
value; the optimization objective is half-MSE.

""" + table(["Width", "Network train MSE", "Network test MSE", "Random-features test MSE", "Ridge test MSE"], rows_s) + """

Fashion-MNIST at n=1000; accuracy entries are percentages, with SD in percentage points.

""" + table(["Width", "Network train accuracy", "Network test accuracy", "Random-features test accuracy", "Logistic test accuracy", "Network test CE"], rows_f) + """

## Training size sweep

![Synthetic learning curve](figures/F3_test.png)

Synthetic test MSE at m=64, using log-log figure axes.

""" + table(["n", "Network", "Random features", "Ridge"], rows_n) + """

Three sizes do not establish a 1/n scaling law. A crossing between observed
points is a bracketed crossover, not an accurately located sample threshold.
""" + extension_text + """

## Paired baseline comparisons

Network minus linear test loss: negative means lower network loss. Intervals are
computed using MSE for synthetic regression and cross-entropy for Fashion-MNIST.
They are
two-sided 95% t intervals over three paired data-seed differences (2 degrees of
freedom). These are exploratory comparisons without a multiple-comparison correction.
Figure bands show one data-seed SD, not these intervals. Within-data
initialization SD and counts are in the companion CSVs.

""" + table(["Task", "Width", "Mean loss difference", "Paired 95% CI"], comparison_rows) + """

## Convergence and budgets

""" + table(["Task", "n", "Width", "Converged / 6", "Budget cap / 6", "Failed / 6", "Mean epochs"], convergence_rows) + """

Stochastic training can retain a small training loss without meeting the strict
full-gradient threshold. A capped model's remaining error may reflect optimization;
low training loss alone cannot rule that out. Failures are retained in the raw results.
""" + budget_text + """

## D1 and D5 evidence for section 8

D1 compares synthetic n=10000, m=4 with m=16 and 32, a tenfold step control and
an n=20000 data control. D5 compares Fashion-MNIST m=2 with m=16 and a tenfold
step control. Width interventions hold the narrow model's pilot learning rate
fixed. Diagnostic runs use fixed 1000-epoch budgets, or 10000 for the step
control, and do not claim convergence from budget completion.

The table uses MSE for D1 and cross-entropy for D5. Differences are from the
corresponding narrow base, paired by both data and initialization seeds.

""" + table(["Variant", "Train loss metric", "Test loss metric", "Difference from base", "Paired 95% CI"], diagnosis_rows) + """

D5 accuracy (percent; mean ± data-seed SD):

""" + table(["Variant", "Train accuracy", "Test accuracy"], diagnostic_accuracy_rows) + """

D1 widening reduced test MSE relative to the narrow base; both widening
intervals exclude zero. The more-data and more-steps intervals include zero,
so their effects are not distinguishable at this replication count. This
supports a width limitation, subject to the unresolved convergence criterion.
It does not prove the negative controls have exactly zero effect.

D5 widening substantially improved training fit and test accuracy, while test
cross-entropy rose and its paired interval includes zero. Accuracy and
cross-entropy describe different aspects of prediction; improved classification
accuracy does not imply better probability estimates. The longer narrow-model
control did not establish a test-loss improvement. The held narrow-model rate
and capped optimization prevent a definitive representation-only diagnosis.

![Diagnostic training and gradient traces](figures/M3_diagnostic_training.png)

Final optimization checks, averaged over runs; the per-run curves remain the
evidence for individual convergence checks. The required gradient ratio is
below 0.001 and relative improvement over 50 epochs must be below 0.0001.

""" + table(["Variant", "Final gradient / initial", "50-epoch relative improvement", "Stopping"], optimization_rows) + f"""

The evidence requires the widening intervention and negative controls together.
If the narrow model lacks convergence evidence, these cases remain consistent
with a representation limitation but do not establish that diagnosis. A 16-unit
student can express the synthetic teacher, but a narrower model can still
approximate it. A two-unit hidden layer can feed ten output logits; class count
alone does not prove the D5 bottleneck hypothesis.

## Test isolation and reproducibility

The evaluator opened holdouts only after the selection log, both selection
JSONs and the frozen-run manifest were committed. The audit records freeze
commit **{audit['freeze_commit']}**, evaluation time **{audit['timestamp_utc']}**
and **{audit['runs_evaluated']}** evaluated models. Every checkpoint checksum and
training-record digest was verified before opening either holdout. The official
Fashion-MNIST files were checked against the publisher's MD5 values.

The complete run contains {len(records)} attempts: {dict(status)}. Raw JSON curves,
configs, source fingerprints and seeds are under `results/m3_complete/`; trained
checkpoints and data caches remain local and are git-ignored. Regenerate figures
and this section with `python -m analysis.complete_capacity` after evaluation.
The execution driver is `python -m experiments.complete_capacity`; exact stage
commands are in `docs/m3_capacity.md`.

## Limitations and contribution

Only three independent data samples support the intervals. Random features use
the network's selected learning rate and equal nominal epoch/compute ceilings;
they have no independent LR pilot, so their optimization quality is a limitation
of the feature-learning comparison. The 50-epoch pilot may prefer rates that
are not optimal at the longer main budget. PCA results apply to this compressed
representation; no raw-pixel sensitivity run is included. SGD stopping failures
limit capacity-only conclusions. H2/F12 was dropped from the final reduced scope. M5's measured H1 brackets
are retained, without claiming a pure architectural capacity law.

M3 supplies the pilot, width/size comparisons, baseline analysis, F2/F3 and
D1/D5 evidence. The shared infrastructure implemented here unblocks these
experiments. The final group report now assembles F10 alongside the regularization and
memorization sections, retaining the separate freezes and original evidence.

Dataset source: [Fashion-MNIST publisher repository](https://github.com/zalandoresearch/fashion-mnist).
"""
    Path("report/05_capacity.md").write_text(text, encoding="utf-8")
    print("\n".join(conclusions))


if __name__ == "__main__":
    main()
