"""Regenerate every figure from the results files with one command.

Usage:  python -m analysis.figures            # all figures
        python -m analysis.figures F2 F3      # selected figures

Figures are written to report/figures/. Every figure states task, n, width,
activation, lambda, budget level, stopping rule, the number of data and init
seeds, what the band shows, and the share of runs that converged (plan 9.3).
"""
import sys

RESULTS_DIR = "results"
FIGURES_DIR = "report/figures"


def load_results(experiment=None):
    """Read all results JSON files (optionally one experiment) into a list of dicts."""
    from experiments.capacity import read_results
    return [r for r in read_results(RESULTS_DIR)
            if experiment is None or r["config"].get("experiment") == experiment]


def f1_gradcheck(path="results/gradcheck_study/study.json"):
    """F1: left, relative error vs finite-difference step; right, planted bugs.
    Reads the output of python -m experiments.gradcheck_study."""
    import json
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with open(path) as f:
        study = json.load(f)
    st = study["settings"]
    steps = np.array(st["steps"])
    tol, chosen = st["tol"], st["step"]
    net = st["network"]
    ink, muted, grid = "#2b2b2a", "#6b6a64", "#e4e3de"
    colors = {"central": "#2a78d6", "forward": "#eb6834"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.4),
                                   gridspec_kw={"width_ratios": [1.05, 1]})
    # ---- left: error vs step
    for c in study["p1_p2"]["pooled"]:
        col, ls = colors[c["scheme"]], "-" if c["dtype"] == "float64" else "--"
        med, mx, mn = (np.array(c[k]) for k in ("median_of_task_medians", "max", "min"))
        ax1.fill_between(steps, mn, mx, color=col, alpha=0.10 if c["dtype"] == "float64" else 0.07,
                         linewidth=0)
        ax1.plot(steps, med, ls, color=col, lw=2, marker="o" if c["dtype"] == "float64" else "s",
                 ms=4, label=f"{c['scheme']}, {c['dtype']}")
    ax1.axhline(tol, color=ink, lw=1, ls=":")
    ax1.text(3e-11, tol / 2.2, f"tolerance {tol:g}", color=ink, fontsize=9, ha="center")
    ax1.axvline(chosen, color=muted, lw=1)
    ax1.text(chosen / 1.15, 1.5e-13, f"chosen h = {chosen:g}", color=muted, fontsize=8,
             rotation=90, va="bottom", ha="right",
             bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(steps[0] * 2, steps[-1] / 2)       # large steps on the left
    ax1.set_ylim(1e-13, 3)
    ax1.set_xlabel("finite-difference step h")
    ax1.set_ylabel(r"relative error $\|g_a-g_n\|/(\|g_a\|+\|g_n\|)$")
    ax1.set_title("Error vs step (tanh, weight decay %g)" % st["weight_decay_p1_p2_p3"], fontsize=11)
    ax1.legend(loc="lower left", fontsize=9, frameon=False)
    ax1.grid(True, which="major", color=grid, lw=0.6)

    # ---- right: planted bugs, dot plot on a log axis
    rows = [r for r in study["p4"]["table"] if r["applicable"]]
    labels = []
    seen = []
    for r in rows:
        key = (r["bug"], r["task"])
        if key not in seen:
            seen.append(key)
    floor = 1e-13
    for y, (bug, task) in enumerate(seen):
        labels.append(f"{bug}  [{'reg' if task == 'regression' else 'cls'}]")
        for r in rows:
            if (r["bug"], r["task"]) != (bug, task):
                continue
            filled = r["weight_decay"] > 0
            dy = -0.17 if filled else 0.17
            e = r["rel_error"]
            ax2.plot([max(e["min"], floor), e["max"]], [y + dy] * 2, color=muted, lw=1.2)
            ax2.plot(e["median"], y + dy, "o", ms=7, color="#2a78d6" if filled else "white",
                     markeredgecolor="#2a78d6", markeredgewidth=1.6)
            det = r["n_detected"]
            if r["bug"].startswith("none"):
                txt = f"passes {r['n_draws'] - det}/{r['n_draws']}"
            else:
                txt = f"detected {det}/{r['n_draws']}" if det else "MISSED (0/%d detected)" % r["n_draws"]
            ax2.text(4.0, y + dy, txt, fontsize=8, va="center", ha="left",
                     color=ink if det or r["bug"].startswith("none") else "#b3261e",
                     fontweight="normal" if det or r["bug"].startswith("none") else "bold")
    ax2.axvline(tol, color=ink, lw=1, ls=":")
    ax2.text(tol * 1.3, -0.45, f"tolerance {tol:g}", fontsize=9, color=ink, va="center")
    ax2.set_xscale("log")
    ax2.set_xlim(1e-12, 2e2)
    ax2.set_ylim(len(seen) - 0.4, -0.6)
    ax2.set_yticks(range(len(seen)))
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.set_xlabel("relative error at step %g (dot: median, line: min to max)" % chosen)
    ax2.set_title("Planted bugs (tanh, central differences)", fontsize=11)
    ax2.grid(True, axis="x", which="major", color=grid, lw=0.6)
    ax2.plot([], [], "o", color="#2a78d6", label="weight decay 1e-2")
    ax2.plot([], [], "o", color="white", markeredgecolor="#2a78d6", markeredgewidth=1.6,
             label="weight decay 0")
    ax2.legend(loc="lower left", fontsize=9, frameon=True, framealpha=0.9)
    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    k = net["k"]
    fig.suptitle(f"F1. Finite-difference gradient check on d={net['d']}, m={net['m']}, "
                 f"n={net['n']} (k={k['regression']} regression, k={k['classification']} "
                 f"classification), {st['n_draws']} parameter draws per setting", fontsize=12)
    fig.text(0.5, 0.01,
             "Left: line = median over draws (median of the two tasks' medians), band = min to max "
             f"over {2 * st['n_draws']} draws (both tasks); solid float64, dashed float32. "
             "Right: detection uses check_gradients' rule (overall and every per-parameter error "
             f"< {tol:g}); 'transposed_W2' exists only for k = m (classification).",
             ha="center", fontsize=8.5, color=muted, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    os.makedirs(FIGURES_DIR, exist_ok=True)
    out = os.path.join(FIGURES_DIR, "F1_gradcheck.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def f2_width():
    from analysis.capacity import plot_capacity
    return plot_capacity("F2", "results/m3_complete", FIGURES_DIR)


def f3_learning_curve():
    from analysis.capacity import plot_capacity
    return plot_capacity("F3", "results/m3_complete", FIGURES_DIR)
def f4_heatmap():
    raise ValueError("F4 is excluded from the recorded reduced scope")

_COMPLETION_GENERATED = False

def _completion_figure(name):
    global _COMPLETION_GENERATED
    if not _COMPLETION_GENERATED:
        from analysis.project_completion import generate
        generate()
        _COMPLETION_GENERATED = True
    from pathlib import Path
    return Path(FIGURES_DIR) / name
def f5_reg_curves():     return _completion_figure("F5_reg_curves.png")
def f6_paired_diffs():   return _completion_figure("F6_paired_test.png")
def f7_true_vs_random(): return _completion_figure("F7_test.png")
def f8_rho():            return _completion_figure("F8_test.png")


def _budget_rows(manifest):
    from collections import defaultdict
    import json
    from pathlib import Path
    from statistics import mean

    from analysis.capacity import summarize

    groups = defaultdict(list)
    for item in manifest["runs"]:
        path = Path(item["path"].replace("\\", "/"))
        record = json.loads(path.read_text(encoding="utf-8"))
        config = record["config"]
        groups[config["experiment"], config["width"]].append(record)

    rows = {}
    for key, records in groups.items():
        experiment, width = key
        config = records[0]["config"]
        successful = [r for r in records if r["status"] == "ok"]
        capped = [r for r in successful if r["stop_reason"] == "max_budget"]
        stats = summarize(records, "test", "excess_risk") if successful else {}
        n_runs = len(records)
        row = dict(experiment=experiment, optimizer=config["optimizer"], width=width or None,
                   model="Network" if width else ("Ridge" if experiment == "M2_ridge" else "Iterative linear"),
                   n=config["n"], lr=config["lr"], weight_decay=config["weight_decay"],
                   budget_madds=config["budget_madds"], n_runs=n_runs, n_scored=len(successful),
                   mean_excess_risk=stats.get("mean"), data_seed_sd=stats.get("data_sd"))
        for field in ("madds", "epochs"):
            actual = [r[field] for r in records]
            row.update({f"mean_{field}": mean(actual), f"min_{field}": min(actual), f"max_{field}": max(actual)})
        counts = dict(converged=sum(r["stop_reason"] == "converged" for r in successful),
                      capped=len(capped), failed=sum(r["status"] == "failed" for r in records),
                      diverged=sum(r["status"] == "diverged" for r in records),
                      closed_form=sum(r["stop_reason"] == "closed_form" for r in successful))
        for outcome, count in counts.items():
            row.update({f"{outcome}_count": count, f"{outcome}_share": count / n_runs})
        row["capped_seed_pairs"] = " ".join(
            f"{data}:{init}" for data, init in sorted((r["data_seed"], r["init_seed"]) for r in capped)
        )
        rows[key] = row
    return rows


def f9_budgets():
    """Regenerate the M2 excess-risk figure and compute/stop-outcome table."""
    import csv
    import json
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    manifest = json.loads(Path("analysis/m2_frozen_runs.json").read_text(encoding="utf-8"))
    rows = _budget_rows(manifest)
    groups = (("M2_sgd_low", "SGD · low budget", "low"),
              ("M2_sgd_high", "SGD · high budget", "high"),
              ("M2_gd_convergence", "Full-batch GD · convergence check", "high"))
    widths = sorted(w for g, w in rows if g == groups[0][0] and w)
    ridge = rows["M2_ridge", 0]
    output = Path(FIGURES_DIR)
    output.mkdir(parents=True, exist_ok=True)
    table = output / "F9_budgets.csv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ridge))
        writer.writeheader()
        for experiment, _, _ in groups:
            writer.writerows(rows[experiment, width] for width in [*widths, 0])
        writer.writerow(ridge)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.7), sharey=True)
    for ax, (experiment, title, budget) in zip(axes, groups):
        network = [rows[experiment, w] for w in widths]
        means = np.array([r["mean_excess_risk"] for r in network], dtype=float)
        spread = np.array([r["data_seed_sd"] for r in network], dtype=float)
        ax.fill_between(widths, means - spread, means + spread, color="#0072B2", alpha=.16)
        ax.plot(widths, means, "o-", color="#0072B2", lw=2, label="Network mean")
        for ref, color, style in ((ridge, "#454545", "--"), (rows[experiment, 0], "#D55E00", ":")):
            if ref["mean_excess_risk"] is not None:
                ax.axhline(ref["mean_excess_risk"], color=color, ls=style, lw=1.6, label=ref["model"])
        ax.set_xscale("log", base=4)
        labels = [str(w) for w in widths]
        if experiment == "M2_gd_convergence":
            labels = [f"{w}\n{r['capped_count']}/{r['n_runs']} cap" for w, r in zip(widths, network)]
        ax.set_xticks(widths, labels)
        ax.set_title(f"{title}\n{manifest['budget_madds'][budget] / 1e9:.3f} billion MAdds", fontsize=11)
        ax.grid(axis="y", color="#e1e5eb", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Test excess risk (MSE minus noise variance)")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("F9. Test excess risk at fixed compute and with convergence checks", fontsize=14, y=.98)
    fig.supxlabel("Hidden-layer width", fontsize=10, y=.095)
    fig.text(.5, .045, f"Synthetic regression, n={ridge['n']:,}. Tanh networks use no weight decay. "
             f"Linear references use λ={ridge['weight_decay']:g}.", ha="center", fontsize=9)
    fig.text(.5, .014, "Bands show ±1 sample SD across 3 data-seed means (2 initialization runs per seed). "
             "GD means include the capped runs.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .90))
    figure = output / "F9_budgets.png"
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    return figure, table


def f10_diagnosis():     return _completion_figure("F10_diagnoses.png")
def f11_threshold():
    import json
    from pathlib import Path
    from analysis.m5 import plot_f11, h1_summary
    rows = json.loads(Path("analysis/m5_thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    Path(FIGURES_DIR, "F11_h1.json").write_text(json.dumps(h1_summary(rows), indent=2) + "\n", encoding="utf-8")
    return plot_f11(rows, FIGURES_DIR)
def f12_ruler():
    raise ValueError("H2/F12 is dropped from the recorded reduced scope")

FIGURES = {
    "F1": f1_gradcheck, "F2": f2_width, "F3": f3_learning_curve,
    "F5": f5_reg_curves, "F6": f6_paired_diffs, "F7": f7_true_vs_random, "F8": f8_rho,
    "F9": f9_budgets, "F10": f10_diagnosis, "F11": f11_threshold,
}


def main(argv=None):
    names = (sys.argv[1:] if argv is None else argv) or list(FIGURES)
    excluded = {"F4": "width-by-size heatmap excluded by reduced scope", "F12": "H2/F12 dropped by recorded scope"}
    for name in names:
        if name in excluded:
            print(f"{name}: excluded ({excluded[name]})")
            continue
        if name not in FIGURES:
            raise ValueError(f"Unknown figure: {name}")
        FIGURES[name]()
        print(f"{name}: written")


if __name__ == "__main__":
    main()
