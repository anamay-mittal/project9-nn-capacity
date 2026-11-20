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
    return plot_capacity("F2", RESULTS_DIR, FIGURES_DIR)


def f3_learning_curve():
    from analysis.capacity import plot_capacity
    return plot_capacity("F3", RESULTS_DIR, FIGURES_DIR)
def f4_heatmap():        raise NotImplementedError("M3: F4 width x n heatmap (full plan only)")
def f5_reg_curves():     raise NotImplementedError("M4: F5 train/val curves per arm")
def f6_paired_diffs():   raise NotImplementedError("M4: F6 paired test differences")
def f7_true_vs_random(): raise NotImplementedError("M5: F7 true vs random targets")
def f8_rho():            raise NotImplementedError("M5: F8 fit time and accuracy vs rho")
def f9_budgets():        raise NotImplementedError("M2: F9 test error vs width per budget")
def f10_diagnosis():     raise NotImplementedError("M1: F10 diagnosis panel")
def f11_threshold():     raise NotImplementedError("M5: F11 m*(n) vs n")
def f12_ruler():         raise NotImplementedError("M5: F12 test error vs m / m*(n)")

FIGURES = {
    "F1": f1_gradcheck, "F2": f2_width, "F3": f3_learning_curve, "F4": f4_heatmap,
    "F5": f5_reg_curves, "F6": f6_paired_diffs, "F7": f7_true_vs_random, "F8": f8_rho,
    "F9": f9_budgets, "F10": f10_diagnosis, "F11": f11_threshold, "F12": f12_ruler,
}


def main(argv=None):
    names = (sys.argv[1:] if argv is None else argv) or list(FIGURES)
    for name in names:
        try:
            FIGURES[name]()
            print(f"{name}: written")
        except NotImplementedError as e:
            print(f"{name}: not implemented ({e})")


if __name__ == "__main__":
    main()
