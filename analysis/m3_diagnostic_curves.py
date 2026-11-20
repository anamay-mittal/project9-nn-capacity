"""Training-only optimization evidence for the M3 contribution to F10."""
from pathlib import Path
import numpy as np
from experiments.capacity import read_results


def plot(results_dir="results/m3_complete", output="report/figures/M3_diagnostic_training.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    records = [r for r in read_results(results_dir) if r["config"]["experiment"].startswith(("D1_", "D5_"))]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = ["#245faf", "#3c8654", "#d18b35", "#a253a8", "#666666"]
    for row, case in enumerate(("D1", "D5")):
        names = sorted({r["config"]["experiment"] for r in records if r["config"]["experiment"].startswith(case)})
        for color, name in zip(colors, names):
            runs = [r for r in records if r["config"]["experiment"] == name and r["status"] == "ok"]
            if not runs:
                continue
            for column, key in enumerate(("train_loss", "grad_norm")):
                arrays = []
                for d in sorted({r["data_seed"] for r in runs}):
                    curves = [np.asarray(r["curves"][key], dtype=float) for r in runs if r["data_seed"] == d]
                    if key == "grad_norm":
                        curves = [v / v[0] for v in curves]
                    elif case == "D1":
                        curves = [2 * v for v in curves]
                    arrays.append(np.mean(curves, axis=0))
                values = np.stack(arrays)
                mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
                epochs = np.arange(1, len(mean))
                ax = axes[row, column]
                ax.plot(epochs, mean[1:], color=color, label=name[len(case) + 1:].replace("_", " "), lw=1.4)
                lower = mean[1:] - sd[1:]
                ax.fill_between(epochs, np.where(lower > 0, lower, np.nan), mean[1:] + sd[1:], color=color, alpha=.09)
        for column in (0, 1):
            ax = axes[row, column]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("epoch")
            ax.grid(alpha=.18)
            ax.legend(fontsize=8)
            ax.set_title(case + (": training fit" if column == 0 else ": gradient norm / initial norm"))
        axes[row, 0].set_ylabel("training MSE" if case == "D1" else "training cross-entropy")
        axes[row, 1].set_ylabel("relative gradient norm")
        axes[row, 1].axhline(1e-3, color="black", ls=":", label="gradient criterion")
    synth = next(r for r in records if r["config"]["task"] == "synthetic")
    axes[0, 0].axhline(synth["noise_variance"], color="black", ls=":")
    fig.suptitle("M3 diagnostic optimization traces — fixed epoch budgets", fontsize=15)
    fig.text(.02, .015, "Means after averaging init seeds within each data seed; bands = ±1 data-seed SD. Dotted lines: known MSE noise floor (top left),\n"
             "gradient threshold 0.001 (right). SD bands crossing zero are omitted on log axes. Passing the gradient condition alone does not establish convergence.", fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .95))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(plot())
