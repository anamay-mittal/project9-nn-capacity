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
    raise NotImplementedError("M2: load_results")


def f1_gradcheck():      raise NotImplementedError("M1: F1 gradient-check error vs step, planted bugs")
def f2_width():          raise NotImplementedError("M3: F2 train/test error vs width")
def f3_learning_curve(): raise NotImplementedError("M3: F3 test error vs n")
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
