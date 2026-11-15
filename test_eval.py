"""The ONLY script allowed to read the test sets. Owner: M2 (test-set custodian).

Run once, after analysis/selection_log.md is committed (Day 2, hour-3 gate).
It loads the frozen selections and trained models, computes the test metrics
(excess risk for the synthetic task; accuracy and cross-entropy for
Fashion-MNIST) and adds them to the results.

It must refuse to run if the selection log has uncommitted changes.
"""
import subprocess
import sys

SELECTION_LOG = "analysis/selection_log.md"


def selection_log_is_committed():
    out = subprocess.run(["git", "status", "--porcelain", "--", SELECTION_LOG],
                         capture_output=True, text=True, check=True).stdout
    return out.strip() == ""


def main():
    if not selection_log_is_committed():
        sys.exit(f"Refusing to open the test sets: commit {SELECTION_LOG} first.")
    raise NotImplementedError("M2: test evaluation")


if __name__ == "__main__":
    main()
