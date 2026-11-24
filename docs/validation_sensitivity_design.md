# Validation-size sensitivity

This implements the original plan's one-configuration check with validation
size 0.2n. Before these runs, fix synthetic n=1000, width 64, the original
validation-selected rate, no regularization, no early stopping and all six
seed pairs. Change validation size from the main matched study's 1000 to 200.
All other numerical training settings remain unchanged. Use a new results
namespace and a separate freeze/audit. The held-out reference is the matching
MEM_synthetic rho=0,width=64 group in the completion study.

This fixed-hyperparameter check does not test whether learning-rate or penalty
selection is robust to validation size. For an unregularized run, validation
never changes updates or stopping; identical predictions are therefore an
expected implementation-isolation check, not a general theorem about selection.
Training and validation use independent seed streams. No settings are chosen
using these held-out results.

Commands: `python -m scripts.validation_sensitivity prepare`, then the generic
sweep command with `--results results/validation_sensitivity`, then
`python -m scripts.validation_sensitivity freeze`. Commit before running
`test_eval.py --manifest analysis/validation_sensitivity_frozen_runs.json
--audit analysis/validation_sensitivity_test_audit.json`.
