# Selection log

Owner: M4. Every tuning choice made on the validation set is recorded here and
committed **before** M2 runs `test_eval.py`. The commit timestamp of this file is
the evidence that the test set was not consulted (plan section 5.3).

Protocol: for each data seed, average validation loss over the init seeds; pick
the value with the lowest average. Patience is fixed at 20 before any runs.

## Learning rate per width (pilot, M3)

| Task | Width | Selected lr | Date | Commit |
|---|---|---|---|---|

## Weight decay (Part 3, M4)

Documentation clarification imported from M4 on 2026-11-26, after evaluation.
The choices below were already frozen in `analysis/project_completion_selection.json`
at commit `593f0dd`, before the evaluator freeze `d68bd11`. These added tables
explain the existing choices; they do not constitute new tuning or an earlier
preregistration. The original frozen completion section below is preserved.

Penalty is 0.5 * lambda * (||W1||^2 + ||W2||^2), biases unpenalized. Candidates
{0.0001, 0.001, 0.01, 0.1}; validation loss is averaged over the two inits within
each data seed, then over the three data seeds; the lowest mean wins. Values are
copied from `analysis/project_completion_selection.json` (created 2026-11-24T17:03:40Z,
validation only). The Commit column points to the commit of that JSON file because the
hash of this log's own commit cannot be written inside the log:
find it with `git log --follow analysis/project_completion_selection.json`.

| Task | Cell (m, n) | Arm | Selected lambda | Mean val loss | Date | Commit |
|---|---|---|---|---|---|---|
| synthetic | synthetic_overfit (256, 100) | B | 0.01 | 0.05543349 | 2026-11-24 | see JSON's git log |
| synthetic | synthetic_balanced (64, 1000) | B | 0.01 | 0.03819535 | 2026-11-24 | see JSON's git log |
| fmnist | fmnist_overfit (256, 300) | B | 0.1 | 0.80784653 | 2026-11-24 | see JSON's git log |
| fmnist | fmnist_balanced (64, 1000) | B | 0.01 | 0.57191129 | 2026-11-24 | see JSON's git log |

All candidates (mean validation loss), so the choice can be audited:

| Cell | 0.0001 | 0.001 | 0.01 | 0.1 |
|---|---|---|---|---|
| synthetic_overfit | 0.05763 | 0.05619 | **0.05543** | 0.06180 |
| synthetic_balanced | 0.07949 | 0.05047 | **0.03820** | 0.04657 |
| fmnist_overfit | 1.10433 | 1.05246 | 0.93100 | **0.80785** |
| fmnist_balanced | 0.83778 | 0.73334 | **0.57191** | 0.68876 |

Note: fmnist_overfit selected the largest candidate (0.1), so its true optimum may lie
above the searched grid. Arm C uses patience 20 with best-checkpoint restore and has no
tuned value.

## Baseline penalties (M2)

| Task | n | Baseline | Selected penalty | Date | Commit |
|---|---|---|---|---|---|

## Test script runs

| Date | Commit of this log | Run by |
|---|---|---|

<!-- M3 pilot selections begin -->
## Frozen M3 learning-rate pilot

Selected at 2026-11-20T12:08:50.076509+00:00; validation only. Commit this log and the selection JSON before test evaluation.

| Task | Width | LR | Mean validation loss |
|---|---|---|---|
| fmnist | 1 | 0.3 | 1.7661303 |
| fmnist | 2 | 0.3 | 1.4261296 |
| fmnist | 4 | 0.03 | 0.93185833 |
| fmnist | 16 | 0.01 | 0.6607561 |
| fmnist | 64 | 0.003 | 0.60600995 |
| fmnist | 256 | 0.003 | 0.58191066 |
| synthetic | 1 | 0.01 | 0.045015194 |
| synthetic | 4 | 0.03 | 0.043838569 |
| synthetic | 16 | 0.03 | 0.042948064 |
| synthetic | 32 | 0.03 | 0.040701211 |
| synthetic | 64 | 0.01 | 0.042006082 |
| synthetic | 256 | 0.01 | 0.040290267 |
<!-- M3 pilot selections end -->


<!-- M3 baseline choices -->
## Frozen M3 baseline penalties

| Task | n | Penalty | LR | Mean validation loss |
|---|---|---|---|---|
| fmnist | 1000 | 0.1 | 0.003 | 0.62491377 |
| synthetic | 100 | 0.01 | 0.03 | 0.05309798 |
| synthetic | 1000 | 0.01 | 0.03 | 0.04156339 |
| synthetic | 10000 | 0.01 | 0.03 | 0.04094549 |

Frozen 240 final runs. Pilot budget: 50 epochs; main cap: 1000 epochs.
Commit this log, both selection files and the frozen-run manifest before test evaluation.

<!-- M2 frozen selections begin -->
## Frozen M2 budget sweep

Frozen at 2026-11-22T16:34:15.091152+00:00 using training and validation only.

Synthetic regression with n = 1,000 and 6 seed pairs per configuration.
SGD uses two fixed ceilings of 1,111,808,000 and 4,414,208,000 MAdds. Full-batch GD checks convergence
under the 4,414,208,000-MAdd ceiling. The linear variants share the M3 penalty 0.01.

| Model | SGD rate (M3) | GD rate | Mean GD validation loss |
|---|---:|---:|---:|
| Width 1 | 0.01 | 0.3 | 0.045721913 |
| Width 4 | 0.03 | 0.3 | 0.049602999 |
| Width 16 | 0.03 | 0.3 | 0.045824139 |
| Width 64 | 0.01 | 0.3 | 0.04278863 |
| Width 256 | 0.01 | 0.3 | 0.040363586 |
| Iterative linear | 0.03 | 0.03 | 0.041545254 |

Frozen 114 attempts, including closed-form ridge.
<!-- M2 frozen selections end -->

<!-- Project completion selections begin -->
## Frozen project-completion choices

| Cell | Selected weight decay | Mean validation loss |
|---|---|---|
| synthetic_overfit | 0.01 | 0.05543349 |
| synthetic_balanced | 0.01 | 0.03819535 |
| fmnist_overfit | 0.1 | 0.80784653 |
| fmnist_balanced | 0.01 | 0.57191129 |

D2 low-budget rate: 0.003, chosen only on the full six-run validation pilot.
Patience 20; restore best validation weights. Original M3 network rates are otherwise reused.
Completion and fixed-validation-size checks are exploratory additions using the already-used holdout.
<!-- Project completion selections end -->
