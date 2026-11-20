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

| Task | Cell (m, n) | Arm | Selected lambda | Mean val loss | Date | Commit |
|---|---|---|---|---|---|---|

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
