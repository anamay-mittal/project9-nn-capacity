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
