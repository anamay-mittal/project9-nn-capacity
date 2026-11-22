# M2 implementation plan

Work on `M2-anshul`. The experiment asks how network width affects test error when every model gets the same compute budget, and whether those rankings change when we check for convergence. See [the project plan](project_plan.pdf), §§7, 10 and 11.

Run commands from the repository root in PowerShell. **Anshul runs the scripts and tests.** Commands labeled planned become available as we implement each step.

## 1. Fix and verify the compute counter

- [ ] Update `nn/optim.py` to count the matrix products used by the training updates and full-training gradient checks. Include the initial gradient calculation. Minibatch SGD uses two full-dataset equivalents per complete epoch. Full-batch GD uses one because it reuses the previous gradient for the update.
- [ ] Extend the existing budget test. For 10 examples at 18 multiply-adds per example and a cap of 1,000, SGD should finish 2 epochs at 900 multiply-adds and full-batch GD should finish 4 epochs at 900. Also verify that a budget exactly equal to the next epoch's cost plus the cost already spent permits that epoch.

```powershell
python -m pytest -q tests/test_infrastructure.py -k budget
python -m pytest -q
```

## 2. Run the timing pilot and choose two budgets

- [x] Add a validation-only `pilot` command to `experiments/budgets.py`. It records 50- and 200-epoch timings and measured multiply-adds for widths `1, 4, 16, 64, 256` and for the iterative linear model under both SGD and full-batch GD. The GD timings use the saved M3 rates provisionally. GD learning-rate selection belongs to Step 3.
- [ ] Run the pilot and review the projected epochs and serial runtime for the sweep. If the default candidates are too expensive, use `estimate` with `--low-epochs` and `--high-epochs` to try smaller reference workloads without rerunning the pilot. Use `--record` with the chosen settings to update `docs/design_decisions.md`.

Run the pilot first. Record the default ceilings after reviewing its output.

```powershell
python -m experiments.budgets pilot
python -m experiments.budgets estimate --record
```

## 3. Generate the sweep configs

- [x] Build two fixed-budget SGD groups and one convergence-check group using full-batch GD with the larger ceiling. Use the same training split, network widths, and 3 data seeds × 2 initialization seeds in each group.
- [x] Reuse M3's validation-selected SGD rates. For GD, compare the five rates in the project config for 200 epochs, or fewer if the high ceiling requires it. Select the lowest final validation loss, averaging initialization seeds within each data seed first. Save the trials and choices to `analysis/m2_gd_learning_rates.json`.
- [x] Include iterative linear runs at both SGD ceilings and the high GD ceiling, plus the closed-form ridge reference. Derive each epoch limit from the model's cost and budget after the initial gradient.
- [ ] Run the planner. Expect six smoke configs and 114 full configs. The smoke configs use one seed pair and at most two iterative epochs per config.

Run from the repository root. The planner runs GD tuning before writing `experiments/generated/m2/smoke.json` and `experiments/generated/m2/full.json`.

```powershell
python -m experiments.budgets plan
```

## 4. Smoke-test and run the full sweep

- [x] Run the smoke manifest first. All six runs passed checks for compute, stop reason, empty test results, and checkpoint integrity.
- [x] Run the full manifest in a fresh M2 results directory. Verified all 114 results and all six seed pairs per configuration. Both SGD groups completed 36 runs each at their budget limits. Of 36 full-batch GD runs, 14 converged and 22 reached the cap. All six closed-form ridge fits completed. There were no failed or diverged attempts.

Commands to run after the planner:

```powershell
python -m experiments.sweep experiments/generated/m2/smoke.json --results results/m2_smoke
python -m experiments.sweep experiments/generated/m2/full.json --results results/m2_budgets
```

## 5. Freeze selections and evaluate the holdout

- [ ] Add a `freeze` command that records the final choices in `analysis/selection_log.md` and writes a manifest with training-result digests.
- [ ] Add an audit path option to `test_eval.py` for the M2 evaluation. Review and commit the frozen manifest, selection log, and any selection files listed in the manifest before running the evaluator.
- [ ] Confirm successful frozen runs have test excess risk and the M2 audit records the freeze commit and number evaluated.

Planned commands, with the selection commit between them:

```powershell
python -m experiments.budgets freeze
python test_eval.py --manifest analysis/m2_frozen_runs.json --audit analysis/m2_test_audit.json
```

## 6. Generate Figure F9 and write the report section

- [ ] Implement F9 in `analysis/figures.py`. Plot test excess risk versus width for both fixed budgets and the convergence-check group, with the linear references. Average initialization runs within each data seed before calculating uncertainty across data seeds.
- [ ] Add a companion table with actual compute, epochs, and the counts and shares of runs that converged, hit the cap, or failed. Identify capped runs in the convergence comparison. Explain any width-ranking changes and the role of the optimizer difference.
- [ ] Verify the figure and table regenerate from saved result files, then add the findings to the report.

```powershell
python -m analysis.figures F9
```
