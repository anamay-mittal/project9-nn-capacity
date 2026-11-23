# M3: capacity implementation and runbook

M3 owns the learning-rate pilot, Part 2 configs, F2/F3, D1/D5 evidence,
the dense synthetic sweep supplied to M5, and report section 5.
This implements the reduced scope in plan 11.1, not the full grid.
The additional [Fashion-MNIST size study](m3_fmnist_size.md), requested
November 23, extends E2.2 beyond that scope and has separate results and audit files.

## Current boundary

M3's planning, selection, plotting and diagnosis-summary code is implemented.
The shared data loaders, baselines, runner, checkpoints, compute counter and
guarded test evaluation are now implemented too, under the user's authorization
to complete the missing infrastructure. Unit-test fixtures remain separate from
the real experimental results under `results/m3_complete`.

Files:

* `experiments/configs/m3_capacity.yaml`: widths, sizes, seeds, and optimizer.
* `experiments/capacity.py`: configs, validation-only selection and runner dispatch.
* `analysis/capacity.py`: F2/F3, seed-aware CSV summaries and paired diagnosis results.
* `report/05_capacity.md`: measured findings and limitations from the frozen study.
* `tests/test_capacity.py`: selection, coverage, controls, metrics and plotting checks.
* `tests/test_infrastructure.py`: data isolation, real-run checkpoints and budgets.
* `experiments/complete_capacity.py`: exact experimental stage driver.
* `analysis/complete_capacity.py`: report, summaries and figures from evaluated runs.
* `docs/m3_viva.md`: methods, derivations and answers for the viva.
* `report/build_m3_slides.mjs`: editable slides from the measured summary JSON.

## Exact execution workflow

Run with one BLAS thread per worker. In PowerShell:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m experiments.complete_capacity prepare
python -m experiments.complete_capacity pilot
python -m experiments.sweep experiments/generated/m3_complete/pilot/manifest.json --workers 6 --results results/m3_complete
python -m experiments.sweep experiments/generated/m3_complete/baseline_pilot/manifest.json --workers 6 --results results/m3_complete
python -m experiments.complete_capacity select
python -m experiments.complete_capacity final
python -m experiments.sweep experiments/generated/m3_complete/final/manifest.json --workers 6 --results results/m3_complete
python -m experiments.complete_capacity freeze
```

Before test evaluation, commit `analysis/selection_log.md`, both M3 selection
JSONs and `analysis/m3_frozen_runs.json`. The evaluator refuses untracked or
modified selections and checks checkpoint hashes and immutable training digests
before opening either holdout. Then:

```powershell
python test_eval.py --manifest analysis/m3_frozen_runs.json
python -m analysis.complete_capacity
```

This execution uses a 50-epoch pilot, a 1000-epoch main cap, task-specific
training-MAdd ceilings, and the optional D1 n=20000 control. There are 360 network
pilot attempts, 192 baseline pilot attempts, and 240 final attempts, including
baselines and diagnostics. Trained checkpoint/cache directories are ignored
by Git; raw results, the fixed teacher and audit selections are retained.
Interrupted sweeps resume the same full configs. They refuse stale results
if the normalized training-source fingerprint changed; use a separately named
results root for a new implementation rather than overwriting old evidence.

The generic commands below illustrate custom budgets and scopes, separately
from the exact execution driver above.

## Completed deliverables

* `report/05_capacity.md`: measured findings, paired intervals, controls and limitations.
* `report/figures/F2_test.png` and `F3_test.png`, with per-point CSVs.
* `report/figures/M3_diagnostic_training.png`: training/gradient traces for M1's F10.
* `report/figures/M3_diagnoses_test.json`: paired diagnostic evidence and D5 accuracy.
* `report/m3_summary.json`: full-precision numerical source for the deck.
* `report/m3_budget_context.json`: verified M2 context, with paired high-minus-low effects.
* `report/05b_fmnist_size.md`, `report/m3_fmnist_size_summary.json` and
  `report/figures/M3_FMNIST_size_test.png`: the separately frozen fourth comparison.
* `report/slides/m3_capacity.pptx`: twelve editable slides with speaker notes (nine main slides, plus three backup evidence slides).
* `analysis/m3_test_audit.json`: the selection-freeze commit and test-data hashes.

The core M3 experiments are complete at the frozen budgets. None of the 72
main network runs met the strict convergence rule, so pure-capacity conclusions
remain limited. H2 is still conditional on M5's measured threshold brackets.

The live presentation runtime failed, so the local Artifact Tool fallback
generates the PowerPoint. `report/build_m3_slides.mjs` takes the bundled paths
via `M3_NODE_MODULES`, `M3_RUNTIME_PYTHON`, and `M3_PRESENTATION_SKILL` and writes
private validation files under `tmp/m3_deck`. Native chart workbooks use ten
significant figures to stay within Excel precision; the source JSON retains
the original float64 values. The deck's charts and diagnosis table are editable.

## Integration with M2's November 22 update

M2's merged study supplies F9, two fixed SGD ceilings, and a separately tuned
full-batch GD comparison. `analysis/m3_budget_context.py` checks all 114 frozen
training digests and the complete six-seed design before deriving the report
context. The GD total of 14 converged runs comprises 8/30 networks and 6/6
linear fits. M3's original 0/72 convergence result is unchanged.

M2's counter correction charges one full-training gradient per GD epoch because
the update reuses the previous gradient. SGD still charges two equivalents.
All 678 historical iterative M3 attempts use SGD and retain the same recorded
costs under the corrected helper. No original M3 runs were retrained or retuned.

Both M3 selection commands now refuse reselection once final holdout metrics
exist. To reproduce final outputs, run `python -m analysis.complete_capacity`;
it reads saved results and leaves selections and raw records unchanged. A new
training study needs an isolated results/selection namespace or checkout.
Do not bypass the existing source-fingerprint guard to reuse old attempts as new runs.

The baseline-log update now has an explicit end marker. It also recognizes old
unbounded M3 sections and preserves M2/M4 sections appended afterward. The
historical selection log and both studies' freeze manifests remain unchanged.

The redesigned deck imports the existing presentation (or `M3_SOURCE_PPTX`)
for source inspection and preserves its canvas/theme. It then rebuilds the
requested story from frozen JSON: the four comparisons, separate D1/D5
hypotheses and controls, and conclusions. M2 context, paired intervals and
complete baseline values are backup slides. The synthetic width chart focuses
on train/test MSE with ridge/noise references; the backup table preserves every
random-feature width value without compressing the main chart's useful scale.

Charts and tables remain native/editable. The redesigned chart series use new
workbook snapshots of the complete measured JSON, rather than attaching old
workbooks to changed series. The finalizer checks charts, tables, geometry and
fonts. Use fresh `M3_BUILD_DIR` and `M3_FINAL_PPTX` paths for revisions. The old
`restore_m3_chart_sources.py` helper remains for the historical append-only workflow.

## Scope and counts

* Widths: 1, 4, 16, 64, 256; n=1000; synthetic and Fashion-MNIST.
* Synthetic size curve: n=100, 1000, 10000 at m=64.
* Three data seeds (0,1,2), two initialization seeds (0,1) per cell.
* One learning rate per task/width, shared across n.
* Tanh, momentum SGD (0.9), batch size 64, true targets, no regularization.
* 72 main network runs: 60 width-sweep runs plus 12 new size-sweep runs.
  F3 reuses the six synthetic n=1000/m=64 runs from E2.1.
* Pilot: 360 runs including synthetic m=32 for D1 and Fashion-MNIST m=2 for D5.
  All five candidate rates get all six seed attempts at the same epoch budget.
* D1/D5: 42 runs, plus six if the optional D1 more-data control is requested.
* F4 heatmap and ReLU comparison are excluded. H2 is optional and waits on M5.

The pilot and maximum budgets are intentionally required CLI inputs: the group
must size them with M2's cost pilot. The commands below use illustrative
numbers, not locked scientific choices. D1/D5 use epoch caps; main/dense configs
also accept M2's multiply-add ceiling. M2 must enforce that ceiling even when
`stopping: convergence`, and flag runs capped by either resource limit.

## Commands

Use the project's Python environment. On this checkout the test environment is
`.venv`; replace `python` below with `.\.venv\Scripts\python.exe` if it is not
activated. Run commands from the repository root.

### 1. Generate and run the pilot

```powershell
python -m experiments.capacity plan pilot --max-epochs 100 --output experiments/generated/m3/pilot
python -m experiments.capacity run experiments/generated/m3/pilot/manifest.json
```

Planning only writes YAML configs and a JSON manifest. The run command dispatches
to the shared runner. It uses the shared fixed teacher, data splits, optimizer
and guarded evaluator.
Pass a modified `--spec` if the group changes the seed or width grid; retain it
with the project. Config identities include experiment, LR, budget and both
seeds, so different pilot rates cannot collide in generated YAML filenames.
M2's result IDs must have the same uniqueness property.

### 2. Freeze the selected rates

```powershell
python -m experiments.capacity select --manifest experiments/generated/m3/pilot/manifest.json --results results
```

This writes `analysis/m3_learning_rates.json` and a bounded M3 section of
`analysis/selection_log.md`; other members' log text is preserved. Commit both
files before M2 opens the test set. No log commit is made automatically.

Selection requires one result for every config in the pilot manifest. Duplicate
or missing results are errors. A rate is eligible only if every seed finished
the full pilot budget with finite validation loss and status `ok`; divergent,
failed or short runs disqualify it. If every rate fails for a width, investigate
training rather than selecting from the survivors. Initialization seeds are
averaged within each data seed, then data-seed means are averaged. Ties choose
the smaller LR. Test values are never used. The selection JSON retains trial
scores, pilot configs, source-file hashes and source code commits for audit.

### 3. Generate the main runs and diagnostics

```powershell
python -m experiments.capacity plan main --selection analysis/m3_learning_rates.json --max-epochs 1000 --output experiments/generated/m3/main
python -m experiments.capacity run experiments/generated/m3/main/manifest.json
python -m experiments.capacity plan diagnostics --selection analysis/m3_learning_rates.json --max-epochs 1000 --extra-n 20000 --output experiments/generated/m3/diagnostics
python -m experiments.capacity run experiments/generated/m3/diagnostics/manifest.json
```

Add `--budget-madds <M2-approved-ceiling>` to the **main** command when that
ceiling is fixed. `max_epochs` is still a safety limit, not proof of convergence.

Diagnostic variants are:

| Case | Variants |
|---|---|
| D1 | Synthetic n=10000, m=4 base; m=16 and 32 interventions; m=4 with 10x epoch budget; optional m=4 with larger n |
| D5 | Fashion-MNIST n=1000, m=2 base; m=16 intervention; m=2 with 10x epoch budget |

Diagnostic runs use fixed epoch budgets (`stopping: budget`) to isolate the
width/step intervention. All variants share the **narrow model's** pilot LR
and the same seed pairs; the main sweeps retain per-width rates. This avoids
changing both LR and width in a diagnostic comparison. A more-steps control
really gets a longer duration instead of stopping at the same earlier point.
These budget runs must not be described as converged merely because they finish.
Inspect full-training loss/gradient traces against the plan's criterion before
claiming a representation limitation. Summaries deliberately do not assign a cause.
For the more-data control, M2 should use nested training samples for the same
data seed and preserve the validation set; the config alone cannot ensure that.

### 4. Preview and finalize figures

```powershell
python -m analysis.capacity F2 --split val --allow-partial
python -m analysis.capacity F3 --split val --allow-partial
python -m analysis.capacity diagnoses --split val
```

Validation/partial figures are prominently labeled PRELIMINARY. Final test figures
refuse missing test metrics, incomplete planned grids, missing baselines,
duplicate seed pairs and mixed network budgets/protocols. After M2 freezes
selections, commits the log and evaluates the test sets:

```powershell
python -m analysis.figures F2 F3
python -m analysis.capacity diagnoses --split test
```

Outputs are `report/figures/F2_test.png`, `F3_test.png`, their CSVs, and
`M3_diagnoses_test.json`. The CSVs include mean, between-data SD, within-data
initialization SD, per-point counts, failures, convergence and budget counts.
F2 shows synthetic MSE, Fashion-MNIST error (1-accuracy) and cross-entropy.
F3 uses log-log axes for synthetic test MSE against n. The known noise variance
is drawn on the MSE scale; half-MSE training objectives are never relabeled MSE.
Bands show +/-1 sample SD across data-seed means, **not** 95% confidence intervals.
Failed attempts are counted, not hidden; means use successful runs, so explain
survivor bias if any fail. Baselines must use matching samples/preprocessing.

Diagnosis JSON contains paired loss differences relative to the narrow base,
95% t intervals over data-seed means (3 or 5 seeds, plus intermediate counts),
the configs, and counts. Failed or unpaired variants are refused. The negative
control must also be examined; a confidence interval alone cannot identify a cause.
M1 consumes this evidence for F10. M4 still owns report-wide statistical methods.

### 5. Supply the H2 dense sweep if retained

Wait for M5's m*(n) brackets. Add the four chosen near-threshold widths to a
copy of the spec, run their LR pilot, and select rates before using test data.
The command refuses widths without a frozen rate. For example, if these widths
have actually been piloted:

```powershell
python -m experiments.capacity plan dense --selection analysis/m3_learning_rates.json --max-epochs 1000 --widths 4 16 32 64 --sizes 100 300 1000 --output experiments/generated/m3/dense
python -m experiments.capacity run experiments/generated/m3/dense/manifest.json
```

The numbers above illustrate syntax; use widths around the **measured** threshold.
M5 owns the m/m*(n) figure and the scientific interpretation of H2.

## Handoff contract for M2

1. `experiments.run.run(config)` must use the existing shared network/optimizer,
   persist one result per unique full config, retain failed/diverged runs and
   save model checkpoints for the later test script. Resuming is M2's runner concern.
2. Keep the draft `docs/results_format.md` fields, including config, status,
   epochs, stop_reason, both seeds, final metrics and training curves. Main
   convergence uses both loss improvement and full-training gradient norm.
3. Synthetic results need top-level `noise_variance` from the fixed teacher.
   Final `train_metric`/`val_metric` mean MSE, not half-MSE. Fashion-MNIST metrics
   are accuracy fractions in [0,1]. For regularized baselines, supply explicit
   `train_cross_entropy`/`val_cross_entropy`, excluding the penalty.
4. Test evaluation adds `test: {mse: ...}` for synthetic and
   `test: {accuracy: ..., cross_entropy: ...}` for Fashion-MNIST. No test result
   is required to select learning rates. An absent test field is an error for
   final figures, never a reason to substitute validation.
5. Tag baseline configs with `baseline: linear` (or ridge/logistic),
   `baseline: constant`, or `random_features: true`; keep `experiment: E2.1`
   or `E2.2` for the corresponding Part 2 cells. Linear penalties may be
   nonzero and are selected on validation. Include both seed fields.
6. Linear/constant width references need only one run per seed pair at n=1000,
   not duplicates at every width. For F3, provide one per seed pair at each n.
   Random features need every width at n=1000 and m=64 at every synthetic n.
7. Final figures use the reduced default grid, three data seeds and two init
   seeds. A changed grid requires adapting figure coverage checks deliberately;
   `--allow-partial` is for previews, not a final-scope override.

## Validation

```powershell
python -m pytest -q -rs
```

M3 tests use artificial result fixtures to exercise validation-only selection,
missing/duplicate runs, failed rates, seed-level aggregation, MSE scaling,
paired controls, final-figure completeness and renderer output. They do not
replace the real measured runs or establish any research hypothesis.

## Presentation checklist

* Show controlled variables and the six-run design before interpreting curves.
* Explain width vs sample size; p=22m+1 for the synthetic network.
* Explain linear vs random-features vs learned-features comparisons.
* Separate optimization failure, representation limitations and overfitting.
* Show the test MSE/noise-floor distinction and define the error bands.
* D1: m=16 can express the teacher; this does not prove m<16 always fails.
* D5: m=2 does not mathematically restrict the output to two classes.
* Present observed trends rather than promising a crossover or double descent.
* State failed/capped runs and the uncertainty from only three data samples.

## Workload comparison (judgment, not an assigned grade)

From hardest to easiest overall: M2 > M1 > M5 > M4 > M3.
M2 owns the broadest integration surface and the critical path. M1 has the
heaviest mathematical correctness burden. M5 has noisy search, memorization
experiments and uncertain extension results. M4 combines training interventions
with report-wide statistics. M3 uses existing machinery for controlled sweeps,
but still needs careful scientific interpretation. For pure mathematics,
M1 is the hardest; for runtime, M5 and the sweeps can dominate.
