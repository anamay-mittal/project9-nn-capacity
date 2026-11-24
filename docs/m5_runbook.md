# M5 randomized targets and memorization thresholds

This runbook covers M5's E4.1, E4.2 and H1. H2 is officially dropped under
the reduced project scope. E4.3 is entirely M4-owned and is excluded from M5
manifests, experiments and conclusions.

## Locked scope and inputs

* E4.1 is the synthetic rho=1 width sweep at n=1,000. It reuses the
  Section 8 H1 runs at widths {1,4,16,32,64,256}; the reduced width sweep is
  therefore complete without duplicate training. E4.2 is the Fashion-MNIST
  rho sweep at width 256, n=1,000, rho in {0,0.5,1}. Each E4.2 condition uses
  data seeds 0,1,2 crossed with init seeds 0,1. This follows the project plan's
  clean-label accuracy-versus-rho analysis and reduced Fashion-MNIST scope.
* Section 8 uses the synthetic task (d=20, one output), n in {100,300,1000},
  rho=1 and widths {1,4,16,32,64,256}. The frozen M3 rates for these exact
  widths are used; no rate is borrowed from another width. Each width receives
  all six seed pairs. A width passes at 5/6 fitted runs.
* Part 4 uses the frozen M3 rate for each width and task, 1,000 epochs maximum,
  and the recorded M3 task MAdd ceiling (80,936,448,000 Fashion-MNIST MAdds).
  Section 8 uses the M2 high synthetic ceiling (4,414,208,000 MAdds). Per-run
  epoch caps are computed from n, width and the shared MAdd counter so the
  compute ceiling, rather than an arbitrary epoch count, is binding.
* The runner randomizes only training targets. Validation remains clean.
  Randomized regression fit is checked by the runner against the realized
  randomized target variance; classification fit means accuracy exactly 1.
  MSE is read from `final.train_mse`, never inferred from half-MSE loss.

The checked-in project plan was inspected. Its reduced scope assigns E4.1 to
the synthetic randomized-target sweep, E4.2 to Fashion-MNIST, and Section 8 to
the cheap synthetic task.

## Run Part 4

```bash
python -m experiments.m5_study prepare \
  --output experiments/generated/m5/e42/manifest.json
python -m experiments.m5_study run experiments/generated/m5/e42/manifest.json \
  --workers 1 --results results/m5
```

This creates 18 distinct E4.2 attempts. E4.1 is already represented by the 36
Section 8 n=1,000 attempts under `M5_H1_n1000`; the analysis reuses those
random-target runs by width. M5 uses `experiments/m5_timed_run.py` for E4.2 so
it can record fit time at rho=0 while reusing the existing loader, model,
metrics and optimizer loop. The shared M2 runner is unchanged. The M5 runner
retains results by exact config and refuses incompatible existing records.
The verified run produced 18 successful records (six per rho), all at the
1,000-epoch/MAdd cap. Failed and diverged attempts are preserved.

## Measure m*(n)

```bash
python -m experiments.m5_study prepare-h1 \
  --output experiments/generated/m5/h1_base.json
python -m experiments.bisect_width \
  --config experiments/generated/m5/h1_base.json \
  --sizes 100 300 1000 --widths 1 4 16 32 64 256 \
  --results results/m5 --output analysis/m5_thresholds.json
```

The grid is searched in binary-search order, then all remaining grid points
are run to detect non-monotone pass/fail behavior and establish the smallest
passing grid width. `threshold_bracket` contains the last failing and first
passing tested widths. It is a finite-grid interval, not a point estimate of a
continuous threshold. No pass in the grid is reported as unbracketed.

## H2 scope

H2 was officially dropped under the reduced scope and has no remaining M5
experiment or conclusion requirement. The old M3 handoff and validation-only F12 discussion are historical context;
their generated manifests/figures are not included as deliverables;
do not treat them as pending work or run the handoff as part of M5. E4.3 is
entirely M4-owned.

Regenerate the scoped validation-side M5 figures and H1 report summary with:

```bash
python -m analysis.m5 --thresholds analysis/m5_thresholds.json \
  --m5-results results/m5 --m3-results results/m3_complete
```

F7 and F8 are validation figures; F8 uses validation accuracy for Fashion-MNIST.
The retained exploratory F12 uses only M3 E2.1 validation MSE at n=1,000 and
is not a reduced-scope deliverable. Test evaluation remains governed by the
committed holdout-selection gate. Summaries average init seeds within each data
seed before computing across-data means and spreads.

Regenerate F7, F8, F11, and the retained exploratory F12 from saved results with:

```bash
python -m analysis.m5 --thresholds analysis/m5_thresholds.json \
  --m5-results results/m5 --m3-results results/m3_complete \
  --figures report/figures --report /tmp/m5_summary.json
```

## Final group integration

Original M5 F7/F8 are validation-side context. The final `analysis.figures`
command generates F7/F8 from the separately frozen matched completion study,
which supplies guarded held-out metrics without assuming historical checkpoints
exist. E4.3 is completed in that study. See `project_completion_runbook.md`.
The original H1 thresholds and F11 remain unchanged.
