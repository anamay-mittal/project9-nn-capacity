# 5. Width and training size against baselines

**Status: experiment/report scaffold. No M3 scientific results are available yet.**

## Questions and design

We test how changing hidden width and training sample size separately affects
fit and generalization. The reduced design uses tanh networks, widths
{1,4,16,64,256} at n=1000 for both tasks, and synthetic n in {100,1000,10000}
at m=64. Every cell has three independently sampled data seeds and two
initializations per data seed. The n=1000,m=64 synthetic cell is reused.

The synthetic target is a fixed 16-unit tanh teacher plus independent Gaussian
noise. A width-16 student can represent that teacher, but optimization need not
recover it, and a narrower student's empirical performance is not predetermined.
Parameter count is p=m(d+1)+k(m+1), or 22m+1 for synthetic regression.

Part 2 networks use true targets, no weight decay and no early stopping. Learning
rates are selected per task/width from the prescribed five values using a
fixed-budget validation-only pilot, then shared across training sizes. Selection
requires complete seed coverage and records failures and provenance. Insert the
actual pilot budget, selection commit and final compute limits after freezing.

Linear and random-features baselines use the same training samples,
preprocessing and validation splits. The linear comparison measures the
benefit of nonlinear modeling; the random-features comparison measures the
benefit of learning hidden features. Baseline penalties are selected by M2
without test-set access.

## Width sweep: F2

Insert `figures/F2_test.png` after M2's frozen test evaluation. It reports train
and test MSE for synthetic data and classification error/cross-entropy for
Fashion-MNIST, with baseline references. The MSE noise floor is sigma^2;
equivalently excess risk is test MSE minus sigma^2. Training objectives are
half-MSE and must not be confused with MSE.

Fill from `figures/F2_test.csv`:

* How train fit changes with width; whether all cells converged.
* Whether and where held-out performance improves or worsens.
* Whether network/baseline differences exceed data/initialization variability.
* Failed or capped cells that prevent a capacity-only interpretation.

Do not infer that increasing width must yield a U-shaped test curve. A missing
anticipated effect is a result, not a reason to alter the experiment using test data.

## Training-size sweep: F3

Insert `figures/F3_test.png` and summarize `figures/F3_test.csv`. Report how
synthetic test MSE changes with n at fixed width, baseline performance and
whether any crossover is supported by the observed grid. Do not extrapolate a
crossover or claim a 1/n rate from a small noisy set of points.

## Variability and stopping

Initialization runs are averaged within each data seed before reporting the
mean and between-data sample SD. Figure bands are +/-1 SD, not 95% confidence
intervals. Within-data initialization SD and per-point counts are in the CSVs.
Any hypothesis comparison should use M4's paired statistics across data seeds.
With only three data seeds, intervals can be wide.

A run that reaches a maximum budget is never labeled converged. Report the
actual converged, capped and failed shares for each cell. Means of successful
runs can be biased if failures depend on configuration; disclose this explicitly.

## Contributions to section 8: D1 and D5

Use `M3_diagnoses_test.json` and the underlying loss/gradient traces for M1's F10.
D1 compares synthetic m=4 against m=16 and 32, with more steps and optionally
more data as negative controls. D5 compares Fashion-MNIST m=2 against m=16,
with more steps as a control. Diagnostic rates are held at the narrow-model
pilot value and the seed pairs are shared, isolating the intended interventions.

These diagnostic runs use fixed epoch budgets, with 10x epochs for the step
control. Completing those budgets does not prove convergence. Rule out
optimization from the full-training traces before accepting a representation
diagnosis. Compare controlled changes with seed spread and negative controls;
final accuracy alone does not identify a cause. A two-unit hidden layer can
still have ten output classes, so class count alone is not evidence for D5.

## Limitations and contribution statement

Fill after experiments: actual budgets, missing cases/cuts, convergence issues,
seed uncertainty and preprocessing limitations. M3 owns the capacity configs,
learning-rate pilot, F2/F3, D1/D5 evidence and optional dense widths supplied to
M5. Data infrastructure, baselines and test access remain M2's responsibility;
M4 owns report-wide inference, and M1 assembles the diagnosis panel.
