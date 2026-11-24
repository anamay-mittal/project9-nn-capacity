# Locked design decisions

Locked in the first hour (plan section 2). Any later change goes in the change
log at the bottom, with its reason.

## Tasks

| Item | Synthetic | Fashion-MNIST |
|---|---|---|
| Inputs | x ~ N(0, I), d = 20 | standardized, 64 PCA components (fitted on train only) |
| Targets | teacher with 16 tanh units + Gaussian noise, Var(f*)/noise = 10 | 10 classes |
| Loss | half mean squared error | cross-entropy |
| Reported metric | excess risk = test MSE − noise variance | test accuracy, test cross-entropy |
| Linear baseline | ridge, closed form | multinomial logistic regression, L2 |
| Validation | 1,000 fresh samples | 5,000 held out from official train |
| Test | 20,000 fresh samples | official 10,000 |

## Model and optimizer

- Activations: tanh (main), ReLU (gradient check only in the two-day plan).
- Init: Glorot uniform (tanh), He normal (ReLU), zero biases, scale multiplier kept for D3.
- Minibatch SGD, momentum 0.9, batch size 64. Full-batch GD for the gradient check.
- Learning rate: constant, one per width, from {0.3, 0.1, 0.03, 0.01, 0.003} by validation loss at a pilot budget.
- Convergence: loss improved < 0.01% over 50 epochs AND gradient norm < 1e-3 × initial.
- Early stopping patience: 20.

## Two-day scope (plan section 11.1 — overrides the full grids)

| Item | Value |
|---|---|
| Seeds | 3 data × 2 init = 6 runs per configuration |
| Widths | 1, 4, 16, 64, 256, plus 4 widths near m*(n) |
| Synthetic n | 100, 1,000, 10,000 |
| Fashion-MNIST | one width sweep at n = 1,000, the overfitting cell, one random-label run, D5, D6 |
| Part 3 | arms A, B, C; overfitting and balanced cells; 4 values of λ |
| Part 4 | E4.1, E4.2 with ρ in {0, 0.5, 1}, E4.3 |
| Part 5 | two budgets; cases D1, D2, D4, D5, D6 |
| Section 8 | H1 and H2; n in {100, 300, 1,000}; pass rule 5 of 6 |

Cut order if time runs short: H2, then D5 and D6, then the second budget level.

## Findings from Part 1 that affect other parts

- **Cost model (for M2).** The plan's 3·m·(d + k) multiply-adds per example is an upper
  bound. The code does m·d + k·m forward and 2·k·m + m·d backward, i.e. m·(2d + 3k)
  exactly, because the backward pass never needs the gradient with respect to the input.
  Derivation: `report/02_model_and_backprop.md`. Decide which count the budgets use.
- **ReLU kink rule.** The fixed 1e-3 threshold at step 1e-5 is safe but about 33× stricter
  than needed; the measured rule is "reject if min |pre-activation| < c × step" with
  c = max(1, max |X|). Kept at 1e-3 for now (it rejected no draws). See
  `docs/gradcheck_recipe.md`.
- **Training loop.** `nn.optim.train` is the shared loop (full-batch or minibatch,
  convergence criterion of section 7.2, `trainable=` for random features, `callback=` for
  early stopping). The runner should call it rather than reimplement it.

## Open questions

- Submission date and page limit?
- Is PyTorch allowed for the independent gradient cross-check?
- Is Fashion-MNIST acceptable as the real dataset?
- Who takes M2 to M5?

## Change log

| Date | Change | Reason | Agreed by |
|---|---|---|---|
| 2026-11-16 | M3 diagnostic configs hold LR at the narrow model's pilot choice and use fixed epoch budgets, including a 10x step control. Main sweeps retain per-width LR and convergence stopping. | Isolate widening from LR changes and ensure the extra-steps control actually receives extra training. Budget completion alone is not convergence; diagnosis still requires full-training convergence evidence. | M3 implementation; scientific runs not yet launched |
| 2026-11-20 | Complete the missing shared infrastructure using the existing NumPy model and training loop. Fixed teacher seed 2026; nested sample streams; publisher-verified Fashion-MNIST files and per-sample train-only PCA. | User explicitly authorized implementing the missing infrastructure to complete M3. | User authorization in chat |
| 2026-11-20 | Use m(2d+3k) training matrix-product MAdds per example, including initial/per-epoch full-gradient checks; exclude validation/scalar operations and I/O. | Matches the actual shared forward/backward matrix products; avoids presenting wall-clock time as equal compute. | Implementation decision |
| 2026-11-20 | Freeze a 50-epoch validation pilot and 1000-epoch main cap, with task-specific MAdd ceilings equivalent to the width-256 n=1000 run at that cap. Diagnostic step controls use 10000 epochs; include D1's n=20000 control. | Twenty-epoch timing runs completed in about 0.47s synthetic / 1.01s Fashion-MNIST on the widest model before the real pilot. Capped runs remain explicitly unconverged. | Implementation decision, before test access |

## Additional M3 scope requested November 23, 2026

The user requested the missing Fashion-MNIST training-size comparison after
the reduced-scope M3 results were complete. The new study fixes width 64 and
uses n in {300,1000,3000,10000}, with three data and two initialization seeds.
It reuses the original network rate across sizes, uses a validation-only
logistic pilot at new sizes, and retains the original epoch/MAdd limits.
Its [recorded design](m3_fmnist_size.md), separate results namespace, selection
file, frozen manifest and audit preserve the original M3 study. This extends
E2.2; it does not change D1/D5 or claim a new independent holdout.

M3 pilot and main budgets are required CLI inputs rather than new locked
numeric choices. M2's pilot must establish the real maximum compute ceiling;
main/dense manifests can carry it via `--budget-madds`. See
[the runbook](m3_capacity.md) for the selection and result-consumer contract.

<!-- M2 compute budgets begin -->
## M2 compute budgets

Synthetic regression, n = 1,000. Pilot measured 2026-11-22T16:15:32.766374+00:00.

Low ceiling **1,111,808,000 MAdds** and high ceiling **4,414,208,000 MAdds** correspond to 50 and 200 SGD epochs at width 256.

Projected epochs include the initial gradient cost. SGD charges two full-dataset gradient equivalents per epoch. Full-batch GD charges one and can stop earlier if it converges.

| Model | Optimizer | Low epochs | High epochs |
|---|---|---:|---:|
| Width 1 | SGD | 12,927 | 51,327 |
| Width 4 | SGD | 3,231 | 12,831 |
| Width 16 | SGD | 807 | 3,207 |
| Width 64 | SGD | 201 | 801 |
| Width 256 | SGD | 50 | 200 |
| Iterative linear | SGD | 13,897 | 55,177 |
| Width 1 | GD | n/a | 102,655 |
| Width 4 | GD | n/a | 25,663 |
| Width 16 | GD | n/a | 6,415 |
| Width 64 | GD | n/a | 1,603 |
| Width 256 | GD | n/a | 400 |
| Iterative linear | GD | n/a | 110,354 |

Estimated serial grid time **22.6 minutes** for 6 seed pairs per configuration, including closed-form ridge. The estimate projects from 50- and 200-epoch timings, assumes GD reaches the cap, and excludes separate learning-rate tuning.
<!-- M2 compute budgets end -->

The two fixed-budget groups use minibatch SGD with the existing M3 validation
choices. The convergence-check group uses full-batch GD without momentum,
with learning rates selected on validation loss for each width and the
iterative linear baseline. Changes in width rankings can reflect the optimizer,
learning rate, and stopping rule. The iterative linear models and closed-form
ridge use the same M3-selected penalty.


## November 24, 2026: authorized whole-project completion

The user authorized completing the remaining members' work. The immutable
added design is `project_completion_design.md`; its source snapshot and
validation-only choices were committed before model scoring. This adds four
A/B/C regularization cells, E4.3, D2/D4/D6, matched held-out F7/F8 models and
final F10/report/presentation assembly. C now restores its best validation
checkpoint even when a cap arrives before patience. Statistics use independent
data-seed means, paired t intervals and data-seed bootstrap.

M5's latest published scope drops H2/F12. F4, the main ReLU comparison, arm D,
raw-pixel and other full-plan extras remain excluded. The requested fourth M3
comparison and a fixed-hyperparameter validation-size isolation check are
included. Original frozen M2/M3/M5 records, selections and test audits remain
unchanged. The later completion reuses an already-inspected holdout, so its
comparisons are explicitly exploratory rather than independent confirmation.
