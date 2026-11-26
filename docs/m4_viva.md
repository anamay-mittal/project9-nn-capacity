# M4 presentation and viva guide

Use `report/06_regularization.md`, `report/08b_diagnoses.md`,
`report/07b_heldout_memorization.md` and `report/project_completion_summary.json`
for numbers. The slides are `report/slides/project9_m4_regularization.pptx`.

## Your contribution (say it accurately)

My part studies whether weight decay or early stopping reduces overfitting, and it
supplies the statistics used across the report. I own the three-arm regularization
study (A unregularized, B weight decay, C early stopping), the validation-only
selection log, `analysis/stats.py`, and the overfitting diagnoses D4 (synthetic) and D6
(Fashion-MNIST).

Be honest that the final regularization runs, tests and report were completed in the
shared "project-completion" pass (`docs/project_completion_design.md`), which was
authorized and integrated for all remaining members. Say what you personally wrote or ran;
do not claim M1's backprop, M3's width/size sweeps or M5's memorization threshold.

## The four cells and three arms

| Cell | Task | Width m | Training size n |
|---|---|---|---|
| synthetic_overfit | regression | 256 | 100 |
| synthetic_balanced | regression | 64 | 1000 |
| fmnist_overfit | 10-class | 256 | 300 |
| fmnist_balanced | 10-class | 64 | 1000 |

- **A**: no regularization, 1000-epoch cap.
- **B**: weight decay, lambda from {0.0001, 0.001, 0.01, 0.1}, chosen on validation loss only.
- **C**: early stopping, patience 20, restore the best validation checkpoint.

Each cell and arm uses 3 independent data seeds x 2 initializations.

## Concepts you must be able to explain

**Weight decay.** The objective is data loss + 0.5 * lambda * (||W1||^2 + ||W2||^2). Its
gradient adds lambda * W to each weight gradient, so every step shrinks weights slightly
toward zero. Biases are not penalized. Smaller weights make `tanh` units less saturated and the
fitted function smoother, which limits how well the network can chase noise.

**Why train/validation curves in F5 remove the penalty.** Arms are compared on the
unpenalized loss (MSE or cross-entropy). Otherwise B's training number would include
the L2 term and could not be compared with A or C or with validation loss.

**Early stopping.** Training stops after 20 epochs without a validation improvement, and
the best-validation weights are restored (also when the training cap arrives first).
It is validation-based model selection, not a convergence claim. Work actually performed
is still charged: the table shows "selected / trained" epochs.

**Why selection is validation-only.** If lambda were chosen using test loss, the test
number would be optimistically biased. The selection log is committed first, and
`test_eval.py` refuses to run if it is uncommitted.

**Why initializations are averaged first.** Two inits on one data sample are not
independent replications of the data. The two are averaged within each data seed, leaving
n = 3 independent values.

**Paired t interval.** For each data seed take (arm mean - A mean), then a 95% t interval
on the three differences: mean +/- t(0.975, 2) * SD / sqrt(3), with t = 4.30. The wide
critical value is why intervals are wide. "Paired" means the same data and seeds are
used for both arms, which removes between-sample variation.

## Key results

- Both B and C lower mean test loss in all four cells; 6 of 8 paired intervals exclude zero.
- synthetic_overfit: B -0.0046 [-0.0272, 0.0180], C -0.0140 [-0.0411, 0.0132]. Not established.
- synthetic_balanced: B -0.0973, C -0.0910, clear. fmnist_overfit: B -0.289, C -0.341, clear.
  fmnist_balanced: B -0.298, C -0.275, clear.
- D6: more data +5.6 accuracy points [+4.2, +7.0] is the only clear fix; width 512 does nothing.
- D4: weight decay, early stopping and more data have intervals including zero; 10,000
  epochs (negative control) slightly worsens test MSE. Intervals are too wide to name one cause.
- E4.3: with fully random targets all 24 unregularized runs fit, 0 of 24 selected-L2 runs did,
  within the budget. This is a finite-budget result, not "weight decay prevents memorization".

## Likely questions

**Why not just say weight decay works?** In two of eight comparisons the interval includes
zero. With three data seeds we can neither establish nor rule out a small effect.

**Is the validation-selected lambda trustworthy?** It is chosen without the test set, but
the grid has only four values, and fmnist_overfit picked the largest (0.1), so a stronger
penalty might be better.

**Why can early stopping lower cross-entropy but also lower accuracy (D6)?** Cross-entropy
rewards calibrated probabilities; accuracy only counts top-1 correctness. The accuracy
change is -0.77 points [-1.30, -0.24] while CE improves; they measure different things.

**Is the test set independent?** No. Earlier project stages used the same holdout, so
these comparisons are exploratory, not confirmatory.

**What is not claimed?** No multiple-comparison correction; no claim that effects are exactly
zero where intervals include zero; no claim that a diagnosis is unique when negative controls
do not isolate one cause.
