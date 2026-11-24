# Project completion: recorded design

The user authorized finishing all remaining members' work on November 24, 2026.
M5 commit 9d9322f is integrated; its original 108 threshold and 18 randomized-label
records remain intact. H2/F12 stays dropped, as recorded in M5's latest scope.
The full-plan F4 heatmap, ReLU comparison and other dropped experiments stay excluded.

## Remaining studies

All new records live under `results/project_completion`, with three data seeds
(0,1,2) and two initialization/order seeds (0,1). Tanh, momentum SGD 0.9, batch
size 64 and original task/width validation-selected rates are reused. New
regularization choices use validation only, never earlier or new test results.
This is an exploratory completion after the original test set was already used;
reusing that holdout does not create an independent confirmatory test sample.

Regularization uses arms A (unregularized), B (weight decay) and C (validation
early stopping, patience 20, restore best weights). Four cells are fixed:
synthetic overfitting (n=100,m=256), synthetic balanced (n=1000,m=64), Fashion-MNIST
overfitting (n=300,m=256) and Fashion-MNIST balanced (n=1000,m=64). B selects
lambda from {0.0001,0.001,0.01,0.1} by mean validation loss after averaging
initializations within data seeds. Every candidate has six attempts. The tuning
budget matches the final 1000-epoch cap and original task MAdd ceiling. Selected
B checkpoints are reused without retraining. A/C each add six fits per cell.
C restores its best checkpoint even if its epoch/MAdd cap arrives first.

D2 uses synthetic n=1000,m=64 at M2's low ceiling (1,111,808,000 MAdds), versus
the high ceiling (4,414,208,000), the validation-selected rate from a five-rate
low-budget pilot, and width 256 at the low ceiling as a negative control.
The original width-64 rate is the base rate. Interpret training optimization
and held-out generalization separately, and retain unsuccessful candidates.

D4 reuses the synthetic overfitting A/B/C runs, adds n=1000 at width 256, and
uses 10,000 epochs at the original n=100 as the extra-steps negative control.
D6 reuses the Fashion-MNIST overfitting A/B/C runs, adds n=1000 at width 256,
and widens to 512 at n=300 with the narrow model rate as the negative control.
D1 and D5 retain their original evidence. Diagnoses remain provisional whenever
strict convergence or negative-control evidence does not establish a unique cause.

E4.3 compares rho=1 with lambda=0 versus the validation-selected B penalty in
all four regularization cells. This uses the same seed/randomization streams,
model and training budgets. A selected penalty need not prevent memorization;
report what happens rather than strengthening it after observing results.

For final held-out F7/F8, create a new matched study because original M5
checkpoints are not in Git. Synthetic true versus random targets use n=1000,
widths {1,4,16,64,256}, rho in {0,1}, the original 1000-epoch/MAdd limits,
with six seed pairs per cell. Fashion-MNIST uses n=1000,m=256,rho in {0,.5,1},
six pairs each. M5's timed wrapper records first fit, including rho=0.
The two rho=0,width-256 cells also supply D4/D6's more-data controls.
These matched completion results are separate from original M5's budget-limited
H1 grid. Keep its non-monotone n=1000 threshold result and its F11 unchanged.

## Evaluation and reporting

Freeze chosen penalties/rates and all final training digests, then commit them
before the only test evaluator scores new models. Original M2/M3/M5 raw training
records and original audits are never overwritten. Failed pilots remain visible.
Report caps, failures, selected epochs, actual MAdds, fit times and uncertainty.
Statistics average initializations first; paired t intervals use three independent
data-seed means (two degrees of freedom). Bootstrap also resamples data seeds.
No multiple-comparison correction is implied.

Complete F5/F6, held-out F7/F8, and F10 combining D1,D2,D4,D5,D6; regenerate
retained F1,F2,F3,F9,F11; assemble a final report/PDF and group presentation.
The M3-specific slides remain a separate deliverable. Final scope/contribution
statements must describe the actual implementation and limitations honestly.
