# 7b. Matched memorization experiments with held-out evaluation

The original M5 threshold and validation studies are retained unchanged. Their
models were not available as tracked checkpoints. This completion therefore
trains new matched true/random-target comparisons, freezes the models and
scores them through the same guarded test evaluator. It supplies held-out
F7/F8 without inventing test metrics for historical M5 records.

Synthetic E4.1-style comparisons use n=1000 and widths {1,4,16,64,256}, true
or completely randomized training targets, with the same seeds, per-width
rates, 1000-epoch cap and original task MAdd ceiling. Official test targets
remain clean. A regression fit means MSE below 1% of the realized training
target variance; classification fit means 100% training accuracy at some epoch.

![F7: train and clean-label test error](figures/F7_test.png)

| Width | rho | Fits | Train MSE | Clean test MSE |
|---|---|---|---|---|
| 1 | 0.0 | 0/6 | 0.0837 ± 0.0063 | 0.0874 ± 0.0003 |
| 1 | 1.0 | 0/6 | 0.5138 ± 0.0518 | 0.5580 ± 0.0167 |
| 4 | 0.0 | 0/6 | 0.0604 ± 0.0074 | 0.0829 ± 0.0050 |
| 4 | 1.0 | 0/6 | 0.4193 ± 0.0327 | 0.6514 ± 0.0439 |
| 16 | 0.0 | 0/6 | 0.0272 ± 0.0030 | 0.1217 ± 0.0100 |
| 16 | 1.0 | 0/6 | 0.1637 ± 0.0131 | 1.1592 ± 0.1764 |
| 64 | 0.0 | 6/6 | 0.0038 ± 0.0005 | 0.1753 ± 0.0213 |
| 64 | 1.0 | 6/6 | 0.0005 ± 0.0001 | 1.7360 ± 0.1345 |
| 256 | 0.0 | 6/6 | 0.0017 ± 0.0001 | 0.1436 ± 0.0105 |
| 256 | 1.0 | 6/6 | 0.0000 ± 0.0000 | 1.3635 ± 0.0572 |

Fashion-MNIST uses width 256,n=1000,rho in {0,.5,1}, with all six seed pairs.
Rho is the replacement probability; a uniformly replaced class can coincidentally
match the original label. Validation and test labels are never randomized.

![F8: first fit and generalization](figures/F8_test.png)

| rho | Fits | Mean first-fit epoch | Mean first-fit seconds | Test accuracy (%) | Test CE |
|---|---|---|---|---|---|
| 0.0 | 6/6 | 129.7 | 33.80 | 79.7617 ± 0.4007 | 0.9135 ± 0.0577 |
| 0.5 | 6/6 | 219.5 | 65.26 | 52.7500 ± 2.4488 | 1.8661 ± 0.1458 |
| 1.0 | 6/6 | 221.2 | 60.99 | 9.3350 ± 1.3813 | 5.2870 ± 0.1866 |

Timing excludes download, PCA and setup, but includes the observed training,
fit checks and validation checks. It is hardware/load dependent. Time means
condition on reaching fit; failure to fit is censored, not assigned zero time.

## E4.3: selected weight decay on fully randomized targets

Penalties are selected from clean validation-only regularization candidates,
then reused without strengthening them after inspecting randomized-target or
test outcomes. Lambda=0 and selected lambda share randomization and seed pairs.

| Cell | Arm | Lambda | Fits within budget | Train metric | Clean test metric |
|---|---|---|---|---|---|
| synthetic_overfit | A | 0 | 6/6 | 0.0000 ± 0.0000 | 0.7725 ± 0.0684 |
| synthetic_overfit | B | 0.01 | 0/6 | 0.0176 ± 0.0004 | 0.8168 ± 0.0396 |
| synthetic_balanced | A | 0 | 6/6 | 0.0005 ± 0.0001 | 1.7360 ± 0.1345 |
| synthetic_balanced | B | 0.01 | 0/6 | 0.3753 ± 0.0253 | 0.6133 ± 0.0723 |
| fmnist_overfit | A | 0 | 6/6 | 0.0132 ± 0.0001 | 4.7864 ± 0.3737 |
| fmnist_overfit | B | 0.1 | 0/6 | 1.3948 ± 0.0141 | 2.6734 ± 0.1691 |
| fmnist_balanced | A | 0 | 6/6 | 0.0574 ± 0.0031 | 5.8756 ± 0.2641 |
| fmnist_balanced | B | 0.01 | 0/6 | 0.6120 ± 0.0171 | 3.1708 ± 0.0961 |

Synthetic metrics are MSE; Fashion-MNIST metrics are CE. In these four cells,
all 24 unregularized runs reach fit and none of the 24 selected-L2 runs do.
This is a finite-budget outcome for these penalties, not a universal claim
that weight decay makes memorization impossible. Report fit and generalization
separately. H2/F12 stays dropped; the original H1
threshold estimates remain optimizer- and budget-conditioned, including the
n=1000 non-monotonic pass/fail pattern. No new threshold law is inferred here.
