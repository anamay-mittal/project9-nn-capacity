# Additional M3 experiment: Fashion-MNIST against training size

## Measured findings

At fixed width 64, mean test accuracy changed from 73.42%
at n=300 to 82.75% at n=10000. Mean test
cross-entropy changed from 1.0471 to
0.7720. 0/24 network fits met the
strict convergence rule. These are finite-budget pipeline comparisons.

![Accuracy and cross-entropy against training size](figures/M3_FMNIST_size_test.png)

Accuracy entries are percentages; ± denotes sample SD over three data-seed
means after averaging two initializations, not a confidence interval.

| n | Network train accuracy | Network test accuracy | Random features test accuracy | Logistic test accuracy | Network test CE |
|---|---|---|---|---|---|
| 300 | 100.0000 ± 0.0000 | 73.4250 ± 0.3594 | 70.1950 ± 0.1300 | 73.5650 ± 0.3993 | 1.0471 ± 0.0386 |
| 1000 | 100.0000 ± 0.0000 | 79.0917 ± 0.1502 | 75.0067 ± 0.2242 | 78.6000 ± 0.2543 | 0.8925 ± 0.0230 |
| 3000 | 100.0000 ± 0.0000 | 81.2400 ± 0.1967 | 77.7750 ± 0.1486 | 80.5233 ± 0.2214 | 0.8909 ± 0.0181 |
| 10000 | 99.4617 ± 0.0597 | 82.7533 ± 0.2382 | 79.2850 ± 0.2163 | 81.4767 ± 0.1136 | 0.7720 ± 0.0141 |

## Design and test discipline

This is the fourth dataset/variable combination, extending E2.2 to Fashion-MNIST.
It is separate from the synthetic D1 and Fashion-MNIST D5 diagnoses.
The [design](../docs/m3_fmnist_size.md) was recorded before running this extension.
Tanh width 64, SGD momentum 0.9, batches of 64, no network regularization,
1000 maximum epochs and a common 80,936,448,000-MAdd ceiling match the original
Fashion-MNIST design. The frozen width-64 network rate **0.003**
is reused across all sizes. Random features use that rate too, without an
independent LR pilot, which limits claims about feature learning.

The 5000 validation images are fixed within each data seed; training samples
are nested as n increases. Standardization and 64-component PCA are fitted
separately on each training sample. Each model at a given n/seed uses identical
data and preprocessing. Since preprocessing changes with n, this measures the
learning curve of the entire fitted pipeline, not a fixed representation.

Logistic penalties/rates at the three new sizes come from 360 validation-only,
50-epoch pilot attempts; n=1000 reuses its original frozen choice. There are
96 newly trained final models, including fresh n=1000 repetitions and constant
references. Pilot statuses: {'ok': 360}. Selections and
training digests were committed before the new evaluator run, at freeze commit
**5429bcc131891e3eaf70cd5d83bfa4a6567cd448**, and **96** models were evaluated.
The original M3 freeze, audit and raw results remain unchanged.

This user-requested extension follows inspection of the original results and
uses the same official test set. It is exploratory and supplies no independent
holdout. No extension test score selects learning rates, penalties or budgets.

## Compute and convergence

| n | Model | Mean epochs | Mean billion MAdds | Converged / 6 | Capped / 6 |
|---|---|---|---|---|---|
| 300 | network | 1000.0 | 6.070 | 0 | 6 |
| 300 | random_features | 1000.0 | 6.070 | 0 | 6 |
| 300 | linear | 1000.0 | 0.768 | 0 | 6 |
| 300 | constant | 0.0 | 0.000 | 0 | 0 |
| 1000 | network | 1000.0 | 20.234 | 0 | 6 |
| 1000 | random_features | 1000.0 | 20.234 | 0 | 6 |
| 1000 | linear | 1000.0 | 2.561 | 0 | 6 |
| 1000 | constant | 0.0 | 0.000 | 0 | 0 |
| 3000 | network | 1000.0 | 60.702 | 0 | 6 |
| 3000 | random_features | 1000.0 | 60.702 | 0 | 6 |
| 3000 | linear | 1000.0 | 7.684 | 0 | 6 |
| 3000 | constant | 0.0 | 0.000 | 0 | 0 |
| 10000 | network | 399.0 | 80.795 | 0 | 6 |
| 10000 | random_features | 399.0 | 80.795 | 0 | 6 |
| 10000 | linear | 1000.0 | 25.613 | 0 | 6 |
| 10000 | constant | 0.0 | 0.000 | 0 | 0 |

Epoch caps and MAdd ceilings are distinct. Larger samples cost more per epoch,
so a size effect also reflects the recorded optimization limits. Constant
models use a closed-form reference and zero counted training MAdds.

## Paired comparisons

Network minus logistic regression; accuracy differences are fractions, not
percentage points. Intervals are exploratory 95% t intervals over three paired
data-seed differences (two degrees of freedom); no multiplicity adjustment.

| n | Measure | Mean difference | 95% paired CI |
|---|---|---|---|
| 300 | accuracy | -0.00140 | [-0.00478, 0.00198] |
| 300 | cross_entropy | -0.42467 | [-2.08484, 1.23549] |
| 1000 | accuracy | 0.00492 | [0.00217, 0.00766] |
| 1000 | cross_entropy | 0.22482 | [0.18516, 0.26447] |
| 3000 | accuracy | 0.00717 | [-0.00110, 0.01544] |
| 3000 | cross_entropy | 0.29065 | [0.26325, 0.31806] |
| 10000 | accuracy | 0.01277 | [0.00616, 0.01937] |
| 10000 | cross_entropy | 0.24495 | [0.22753, 0.26238] |

For the network, n=10000 minus n=300 gives accuracy difference
0.09328, CI [0.08096, 0.10561],
and CE difference -0.27505, CI
[-0.40572, -0.14438].
These are paired pipeline/sample-size contrasts, not independent test-set replications.
Four points do not establish a scaling law or monotonicity between observations.

Regenerate with `python -m analysis.fmnist_size`. Full numerical values are in
`m3_fmnist_size_summary.json`; per-point CSVs accompany the figure. Checkpoints
and PCA caches remain local; raw training curves and the audit are retained.
