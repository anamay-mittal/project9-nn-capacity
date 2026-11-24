# 5. Width and training size against baselines

## Findings

Synthetic n=1000: widening 1 to 256 changed mean train MSE 0.0837 to 0.0017, and mean test MSE 0.0874 to 0.1436.

At n=1000, the highest observed Fashion-MNIST network accuracy was 79.76% at m=256.

Synthetic m=64: mean test MSE was 0.1442, 0.1753, 0.0567 at n=100, 1000, 10000; the curve was not monotonic.

0/72 main network runs met both convergence conditions. Width effects are therefore budget-conditioned observations, not isolated proofs of representation capacity.

Observed best widths describe this frozen sweep; they were not selected for deployment or used to rerun experiments after test inspection.

## Experimental design

The reduced design uses tanh widths {1,4,16,64,256} at n=1000 on both tasks,
and synthetic n in {100,1000,10000} at m=64. Every cell uses three data seeds
and two initialization/minibatch-order seeds. The shared n=1000,m=64 cell is reused.
The synthetic teacher has 16 tanh units in d=20; Fashion-MNIST uses 64 PCA
components fitted after standardization on each training sample only. Validation
sets contain 1000 synthetic samples or 5000 training images; holdouts contain
20000 synthetic samples or the official 10000 Fashion-MNIST test images.

The 50-epoch pilot selects a constant learning rate per task/width from
{0.3,0.1,0.03,0.01,0.003}, averaging initializations within data seeds first.
All six attempts must finish successfully for a rate to be eligible. Linear
penalties come from {0,0.0001,0.01,0.1}; Fashion-MNIST also tunes the baseline
learning rate. All tuning uses validation loss. Frozen choices and source hashes
are in the selection JSONs and selection log.

Main networks and random features use momentum SGD (0.9), batches of 64, no
weight decay and no early stopping. Their safety cap is 1000 epochs and they
also have task-specific common training-MAdd ceilings: 22027008000 synthetic
and 80936448000 Fashion-MNIST. A training gradient pass costs m(2d+3k) MAdds per
example; counts include the initial and per-epoch full-training gradient checks,
but exclude validation, checkpoint I/O, scalar/activation operations and test evaluation.
Reaching either ceiling is not convergence. The convergence rule requires both
less than 0.01% improvement over 50 epochs and gradient norm below 0.001 of its
initial value. The ridge baseline uses its closed-form solution; its cubic solve
cost is not represented by the training-matrix-product counter.

## Width sweep

![Train and test performance against width](figures/F2_test.png)

Synthetic MSE at n=1000; entries are mean ± sample SD over the three data-seed means.
The noise variance is **0.04797266**. Excess risk equals each test MSE minus this
value; the optimization objective is half-MSE.

| Width | Network train MSE | Network test MSE | Random-features test MSE | Ridge test MSE |
|---|---|---|---|---|
| 1 | 0.0837 ± 0.0063 | 0.0874 ± 0.0003 | 0.5394 ± 0.0005 | 0.0856 ± 0.0003 |
| 4 | 0.0604 ± 0.0074 | 0.0829 ± 0.0050 | 0.4809 ± 0.0003 | 0.0856 ± 0.0003 |
| 16 | 0.0272 ± 0.0030 | 0.1217 ± 0.0100 | 0.3197 ± 0.0010 | 0.0856 ± 0.0003 |
| 64 | 0.0038 ± 0.0005 | 0.1753 ± 0.0213 | 0.0909 ± 0.0002 | 0.0856 ± 0.0003 |
| 256 | 0.0017 ± 0.0001 | 0.1436 ± 0.0105 | 0.0897 ± 0.0017 | 0.0856 ± 0.0003 |

Fashion-MNIST at n=1000; accuracy entries are percentages, with SD in percentage points.

| Width | Network train accuracy | Network test accuracy | Random-features test accuracy | Logistic test accuracy | Network test CE |
|---|---|---|---|---|---|
| 1 | 21.0000 ± 1.3314 | 19.6067 ± 0.0701 | 19.8367 ± 0.8423 | 78.6000 ± 0.2543 | 1.7662 ± 0.0206 |
| 4 | 84.8667 ± 1.6434 | 69.8883 ± 0.3827 | 42.4200 ± 2.0336 | 78.6000 ± 0.2543 | 1.2086 ± 0.0311 |
| 16 | 99.8500 ± 0.0500 | 75.5833 ± 0.9114 | 64.2933 ± 1.9401 | 78.6000 ± 0.2543 | 1.3162 ± 0.0430 |
| 64 | 100.0000 ± 0.0000 | 79.0917 ± 0.1502 | 75.0067 ± 0.2242 | 78.6000 ± 0.2543 | 0.8925 ± 0.0230 |
| 256 | 100.0000 ± 0.0000 | 79.7617 ± 0.4007 | 78.0683 ± 0.1377 | 78.6000 ± 0.2543 | 0.9135 ± 0.0577 |

## Training size sweep

![Synthetic learning curve](figures/F3_test.png)

Synthetic test MSE at m=64, using log-log figure axes.

| n | Network | Random features | Ridge |
|---|---|---|---|
| 100 | 0.1442 ± 0.0172 | 0.1372 ± 0.0124 | 0.1098 ± 0.0042 |
| 1000 | 0.1753 ± 0.0213 | 0.0909 ± 0.0002 | 0.0856 ± 0.0003 |
| 10000 | 0.0567 ± 0.0004 | 0.0858 ± 0.0002 | 0.0835 ± 0.0001 |

Three sizes do not establish a 1/n scaling law. A crossing between observed
points is a bracketed crossover, not an accurately located sample threshold.


## Additional Fashion-MNIST training-size sweep

The user-requested extension completes the fourth dataset/variable combination,
at fixed width 64. It is separate from D1/D5 and from the original reduced-scope
freeze. Accuracy entries are percentages, with one data-seed SD.

![Fashion-MNIST learning curve](figures/M3_FMNIST_size_test.png)

| n | Network test accuracy | Random features test accuracy | Logistic test accuracy | Network test CE |
|---|---|---|---|---|
| 300 | 73.4250 ± 0.3594 | 70.1950 ± 0.1300 | 73.5650 ± 0.3993 | 1.0471 ± 0.0386 |
| 1000 | 79.0917 ± 0.1502 | 75.0067 ± 0.2242 | 78.6000 ± 0.2543 | 0.8925 ± 0.0230 |
| 3000 | 81.2400 ± 0.1967 | 77.7750 ± 0.1486 | 80.5233 ± 0.2214 | 0.8909 ± 0.0181 |
| 10000 | 82.7533 ± 0.2382 | 79.2850 ± 0.2163 | 81.4767 ± 0.1136 | 0.7720 ± 0.0141 |

The [extension report](05b_fmnist_size.md) contains all train metrics, compute,
paired intervals and audit details. Its 360 baseline
pilot attempts and 96 new final models are separate
from the original 792 attempts. 0/24 extension
networks met the strict convergence rule. The original width-64 rate is reused;
new logistic choices use validation only. Training-fitted PCA changes with n.
This exploratory extension uses the previously used official test set and
does not provide an independent holdout or change the original M3 conclusions.


## Paired baseline comparisons

Network minus linear test loss: negative means lower network loss. Intervals are
computed using MSE for synthetic regression and cross-entropy for Fashion-MNIST.
They are
two-sided 95% t intervals over three paired data-seed differences (2 degrees of
freedom). These are exploratory comparisons without a multiple-comparison correction.
Figure bands show one data-seed SD, not these intervals. Within-data
initialization SD and counts are in the companion CSVs.

| Task | Width | Mean loss difference | Paired 95% CI |
|---|---|---|---|
| synthetic | 1 | 0.00184 | [0.00153, 0.00215] |
| synthetic | 4 | -0.00268 | [-0.01504, 0.00968] |
| synthetic | 16 | 0.03606 | [0.01088, 0.06124] |
| synthetic | 64 | 0.08967 | [0.03672, 0.14263] |
| synthetic | 256 | 0.05798 | [0.03176, 0.08421] |
| fmnist | 1 | 1.09845 | [1.06898, 1.12792] |
| fmnist | 4 | 0.54088 | [0.43772, 0.64404] |
| fmnist | 16 | 0.64845 | [0.50427, 0.79264] |
| fmnist | 64 | 0.22482 | [0.18516, 0.26447] |
| fmnist | 256 | 0.24573 | [0.15278, 0.33867] |

## Convergence and budgets

| Task | n | Width | Converged / 6 | Budget cap / 6 | Failed / 6 | Mean epochs |
|---|---|---|---|---|---|---|
| synthetic | 100 | 64 | 0 | 6 | 0 | 1000.0 |
| synthetic | 1000 | 1 | 0 | 6 | 0 | 1000.0 |
| synthetic | 1000 | 4 | 0 | 6 | 0 | 1000.0 |
| synthetic | 1000 | 16 | 0 | 6 | 0 | 1000.0 |
| synthetic | 1000 | 64 | 0 | 6 | 0 | 1000.0 |
| synthetic | 1000 | 256 | 0 | 6 | 0 | 1000.0 |
| synthetic | 10000 | 64 | 0 | 6 | 0 | 399.0 |
| fmnist | 1000 | 1 | 0 | 6 | 0 | 1000.0 |
| fmnist | 1000 | 4 | 0 | 6 | 0 | 1000.0 |
| fmnist | 1000 | 16 | 0 | 6 | 0 | 1000.0 |
| fmnist | 1000 | 64 | 0 | 6 | 0 | 1000.0 |
| fmnist | 1000 | 256 | 0 | 6 | 0 | 1000.0 |

Stochastic training can retain a small training loss without meeting the strict
full-gradient threshold. A capped model's remaining error may reflect optimization;
low training loss alone cannot rule that out. Failures are retained in the raw results.


## Relation to M2's completed compute study

[M2's report](08_compute_budgets.md) and [F9](figures/F9_budgets.png) provide a
separate frozen study at synthetic n=1000. The following values all use test
excess risk, which subtracts the same noise variance. M3's column retains its
1000-epoch safety cap and wider MAdd ceiling; it is not an equal-spent-compute
comparison with either M2 column.

| Width | M3 capped SGD | M2 low SGD | M2 high SGD | M2 GD (all runs) | GD converged |
|---|---|---|---|---|---|
| 1 | 0.03947 | 0.03967 | 0.03930 | 0.03895 | 2/6 |
| 4 | 0.03495 | 0.03419 | 0.03478 | 0.03408 | 6/6 |
| 16 | 0.07369 | 0.06933 | 0.09097 | 0.06163 | 0/6 |
| 64 | 0.12731 | 0.04605 | 0.11124 | 0.06098 | 0/6 |
| 256 | 0.09561 | 0.03475 | 0.03471 | 0.03290 | 0/6 |

M2's low and high ceilings are 1,111,808,000 and
4,414,208,000 training MAdds. At width 64, moving from
201 to 801 SGD epochs lowered mean training MSE from 0.03055
to 0.00584, while mean test excess risk rose from
0.04605 to 0.11124. The paired high-minus-low
test-risk difference is 0.06519, with exploratory 95% t interval
[0.02692, 0.10346] across three data-seed
means. This provides a controlled example of better training fit with worse
generalization under the same SGD learning rate. It does not select a new budget
for M3 using the test set.

Full-batch GD converged for 8/30 network
runs and 6/6 iterative linear runs. The
14/36 total therefore includes linear models. All six width-4 GD runs converged,
while all GD runs at widths 16, 64 and 256 hit the cap. These results do not
retroactively establish convergence of M3's original 0/72 SGD runs. GD also
changes batching, momentum, validation-selected rate and stopping, so the
GD-versus-SGD difference cannot isolate extra optimization time alone.

The integration checks every M2 training digest before using its saved test
metrics. M2's own freeze commit is **e32ef993930f1823b2012bb42c7d62e8fe4f9478**; the
M3 freeze and its original metrics remain unchanged. These are exploratory
cross-study descriptions, not pooled replications or new hyperparameter choices.


## D1 and D5 evidence for section 8

D1 compares synthetic n=10000, m=4 with m=16 and 32, a tenfold step control and
an n=20000 data control. D5 compares Fashion-MNIST m=2 with m=16 and a tenfold
step control. Width interventions hold the narrow model's pilot learning rate
fixed. Diagnostic runs use fixed 1000-epoch budgets, or 10000 for the step
control, and do not claim convergence from budget completion.

The table uses MSE for D1 and cross-entropy for D5. Differences are from the
corresponding narrow base, paired by both data and initialization seeds.

| Variant | Train loss metric | Test loss metric | Difference from base | Paired 95% CI |
|---|---|---|---|---|
| D1_base | 0.0693 ± 0.0008 | 0.0711 ± 0.0010 | 0.00000 | [0.00000, 0.00000] |
| D1_more_data | 0.0686 ± 0.0005 | 0.0698 ± 0.0007 | -0.00139 | [-0.00385, 0.00107] |
| D1_more_steps | 0.0688 ± 0.0004 | 0.0704 ± 0.0002 | -0.00073 | [-0.00341, 0.00195] |
| D1_width16 | 0.0489 ± 0.0009 | 0.0528 ± 0.0008 | -0.01832 | [-0.01937, -0.01728] |
| D1_width32 | 0.0457 ± 0.0012 | 0.0568 ± 0.0013 | -0.01437 | [-0.01589, -0.01284] |
| D5_base | 1.2611 ± 0.0448 | 1.4693 ± 0.0394 | 0.00000 | [0.00000, 0.00000] |
| D5_more_steps | 1.2397 ± 0.0357 | 1.4980 ± 0.0619 | 0.02868 | [-0.04254, 0.09991] |
| D5_width16 | 0.2144 ± 0.0224 | 1.5880 ± 0.1697 | 0.11869 | [-0.20589, 0.44327] |

D5 accuracy (percent; mean ± data-seed SD):

| Variant | Train accuracy | Test accuracy |
|---|---|---|
| D5_base | 39.1500 ± 0.9042 | 36.2567 ± 0.9264 |
| D5_more_steps | 39.6167 ± 1.5671 | 36.0333 ± 0.8233 |
| D5_width16 | 92.3833 ± 0.6825 | 72.9367 ± 0.2297 |

D1 widening reduced test MSE relative to the narrow base; both widening
intervals exclude zero. The more-data and more-steps intervals include zero,
so their effects are not distinguishable at this replication count. This
supports a width limitation, subject to the unresolved convergence criterion.
It does not prove the negative controls have exactly zero effect.

D5 widening substantially improved training fit and test accuracy, while test
cross-entropy rose and its paired interval includes zero. Accuracy and
cross-entropy describe different aspects of prediction; improved classification
accuracy does not imply better probability estimates. The longer narrow-model
control did not establish a test-loss improvement. The held narrow-model rate
and capped optimization prevent a definitive representation-only diagnosis.

![Diagnostic training and gradient traces](figures/M3_diagnostic_training.png)

Final optimization checks, averaged over runs; the per-run curves remain the
evidence for individual convergence checks. The required gradient ratio is
below 0.001 and relative improvement over 50 epochs must be below 0.0001.

| Variant | Final gradient / initial | 50-epoch relative improvement | Stopping |
|---|---|---|---|
| D1_base | 0.0703011 | -0.00932607 | fixed budget |
| D1_more_data | 0.057704 | 0.0111316 | fixed budget |
| D1_more_steps | 0.0622413 | -0.00401868 | fixed budget |
| D1_width16 | 0.0330396 | -0.00894375 | fixed budget |
| D1_width32 | 0.0513582 | -0.00490332 | fixed budget |
| D5_base | 0.196381 | 0.00701976 | fixed budget |
| D5_more_steps | 0.149132 | 0.00530614 | fixed budget |
| D5_width16 | 0.0685955 | 0.0307116 | fixed budget |

The evidence requires the widening intervention and negative controls together.
If the narrow model lacks convergence evidence, these cases remain consistent
with a representation limitation but do not establish that diagnosis. A 16-unit
student can express the synthetic teacher, but a narrower model can still
approximate it. A two-unit hidden layer can feed ten output logits; class count
alone does not prove the D5 bottleneck hypothesis.

## Test isolation and reproducibility

The evaluator opened holdouts only after the selection log, both selection
JSONs and the frozen-run manifest were committed. The audit records freeze
commit **e103591766beb729ace85ebb1f16f462a45c75d2**, evaluation time **2026-11-20T12:38:42.226197+00:00**
and **240** evaluated models. Every checkpoint checksum and
training-record digest was verified before opening either holdout. The official
Fashion-MNIST files were checked against the publisher's MD5 values.

The complete run contains 792 attempts: {'ok': 791, 'diverged': 1}. Raw JSON curves,
configs, source fingerprints and seeds are under `results/m3_complete/`; trained
checkpoints and data caches remain local and are git-ignored. Regenerate figures
and this section with `python -m analysis.complete_capacity` after evaluation.
The execution driver is `python -m experiments.complete_capacity`; exact stage
commands are in `docs/m3_capacity.md`.

## Limitations and contribution

Only three independent data samples support the intervals. Random features use
the network's selected learning rate and equal nominal epoch/compute ceilings;
they have no independent LR pilot, so their optimization quality is a limitation
of the feature-learning comparison. The 50-epoch pilot may prefer rates that
are not optimal at the longer main budget. PCA results apply to this compressed
representation; no raw-pixel sensitivity run is included. SGD stopping failures
limit capacity-only conclusions. H2/F12 was dropped from the final reduced scope. M5's measured H1 brackets
are retained, without claiming a pure architectural capacity law.

M3 supplies the pilot, width/size comparisons, baseline analysis, F2/F3 and
D1/D5 evidence. The shared infrastructure implemented here unblocks these
experiments. The final group report now assembles F10 alongside the regularization and
memorization sections, retaining the separate freezes and original evidence.

Dataset source: [Fashion-MNIST publisher repository](https://github.com/zalandoresearch/fashion-mnist).
