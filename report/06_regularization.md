# 6. Regularization: weight decay and early stopping

Four cells cover the reduced overfitting/balanced design on both tasks. A is
unregularized; B selects one L2 penalty per cell from {0.0001,0.001,0.01,0.1}
using validation only; C uses patience 20 and restores the best validation
checkpoint, including when the training cap arrives before patience expires.
Every cell/arm has three data seeds crossed with two initializations. The
original per-width network rates are reused. B candidates are trained under
the same limits as the final study and selected checkpoints are reused.

Train/test entries are unpenalized MSE for synthetic regression and CE for
Fashion-MNIST, with one data-seed SD. Epoch entries are selected / trained;
C may select an earlier checkpoint while charging all work actually performed.
The paired test change is arm minus A, with an exploratory 95% t interval.

| Cell | Arm | Lambda | Train metric | Test metric | Mean epochs selected/trained | Paired test change and CI |
|---|---|---|---|---|---|---|
| synthetic_overfit | A | 0 | 0.0010 ± 0.0005 | 0.1195 ± 0.0161 | 1000.0/1000.0 | 0.00000 [0.00000, 0.00000] |
| synthetic_overfit | B | 0.01 | 0.0389 ± 0.0051 | 0.1149 ± 0.0092 | 1000.0/1000.0 | -0.00462 [-0.02723, 0.01800] |
| synthetic_overfit | C | 0 | 0.0556 ± 0.0134 | 0.1055 ± 0.0052 | 34.7/54.7 | -0.01396 [-0.04113, 0.01320] |
| synthetic_balanced | A | 0 | 0.0038 ± 0.0005 | 0.1753 ± 0.0213 | 1000.0/1000.0 | 0.00000 [0.00000, 0.00000] |
| synthetic_balanced | B | 0.01 | 0.0704 ± 0.0043 | 0.0780 ± 0.0027 | 1000.0/1000.0 | -0.09729 [-0.15061, -0.04396] |
| synthetic_balanced | C | 0 | 0.0565 ± 0.0082 | 0.0843 ± 0.0005 | 64.3/84.3 | -0.09101 [-0.14383, -0.03818] |
| fmnist_overfit | A | 0 | 0.0041 ± 0.0006 | 1.1103 ± 0.0536 | 1000.0/1000.0 | 0.00000 [0.00000, 0.00000] |
| fmnist_overfit | B | 0.1 | 0.3690 ± 0.0594 | 0.8213 ± 0.0671 | 1000.0/1000.0 | -0.28904 [-0.45117, -0.12691] |
| fmnist_overfit | C | 0 | 0.2083 ± 0.0511 | 0.7692 ± 0.0394 | 28.7/48.7 | -0.34118 [-0.40337, -0.27900] |
| fmnist_balanced | A | 0 | 0.0073 ± 0.0006 | 0.8925 ± 0.0230 | 1000.0/1000.0 | 0.00000 [0.00000, 0.00000] |
| fmnist_balanced | B | 0.01 | 0.1313 ± 0.0078 | 0.5946 ± 0.0119 | 1000.0/1000.0 | -0.29797 [-0.32811, -0.26783] |
| fmnist_balanced | C | 0 | 0.2190 ± 0.0323 | 0.6171 ± 0.0120 | 62.2/82.2 | -0.27541 [-0.31585, -0.23496] |

![F5: training and validation trajectories](figures/F5_reg_curves.png)

F5 compares unpenalized half-MSE or CE, so B's L2 term is removed from its
training-objective trace before comparison with validation loss. Individual
paths show their full observed duration. Bold means stop at common coverage;
C dots mark the actual selected validation checkpoints.

![Weight norms](figures/F5_weight_norms.png)

![Penalty selection](figures/F5_lambda_selection.png)

![F6: paired test changes](figures/F6_paired_test.png)

A negative paired change favors regularization on the reported loss metric.
Intervals containing zero do not establish an effect at three independent
data replications. They do not prove effects are exactly zero. The report
retains all penalties, actual epochs/MAdds and stopping outcomes. Early
stopping is validation selection, not a claim of full-gradient convergence.
The same test set had been used in earlier project stages, so these additional
comparisons are exploratory rather than independent confirmatory tests.
