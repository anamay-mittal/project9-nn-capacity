---
title: Neural-Network Capacity and Generalization
author: Project 9 group
date: November 24, 2026
---

# Introduction and research questions

This project implements one-hidden-layer networks in NumPy and studies five
questions: gradient correctness, width/data effects, regularization, random-target
memorization, and diagnosis of poor performance. The main distinction is between
what a model can express, what training finds, and what generalizes.

The original width study improves synthetic training MSE from 0.0837 to 0.0017
while test MSE changes from 0.0874 to 0.1436. The additional fixed-width
Fashion-MNIST learning curve rises from 73.4% to 82.8% test accuracy. In the
completion study, 6 of eight regularization loss-change intervals lie
strictly below zero and 0 lie strictly above zero; the remainder include
zero. These are exploratory, unadjusted paired intervals. Fully randomized
Fashion-MNIST labels yield 9.34%
clean-label test accuracy despite 6/6 models reaching
100% training accuracy. The observed memorization thresholds depend on the
optimizer and finite compute, including a non-monotone width outcome.

The agreed reduced scope keeps F1,F2,F3,F5,F6,F7,F8,F9,F10,F11 and diagnoses
D1,D2,D4,D5,D6. F4, the main ReLU comparison, combined regularization arm D,
additional full-grid/sensitivity arms and H2/F12 are excluded. The requested
Fashion-MNIST size extension and a fixed-validation-size check are included.



# Model, objective and backpropagation

For a minibatch with $n$ rows, input dimension $d$, hidden width $m$ and output
dimension $k$, the network is

$$A=XW_1^\top+\mathbf{1}b_1^\top,\qquad H=\tanh(A),\qquad Z=HW_2^\top+\mathbf{1}b_2^\top.$$

Here $X$ has shape $n\times d$, $W_1$ is $m\times d$, $W_2$ is $k\times m$,
and biases are broadcast across rows. The parameter count is

$$p=m(d+1)+k(m+1).$$

Thus synthetic regression has $p=22m+1$, while Fashion-MNIST after PCA has
$p=75m+10$. Adding a zero-output-weight hidden unit preserves an existing
function, so the unregularized function classes are nested with width. This
existence statement does not guarantee that SGD finds the best function.
A student of width 16 can express the 16-unit teacher; narrower students may
still approximate it. Parameter counting alone does not guarantee interpolation.

Regression minimizes half-MSE and optional L2 weight decay:

$$\mathcal{L}=\frac{1}{2n}\|Z-Y\|_F^2+
\frac{\lambda}{2}(\|W_1\|_F^2+\|W_2\|_F^2).$$

For classification, $P=\operatorname{softmax}(Z)$ and the data term is
$-n^{-1}\sum_{i,c}Y_{ic}\log P_{ic}$. The implementation uses stable log-softmax.
Biases are not penalized. Reported regression MSE is twice the unpenalized
half-MSE objective. Reported classification CE excludes the penalty.

Let $D_2=(Z-Y)/n$ for regression, or $(P-Y)/n$ for classification. Then

$$D_1=(D_2W_2)\odot(1-H^2),$$

$$\nabla_{W_2}\mathcal L=D_2^\top H+\lambda W_2,\quad
\nabla_{b_2}\mathcal L=\sum_i D_{2,i},$$

$$\nabla_{W_1}\mathcal L=D_1^\top X+\lambda W_1,\quad
\nabla_{b_1}\mathcal L=\sum_i D_{1,i}.$$

These expressions match the shared NumPy implementation. The complete
line-by-line derivation remains in `02_model_and_backprop.md`. Glorot
initialization is motivated by [Glorot and Bengio (2010)](https://proceedings.mlr.press/v9/glorot10a.html).

For $y=f_*(x)+\epsilon$, independent zero-mean test noise gives

$$\mathbb E[(\hat f(x)-y)^2]=\mathbb E[(\hat f(x)-f_*(x))^2]+\sigma^2.$$

The population excess risk is MSE minus the noise variance. An empirical
finite-test estimate need not obey the population lower bound exactly.


# Gradient verification

Central finite differences use step 0.00001 on a small network ($d=5,m=3,n=4$),
for regression and classification, with and without L2. Both stacked and each
parameter-block relative errors must be below 0.0000001. All 160 baseline
checks pass; maximum parameter-block error is approximately 3.3e-10.

| Task | Activation | Max stacked error | Checks passed |
|---|---|---|---|
| regression | tanh | 1.55e-10 | 40/40 |
| regression | relu | 1.85e-11 | 40/40 |
| classification | tanh | 6.22e-11 | 40/40 |
| classification | relu | 3.49e-11 | 40/40 |

![Step-size reliability study: largest stacked error across draws.](figures/P_gradcheck.png){width=95%}


The measured float64 central-difference safe window covers steps from 0.0001
to approximately 0.000000316. Float32 round-off prevents the same tight tolerance.
ReLU checks reject perturbations crossing an activation kink. Planted bugs test
what the checker detects; a dropped regularizer is unidentifiable when lambda
is zero, and optimizer/minibatch bugs require separate tests. The checker is
necessary evidence for the derivatives, not a proof of the whole pipeline.



# Experimental design and statistical protocol

The synthetic teacher is fixed for the entire project: 16 tanh units, $d=20$,
Gaussian inputs and Gaussian target noise with signal-to-noise variance ratio 10.
Fashion-MNIST has ten classes. Images are standardized and reduced to 64 PCA
components, with all preprocessing fitted on the selected training sample only.
Validation uses 1000 synthetic samples or 5000 training images; official held-out
sets contain 20000 synthetic samples and 10000 Fashion-MNIST images.

Each configuration uses three data seeds and two initialization/minibatch-order
seeds. Initializations are averaged within a data seed first. A plotted SD is
the sample SD of those three data-seed means, not a confidence interval.
For paired differences $d_1,d_2,d_3$, the exploratory 95% interval is

$$\bar d\;\pm\;t_{0.975,2}\frac{s_d}{\sqrt{3}},\qquad t_{0.975,2}=4.30265.$$

There are three independent data replications, not six. No multiplicity
correction is implied. The shared statistical module also implements separate
initialization spread and bootstrap resampling at the data-seed level.

Main tanh runs use SGD momentum 0.9, batches of 64 and constant learning rates
chosen per task/width from a validation-only 50-epoch pilot. Those rates are
reused across sample sizes. Selected baselines and penalties are committed
before test evaluation. The original studies are preserved. The additional
completion studies reuse an already-used holdout and are exploratory, not a
new independent confirmatory test. Their own choices and training digests are
still committed before their evaluator run.

Strict convergence requires both relative training-objective improvement below
0.0001 over 50 epochs and full-gradient norm below 0.001 times initialization.
A stopping cap is never labelled convergence. If $C=nm(2d+3k)$ is one full
training gradient pass, SGD's recorded matrix-product cost after $E$ epochs is
$C(1+2E)$. Full-batch GD reuses the preceding gradient and costs $C(1+E)$.
This proxy excludes validation, fit-monitoring forwards, scalar operations,
checkpoint I/O and the ridge cubic solve; elapsed fit time is reported separately.


# Width and training size against baselines

The four comparisons change width or training size separately. Full-precision
means, SDs and paired baseline comparisons remain in the numerical summaries.




![Synthetic width sweep, n=1000. Train fit and test prediction give different conclusions.](figures/P_width_synthetic.png){width=95%}


At width 256, test MSE is 0.1436, versus random features 0.0897 and ridge
0.0856. Narrow random-feature errors extend to 0.5394 and are therefore listed
in the detailed baseline table rather than compressing this figure's useful
scale. Widening reduces training error but does not ensure better generalization.




![Fashion-MNIST width sweep, n=1000, with identical sampled data and train-fitted preprocessing.](figures/P_width_fmnist.png){width=95%}


The highest observed network mean is 79.7617% at width 256, versus logistic
78.60%. Training reaches 100%, leaving a sizeable generalization gap. Means
alone do not establish a clear accuracy advantage. Random features reuse the
network's rate without an independent pilot, which limits feature-learning claims.




![Synthetic size sweep, width 64. The middle observation is retained.](figures/P_size_synthetic.png){width=95%}


Network test MSE is 0.1442, 0.1753 and 0.0567 at n=100,1000,10000. The curve
is not monotone on these points. At n=10000 it is below ridge's 0.0835.
Three points do not establish a scaling law or an exact crossover. Larger n
also changes per-epoch cost and can reach the compute ceiling earlier.




![The separately frozen Fashion-MNIST sample-size extension, width 64.](figures/P_size_fmnist.png){width=95%}


Accuracy is 73.4250%,79.0917%,81.2400%,82.7533% at n=300,1000,3000,10000.
Network test CE falls from 1.0471 to 0.7720 across endpoints. The accuracy gain
is 9.3283 percentage points, exploratory paired 95% interval [8.0962,10.5605].
The 10000-image model uses 399 epochs under the MAdd ceiling, versus 1000 at
smaller sizes. PCA is refitted at each n, so the result concerns the fitted
pipeline. Original main-network convergence is 0/72, and this extension is 0/24.


# Regularization: weight decay and early stopping

A is unregularized. B uses validation-selected L2. C uses patience 20 and
restores the best validation checkpoint, even if the maximum budget arrives
first. Four lambda candidates are run with six seeds each at the same limits
as the final study. Selected B checkpoints are reused rather than retrained.


| Cell | A test loss | B test loss | C test loss |
|---|---|---|---|
| Syn overfit | 0.1195 $\pm$ 0.0161 | 0.1149 $\pm$ 0.0092 | 0.1055 $\pm$ 0.0052 |
| Syn balanced | 0.1753 $\pm$ 0.0213 | 0.0780 $\pm$ 0.0027 | 0.0843 $\pm$ 0.0005 |
| FM overfit | 1.1103 $\pm$ 0.0536 | 0.8213 $\pm$ 0.0671 | 0.7692 $\pm$ 0.0394 |
| FM balanced | 0.8925 $\pm$ 0.0230 | 0.5946 $\pm$ 0.0119 | 0.6171 $\pm$ 0.0120 |

Synthetic losses are MSE and Fashion-MNIST losses are CE. Entries show mean
and one data-seed SD. They are not pooled across tasks or cells.




![synthetic overfitting: unpenalized train and validation losses.](figures/P_reg_synthetic.png){width=95%}





![synthetic overfitting: how the arms change squared weight norms.](figures/P_norm_synthetic.png){width=95%}





![synthetic paired test-loss effects, B/C minus A.](figures/P_reg_effect_synthetic.png){width=95%}





![fmnist overfitting: unpenalized train and validation losses.](figures/P_reg_fmnist.png){width=95%}





![fmnist overfitting: how the arms change squared weight norms.](figures/P_norm_fmnist.png){width=95%}





![fmnist paired test-loss effects, B/C minus A.](figures/P_reg_effect_fmnist.png){width=95%}



B's penalized training objective is converted back to unpenalized loss before
comparing it with validation. The full F5 figures preserve individual paths
and C checkpoint markers. In the report-sized mean plots, each arm stops at
common run coverage. C's selected epoch and training work are different
quantities. A validation stop does not imply full-gradient convergence.

The eight paired intervals are exploratory with only three independent data
replications and no multiplicity correction. An interval crossing zero does
not establish a difference; it does not prove an effect exactly zero.


# Memorization versus learning

The original M5 grid and validation records remain unchanged. New matched
true/random-target studies supply held-out F7/F8 because original M5 models
were not available as tracked checkpoints. Rates, seeds and budget limits are
matched within the new comparisons. Only training targets are randomized.




![Synthetic n=1000: ability to fit true and fully randomized targets.](figures/P_mem_train.png){width=95%}





![The same models evaluated on clean held-out targets.](figures/P_mem_test.png){width=95%}



A fitted regression model crosses training MSE below 1% of its realized
training-target variance at some epoch. A classification fit reaches 100%
training accuracy. These definitions concern fitting, not strict convergence.
Training labels can be memorized while clean-label test prediction remains poor,
consistent with the distinction investigated by [Zhang et al. (2017)](https://arxiv.org/abs/1611.03530).

For Fashion-MNIST, clean-label test accuracy changes from
79.76% at rho=0 to
9.34% at rho=1.
Random replacement can coincidentally reproduce the old label, so rho is a
replacement fraction rather than a guaranteed fraction of incorrect labels.




![Fashion-MNIST width 256,n=1000: first fit and clean-label generalization.](figures/P_rho_fmnist.png){width=95%}



\Needspace{17\baselineskip}

## Selected weight decay on fully randomized targets

E4.3 reuses each clean-validation-selected penalty at rho=1. The unregularized
and regularized models share target randomization and seed pairs. All 24
unregularized models reach fit; none of the 24 selected-L2 models reaches the
criterion within budget. This finding concerns these penalties and budgets,
not the impossibility of memorization.

| Cell | Arm | Lambda | Fits | Clean test loss |
|---|---|---|---|---|
| Syn overfit | A | 0 | 6/6 | 0.7725 |
| Syn overfit | B | 0.01 | 0/6 | 0.8168 |
| Syn balanced | A | 0 | 6/6 | 1.7360 |
| Syn balanced | B | 0.01 | 0/6 | 0.6133 |
| FM overfit | A | 0 | 6/6 | 4.7864 |
| FM overfit | B | 0.1 | 0/6 | 2.6734 |
| FM balanced | A | 0 | 6/6 | 5.8756 |
| FM balanced | B | 0.01 | 0/6 | 3.1708 |

Time-to-fit statistics condition on reaching fit. Non-fitting runs are censored,
not assigned zero. Times exclude preprocessing but include the observed checks;
they depend on CPU load and are not a hardware-independent cost measure.


# Compute budgets, convergence and controlled diagnoses

M2 compares two fixed SGD ceilings with a separately tuned full-batch GD study
at synthetic n=1000. Its 114-model freeze is preserved. GD converges for 8/30
networks and all six iterative linear models; wider GD configurations remain
capped. Changing GD/SGD also changes rate, momentum and stopping.




![M2 width comparisons under different compute and optimization settings.](figures/P_compute_budgets.png){width=95%}



At width 64, extra SGD compute changes mean training MSE from
0.03055 to 0.00584, but test MSE from
0.09403 to 0.15921. This separates progress
on training optimization from generalization. D2 also uses a validation-selected
rate treatment (0.003) and an equal-compute widening
control. The complete per-run caps and MAdds are retained.


| Case | Hypothesis | Intervention | Negative control |
|---|---|---|---|
| D1 | Synthetic width-4 student | Widen to 16/32 | Extra epochs/data |
| D2 | Too little optimization | More compute / tuned rate | More width at low compute |
| D4 | Synthetic overfitting | Regularize / more data | Extra epochs |
| D5 | Fashion-MNIST width-2 layer | Widen to 16 | Extra epochs |
| D6 | Fashion-MNIST overfitting | Regularize / more data | More width |



![D1 paired changes: the intervention and negative controls are examined together.](figures/P_D1.png){width=95%}





![D2 paired changes: the intervention and negative controls are examined together.](figures/P_D2.png){width=95%}





![D4 paired changes: the intervention and negative controls are examined together.](figures/P_D4.png){width=95%}





![D5 paired changes: the intervention and negative controls are examined together.](figures/P_D5.png){width=95%}





![D6 paired changes: the intervention and negative controls are examined together.](figures/P_D6.png){width=95%}



D1 widening lowers test MSE, while its extra-step/data intervals include zero.
D5 widening improves test accuracy from 36.3% to 72.9%, but its CE change
interval includes zero. Two hidden units can feed ten logits, so class count
alone does not prove a bottleneck. New D4/D6 effects must likewise be read
with their negative controls, training gradients and recorded stopping reasons.

A beneficial intervention is not proof of a unique cause. Capped optimization,
rate choices and changed work per epoch can confound representation claims.
D2 targets training fit; the other plotted cases use held-out MSE or accuracy.
The full F10 numerical table includes both train and test changes.


# Memorization threshold as a capacity ruler

M5 defines the first passing tested width by fitting randomized regression
targets in at least five of six paired runs. It searches six widths at n=100,
300,1000 under a common 4,414,208,000-MAdd ceiling. All 108 attempts finish
without numerical failure. The grid is checked beyond bisection to expose
non-monotone pass/fail outcomes.

| n | Observed bracket | First passing width | Non-monotone |
|---|---|---|---|
| 100 | [1, 4] | 4 | no |
| 300 | [4, 16] | 16 | no |
| 1000 | [32, 64] | 64 | yes |

![Original M5 bracket-based H1 figure, regenerated from its saved threshold summary.](figures/F11.png){width=95%}


At n=1000, width 64 fits in all six runs while width 256 fits in none under
that ceiling. Wider models receive fewer updates. Thus this is an optimizer-
and budget-conditioned first-passing-grid estimate, not a pure architectural
capacity theorem. The bracket midpoints (2.5,10,48) give descriptive slope
0.04659, compared with $1/22=0.04545$. Endpoint choices give slope range
[0.03027,0.06291]. Three coarse brackets and the reversal do not establish a
linear threshold law. Double-descent discussions motivate further study
[Belkin et al. (2019)](https://arxiv.org/abs/1812.11118), but H2/F12 is dropped
here and no universal peak or curve collapse is claimed.


# Limitations and conclusions

The completion study has 234 selected final attempts and
stopping outcomes {'max_budget': 210, 'early_stopping': 24}. These outcomes include validation stopping
and capped paths, not just strict convergence. Original M3 has 0/72 main networks
and 0/24 size-extension networks satisfying both convergence conditions.

The fixed-validation-size check changes synthetic validation from 1000 to 200
at n=1000,width64, retaining all training settings and six seed pairs. Maximum
absolute test-MSE change is 0. Validation does
not update this unregularized model; this is an isolation check, not evidence
that tuning or early stopping is insensitive to validation size.

Only three independent training samples support intervals. The synthetic teacher
is one fixed realization; Fashion-MNIST uses compressed, train-fitted PCA.
Random features have no separate rate pilot. Additional completion experiments
reuse the official test set after earlier study inspection, so their conclusions
are exploratory. Time-to-fit depends on CPU load, and the MAdd measure is a
specified gradient-matrix-product proxy rather than all executed instructions.

Across the retained scope, better fitting does not ensure generalization;
regularization effects depend on the cell; fitting randomized assignments differs
from learning a population relationship; and optimization evidence is necessary
before accepting a representation-only diagnosis. Negative and uncertain
findings are part of the result rather than reasons to alter the tested design.


# Appendix: choices, provenance and reproduction

## Selected regularization settings

| Cell | Training n | Width | Selected lambda |
|---|---|---|---|
| Syn overfit | 100 | 256 | 0.01 |
| Syn balanced | 1000 | 64 | 0.01 |
| FM overfit | 300 | 256 | 0.1 |
| FM balanced | 1000 | 64 | 0.01 |

Patience is 20. The original task/width learning rates are reused, except D2
explicitly compares its base rate with the frozen low-budget validation choice.

## Paired regularization intervals

| Cell / method | Test-loss change | 95% paired interval |
|---|---|---|
| Syn overfit / B | -0.00462 | [-0.02723, 0.01800] |
| Syn overfit / C | -0.01396 | [-0.04113, 0.01320] |
| Syn balanced / B | -0.09729 | [-0.15061, -0.04396] |
| Syn balanced / C | -0.09101 | [-0.14383, -0.03818] |
| FM overfit / B | -0.28904 | [-0.45117, -0.12691] |
| FM overfit / C | -0.34118 | [-0.40337, -0.27900] |
| FM balanced / B | -0.29797 | [-0.32811, -0.26783] |
| FM balanced / C | -0.27541 | [-0.31585, -0.23496] |

## Evaluator freezes

| Study | Models scored | Freeze commit prefix |
|---|---|---|
| M2 | 114 | e32ef993930f |
| M3 original | 240 | e103591766be |
| M3 size extension | 96 | 5429bcc13189 |
| Completion | 234 | d68bd1153814 |
| Validation-size check | 6 | f1292ad0fa3b |

Full digests, timestamps, source versions and test checksums are retained in
those audit/manifests. Original M5 H1 is training-side evidence and has no
invented test evaluation; the new matched study supplies held-out F7/F8.
Original raw runs, including failed pilots, are preserved. Model checkpoints,
downloads and PCA caches remain local and ignored by Git.

## Full hyperparameters and per-run outcomes

The [run index](project_run_index.csv) contains every final frozen model and
original M5 record, with its complete config, data/init seeds, learning rate,
penalty, training cap, budget, actual stopping outcome, selected epoch and
held-out metrics where available. It includes the original separate studies;
empty test fields for historical M5 are intentional. The immutable selection
log is `analysis/selection_log.md`; all pilot attempts remain in raw results.

## Scope and contributions

The plan assigns M1 theory/core and D2/final assembly, M2 shared infrastructure
and budgets/test custody, M3 capacity and D1/D5, M4 regularization/statistics and
D4/D6/E4.3, and M5 memorization/H1. Completion integrates the published work and
adds the remaining regularization/statistics/diagnoses, matched held-out models,
reproduction and final assembly. Commit history distinguishes these changes.
H2/F12 and the explicit full-plan extras are excluded rather than incomplete.

## Reproduction

Install the base and report dependencies, then regenerate retained figures,
measured sections and this report from the already-scored records:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-report.txt
python -m analysis.finalize_project
```

The report PDF uses the installed pdflatex engine and the checked-in minimal
LaTeX template. `python -m analysis.figures` reproduces retained figure outputs;
F4/F12 requests report their scope exclusion. Reproduction reads saved metrics,
not downloaded test datasets or model checkpoints. Training-stage commands and
separate freeze/evaluation gates are documented in the completion runbook.
Selection commands intentionally refuse to retune already-scored studies.

\Needspace{14\baselineskip}

## References

- Glorot, X. and Bengio, Y. (2010). [Understanding the difficulty of training deep feedforward neural networks](https://proceedings.mlr.press/v9/glorot10a.html).
- Zhang, C., Bengio, S., Hardt, M., Recht, B. and Vinyals, O. (2017). [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530).
- Belkin, M., Hsu, D., Ma, S. and Mandal, S. (2019). [Reconciling modern machine learning practice and the bias-variance trade-off](https://arxiv.org/abs/1812.11118).
- [Fashion-MNIST publisher data and checksums](https://github.com/zalandoresearch/fashion-mnist).
- The checked-in project plan, frozen selection logs and actual numerical records provide the experiment-specific evidence in this report.
