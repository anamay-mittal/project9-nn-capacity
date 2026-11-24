# M3 capacity presentation and viva guide

Use the measured tables in `report/05_capacity.md` and `report/m3_summary.json`
for numerical answers. Learning-rate choices are in the committed selection
files. Treat a run marked `max_budget` as capped, even if its loss looks flat.

## Your contribution

My part studies how network width and training sample size affect fitting and
generalization. I implemented the pilot, controlled sweeps, plots and D1/D5
comparisons, and completed the shared data, baseline, checkpoint and evaluation
infrastructure required to run them. I selected hyperparameters using validation
loss, froze the selections before test evaluation, and repeated each cell over
three data samples and two initializations.

Say which shared infrastructure you added; do not attribute another member's
uncompleted report, regularization study or memorization extension to yourself.

## The six experiment groups you explain

| Group | What changes | What stays fixed | Main question |
|---|---|---|---|
| Synthetic width sweep (E2.1) | Hidden width 1,4,16,64,256 | n=1000 | How do fitting and generalization vary with width? |
| Fashion-MNIST width sweep (E2.1) | Hidden width 1,4,16,64,256 | n=1000 | How do accuracy and cross-entropy vary with width? |
| Synthetic size sweep (E2.2) | n=100,1000,10000 | Width 64 | How does regression generalization vary with sample size? |
| Fashion-MNIST size extension (E2.2) | n=300,1000,3000,10000 | Width 64 | How does classification generalization vary with sample size? |
| D1 diagnosis | Widen 4 to 16/32; separately add steps or data | Synthetic setting and narrow-model rate | Does a narrow student show evidence of a representation limitation? |
| D5 diagnosis | Widen 2 to 16; separately add steps | Fashion-MNIST setting and narrow-model rate | Does a very narrow classifier show evidence of a representation limitation? |

The fourth combination is **not D1**. Width/size sweeps describe performance
across controlled settings; D1 and D5 investigate a proposed cause using
interventions and negative controls. Each group includes multiple seeded runs.
Baselines are comparisons within these groups, not additional owned project parts.

The Fashion-MNIST size sweep is an additional user-requested extension beyond
the two-day scope, with its own freeze/audit. See `report/05b_fmnist_size.md` for
its measured results; keep the original study's counts separate.

The PowerPoint presents these groups in slides 3–8, after the research question
and experiment map. Slide 9 closes the main presentation. Slides 10–12 are
backup evidence for compute budgets, paired intervals and baseline values.
D1 and D5 each have their own setup, hypothesis, controlled changes and measured
interpretation. Keep the distinction between descriptive sweeps and diagnoses.

## Network width and parameter count

A hidden unit computes a nonlinear feature of the input. With input dimension
$d$, hidden width $m$, and output dimension $k$, the network is

$$a=W_1x+b_1,\qquad h=\tanh(a),\qquad z=W_2h+b_2.$$

$W_1$ has $md$ weights, $b_1$ has $m$ entries, $W_2$ has $km$ weights and
$b_2$ has $k$ entries. Therefore

$$p=md+m+km+k=m(d+1)+k(m+1).$$

For synthetic regression, $d=20$ and $k=1$, giving $p=22m+1$. Width 64 has
1409 parameters. Fashion-MNIST uses $d=64$ after PCA and $k=10$, so $p=75m+10$;
width 64 has 4810 parameters. Neither $p>n$ nor a large nominal width guarantees
that the optimizer can interpolate the data.

**Why use a nonlinear activation?** Without it, two affine layers collapse to
one: $W_2(W_1x+b_1)+b_2=(W_2W_1)x+(W_2b_1+b_2)$. Widening would not create the
same nonlinear function class. Tanh provides smooth nonlinear features and has
derivative $1-\tanh^2(a)$; large magnitudes can saturate it and reduce gradients.

## Capacity and optimization

**What is capacity?** The range of functions the architecture can express.
Width is an experimental control for that range, not a complete measure of
effective capacity: activation, parameter scale, optimizer and budget also matter.

**Why vary width and n separately?** Changing both would make it unclear whether
an improvement came from a richer model or more information. Our width sweep
holds n=1000; the synthetic size sweep holds m=64.

**What is the difference between representation and optimization error?** A
representation limitation means no sufficiently good function is available in
the chosen model class. An optimization limitation means training did not reach
a good available solution. Large training error alone cannot distinguish them.

**Does width 16 guarantee success on the 16-unit teacher?** It can express the
teacher by using the teacher's parameters. This is an existence claim, not a
guarantee of SGD recovery. Width below 16 may still approximate the teacher well
on this distribution or sample.

**Why tune learning rate by width?** The same rate can be stable and useful at
one width but ineffective at another. A fixed arbitrary rate could confuse
optimization with capacity. We freeze one rate per task/width from a common
50-epoch validation pilot and reuse it across n.

**Can the pilot be misleading?** Yes. A rate that performs well at 50 epochs
may not be best at 1000. This is a documented limitation, not a reason to retune
after inspecting test results.

## Noise floor and excess risk

Synthetic targets follow $y=f_*(x)+\epsilon$, where the teacher function is
$f_*$, $E[\epsilon\mid x]=0$, and $E[\epsilon^2\mid x]=\sigma^2$. For a
predictor $g$, expand the squared error:

$$\begin{aligned}
E[(g(x)-y)^2\mid x]
&=E[((g(x)-f_*(x))-\epsilon)^2\mid x]\\
&=(g(x)-f_*(x))^2-2(g(x)-f_*(x))E[\epsilon\mid x]+E[\epsilon^2\mid x]\\
&=(g(x)-f_*(x))^2+\sigma^2.
\end{aligned}$$

The cross term vanishes because the noise has zero conditional mean. Averaging
over x shows that the best population MSE is $\sigma^2$ and excess risk is
$R(g)-\sigma^2$. A finite test-set estimate can be slightly negative after
subtracting the known noise variance; population excess risk is nonnegative.

For example, let $f_*(x)=2$ and let independent noise be +1 or -1 equally often.
Predicting 2 gives squared errors 1 and 1, mean 1: the noise floor. Predicting
3 gives squared errors 0 and 4, mean 2: excess risk 1. The corresponding
half-MSE objectives are 0.5 and 1. Never label half-MSE as MSE.

**What does SNR=10 mean?** The teacher-output variance divided by noise variance
equals 10 using a fixed independent calibration sample. It does not mean every
observed target is ten times its noise realization.

## Baselines

**Why a linear baseline?** It tests whether the additional nonlinear model class
helps compared with a simpler predictor using the same splits and preprocessing.
We use closed-form ridge for regression and L2 multinomial logistic regression
for classification. Their penalties come from validation data.

**Why random features?** Freeze $W_1,b_1$ at initialization and train only the
output layer. A gap to the full network is evidence associated with learning
hidden features, subject to the baseline's optimization quality. Our random
features reuse the network pilot rate; they do not have a separate LR pilot.

**Why compare unpenalized metrics?** Weight decay adds a penalty to the training
objective. Comparing penalized objectives across different penalties confounds
prediction quality with the penalty. Test MSE, accuracy and cross-entropy exclude it.

**Can the linear model win?** Yes. A simpler model can estimate its parameters
more reliably from a small sample. Whether and where the network overtakes it
is an observed result, not an assumption.

## Validation and test isolation

Training data determine parameter updates. Validation data determine tuning
choices. Test data estimate the performance of frozen choices. Repeatedly
choosing settings from test accuracy makes the test sample part of selection.

Our evaluator requires committed selection files and a frozen-run manifest,
checks every training digest and checkpoint checksum, then opens the holdouts.
Training code cannot request the official Fashion-MNIST test split through its
normal loader. Synthetic validation and test samples use separate random streams.

**Why fit PCA on training data only?** The mean, scale and principal directions
are estimated parameters. Fitting them using validation or test images would
let held-out information influence the representation. Each run's checkpoint
stores its training-fitted transform for later test evaluation.

## Repetition and uncertainty

Data seed controls the sampled training/validation split. Initialization seed
controls starting weights and minibatch order. For each data seed, average the
two initialization results first. Then report the mean and sample SD of the
three data-seed means. There are three independent data replications, not six.

For a paired comparison, subtract method B from A within each data seed,
giving differences $d_1,d_2,d_3$. The mean and 95% t interval are

$$\bar d=\frac{d_1+d_2+d_3}{3},\qquad
s_d=\sqrt{\frac{\sum_{j=1}^3(d_j-\bar d)^2}{2}},\qquad
\bar d\pm4.30265\frac{s_d}{\sqrt3}.$$

The 4.30265 factor is the two-sided 95% Student-t critical value with two
degrees of freedom. Figure shading is **one data-seed SD**, not this confidence
interval. The reported exploratory comparisons have no multiple-comparison
correction, and three samples produce uncertain estimates.

## Convergence and compute

The rule requires both less than 0.01% training-loss improvement over 50 epochs
and a full-training gradient norm below 0.001 of its initial norm. Reaching an
epoch or compute limit means the run is capped. A decreasing loss, a flat-looking
curve or high accuracy alone does not establish convergence.

One forward/backward call uses $m(2d+3k)$ training matrix-product MAdds per
example. It includes $md$ for the first forward matrix product, $mk$ for the
output, $mk$ for the output-weight gradient, $mk$ for propagating the hidden
error, and $md$ for the first-layer gradient. Initial and per-epoch full-gradient
checks also count; validation and scalar operations are excluded from this proxy.

For $n$ training examples, write $C=nm(2d+3k)$ for one full-data
forward/backward pass. After $E$ epochs, SGD uses $C(1+2E)$: one initial
check, then one training pass and one full-gradient check per epoch. Full-batch
GD reuses the gradient from the preceding check, so it uses $C(1+E)$.
M2 corrected this GD accounting. M3 uses SGD, and all 678 historical iterative
M3 attempts retain the same recorded compute under the corrected counter.

Equal epoch caps do not imply equal compute, because width and n affect cost.
Our Part 2 results have both an epoch cap and a task-specific MAdd ceiling.
They do not establish an equal-spent-compute ranking for all widths.

## D1 and D5

**D1:** compare a width-4 synthetic student with widths 16 and 32. Additional
steps and more data for the narrow student are negative controls. Widening
should help a genuine representation limitation after optimization is ruled out.

**D5:** compare Fashion-MNIST widths 2 and 16, with additional training for width
2. Two hidden units can feed ten output logits, so “2 is less than 10” is not
a proof that the model cannot classify ten classes.

Diagnostic variants hold the narrow model's learning rate fixed. If this rate
is unsuitable for a wider variant, that is an optimization confound to discuss.
The fixed epoch budgets isolate the intervention but do not certify convergence.
Use the paired differences, gradient traces and controls together. If the
evidence cannot rule out optimization, say **the diagnosis is inconclusive**.

## Questions about disappointing results

**What if wider networks perform worse?** Check their training fit, selected
rate, convergence and uncertainty before invoking overfitting. Width alone
does not determine the explanation.

**What if no clean crossover appears?** Report the observed grid and intervals.
Do not invent an unmeasured crossover or change settings using test results.

**What if double descent does not appear?** This reduced grid is not the dense
threshold experiment. H2/F12 was dropped from the final reduced scope. M5's measured H1 brackets
are available, but this project makes no double-descent conclusion.

**How does M3 fit into the final project?** The group report integrates the
regularization, memorization, H1 and F10 studies. M3 owns the four capacity
comparisons and D1/D5. H2/F12, the raw-pixel check and additional seeds beyond
the reduced scope are excluded.

## Measured findings to remember

These figures describe the frozen 50-epoch tuning pilot and the recorded main
budgets. They do not establish what a different optimizer or longer budget would do.

* **Synthetic width sweep, n=1000:** increasing m from 1 to 256 reduced mean
  training MSE from 0.0837 to 0.0017 but increased test MSE from 0.0874 to
  0.1436. Better fitting did not imply better generalization.
* **Synthetic size sweep, m=64:** test MSE was 0.1442, 0.1753 and 0.0567 at
  n=100, 1000 and 10000. The middle point matters: the measured curve was
  not monotonically decreasing. At n=10000 the network beat ridge's mean
  MSE 0.0835; actual training work and stopping limits also differed across n.
* **Fashion-MNIST width sweep:** the highest observed network mean test
  accuracy was 79.76% at m=256; logistic regression gave 78.60%. These means
  alone do not establish a statistically clear accuracy advantage.
* **D1:** widening 4 to 16 lowered test MSE by 0.01832, with paired 95% CI
  [-0.01937,-0.01728]. More steps and more data had intervals including zero.
  This supports a width limitation, but the strict convergence check remains unmet.
* **D5:** widening 2 to 16 improved training CE from 1.2611 to 0.2144 and
  test accuracy from 36.3% to 72.9%. Mean test CE rose from 1.4693 to 1.5880;
  its difference interval included zero. Explain both decision accuracy and
  the probability-sensitive loss.
* **Convergence:** zero of the 72 main network runs met both strict criteria.
  Say: "These are finite-budget comparisons. We report the stopping failures
  and limit capacity-only conclusions accordingly."
* **Additional Fashion-MNIST size sweep, m=64:** test accuracy was 73.4250%,
  79.0917%, 81.2400% and 82.7533% at n=300,1000,3000,10000. Network test CE
  fell from 1.0471 to 0.7720 across the endpoints. The paired accuracy gain
  was 9.3283 percentage points, with exploratory 95% CI [8.0962,10.5605].
  The n=10000 network used 399 epochs under the MAdd ceiling; smaller-size
  networks used 1000. None of these 24 additional network runs converged.
  PCA is refitted on each training sample, so this is a fitted-pipeline learning
  curve. At n=10000 the network had higher accuracy than logistic regression
  (81.4767%) but higher CE (0.7720 versus 0.5271); distinguish correct decisions
  from the quality of the predicted probabilities.

The study contains 792 retained attempts: 360 network pilot, 192 baseline pilot
and 240 final attempts. One network pilot diverged and remains in the evidence;
all final attempts completed without training failures. Test evaluation followed
the committed selection freeze recorded in `analysis/m3_test_audit.json`.
The separate size extension adds 360 successful baseline pilot attempts and
96 successful final fits, with its own `analysis/m3_fmnist_size_test_audit.json`.
Keep those counts and their freeze commits separate when presenting the studies.

## How M2's completed study changes your explanation

M2 adds a separate frozen study of 114 evaluated models at synthetic $n=1000$.
Your original M3 selections, test results and convergence counts stay unchanged.
The comparison table and its verified source are in `report/m3_budget_context.json`
and the M2 budget-context slide of `report/slides/m3_capacity.pptx`.

**Does more compute necessarily improve generalization?** At width 64, M2's
low/high SGD budgets allowed 201 and 801 epochs with the same learning rate
and seed pairs. Mean training MSE fell from 0.03055 to 0.00584, while mean
test excess risk rose from 0.04605 to 0.11124. The paired high-minus-low
test-risk difference was 0.06519, with 95% CI [0.02692, 0.10346]. Here extra
training improved fit while worsening generalization. This finding concerns
that width, dataset and pair of budgets.

**Did M2 solve the convergence issue?** Its full-batch GD runs met the strict
rule for 8 of 30 networks and all 6 linear models: 14 of 36 fits in total.
All six width-4 GD networks converged. This provides useful evidence about
optimization, but it does not establish convergence of M3's original SGD runs,
whose main-network count remains 0 of 72. GD also changes learning rate,
momentum and stopping policy, so its comparison with SGD cannot isolate
training time alone. The GD risk means include capped runs.

**What can you say about H2 now?** M5 measured H1 brackets [1,4], [4,16]
and [32,64] at n=100,300,1000. H2/F12 was officially dropped from the
reduced scope. H1 is a budget-conditioned training threshold, not evidence
that a double-descent generalization peak was measured.
