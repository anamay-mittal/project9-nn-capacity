> Historical M5 validation-side study. For the final matched held-out F7/F8
> and completed E4.3, see [section 7b](07b_heldout_memorization.md) and the
> [assembled report](REPORT.md). The records described below remain unchanged.

# 7. Randomized labels and targets (M5)

## Question and method

Part 4 asks whether the network can fit training assignments that carry no
input-target relationship, and how increasing the randomized fraction affects
fitting and clean-label generalization. The reduced design assigns E4.1 to a
synthetic regression random-target width sweep at n=1,000, and E4.2 to the
Fashion-MNIST classification rho comparison at width 256. Section 8 uses the
same synthetic task and randomized-target runs at n=100, 300, and 1,000. The
shared runner randomizes only training targets; validation targets remain
clean. Regression targets are sampled from the task target distribution;
classification replacements are uniform random classes. Seeds are paired
across comparable conditions (data seeds 0,1,2; initialization seeds 0,1).

E4.1 reuses Section 8's n=1,000 synthetic runs at widths
{1,4,16,32,64,256}, rho=1; no duplicate training is needed. E4.2 has 18
attempts: width 256, n=1,000, rho in {0,0.5,1}, crossed with all six seed
pairs. It uses the exact-width frozen M3 Fashion-MNIST rate and recorded
80,936,448,000 MAdd ceiling. No M5 learning-rate selection or test-set
evaluation is performed.

For classification, a run fits when its training accuracy reaches 100%. The
M5 timed wrapper records the first such epoch and elapsed training time for
all rho values, including rho=0; it reuses the shared data loader, model,
metrics, and `nn.optim.train`. For regression, the shared runner's fit rule is
training MSE below 1% of the realized randomized training-target variance.
MSE is distinct from the half-MSE objective in the optimization curve. E4.2
generalization is measured on clean validation labels, reported as accuracy.

## Status and limitations

E4.1 is complete through its Section 8 run reuse, and F7 has been generated
from those actual randomized synthetic runs and existing true-target synthetic
results. E4.2 completed all 18 runs (six per rho); all were successful, and
all reached the recorded MAdd/epoch cap. The official training images and
labels were obtained with the publisher-checksummed training loader. No test
files were downloaded or accessed.

The shared M2 runner still only records `fit_epoch` for nonzero rho and does
not record fit elapsed time. M5 therefore used `experiments/m5_timed_run.py`,
which reuses the shared loader, initialization, metrics, and optimizer loop
and adds epoch-level fit timing without changing M2-owned code. Mean fit epochs
were 129.7, 219.5, and 221.2 for rho=0, 0.5, and 1; mean time to fit was 7.79,
13.25, and 12.86 seconds. These are paired runs under this implementation and
hardware; the across-data-seed SDs are 19.1, 33.8, and 19.0 epochs, and 1.34,
1.61, and 1.42 seconds.

Mean clean-label validation accuracy fell from 0.8019 at rho=0 to 0.5276 at
rho=0.5 and 0.0916 at rho=1. Across-data-seed SDs were 0.0093, 0.0188, and
0.0124, respectively. Training accuracy reached 100% in all 18 runs, including
the fully randomized condition, while clean-label validation accuracy at
rho=1 was near the ten-class chance level. This separates memorization of the
training assignments from generalization to clean labels. Initialization
repeats were averaged within each data seed before computing across-data-seed
summaries.

Fit elapsed time starts immediately before the initial model fit check and
excludes Fashion-MNIST download, PCA preprocessing, and model/data setup. It
includes the epoch-level validation and fit checks performed during training.

| rho | Fit runs | Mean fit epoch ± data-seed SD | Mean fit time (s) ± data-seed SD | Clean validation accuracy ± data-seed SD |
|---:|---:|---:|---:|---:|
| 0.0 | 6/6 | 129.7 ± 19.1 | 7.79 ± 1.34 | 0.8019 ± 0.0093 |
| 0.5 | 6/6 | 219.5 ± 33.8 | 13.25 ± 1.61 | 0.5276 ± 0.0188 |
| 1.0 | 6/6 | 221.2 ± 19.0 | 12.86 ± 1.42 | 0.0916 ± 0.0124 |

Each of the 18 attempts used the full 80,936,448,000-MAdd/1,000-epoch
allowance. Raw JSON and checkpoints are in `results/m5/E4.2/` and
`results/m5/checkpoints/E4.2/`. The F8 plot is `report/figures/F8_val.png`;
its grouped numeric data and seed summaries are `report/figures/F8_val.json`.

E4.3 (randomized targets with weight decay) belongs to M4 and is excluded from
M5 code, configs, runs, figures, and conclusions.

F7 and F8 are validation-based figures. F8 plots first-fit time and clean-label
validation accuracy; its data are in `report/figures/F8_val.json`. Test-labeled
figures require authorized scored test metrics; M5 did not download or access
the holdout test split.
