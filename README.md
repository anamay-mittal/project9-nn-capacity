# Project 9: Neural-Network Capacity and Generalization

One-hidden-layer networks written from scratch in NumPy, trained on a teacher–student
regression task (known noise floor) and on Fashion-MNIST. Every claim about capacity or
generalization is backed by a controlled change, repeated over data seeds and init seeds.

The full plan is in [docs/project_plan.pdf](docs/project_plan.pdf). The locked design
choices are in [docs/design_decisions.md](docs/design_decisions.md).

## Setup

```bash
git clone <repo-url>
cd project9-nn-capacity
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
pytest
```

PyTorch is only needed for the one-off autograd cross-check of the gradients
(`pip install -r requirements-dev.txt`). It is never used for training.

## Layout

```
nn/            model.py (forward, loss, backprop), optim.py (SGD, train loop), init.py,
               gradcheck.py, planted_bugs.py (wrong gradients, for testing the checker only)
data/          synthetic.py (teacher, sampling), fmnist.py (load, PCA, splits)
baselines/     ridge.py, logistic.py, random_features.py
experiments/   configs/*.yaml, run.py, sweep.py, bisect_width.py, gradcheck_study.py
analysis/      stats.py, figures.py, selection_log.md
tests/         test_gradcheck.py, test_shapes.py, test_overfit_tiny.py
results/       one JSON per run (never edited by hand)
report/        report source and generated figures
docs/          plan, design decisions, results-file format
test_eval.py   the only script allowed to read the test sets
```

## Status

| Part | State |
|---|---|
| Part 1 core (`nn/`): forward, loss, backprop, init, SGD, training loop, convergence rule | done |
| Unit and integration tests (65 pass, 5 skipped: optional PyTorch and one shape-specific case) | done |
| Gradient-check reliability study, Figure F1, [recipe](docs/gradcheck_recipe.md) | done |
| Report sections [2](report/02_model_and_backprop.md) and [3](report/03_gradient_verification.md) | drafted |
| M3 capacity: pilot, width/size sweeps, baselines, D1/D5, F2/F3 and [measured report](report/05_capacity.md) | complete within the recorded budgets; 792 attempts, 240 frozen models evaluated |
| Shared data, PCA, baselines, runner, checkpoints, compute accounting and guarded test evaluation | implemented to complete M3 |
| M3 [runbook](docs/m3_capacity.md), [viva guide](docs/m3_viva.md), report and editable slides | supplied; see the report and `report/slides/` |
| M2 fixed-compute study and [F9 report](report/08_compute_budgets.md) | complete; 114 evaluated models; integrated into M3's report and presentation |
| M3 additional Fashion-MNIST size sweep, fixed width 64 | complete; 360 pilot attempts and 96 evaluated models; [design](docs/m3_fmnist_size.md), [results](report/05b_fmnist_size.md) |
| Case D2, assembled F10 and final report edit (M1); M4 studies | pending their owners |
| M5 Section 8 threshold grid, H1 analysis and F11 | measured; see [report](report/09_memorization_threshold.md) |
| M5 E4.1, F7 and H1/F11 | synthetic E4.1 reused from measured Section 8 runs; F7 is validation-only |
| M5 E4.2 and F8 | 18 Fashion-MNIST runs complete; F8 reports fit time and clean-label validation accuracy |
| M5 H2/F12 | officially dropped under the reduced scope; an exploratory n=1,000 validation figure is retained as a non-deliverable artifact |

Reproduce Part 1: `pytest`, then `python -m experiments.gradcheck_study` and
`python -m analysis.figures F1`.

Regenerate the completed M3 figures, paired tables and report directly from the
tracked raw results: `python -m analysis.complete_capacity`. This does not
download data, retrain models or open test datasets. The [M3 runbook](docs/m3_capacity.md)
describes training from scratch and the selection-commit gate. Checkpoints,
downloaded images, transformed splits and holdout caches stay local and are
git-ignored. **None of the 72 main network runs met the strict convergence
criterion**; the report treats their rankings as budget-conditioned results.

The M3 report now verifies and relates M2's frozen results without pooling the
two studies. The twelve-slide M3 deck contains nine main slides and three backup slides,
including separate D1/D5 explanations and the completed Fashion-MNIST size extension.
M5's H1 thresholds and validation-side random-label results are integrated. H2/F12
is dropped under the recorded reduced scope. Remaining regularization, diagnosis,
held-out reporting and final assembly are being completed on `project-completion`.
Existing frozen records and selections remain protected.

## Who owns what

| Member | Role | Owns | Part 5 cases |
|---|---|---|---|
| M1 | Theory and core | `nn/`, `tests/`, gradient-check study (plan §3.6), diagnosis panel F10, final report edit | D2 |
| M2 | Infrastructure, test-set custodian | `data/`, `baselines/`, `experiments/run.py`, `experiments/sweep.py`, `test_eval.py`, cost counter, budget runs | budget accounting |
| M3 | Capacity | Part 2 configs and figures, learning-rate pilot | D1, D5 |
| M4 | Regularization and statistics | Part 3 arms, `analysis/stats.py`, `analysis/selection_log.md` | D4, D6 |
| M5 | Memorization and extension | Part 4 runs, `experiments/bisect_width.py`, section 8 figures | none |

Fill in names here once roles are assigned:
M1 = Anamay, M2 = ?, M3 = ?, M4 = ?, M5 = ?

## Working rules

- Work on a branch, open a pull request, run `pytest` before merging. CI reruns the tests on every push.
- Nothing after the hour-6 gate starts until the gradient check passes below 1e-7 and one end-to-end run writes a results file.
- Training code never reads the test sets. Only `test_eval.py` does, and only after `analysis/selection_log.md` is committed.
- Every run is one config file in, one JSON results file out ([docs/results_format.md](docs/results_format.md)). Results files are never edited by hand. Failed or diverged runs are kept.
- Any change to a locked design decision is logged in `docs/design_decisions.md` with its reason.

## Commands (once implemented)

```bash
python -m experiments.run experiments/configs/example.yaml     # one run
python -m experiments.sweep experiments/configs/<sweep>.yaml   # a grid of runs
python -m analysis.figures                                     # regenerate every figure
python test_eval.py                                            # M2 only, after the selection log is committed
```
