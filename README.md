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

## Completed project

The retained reduced scope is complete, including the remaining members' studies.
Start with the [final report PDF](report/project9_final_report.pdf), its
[Markdown source](report/REPORT.md), and the
[editable group presentation](report/slides/project9_final.pptx).
The [completion runbook](docs/project_completion_runbook.md) describes reproduction,
training, selection and the committed test-evaluation gate.

| Part | Delivered evidence |
|---|---|
| M1: model, backprop and gradient verification | NumPy core, F1, derivations, measured reliability study; D2 and final assembly integrated |
| M2: shared infrastructure and compute budgets | Data/PCA, baselines, checkpoints, guarded evaluator; 114 scored budget models and F9 |
| M3: capacity | Width and training size on both datasets, baselines, D1/D5, F2/F3; 240 original plus 96 extension scored models |
| M4: regularization and statistics | A/B/C in four cells, validation-selected L2, restored early-stop checkpoints, E4.3, D4/D6, F5/F6 |
| M5: memorization and H1 | Original 108 H1 plus 18 Fashion-MNIST records; F11 and budget-conditioned threshold brackets |
| Matched held-out memorization and F10 | Added checkpointed true/random-target models, final F7/F8, all D1/D2/D4/D5/D6 controls and paired intervals |
| Final completion evidence | 336 attempts, 234 selected final models scored; six additional validation-size models with separate audit |
| Verification | 82 tests passed, 5 optional/shape-specific tests skipped; all retained figures reproduced; artifact checks passed |

The [M3-specific slides](report/slides/m3_capacity.pptx) and
[viva guide](docs/m3_viva.md) remain separate, as do the
[M4-specific slides](report/slides/project9_m4_regularization.pptx) and
[M4 viva guide](docs/m4_viva.md). See the
[report index](report/README.md) for individual sections and numerical summaries.
Original runs, including failed pilots, are preserved. New choices were selected
using validation and committed with training digests before test scoring.
Checkpoints, downloaded data and PCA caches remain local and ignored by Git.

Reproduce the final figures and report from saved scored records:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-report.txt
python -m analysis.finalize_project
python -m analysis.figures
python -m pytest -q
```

PDF generation requires `pdflatex`; `--no-pdf` produces the numerical/Markdown
outputs without it. Analysis does not retrain or reopen test datasets.

Conclusions remain limited by finite optimization: original M3 main networks
meet strict convergence in 0/72 runs, and its Fashion-MNIST size extension in
0/24. Caps, validation stopping and criterion evidence are distinguished in the
new summary. Later studies reuse the earlier holdout and are exploratory.
Uncertainty treats independent data seeds as replications, averaging two
initializations first. H1 has a retained non-monotone width outcome.

F4, the main ReLU comparison, combined regularization arm D, full-grid extras,
raw-pixel sensitivity and H2/F12 are excluded by the recorded reduced scope.
They are not unfinished deliverables. The requested Fashion-MNIST size extension
and fixed-hyperparameter validation-size isolation check are included.

## Who owns what

| Member | Role | Owns | Part 5 cases |
|---|---|---|---|
| M1 | Theory and core | `nn/`, `tests/`, gradient-check study (plan §3.6), diagnosis panel F10, final report edit | D2 |
| M2 | Infrastructure, test-set custodian | `data/`, `baselines/`, `experiments/run.py`, `experiments/sweep.py`, `test_eval.py`, cost counter, budget runs | budget accounting |
| M3 | Capacity | Part 2 configs and figures, learning-rate pilot | D1, D5 |
| M4 | Regularization and statistics | Part 3 arms, `analysis/stats.py`, `analysis/selection_log.md` | D4, D6 |
| M5 | Memorization and extension | Part 4 runs, `experiments/bisect_width.py`, section 8 figures | none |

Member names are not inferred. The table records the original role split; commit
history and the final report identify the completion integration separately.

## Working rules

- Work on a branch, open a pull request, run `pytest` before merging. CI reruns the tests on every push.
- Nothing after the hour-6 gate starts until the gradient check passes below 1e-7 and one end-to-end run writes a results file.
- Training code never reads the test sets. Only `test_eval.py` does, and only after `analysis/selection_log.md` is committed.
- Every run is one config file in, one JSON results file out ([docs/results_format.md](docs/results_format.md)). Results files are never edited by hand. Failed or diverged runs are kept.
- Any change to a locked design decision is logged in `docs/design_decisions.md` with its reason.

## Run and figure commands

```bash
python -m experiments.run experiments/configs/example.yaml
python -m analysis.figures
```

Use the member/completion runbooks for generated sweep manifests and the
explicit frozen manifest required by `test_eval.py`. The delivered selection
must not be rerun against already-scored results to retune hyperparameters.
