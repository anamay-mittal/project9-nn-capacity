# Complete-project runbook

The retained reduced scope is implemented on `project-completion`. The full
width-by-size heatmap F4, main ReLU comparison, raw-pixel sensitivity and H2/F12
are excluded by the recorded scope. The validation-size isolation check is
included. See `project_completion_design.md` for the immutable added design.

## Reproduce the delivered results without retraining

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-report.txt
python -m pytest -q
python -m analysis.finalize_project
python -m analysis.figures
```

`finalize_project` assembles the complete Markdown/PDF report, readable paper
figures and measured section reports. PDF compilation needs `pdflatex`; the
checked-in minimal template avoids automatic TeX package installation. Use
`--no-pdf` if only the numerical/Markdown outputs are needed. All these analysis
commands use saved scored JSON; they do not reopen test data or checkpoints.

The editable group presentation is `report/slides/project9_final.pptx`.
`report/build_project_slides.mjs` builds it with the Artifact Tool runtime and
Presentation skill tools supplied by Codex. Set `M3_NODE_MODULES`,
`M3_PRESENTATION_SKILL`, `M3_RUNTIME_PYTHON` and optionally `M3_BUILD_DIR` and
`M3_FINAL_PPTX`, then run that script with the bundled Node executable. The M3
presentation is kept separately, including its source builder. Presentation
runtime libraries are authoring dependencies, not training dependencies.

## Retrain the added studies in a fresh checkout/output namespace

Do not rerun selection against the delivered scored results. The guards reject
using held-out values to retune the completed study. Preserve the delivered
records; perform a replication in a fresh checkout or explicitly changed output
namespace and record the change. Generated manifests/checkpoints are ignored.

The original execution order was:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m experiments.finish_project initial
python -m experiments.sweep experiments/generated/project_completion/initial/manifest.json --workers 6 --results results/project_completion
python -m experiments.finish_project select
python -m experiments.finish_project later
```

Commit the validation-only choices, driver/design and selection log before
starting the chosen later phase. Then:

```powershell
python -m experiments.sweep experiments/generated/project_completion/later/manifest.json --workers 4 --results results/project_completion
python -m scripts.validation_sensitivity prepare
python -m experiments.sweep experiments/generated/validation_sensitivity/manifest.json --workers 6 --results results/validation_sensitivity
python -m experiments.finish_project freeze
python -m scripts.validation_sensitivity freeze
```

Commit the training JSON, selection inputs and both frozen manifests **before**
the following evaluation commands. `test_eval.py` verifies Git cleanliness of
selection/training evidence, training digests and checkpoint hashes, then
writes metrics and an evaluation audit. Test datasets are never read by trainers.

```powershell
python test_eval.py --manifest analysis/project_completion_frozen_runs.json --audit analysis/project_completion_test_audit.json
python test_eval.py --manifest analysis/validation_sensitivity_frozen_runs.json --audit analysis/validation_sensitivity_test_audit.json
python -m analysis.finalize_project
```

The initial phase contains 264 attempts and the later phase 72. Of these 336,
234 selected final models are frozen/scored; unselected penalty/rate pilots
remain unscored and all unsuccessful attempts remain visible. The six additional
validation-size runs have a separate manifest/audit. Two initializations are
averaged within each of three independent data seeds before uncertainty is
computed. Time-to-fit is conditional on reaching the fit criterion; missing fits
are censored, never assigned zero time. Completion holdout comparisons are
exploratory because earlier project stages already inspected that same holdout.

## Evidence map

- M1: `nn/`, gradient study, report sections 2/3; completion adds D2 and assembly.
- M2: shared data/runners/baselines, 114 guarded scored budget models, F9.
- M3: 240 original scored models plus 96 Fashion-MNIST size-extension models;
  width/size on both tasks, D1/D5, original separate presentation/viva guide.
- M4 completion: A/B/C in four cells, validation-only L2 selection, E4.3,
  independent-data statistics, early-stop checkpoint restoration, D4/D6.
- M5: original 108 H1 and 18 Fashion-MNIST validation records; F11. Added
  matched checkpointed runs supply held-out F7/F8 without inventing historical
  checkpoint/test evidence.
- `analysis/*_test_audit.json` and corresponding frozen manifests retain exact
  source/test/training hashes. Old studies retain their own separate freezes.
