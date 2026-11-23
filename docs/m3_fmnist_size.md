# Fashion-MNIST training-size extension

## Design recorded before the new runs

This additional experiment completes the fourth dataset/variable combination:
Fashion-MNIST performance against training size, with hidden width fixed at 64.
It is E2.2 extended to the real dataset, **not D1 or D5**. The original reduced
study and its 792 attempts, 240-model freeze and evaluation audit remain intact.

The user requested this extension on November 23, 2026. It extends the agreed
two-day scope, which omitted the Fashion-MNIST size sweep. Its design is
`experiments/configs/m3_fmnist_size.yaml`:

- Sizes: 300, 1000, 3000 and 10000 training images; width 64, tanh, momentum
  SGD 0.9, batch size 64, no early stopping and no network weight decay.
- Three data seeds (0,1,2), two initialization/order seeds (0,1) per cell.
- The existing network learning rate selected at n=1000, width 64 is reused
  for every size. It is not retuned after seeing test results.
- Models: learned-feature network, random features using the same network
  rate, validation-tuned logistic regression, and a constant-label reference.
- Logistic regression at n=1000 reuses its frozen original rate and penalty.
  At the three new sizes, a 50-epoch validation pilot uses the original five
  rates and four penalties, with all six seed attempts required: 360 runs.
- All 96 final models are trained in a separate namespace, including fresh
  n=1000 repetitions. A 1000-epoch cap and the original Fashion-MNIST ceiling
  of 80,936,448,000 training MAdds apply. Different sizes/models may spend
  different amounts of compute or hit different caps; report both.
- Fit standardization and 64-component PCA separately on each training sample.
  Within a data seed, training samples are nested and the 5000 validation
  images remain the same. The fitted representation can change with sample
  size, so this measures the whole train-fitted pipeline's learning curve.
- Report train/test accuracy and cross-entropy, SD over three data-seed means
  after averaging initializations, actual epochs/MAdds and convergence shares.
  Accuracy is not MSE; show cross-entropy alongside it.

This is an exploratory extension after the original test results were known,
using the same official test set. It supplies no new independent holdout.
Freeze and commit all new choices and training digests before the evaluator
opens that test set for these models. Retain every failed pilot attempt.
Do not alter settings in response to extension test results.

## Run

Use one BLAS thread per worker, as in the original M3 runbook:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m experiments.fmnist_size prepare
python -m experiments.fmnist_size pilot
python -m experiments.sweep experiments/generated/m3_fmnist_size/pilot/manifest.json --workers 6 --results results/m3_fmnist_size
python -m experiments.fmnist_size select
python -m experiments.fmnist_size final
python -m experiments.sweep experiments/generated/m3_fmnist_size/final/manifest.json --workers 6 --results results/m3_fmnist_size
python -m experiments.fmnist_size freeze
```

Commit the design, `analysis/m3_fmnist_size_selection.json`, the frozen manifest
`analysis/m3_fmnist_size_frozen_runs.json` and new run records before evaluation.
The original selection log remains committed and unchanged. Then:

```powershell
python test_eval.py --manifest analysis/m3_fmnist_size_frozen_runs.json --audit analysis/m3_fmnist_size_test_audit.json
python -m analysis.fmnist_size
python -m analysis.complete_capacity
```

The extension writes its own report, figure, CSV and JSON. Original F2/F3 and
diagnosis results are not pooled with these repetitions.

## Completed results

All 360 pilot attempts and 96 final fits completed successfully. The freeze
commit is `5429bcc131891e3eaf70cd5d83bfa4a6567cd448`. Network mean test accuracy
rose from 73.4250% at n=300 to 82.7533% at n=10000, and test cross-entropy fell
from 1.0471 to 0.7720. All 24 network fits hit a cap; none met the strict
convergence rule. All 24 fresh n=1000 test results reproduce their corresponding
original M3 values. See [the measured report](../report/05b_fmnist_size.md).

The training records preserve their original code commit and source fingerprint.
Source-provenance hashing now normalizes text line endings and path separators
for Git portability. This metadata fix left every selected hyperparameter and
all 96 final configs unchanged. As with the original runner, rerunning training
under changed source requires a new results namespace; do not overwrite the
retained evidence or its audit. Regenerating analysis uses saved records only.
