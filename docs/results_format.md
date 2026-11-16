# Results-file format (DRAFT — agree in the hour-0 design lock)

One run writes one JSON file to `results/<experiment>/<run_id>.json`. Files are
never edited by hand. Failed or diverged runs are written too, with `status` set.

`run_id` is built from the config so reruns land on the same name, e.g.
`synthetic_n1000_m64_tanh_wd0_rho0_d0_i0`.

```json
{
  "config": { "...": "the full config file, verbatim" },
  "git_commit": "abc1234",
  "data_seed": 0,
  "init_seed": 0,
  "status": "ok",                    // ok | diverged | failed
  "stop_reason": "converged",        // converged | max_budget | early_stopping
  "epochs": 412,
  "madds": 1.2e10,                   // multiply-adds used (cost model, plan 7.1)
  "wall_seconds": 38.5,
  "curves": {                        // one entry per epoch
    "train_loss": [],
    "val_loss": [],
    "grad_norm": [],
    "w1_sqnorm": [],
    "w2_sqnorm": []
  },
  "final": {
    "train_loss": 0.0,
    "val_loss": 0.0,
    "train_metric": 0.0,             // MSE or accuracy
    "val_metric": 0.0,
    "best_epoch": 412,               // early-stopping epoch if used
    "fit_epoch": null,               // first epoch the training set was fitted (Part 4)
    "dead_unit_share": null          // ReLU only
  },
  "test": null                       // filled ONLY by test_eval.py
}
```

Open points to settle: curve logging frequency for long runs, whether weights
are saved (needed by `test_eval.py` and the stretch goal), and file naming.

## M3 consumer requirements

M3's exact additive metric/tag contract is documented in
[the capacity runbook](m3_capacity.md#handoff-contract-for-m2). In particular,
synthetic records carry the fixed teacher's `noise_variance`; regression
`train_metric` and `val_metric` are MSE (not half-MSE); test dictionaries use
`mse`, or `accuracy` and `cross_entropy`. Accuracy is a fraction. A penalized
baseline must expose unpenalized cross-entropy separately from its objective.
Tag linear/constant baselines explicitly and random features with the existing
`random_features` flag.

The sample `run_id` above is only illustrative: it is insufficient for pilots
because it omits LR and budget. Production IDs must distinguish **all config
fields**, including experiment, LR, epoch/compute budget and both seeds.
`experiments.capacity.config_id` supplies a deterministic SHA-256 prefix of
the full sorted config for M3-generated config names.
