# Final project deliverables

- [Complete report PDF](project9_final_report.pdf), [Markdown source](REPORT.md), [LaTeX source](project9_final_report.tex).
- [Editable group presentation](slides/project9_final.pptx): 22 slides with speaker notes, nine native charts and eleven native-table owner slides.
- [M3 presentation](slides/m3_capacity.pptx): the separate capacity-focused deck.
- [M4 presentation](slides/project9_m4_regularization.pptx) and [viva guide](../docs/m4_viva.md): the teammate's regularization/statistics contribution.
- [Complete run index](project_run_index.csv): 816 frozen/original-M5 records with full hyperparameters, actual stopping/costs and available test metrics.
- [Final validation summary](project_validation.json) and [environment](environment.json).
- [Reproduction/training runbook](../docs/project_completion_runbook.md).

The complete report covers all retained reduced-scope studies. H2/F12, F4 and
other explicitly dropped full-plan extras are excluded, not pending.

## Measured section reports and numerical summaries

- [Model/backpropagation derivation](02_model_and_backprop.md).
- [Gradient verification](03_gradient_verification.md).
- [Capacity, baselines and D1/D5](05_capacity.md), [numerical source](m3_summary.json).
- [Fashion-MNIST training-size extension](05b_fmnist_size.md), [numerical source](m3_fmnist_size_summary.json).
- [Regularization: A/B/C and paired effects](06_regularization.md).
- [Historical M5 validation-side results](07_randomized_targets.md).
- [Matched held-out memorization and E4.3](07b_heldout_memorization.md).
- [M2 compute budgets](08_compute_budgets.md).
- [All retained diagnoses and controls](08b_diagnoses.md).
- [H1 memorization thresholds and scope limits](09_memorization_threshold.md).
- [Completion numerical source](project_completion_summary.json) and [validation-size check](validation_sensitivity_summary.json).

`python -m analysis.finalize_project` rebuilds the report and paper figures from
saved metrics. `python -m analysis.figures` regenerates F1,F2,F3,F5,F6,F7,F8,F9,F10,F11.
The original member reports describe separate freezes; the assembled report
connects them without pooling unrelated replications or inventing old test metrics.
