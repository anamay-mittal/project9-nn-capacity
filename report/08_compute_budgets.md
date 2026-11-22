# 8. Compute budgets and convergence

![F9. Test excess risk by width, compute budget, and stopping protocol](figures/F9_budgets.png)

## Experimental design

We fit tanh networks on 1,000 synthetic regression examples with widths 1, 4, 16,
64, and 256. Each configuration uses three data seeds and two initialization
seeds per data seed. The fixed-budget groups use minibatch SGD with momentum
at ceilings of 1,111,808,000 and 4,414,208,000 multiply-adds (MAdds). The third
group uses full-batch GD with validation-selected rates and checks for convergence
under the larger ceiling. The two iterative linear SGD references use the same
ceilings as their network groups. The iterative linear GD reference uses the
same high ceiling and convergence rule. All linear fits use ridge penalty
0.01, including the closed-form reference.

Test excess risk is test MSE minus the known noise variance. We average the two
initialization results within each data seed, then average the three data-seed
means. Shading shows one sample standard deviation across those data-seed means.
All successful runs contribute to the plotted means, including runs that hit the cap.

## Width rankings

| Width | Low-budget SGD | High-budget SGD | Full-batch GD | GD runs capped |
|---:|---:|---:|---:|---:|
| 1 | 0.03967 | 0.03930 | 0.03895 | 4/6 |
| 4 | 0.03419 | 0.03478 | 0.03408 | 0/6 |
| 16 | 0.06933 | 0.09097 | 0.06163 | 6/6 |
| 64 | 0.04605 | 0.11124 | 0.06098 | 6/6 |
| 256 | 0.03475 | 0.03471 | 0.03290 | 6/6 |
| Iterative linear | 0.03864 | 0.03816 | 0.03763 | 0/6 |
| Closed-form ridge | 0.03763 | 0.03763 | 0.03763 | n/a |

Width 4 had the lowest observed mean at the low SGD budget. Width 256 had the
lowest mean at the high budget, ahead of width 4 by only 0.00007. These are
descriptive rankings across three data seeds. The larger shift was the reversal
between widths 16 and 64. Width 16 had the highest mean excess risk at the low
budget, while width 64 had the highest mean at the high budget. For width 64,
the larger budget increased training from 201 to 801 epochs. Mean training MSE
fell from 0.03055 to 0.00584 while mean test excess risk rose from 0.04605 to
0.11124. Test excess risk increased for all three data-seed means at this width.

Full-batch GD produced a lower mean excess risk at widths 16 and 64 than
high-budget SGD. Both widths hit the ceiling in all six GD runs. Width 256 had
the lowest GD mean and also hit the ceiling in all six runs. Every width-4 GD
run converged. At width 1, both initializations for data seeds 0 and 1 hit the
cap, while both for data seed 2 converged. The two high-ceiling groups differ in
batching, momentum, learning rate, and stopping rule, so the comparison cannot
isolate the effect of running a convergence check. The converged iterative
linear GD fit closely matched the closed-form ridge reference.

## Compute and stopping outcomes

| Group | Attempts | Converged | Capped | Failed or diverged | Closed form |
|---|---:|---:|---:|---:|---:|
| Low-budget SGD | 36 | 0 (0%) | 36 (100%) | 0 (0%) | 0 (0%) |
| High-budget SGD | 36 | 0 (0%) | 36 (100%) | 0 (0%) | 0 (0%) |
| Full-batch GD | 36 | 14 (38.9%) | 22 (61.1%) | 0 (0%) | 0 (0%) |
| Closed-form ridge | 6 | 0 (0%) | 0 (0%) | 0 (0%) | 6 (100%) |

The [companion table](figures/F9_budgets.csv) reports the actual mean, minimum,
and maximum epochs and MAdds for each width and baseline. It also records
the count and share of every stopping outcome and lists each capped run as a
`data_seed:init_seed` pair. The MAdd counter covers training matrix products,
including gradient checks. The closed-form ridge solve is outside that counter.

Regenerate the figure and table from the saved holdout results with
`python -m analysis.figures F9`.
