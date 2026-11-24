# 9. Memorization threshold as a capacity ruler (M5)

## Definition and search

For each n, m*(n) is the smallest tested hidden width that fits completely
randomized synthetic regression targets in at least five of six paired
data/init-seed runs. The synthetic task has d=20 inputs and one output, so the
parameter count is p=22m+1 and the simple counting estimate is m approximately
n/22. Training fit is the shared runner's condition
`train_mse < 0.01 * Var(Y_randomized)`; the metric is MSE, not half-MSE loss.

The search used rho=1, tanh, minibatch SGD with momentum 0.9 and batch size 64,
widths {1,4,16,32,64,256}, and data seeds 0,1,2 crossed with init seeds 0,1.
Each attempt used the M2 high synthetic ceiling of 4,414,208,000 training
MAdds. Per-width epoch limits were computed from the shared MAdd accounting so
the ceiling could bind at each n. The finite log grid was visited in bisection
order and then fully checked; the latter step detects non-monotone empirical
pass/fail patterns. The bracket is a grid interval, not a precise continuous
threshold.

## Results

| n | Runs by width (fits / 6) | Last failing | First passing | Bracket | Non-monotone? |
|---:|---|---:|---:|---:|---|
| 100 | 1: 0; 4: 5; 16: 6; 32: 6; 64: 6; 256: 6 | 1 | 4 | [1, 4] | no |
| 300 | 1: 0; 4: 0; 16: 6; 32: 6; 64: 6; 256: 6 | 4 | 16 | [4, 16] | no |
| 1,000 | 1: 0; 4: 0; 16: 0; 32: 0; 64: 6; 256: 0 | 32 | 64 | [32, 64] | **yes** |

All 108 attempts completed with status `ok`; none failed or diverged. All reached
their MAdd/epoch cap. The first passing grid widths are 4, 16 and 64 at n=100,
300 and 1,000, respectively. At n=1,000, width 256 failed in all six runs
while width 64 passed in all six. This non-monotonic result is retained rather
than smoothed away. Under the fixed compute ceiling, wider models receive
fewer updates, so the observed threshold is budget- and optimizer-conditioned;
it is not a pure parameter-capacity measurement.

The grid used 476,649,840,000 MAdds and 3,783.9 serial wall-clock seconds
(about 63.1 minutes). Each raw record retains its own exact MAdds, elapsed
time, training/validation metrics and fit epoch.

F11 uses bracket midpoints (2.5, 10, 48) for a through-origin descriptive
slope. The estimated slope is 0.04659, compared with 1/22 = 0.04545 from
p=22m+1. Endpoint choices within the observed brackets give a slope range
0.03027–0.06291, which includes the counting estimate. The midpoint estimate
is close to n/22, but three coarse points and the n=1,000 reversal do not
establish a linear threshold law. The evidence is compatible with H1 over this
limited grid, but is not strong support for a general scaling claim.

## H2 scope note (dropped)

H2 was officially dropped under the reduced project scope. No additional H2
experiments are required, and the exploratory analysis below is not an M5
deliverable or a conclusion about H2. It is preserved only to document what
the existing M3 data showed.

Using the geometric midpoint of [32,64] to scale width, the normalized values
for widths {1,4,16,64,256} are approximately {0.022,0.088,0.354,1.414,5.657}.
Mean validation MSE (init repeats averaged within each data seed) was
{0.0849,0.0845,0.1193,0.1711,0.1440}; the largest observed value was at width
64 (m/m*(1000)≈1.41). This sparse sweep is consistent with a local increase
near the threshold, but does not resolve whether the peak occurs at the
threshold or just above it. No test metrics were used.

The exploratory calculation is historical context only. Its generated F12
images, handoff manifests and summary files are not included as deliverables.
The dormant analysis utilities can reconstruct validation-only context from
saved records, but H2/F12 is not part of the final figure command.

E4.3 is entirely owned by M4 and is outside this report's scope.

## Reproduction and artifacts

Commands for the threshold grid and scoped analysis are in
[`docs/m5_runbook.md`](../docs/m5_runbook.md). Raw run records are in
`results/m5/M5_H1_n{100,300,1000}/`; the compact grid/count summary is
[`analysis/m5_thresholds.json`](../analysis/m5_thresholds.json). F11 and its
numeric table are [`report/figures/F11.png`](figures/F11.png) and
[`report/figures/F11.csv`](figures/F11.csv). H2/F12 is dropped; the retained
validation-only F12 discussion is exploratory only. No synthetic test split was read
by M5.

The complete group report adds a separately frozen matched held-out F7/F8
study and E4.3. See [the added memorization report](07b_heldout_memorization.md)
and [the complete report](REPORT.md); original H1 records are unchanged.
