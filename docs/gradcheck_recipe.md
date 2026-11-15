# Gradient-check recipe

One page. Every number below comes from `results/gradcheck_study/study.json`
(`python -m experiments.gradcheck_study`, network d = 5, m = 3, n = 4, 20 parameter
draws per setting). Section 3 of the report has the full study; Figure F1 shows it.

## 1. Call it

```python
from nn.gradcheck import check_gradients, min_abs_preactivation
from nn.model import loss_and_grads

# any function params -> (loss, grads), with grads a dict keyed like params
fn = lambda p: loss_and_grads(p, X, Y, "classification", "tanh", weight_decay=1e-2)
report = check_gradients(fn, params)          # central differences, step 1e-5, tol 1e-7
assert report["passed"], report["worst"]      # worst = entry with largest |analytic - numeric|
```

`check_gradients` passes only if the stacked relative error
`||g_a - g_n|| / (||g_a|| + ||g_n||)` **and** every per-parameter relative error are
below `tol`. Keep both: see "known misses" below.

Use a tiny network (d = 5, m = 3, n = 4 is enough), float64, several random draws
(20), and a batch with **n ≥ 2** and **weight decay > 0** (both explained below).

## 2. Settings and the measurement behind each

| Setting | Use | Evidence (float64, tanh, max over 40 draws) |
|---|---|---|
| Scheme | central | Truncation slope 2.00 (central) vs 1.00 (forward). Forward's best max error is 4.0e-8 (at h = 3.16e-8), and its per-parameter error never drops below 1.5e-6, so forward differences cannot pass `check_gradients` at tol 1e-7 at any step. |
| Step | **1e-5** | Central passes the full criterion for every step from 1e-4 to 3.16e-7. Max error 1.5e-10 at 1e-5 (median 3.5e-11), best 1.46e-10 at 3.16e-6: 1e-5 sits in the middle of the safe window, almost three orders below tol. |
| Precision | **float64** | float32 central bottoms out at max 7.3e-5 (h = 3.16e-3); per-parameter 2.2e-4. At h = 1e-5 float32 gives 2.4e-2 on *correct* code. |
| Tolerance | **1e-7** (float64); ~1e-3 if forced to float32 with h ≈ 3e-3 | Correct code: max 3.3e-10 over all 160 baseline checks (per-parameter). Weakest planted bug at the protocol: 3.4e-3 (dropped weight decay, min over 60 draws). In float32 a 1e-3 tolerance leaves only a ~3x margin on that bug, which is why the check runs in float64. |
| ReLU kink rule | reject draw if `min_abs_preactivation(params, X) < c * step`, **c = max(1, max \|X\|)**; c = 3 for standardized inputs | A step h in `W1[j,i]` moves `A[:,j]` by `h*X[:,i]`, in `b1[j]` by `h`; W2, b2 do not move A. The check failed (errors 0.28 to 0.40) exactly when one pre-activation was closer than `h*max(1, max_i|X[s,i]|)` and passed (max 3.0e-9) otherwise: 20/20 draws, both tasks, at h = 1e-4, 1e-5, 1e-6. Largest ratio seen: 2.57; max \|x\| in the protocol batches: 2.55. |

The project default `DEFAULT_KINK_THRESHOLD = 1e-3` at step 1e-5 is c = 100: **safe, about
33x stricter than needed**. On this network it costs nothing (0 of 20 ReLU draws rejected
in every cell; smallest accepted min |pre-activation| 1.3e-3), but with larger m·n it will
reject draws for no reason. A kink crossing is a loud false alarm (error ~0.3), not a
silent pass.

## 3. Bugs the check is known to miss

All five planted bugs (`nn.planted_bugs.BUGS`) are detected in 20/20 draws at step 1e-5,
tol 1e-7, with weight decay 1e-2 (median errors 7.5e-3 to 0.68). No lucky passing draw in
a 60-draw scan per bug and task. The misses are all **setting-dependent**:

| Bug | Invisible when | Measured |
|---|---|---|
| `dropped_weight_decay` | weight decay = 0 (by construction) | 0/20 detected; error 3.5e-11, identical to correct code |
| `dropped_weight_decay` | weight decay small | error scales with λ: detected 20/20 down to λ = 1e-6, 13/20 (reg.) at 1e-7, 0/20 at 1e-8 |
| `missing_1_over_n` | batch of one example (n = 1, by construction) | 0/20 detected; the error is exactly (n−1)/(n+1): 0.33 at n = 2, 0.60 at n = 4 |
| `missing_phi_prime` (tanh) | small init scale, tanh' ≈ 1 | stacked error below tol at scale 1e-3 (median 3.9e-9); only the per-parameter test still catches it (20/20). At scale 1e-4 the per-parameter test also fails on *correct* code (11/20 reg., 20/20 cls.) so it no longer discriminates |
| `missing_phi_prime` (ReLU) | every unit active (relu' = 1) | error 9.8e-12, missed |
| `transposed_W2` | not testable when k ≠ m (raises instead) | classification (k = m = 3) only: 20/20 detected |

Rules that follow: run the check with weight decay > 0, n ≥ 2, the normal init scale,
the per-parameter criterion on, and (for ReLU) a mix of active and inactive units. The
check does not test the loss itself: a wrong loss with a matching gradient passes.
