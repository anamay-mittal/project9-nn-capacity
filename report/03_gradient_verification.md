## 3. Gradient verification

### 3.1 Protocol

The analytic gradients of Section 2 are compared with central finite differences on a
small network with $d = 5$ inputs, $m = 3$ hidden units and $n = 4$ examples, for
regression ($k = 1$) and classification ($k = 3$). Every parameter $\theta_i$ is perturbed in
turn and $\hat g_i = [L(\theta + h e_i) - L(\theta - h e_i)]/(2h)$ with $h = 10^{-5}$. The
discrepancy is the relative error

$$\varepsilon = \frac{\lVert g_a - g_n \rVert}{\lVert g_a \rVert + \lVert g_n \rVert},$$

computed over all parameters stacked and separately for each of $W_1, b_1, W_2, b_2$; a
check passes when all five values are below $10^{-7}$. Inputs and targets are drawn from
$\mathcal N(0,1)$ (one-hot uniform labels for classification), parameters from the project
initialization, with fixed seeds (data $1000+i$, init $2000+i$ for draw $i$). Each setting
uses 20 draws. For ReLU, a draw is rejected if any $|a_{sj}| < 10^{-3}$, where $a_{sj}$ is a
hidden pre-activation. All numbers below are produced by
`python -m experiments.gradcheck_study` and stored in `results/gradcheck_study/study.json`.

### 3.2 Baseline result

| Task | Activation | $\lambda$ | Median $\varepsilon$ | Max $\varepsilon$ | Passed | ReLU draws rejected |
|---|---|---|---|---|---|---|
| regression | tanh | 0 | 3.5e-11 | 1.5e-10 | 20/20 | – |
| regression | tanh | 1e-2 | 3.5e-11 | 1.5e-10 | 20/20 | – |
| regression | ReLU | 0 | 6.9e-12 | 1.4e-11 | 20/20 | 0 |
| regression | ReLU | 1e-2 | 7.9e-12 | 1.8e-11 | 20/20 | 0 |
| classification | tanh | 0 | 3.2e-11 | 6.2e-11 | 20/20 | – |
| classification | tanh | 1e-2 | 3.5e-11 | 6.0e-11 | 20/20 | – |
| classification | ReLU | 0 | 1.6e-11 | 3.5e-11 | 20/20 | 0 |
| classification | ReLU | 1e-2 | 1.8e-11 | 3.4e-11 | 20/20 | 0 |

All 160 checks pass; the largest per-parameter error is $3.3\times10^{-10}$, more than two
orders of magnitude below the tolerance. No ReLU draw was rejected by the kink rule: the
first 20 draws were accepted in every cell, and the smallest accepted $\min|a_{sj}|$ was
$1.3\times10^{-3}$.

### 3.3 How reliable is the check?

Figure F1 (`report/figures/F1_gradcheck.png`) summarizes the study; the left panel shows
$\varepsilon$ against $h$, the right panel the planted bugs.

**P1: step size.** For large $h$ the error falls as $h^p$ with a fitted slope of 2.00 for
central and 1.00 for forward differences, matching truncation errors $O(h^2)$ and $O(h)$.
Below the optimum it rises again as round-off ($\approx \epsilon_{\text{mach}}/h$) dominates. In
float64 the central scheme reaches a maximum error of $1.5\times10^{-10}$ at $h = 10^{-5}$ (best
$1.46\times10^{-10}$ at $3.16\times10^{-6}$) and passes the full criterion for every step from
$10^{-4}$ to $3.16\times10^{-7}$, so the chosen step lies in the middle of a window more than two
decades wide. The forward scheme's best stacked error is $4.0\times10^{-8}$ (at
$3.16\times10^{-8}$), but its per-parameter error never drops below $1.5\times10^{-6}$: forward
differences cannot pass a $10^{-7}$ check at any step.

**P2: precision.** With parameters and data in float32 the central scheme bottoms out at a
maximum stacked error of $7.3\times10^{-5}$ ($2.2\times10^{-4}$ per parameter) at
$h \approx 3\times10^{-3}$; at $h = 10^{-5}$ it reports $2.4\times10^{-2}$ on correct code. A
float32 check would therefore need a tolerance near $10^{-3}$, which is only about three times
below the weakest planted bug ($3.4\times10^{-3}$, dropped weight decay). The check runs in
float64 because round-off there is about $5\times10^{8}$ times smaller, which opens the gap between
correct code ($\sim10^{-10}$) and bugs ($\gtrsim10^{-3}$).

**P3: distance from the ReLU kink.** A perturbation $h$ of $W_1[j,i]$ moves $a_{sj}$ by
$h X_{si}$; of $b_1[j]$, by $h$; perturbing $W_2$ or $b_2$ does not move it. A central
difference therefore straddles the kink if and only if
$|a_{sj}| < h \max(1, \max_i |X_{si}|)$. We set one pre-activation to $\pm\delta$ by shifting
$b_1[j]$, kept all others above $\max(2\delta, 10^{-2})$, and swept $\delta$ from $10^{-9}$ to
$10^{-1}$ at $h \in \{10^{-4}, 10^{-5}, 10^{-6}\}$. In all 20 draws per task and step the check
failed exactly where this condition predicts, with errors of 0.28 to 0.40 when crossing and
at most $3.0\times10^{-9}$ otherwise. The largest ratio $\max(1,\max_i|X_{si}|)$ observed was
2.57, and the largest $|x|$ in the protocol batches is 2.55. The justified rule is
"reject if $\min|a_{sj}| < c\,h$" with $c = \max(1, \max|X|)$, i.e. $c = 3$ for these
standardized inputs. The project threshold $10^{-3}$ at $h = 10^{-5}$ is $c = 100$: safe, but
about 33 times stricter than the data require. It costs nothing on this network (no rejections),
but would reject draws needlessly on larger batches.

**P4: sensitivity to planted bugs.** With $\lambda = 10^{-2}$, each of the five bugs is detected
in 20/20 draws for both tasks (median $\varepsilon$: missing $\phi'$ 0.28/0.30, missing $1/n$
0.60/0.60, dropped weight decay 7.5e-3/1.6e-2, transposed $W_2$ 0.39 (classification only,
since it requires $k = m$), output not minus target 0.49/0.67 for regression/classification).
A scan of 60 further draws per bug found no lucky passing draw. The misses are
setting-dependent: dropped weight decay is invisible at $\lambda = 0$ by construction (0/20,
same error as correct code) and its error scales as $\lambda$, so it is missed at
$\lambda \le 10^{-8}$; missing $1/n$ gives $\varepsilon = (n-1)/(n+1)$ and vanishes for $n = 1$;
missing $\phi'$ is invisible with ReLU when every unit is active, and with tanh at init scale
$10^{-3}$ its stacked error ($3.9\times10^{-9}$ median) is below tolerance, so only the
per-parameter criterion still detects it. Of the existing tests, `test_gradcheck_tanh` with
$\lambda = 10^{-2}$ and `test_planted_bug_is_detected` cover all five bugs; the shape test catches
transposed $W_2$ only for $k \ne m$; the ridge-equivalence test
(`test_zero_hidden_layer_matches_ridge`) is expected to catch dropped weight decay and the
target bug, independently of the finite-difference check.

### 3.4 Limitations

The study uses one tiny architecture, Gaussian inputs and initialization-scale parameters;
gradients at trained parameters, larger widths or badly scaled inputs were not tested. The
kink constant depends on $\max|X|$ and must be recomputed for unstandardized data. The
check verifies the gradient against the implemented loss, not the loss against its
definition. The ReLU sweep uses a grid of three points per decade in $\delta$, so the measured
crossing ratio is resolved only to that grid, although every grid point agreed with the
analytic prediction.
