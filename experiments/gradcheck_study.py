"""Reliability study of the finite-difference gradient check (plan section 3.4/3.6).

Usage:  python -m experiments.gradcheck_study
Writes: results/gradcheck_study/study.json   (plain JSON; settings and seeds included)

Everything runs on the gradient-check network d = 5, m = 3, n = 4, with k = 1
(regression) and k = 3 (classification). Each "draw" i uses a data generator
seeded with DATA_SEED0 + i and an init generator seeded with INIT_SEED0 + i, so
draw i is the same network and batch in every part of the study.

    baseline  the protocol itself: tasks x {tanh, relu} x {lam 0, 1e-2}, central, step 1e-5
    P1        relative error vs step, forward and central, tanh, float64
    P2        P1 repeated in float32 (params, X, Y all cast)
    P3        ReLU: error vs distance of one pre-activation from the kink, derive c in
              "reject if min |pre-activation| < c * step"
    P4        planted bugs: detected or missed, plus searches for realistic misses

Relative error is nn.gradcheck.relative_error (all parameters stacked). "Passes"
means nn.gradcheck.check_gradients' criterion: overall AND every per-parameter
relative error below the tolerance.
"""
import json
import os
import time

import numpy as np

from nn.gradcheck import (DEFAULT_KINK_THRESHOLD, check_gradients, numerical_grads,
                          relative_error)
from nn.init import init_params
from nn.model import loss_and_grads, loss_only
from nn.planted_bugs import BUGS, buggy_loss_and_grads

OUT_PATH = "results/gradcheck_study/study.json"

D, M, N = 5, 3, 4
TASKS = {"regression": 1, "classification": 3}
N_DRAWS = 20
DATA_SEED0, INIT_SEED0 = 1000, 2000
P3_DATA_SEED0, P3_INIT_SEED0 = 5000, 6000      # P3 rejection sampling uses its own stream
LUCKY_DATA_SEED0, LUCKY_INIT_SEED0 = 9000, 9500
N_LUCKY = 60

STEP = 1e-5
TOL = 1e-7
WD_STUDY = 1e-2                                 # weight decay used in P1, P2, P3
STEPS = [float(f"{10.0 ** (-e / 2):.3g}") for e in range(2, 25)]   # 1e-1 ... 1e-12, half-decades
P3_DELTAS = [float(f"{10.0 ** (-e / 3):.3g}") for e in range(3, 28)]  # 1e-1 ... 1e-9, thirds
P3_STEPS = [1e-4, 1e-5, 1e-6]
P3_MARGIN = 1e-2        # every other |pre-activation| must exceed max(2 * delta, P3_MARGIN)


# ---------------------------------------------------------------- data and draws

def make_problem(task, data_seed):
    rng = np.random.default_rng(data_seed)
    k = TASKS[task]
    X = rng.standard_normal((N, D))
    if task == "regression":
        Y = rng.standard_normal((N, k))
    else:
        Y = np.eye(k)[rng.integers(0, k, size=N)]
    return X, Y


def make_draw(task, activation, i, data_seed0=DATA_SEED0, init_seed0=INIT_SEED0, n=N):
    rng = np.random.default_rng(data_seed0 + i)
    k = TASKS[task]
    X = rng.standard_normal((n, D))
    Y = rng.standard_normal((n, k)) if task == "regression" else np.eye(k)[rng.integers(0, k, size=n)]
    params = init_params(D, M, k, activation, np.random.default_rng(init_seed0 + i))
    return X, Y, params


def cast(params, X, Y, dtype):
    return {k: v.astype(dtype) for k, v in params.items()}, X.astype(dtype), Y.astype(dtype)


def preacts(params, X):
    return X @ params["W1"].T + params["b1"]


def fast_check(grads_fn, params, loss_fn, step=STEP, tol=TOL, scheme="central"):
    """Same criterion as nn.gradcheck.check_gradients, but the finite differences call a
    loss-only function instead of loss_and_grads (identical loss, about 2x faster).
    Every planted bug leaves the loss correct, so loss_only is the right loss for them too."""
    _, analytic = grads_fn(params)
    numeric = numerical_grads(loss_fn, params, step, scheme)
    per_param = {name: relative_error(analytic[name], numeric[name]) for name in params}
    overall = relative_error(analytic, numeric)
    return {"passed": bool(overall < tol and all(e < tol for e in per_param.values())),
            "rel_error": overall, "per_param": per_param}


def effective_error(report):
    """The quantity check_gradients compares to tol: max of overall and per-parameter."""
    return max([report["rel_error"], *report["per_param"].values()])


def summary(values):
    v = np.asarray(values, dtype=float)
    return {"median": float(np.median(v)), "max": float(np.max(v)), "min": float(np.min(v))}


# ---------------------------------------------------------------- baseline

def run_baseline():
    out = []
    for task in TASKS:
        for activation in ("tanh", "relu"):
            for wd in (0.0, 1e-2):
                errs, eff, passed = [], [], 0
                rejected, i = 0, 0
                min_pre_accepted, candidates = [], []
                while len(errs) < N_DRAWS:
                    X, Y, params = make_draw(task, activation, i)
                    i += 1
                    if activation == "relu":
                        mp = float(np.min(np.abs(preacts(params, X))))
                        candidates.append({"draw": i - 1, "min_abs_preact": mp,
                                           "max_abs_x": float(np.max(np.abs(X)))})
                        if mp < DEFAULT_KINK_THRESHOLD:
                            rejected += 1
                            continue
                        min_pre_accepted.append(mp)
                    fn = lambda q: loss_and_grads(q, X, Y, task, activation, wd)
                    r = check_gradients(fn, params, step=STEP, tol=TOL)   # the real checker
                    errs.append(r["rel_error"])
                    eff.append(effective_error(r))
                    passed += r["passed"]
                cell = {"task": task, "activation": activation, "weight_decay": wd,
                        "rel_error": summary(errs), "effective_error": summary(eff),
                        "n_passed": int(passed), "n_accepted": N_DRAWS,
                        "draw_indices_tried": i}
                if activation == "relu":
                    cell["kink_threshold"] = DEFAULT_KINK_THRESHOLD
                    cell["n_rejected"] = rejected
                    cell["min_abs_preact_accepted"] = float(min(min_pre_accepted))
                    cell["candidates"] = candidates
                out.append(cell)
    return out


# ---------------------------------------------------------------- P1 / P2

def run_step_sweep():
    """Relative error vs step, scheme x precision x task, tanh, lam = WD_STUDY."""
    curves = []
    for dtype_name, dtype in (("float64", np.float64), ("float32", np.float32)):
        for scheme in ("central", "forward"):
            for task in TASKS:
                errs = np.zeros((N_DRAWS, len(STEPS)))
                eff = np.zeros_like(errs)
                for i in range(N_DRAWS):
                    X, Y, params = make_draw(task, "tanh", i)
                    params, X, Y = cast(params, X, Y, dtype)
                    _, ga = loss_and_grads(params, X, Y, task, "tanh", WD_STUDY)
                    lf = lambda q: loss_only(q, X, Y, task, "tanh", WD_STUDY)
                    for s, h in enumerate(STEPS):
                        gn = numerical_grads(lf, params, step=h, scheme=scheme)
                        errs[i, s] = relative_error(ga, gn)
                        eff[i, s] = max([errs[i, s]] + [relative_error(ga[k], gn[k]) for k in params])
                curves.append({"dtype": dtype_name, "scheme": scheme, "task": task,
                               "median": np.median(errs, 0).tolist(),
                               "max": errs.max(0).tolist(), "min": errs.min(0).tolist(),
                               "effective_max": eff.max(0).tolist()})
    # pooled over the two tasks (40 draws), used by the figure and the summary
    pooled = []
    for dtype_name in ("float64", "float32"):
        for scheme in ("central", "forward"):
            parts = [c for c in curves if c["dtype"] == dtype_name and c["scheme"] == scheme]
            med = np.median(np.array([c["median"] for c in parts]), 0)  # median of task medians
            mx = np.max(np.array([c["max"] for c in parts]), 0)
            mn = np.min(np.array([c["min"] for c in parts]), 0)
            effmax = np.max(np.array([c["effective_max"] for c in parts]), 0)
            best = int(np.argmin(mx))
            safe = [STEPS[s] for s in range(len(STEPS)) if effmax[s] < TOL]
            safe_overall = [STEPS[s] for s in range(len(STEPS)) if mx[s] < TOL]
            # truncation slope: least squares on log-log over the 3 largest steps
            sl = np.polyfit(np.log10(STEPS[:4]), np.log10(med[:4]), 1)[0]
            pooled.append({"dtype": dtype_name, "scheme": scheme,
                           "median_of_task_medians": med.tolist(), "max": mx.tolist(),
                           "min": mn.tolist(), "effective_max": effmax.tolist(),
                           "best_step_by_max": STEPS[best], "best_max_error": float(mx[best]),
                           "best_median_error": float(np.min(med)),
                           "best_step_by_median": STEPS[int(np.argmin(med))],
                           "safe_steps_tol": safe,
                           "safe_range": [max(safe), min(safe)] if safe else None,
                           "safe_steps_overall_only": safe_overall,
                           "truncation_slope_large_steps": float(sl),
                           "error_at_default_step_max": float(mx[STEPS.index(STEP)])})
    return curves, pooled


# ---------------------------------------------------------------- P3

def p3_candidate(task, i):
    X, Y, params = make_draw(task, "relu", i, P3_DATA_SEED0, P3_INIT_SEED0)
    A = preacts(params, X)
    s, j = np.unravel_index(np.argmin(np.abs(A)), A.shape)
    others_ok = True
    for delta in P3_DELTAS:
        for sign in (1.0, -1.0):
            shift = sign * delta - A[s, j]
            A2 = A.copy()
            A2[:, j] += shift
            mask = np.ones_like(A2, dtype=bool)
            mask[s, j] = False
            if np.min(np.abs(A2[mask])) <= max(2 * delta, P3_MARGIN):
                others_ok = False
    return X, Y, params, int(s), int(j), others_ok


def run_kink():
    results = {}
    for task in TASKS:
        draws, i, redraws = [], 0, 0
        while len(draws) < N_DRAWS:
            X, Y, params, s, j, ok = p3_candidate(task, i)
            i += 1
            if not ok:
                redraws += 1
                continue
            draws.append((i - 1, X, Y, params, s, j))
        per_step = {}
        for h in P3_STEPS:
            rows = []
            for n_d, (idx, X, Y, params, s, j) in enumerate(draws):
                sign = 1.0 if n_d % 2 == 0 else -1.0          # alternate the side of the kink
                A = preacts(params, X)
                r_pred = float(max(1.0, np.max(np.abs(X[s]))))  # largest move of A[s,j] per unit step
                errs = []
                for delta in P3_DELTAS:
                    p = {k: v.copy() for k, v in params.items()}
                    p["b1"][j] += sign * delta - A[s, j]
                    assert abs(abs(preacts(p, X)[s, j]) - delta) < 1e-12 + 1e-9 * delta
                    fn = lambda q: loss_and_grads(q, X, Y, task, "relu", WD_STUDY)
                    lf = lambda q: loss_only(q, X, Y, task, "relu", WD_STUDY)
                    errs.append(effective_error(fast_check(fn, p, lf, step=h)))
                errs = np.array(errs)
                fails = [P3_DELTAS[q] for q in range(len(P3_DELTAS)) if errs[q] >= TOL]
                passes = [P3_DELTAS[q] for q in range(len(P3_DELTAS)) if errs[q] < TOL]
                # largest failing delta, smallest delta with every larger delta passing
                largest_fail = max(fails) if fails else None
                safe_from = min(d for d in P3_DELTAS if all(errs[q] < TOL for q in range(len(P3_DELTAS))
                                                         if P3_DELTAS[q] >= d))
                rows.append({"draw": idx, "row": s, "unit": j, "sign": sign,
                             "predicted_ratio": r_pred,
                             "largest_failing_delta_over_step": None if largest_fail is None else largest_fail / h,
                             "safe_from_delta_over_step": safe_from / h,
                             "prediction_consistent": bool(all(
                                 (errs[q] >= TOL) == (P3_DELTAS[q] < h * r_pred)
                                 for q in range(len(P3_DELTAS)))),
                             "errors": errs.tolist()})
            all_err = np.array([r["errors"] for r in rows])
            per_step[f"{h:g}"] = {
                "step": h, "draws": rows,
                "median_error": np.median(all_err, 0).tolist(),
                "max_error": all_err.max(0).tolist(),
                "c_needed_max": float(max(r["largest_failing_delta_over_step"] or 0 for r in rows)),
                "safe_from_ratio_max": float(max(r["safe_from_delta_over_step"] for r in rows)),
                "predicted_ratio_max": float(max(r["predicted_ratio"] for r in rows)),
                "n_prediction_consistent": int(sum(r["prediction_consistent"] for r in rows)),
                "max_error_when_crossing": float(max(
                    e for r in rows for q, e in enumerate(r["errors"]) if P3_DELTAS[q] < h * r["predicted_ratio"])),
                "max_error_when_not_crossing": float(max(
                    e for r in rows for q, e in enumerate(r["errors"]) if P3_DELTAS[q] >= h * r["predicted_ratio"])),
            }
        results[task] = {"n_redraws": redraws, "per_step": per_step}
    return results


# ---------------------------------------------------------------- P4

def bug_check(bug, task, activation, wd, X, Y, params, step=STEP):
    fn = lambda q: buggy_loss_and_grads(q, X, Y, task, activation, wd, bug=bug)
    lf = lambda q: loss_only(q, X, Y, task, activation, wd)
    r = fast_check(fn, params, lf, step=step)
    return r["rel_error"], effective_error(r), r["passed"]


def run_bugs():
    table = []
    for bug in (None,) + BUGS:
        for task, k in TASKS.items():
            if bug == "transposed_W2" and k != M:
                table.append({"bug": bug, "task": task, "applicable": False,
                              "reason": "shape-invalid unless k == m (raises ValueError)"})
                continue
            for wd in (1e-2, 0.0):
                errs, eff, passes = [], [], 0
                for i in range(N_DRAWS):
                    X, Y, params = make_draw(task, "tanh", i)
                    e, ee, p = bug_check(bug, task, "tanh", wd, X, Y, params)
                    errs.append(e); eff.append(ee); passes += p
                table.append({"bug": bug or "none (correct)", "task": task, "weight_decay": wd,
                              "applicable": True, "rel_error": summary(errs),
                              "effective_error": summary(eff),
                              "n_detected": N_DRAWS - int(passes), "n_draws": N_DRAWS,
                              "n_detected_overall_only": int(sum(e >= TOL for e in errs)),
                              "detected_all": passes == 0, "missed_all": passes == N_DRAWS})
    return table


def run_misses():
    misses = {}

    # (a) dropped weight decay: effect shrinks with lam
    lams = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9]
    rows = []
    for task in TASKS:
        for lam in lams:
            vals = [bug_check("dropped_weight_decay", task, "tanh", lam, *make_draw(task, "tanh", i))
                    for i in range(N_DRAWS)]
            rows.append({"task": task, "weight_decay": lam,
                         "rel_error": summary([v[0] for v in vals]),
                         "effective_error": summary([v[1] for v in vals]),
                         "n_detected": int(sum(not v[2] for v in vals)),
                         "n_detected_overall_only": int(sum(v[0] >= TOL for v in vals))})
    misses["dropped_weight_decay_vs_lambda"] = rows

    # (b) missing phi' with tanh: phi'(A) = 1 - tanh(A)^2 -> 1 as the init scale shrinks
    rows = []
    for task in TASKS:
        for scale in [1.0, 1e-1, 1e-2, 1e-3, 1e-4]:
            for bug in ("missing_phi_prime", None):      # None = correct gradients (false alarms)
                vals = []
                for i in range(N_DRAWS):
                    X, Y, _ = make_draw(task, "tanh", i)
                    params = init_params(D, M, TASKS[task], "tanh",
                                         np.random.default_rng(INIT_SEED0 + i), scale=scale)
                    vals.append(bug_check(bug, task, "tanh", 1e-2, X, Y, params))
                rows.append({"task": task, "init_scale": scale, "weight_decay": 1e-2,
                             "bug": bug or "none (correct)",
                             "rel_error": summary([v[0] for v in vals]),
                             "effective_error": summary([v[1] for v in vals]),
                             "n_failed": int(sum(not v[2] for v in vals)),
                             "n_failed_overall_only": int(sum(v[0] >= TOL for v in vals))})
    misses["missing_phi_prime_vs_init_scale"] = rows

    # (c) missing 1/n: invisible when the check uses a batch of one example
    rows = []
    for task in TASKS:
        for n in (1, 2, 4):
            vals = []
            for i in range(N_DRAWS):
                X, Y, params = make_draw(task, "tanh", i, n=n)
                vals.append(bug_check("missing_1_over_n", task, "tanh", 1e-2, X, Y, params))
            rows.append({"task": task, "n": n, "weight_decay": 1e-2,
                         "rel_error": summary([v[0] for v in vals]),
                         "n_detected": int(sum(not v[2] for v in vals))})
    misses["missing_1_over_n_vs_batch_size"] = rows

    # (d) missing phi' with ReLU: invisible when every pre-activation is positive
    rows = []
    for task in TASKS:
        X, Y, params = make_draw(task, "relu", 0)
        p = {k: v.copy() for k, v in params.items()}
        p["b1"] = p["b1"] + (np.abs(preacts(params, X)).max() + 1.0)   # all units active
        e, ee, passed = bug_check("missing_phi_prime", task, "relu", 1e-2, X, Y, p)
        rows.append({"task": task, "construction": "b1 shifted so every pre-activation > 1",
                     "rel_error": e, "detected": not passed})
    misses["missing_phi_prime_relu_all_active"] = rows

    # (e) single lucky draw: scan many draws at the protocol setting
    rows = []
    for bug in BUGS:
        for task, k in TASKS.items():
            if bug == "transposed_W2" and k != M:
                continue
            for wd in (1e-2, 0.0):
                if bug == "dropped_weight_decay" and wd == 0.0:
                    continue
                errs, n_pass = [], 0
                for i in range(N_LUCKY):
                    X, Y, params = make_draw(task, "tanh", i, LUCKY_DATA_SEED0, LUCKY_INIT_SEED0)
                    e, ee, p = bug_check(bug, task, "tanh", wd, X, Y, params)
                    errs.append(e); n_pass += p
                rows.append({"bug": bug, "task": task, "weight_decay": wd, "n_draws": N_LUCKY,
                             "min_rel_error": float(min(errs)), "n_passed": int(n_pass)})
    misses["lucky_draw_scan"] = rows
    return misses


# Which existing test in tests/ would also catch each bug if it were in nn/model.py.
# Decided by reading tests/ (test_overfit_tiny.py is still a stub; the entries for it
# describe what the planned test would do, not an observed result).
TEST_COVERAGE = {
    "missing_phi_prime": {
        "catches": ["tests/test_gradcheck.py::test_gradcheck_tanh (lam 0 and 1e-2)",
                    "tests/test_gradcheck.py::test_planted_bug_is_detected"],
        "does_not_catch": ["tests/test_shapes.py (shapes unchanged)",
                           "tests/test_overfit_tiny.py::test_zero_hidden_layer_matches_ridge (no hidden layer)"],
        "unreliable": ["loss-decrease and memorize tests: the wrong direction is often still a descent direction"]},
    "missing_1_over_n": {
        "catches": ["tests/test_gradcheck.py::test_gradcheck_tanh",
                    "tests/test_gradcheck.py::test_planted_bug_is_detected",
                    "tests/test_overfit_tiny.py::test_zero_hidden_layer_matches_ridge if lam > 0 "
                    "(stationary point becomes ridge with lam / n)"],
        "does_not_catch": ["tests/test_shapes.py"],
        "unreliable": ["loss-decrease (gradient is n times too large: same direction, larger effective step)",
                       "memorize-10-points (may still memorize, or diverge)"]},
    "dropped_weight_decay": {
        "catches": ["tests/test_gradcheck.py::test_gradcheck_tanh[weight_decay=0.01] only",
                    "tests/test_gradcheck.py::test_planted_bug_is_detected only if run with lam > 0",
                    "tests/test_overfit_tiny.py::test_zero_hidden_layer_matches_ridge if lam > 0"],
        "does_not_catch": ["tests/test_gradcheck.py::test_gradcheck_tanh[weight_decay=0.0]",
                           "tests/test_shapes.py", "memorize-10-points (lam = 0 or irrelevant)"],
        "unreliable": []},
    "transposed_W2": {
        "catches": ["tests/test_shapes.py::test_grad_shapes_match_params[regression] "
                    "(k = 1 != m: matrix product raises)",
                    "tests/test_gradcheck.py::test_gradcheck_tanh (regression raises; classification detected)",
                    "tests/test_gradcheck.py::test_planted_bug_is_detected (classification, k == m only)"],
        "does_not_catch": ["tests/test_shapes.py classification case (k == m == 3: shapes valid)"],
        "unreliable": ["training tests: the wrong path only affects W1, b1"]},
    "output_not_minus_target": {
        "catches": ["tests/test_gradcheck.py::test_gradcheck_tanh",
                    "tests/test_gradcheck.py::test_planted_bug_is_detected",
                    "tests/test_overfit_tiny.py::test_width_64_memorizes_10_points (gradient ignores Y)",
                    "tests/test_overfit_tiny.py::test_zero_hidden_layer_matches_ridge"],
        "does_not_catch": ["tests/test_shapes.py"],
        "unreliable": ["loss-decrease (can decrease for a few steps while Z shrinks toward 0)"]},
}


def main():
    t0 = time.time()
    baseline = run_baseline(); t_base = time.time() - t0
    curves, pooled = run_step_sweep(); t_p12 = time.time() - t0 - t_base
    kink = run_kink(); t_p3 = time.time() - t0 - t_base - t_p12
    c_needed = max(kink[t]["per_step"][s]["c_needed_max"] for t in kink for s in kink[t]["per_step"])
    safe_ratio = max(kink[t]["per_step"][s]["safe_from_ratio_max"] for t in kink for s in kink[t]["per_step"])
    max_abs_x = max(c["max_abs_x"] for cell in baseline if cell["activation"] == "relu"
                    for c in cell["candidates"])
    # recommended c: the largest move of a pre-activation per unit step is max(1, max|x|);
    # round the protocol's max |x| up to an integer as the constant
    c_rec = float(np.ceil(max(1.0, max_abs_x)))
    for cell in baseline:
        if cell["activation"] == "relu":
            cell["n_rejected_under_rule"] = int(sum(c["min_abs_preact"] < c_rec * STEP
                                                    for c in cell["candidates"][:cell["draw_indices_tried"]]))
    bugs = run_bugs()
    misses = run_misses()
    # consistency: fast_check agrees with check_gradients on a few draws
    agree = []
    for bug in (None, "missing_phi_prime"):
        for i in range(3):
            X, Y, params = make_draw("classification", "tanh", i)
            fn = lambda q: buggy_loss_and_grads(q, X, Y, "classification", "tanh", 1e-2, bug=bug)
            a = check_gradients(fn, params)["rel_error"]
            b = bug_check(bug, "classification", "tanh", 1e-2, X, Y, params)[0]
            agree.append(abs(a - b) <= 1e-12 * max(1.0, a))

    out = {
        "settings": {
            "network": {"d": D, "m": M, "n": N, "k": TASKS},
            "n_draws": N_DRAWS, "data_seeds": [DATA_SEED0, DATA_SEED0 + N_DRAWS - 1],
            "init_seeds": [INIT_SEED0, INIT_SEED0 + N_DRAWS - 1],
            "data_seed0": DATA_SEED0, "init_seed0": INIT_SEED0,
            "p3_seed0": [P3_DATA_SEED0, P3_INIT_SEED0],
            "lucky_seed0": [LUCKY_DATA_SEED0, LUCKY_INIT_SEED0], "n_lucky": N_LUCKY,
            "data": "X ~ N(0,1); regression Y ~ N(0,1); classification Y one-hot uniform labels",
            "init": "nn.init.init_params (Glorot uniform tanh, He normal ReLU, zero biases)",
            "step": STEP, "tol": TOL, "kink_threshold_project": DEFAULT_KINK_THRESHOLD,
            "weight_decay_p1_p2_p3": WD_STUDY, "steps": STEPS,
            "p3_deltas": P3_DELTAS, "p3_steps": P3_STEPS, "p3_margin": P3_MARGIN,
            "relative_error": "||g_a - g_n|| / (||g_a|| + ||g_n||), all parameters stacked",
            "effective_error": "max of overall and per-parameter relative error (check_gradients criterion)",
        },
        "baseline": baseline,
        "p1_p2": {"curves": curves, "pooled": pooled},
        "p3": {"per_task": kink, "c_needed_max": c_needed,
               "safe_from_ratio_max": safe_ratio, "max_abs_x_protocol": max_abs_x,
               "c_recommended": c_rec,
               "project_threshold_as_multiple_of_step": DEFAULT_KINK_THRESHOLD / STEP},
        "p4": {"table": bugs, "misses": misses, "test_coverage": TEST_COVERAGE},
        "fast_check_matches_check_gradients": bool(all(agree)),
        "timing_seconds": {"baseline": t_base, "p1_p2": t_p12, "p3": t_p3,
                           "total": time.time() - t0},
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {OUT_PATH} in {out['timing_seconds']['total']:.1f} s")


if __name__ == "__main__":
    main()
