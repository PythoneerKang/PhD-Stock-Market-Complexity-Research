#!/usr/bin/env python3
"""Shared metric, bootstrap and prediction-loading helpers for E1/E2/E3.

Kept in a neutral module so active experiment scripts have no dependency on
archived or retired scripts.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pipeline_common import format_q

BOOTSTRAP_METRICS = {
    "average_precision": "higher",
    "gini": "higher",
    "calibration_accuracy": "higher",
    "brier": "lower",
    "ece_10q": "lower",
}


def edge_feature_filename(task, q, source_w, target_w, horizon):
    return (
        f"edge_features_{task}_q{format_q(q)}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.csv"
    )


def make_logistic_model(args):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=args.logreg_max_iter,
            solver="lbfgs",
            random_state=args.random_state,
        )),
    ])


def predict_prob(fitted, X):
    p = np.asarray(fitted.predict_proba(X)[:, 1], dtype=float)
    return np.clip(np.nan_to_num(p, nan=0.5), 0.0, 1.0)


def ranking_metrics(y_true, y_pred):
    """Return AP, ROC-AUC and Gini using one score sort; handles ties/constants."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    n = int(y.size)
    if n == 0:
        return np.nan, np.nan, np.nan
    n_pos = float(y.sum())
    n_neg = n - n_pos
    if n_pos <= 0 or n_neg <= 0:
        return np.nan, np.nan, np.nan
    order = np.argsort(-p, kind="mergesort")
    y_s = y[order]
    p_s = p[order]
    change = np.r_[np.flatnonzero(np.diff(p_s)) + 1, n]
    starts = np.r_[0, change[:-1]]
    sizes = change - starts
    pos_g = np.add.reduceat(y_s, starts)
    neg_g = sizes - pos_g
    tp_cum = np.cumsum(pos_g)
    fp_cum = np.cumsum(neg_g)
    precision = tp_cum / (tp_cum + fp_cum)
    recall = tp_cum / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    ap = float(np.sum((recall - recall_prev) * precision))
    neg_below = n_neg - np.cumsum(neg_g)
    auc = float(np.sum(pos_g * (neg_below + 0.5 * neg_g)) / (n_pos * n_neg))
    return ap, auc, float(2.0 * auc - 1.0)


def quantile_bin_ids(y_pred, n_bins=10):
    """Assign rows to equal-frequency prediction bins (ties allowed)."""
    p = np.asarray(y_pred, dtype=float)
    if p.size == 0:
        return np.array([], dtype=int)
    if np.ptp(p) <= 1e-15:
        return np.zeros(p.size, dtype=int)
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if edges.size <= 1:
        return np.zeros(p.size, dtype=int)
    boundaries = edges[1:-1]
    if boundaries.size == 0:
        boundaries = edges[:1]
    return np.digitize(p, boundaries, right=True).astype(int)


def uniform_bin_ids(y_pred, n_bins=10):
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    if p.size == 0:
        return np.array([], dtype=int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    return np.digitize(p, edges, right=False).astype(int)


def bin_sums(y_true, y_pred, bin_ids):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    b = np.asarray(bin_ids, dtype=int)
    if b.size == 0:
        return np.array([]), np.array([]), np.array([])
    k = int(b.max()) + 1
    counts = np.bincount(b, minlength=k).astype(float)
    sum_p = np.bincount(b, weights=p, minlength=k).astype(float)
    sum_y = np.bincount(b, weights=y, minlength=k).astype(float)
    mask = counts > 0
    return counts[mask], sum_p[mask], sum_y[mask]


def ece_from_bins(y_true, y_pred, bin_ids):
    y = np.asarray(y_true, dtype=float)
    n = int(y.size)
    if n == 0:
        return np.nan
    counts, sum_p, sum_y = bin_sums(y, y_pred, bin_ids)
    if counts.size == 0:
        return np.nan
    return float(np.sum((counts / n) * np.abs(sum_p / counts - sum_y / counts)))


def brier_decomposition(y_true, y_pred, bin_ids):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    n = int(y.size)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    counts, sum_p, sum_y = bin_sums(y, p, bin_ids)
    if counts.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean_p = sum_p / counts
    mean_y = sum_y / counts
    base = float(y.mean())
    weights = counts / n
    reliability = float(np.sum(weights * (mean_p - mean_y) ** 2))
    resolution = float(np.sum(weights * (mean_y - base) ** 2))
    uncertainty = float(base * (1.0 - base))
    return reliability, resolution, uncertainty, reliability - resolution + uncertainty


def calibration_slope_intercept(y_true, y_pred):
    """Damped-Newton logistic calibration fit y ~ 1 + logit(p)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    if p.size == 0 or np.ptp(p) <= 1e-15:
        return np.nan, np.nan
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    z = np.log(pc / (1.0 - pc))
    X = np.column_stack([np.ones_like(z), z])
    mean_y = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    b = np.array([np.log(mean_y / (1.0 - mean_y)), 1.0], dtype=float)

    def nll(beta):
        eta = np.clip(X @ beta, -35.0, 35.0)
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta))

    ll = nll(b)
    for _ in range(100):
        eta = np.clip(X @ b, -35.0, 35.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-12, None)
        grad = X.T @ (y - mu)
        hess = (X * w[:, None]).T @ X + np.eye(2) * 1e-9
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        if not np.all(np.isfinite(step)):
            return np.nan, np.nan
        if np.max(np.abs(step)) < 1e-10:
            break
        scale = 1.0
        accepted = False
        for _ in range(30):
            cand = b + scale * step
            cand_ll = nll(cand)
            if np.isfinite(cand_ll) and cand_ll <= ll + 1e-12:
                b = cand
                ll = cand_ll
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
    if not np.all(np.isfinite(b)):
        return np.nan, np.nan
    return float(b[0]), float(b[1])


def fit_platt_scaling(y_true, y_pred):
    """Fit y ~ sigmoid(intercept + slope * logit(p)).

    Returns (intercept, slope, status). Falls back gracefully for one-class
    calibration samples, constant scores, or nonpositive slope fits.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    finite = np.isfinite(y) & np.isfinite(p)
    y = y[finite]
    p = p[finite]
    if y.size == 0:
        return 0.0, 1.0, "fallback_empty"
    mean_y = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    logit_mean = float(np.log(mean_y / (1.0 - mean_y)))
    if np.unique(y).size < 2:
        return logit_mean, 0.0, "fallback_one_class"
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    z = np.log(pc / (1.0 - pc))
    if not np.isfinite(z).all():
        return logit_mean, 0.0, "fallback_nonfinite_score"
    z_mean = float(z.mean())
    if np.ptp(z) <= 1e-12:
        return logit_mean, 0.0, "fallback_constant_score"
    X = np.column_stack([np.ones_like(z), z])
    b = np.array([logit_mean, 1.0], dtype=float)

    def nll(beta):
        eta = np.clip(X @ beta, -35.0, 35.0)
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta))

    ll = nll(b)
    for _ in range(100):
        eta = np.clip(X @ b, -35.0, 35.0)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-12, None)
        grad = X.T @ (y - mu)
        hess = (X * w[:, None]).T @ X + np.eye(2) * 1e-9
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = None
        if step is None or not np.all(np.isfinite(step)):
            break
        if np.max(np.abs(step)) < 1e-10:
            break
        scale = 1.0
        accepted = False
        for _ in range(30):
            cand = b + scale * step
            cand_ll = nll(cand)
            if np.isfinite(cand_ll) and cand_ll <= ll + 1e-12:
                b = cand
                ll = cand_ll
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
    if not np.all(np.isfinite(b)):
        return logit_mean - z_mean, 1.0, "fallback_nonfinite_fit"
    if b[1] <= 0.0:
        return logit_mean - z_mean, 1.0, "fallback_nonpositive_slope"
    return float(b[0]), float(b[1]), "ok"


def apply_platt_scaling(p, intercept, slope):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    z = np.log(p / (1.0 - p))
    eta = np.clip(intercept + slope * z, -35.0, 35.0)
    out = 1.0 / (1.0 + np.exp(-eta))
    return np.clip(out, 1e-12, 1.0 - 1e-12)


def day_groups_from_days(day_ids):
    unique_days, inv = np.unique(day_ids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    bounds = np.searchsorted(inv[order], np.arange(len(unique_days) + 1))
    groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(unique_days))]
    return unique_days, groups


def within_day_and_day_level_metrics(y_true, y_pred, day_groups):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    aucs = []
    weights = []
    day_rate = []
    day_pred = []
    for idx in day_groups:
        yy = y[idx]
        pp = p[idx]
        day_rate.append(float(yy.mean()))
        day_pred.append(float(pp.mean()))
        n1 = float(yy.sum())
        n0 = float(len(yy) - n1)
        if n1 > 0 and n0 > 0:
            _, auc, _ = ranking_metrics(yy, pp)
            if np.isfinite(auc):
                aucs.append(auc)
                weights.append(n1 * n0)
    if weights:
        within_auc = float(np.average(aucs, weights=weights))
        within_gini = float(2.0 * within_auc - 1.0)
        n_days_used = len(weights)
    else:
        within_auc = np.nan
        within_gini = np.nan
        n_days_used = 0
    day_rate = np.asarray(day_rate, dtype=float)
    day_pred = np.asarray(day_pred, dtype=float)
    if len(day_rate) >= 2 and np.std(day_rate) > 1e-15 and np.std(day_pred) > 1e-15:
        day_pearson = float(np.corrcoef(day_rate, day_pred)[0, 1])
        day_spearman = float(spearmanr(day_rate, day_pred).statistic)
    else:
        day_pearson = np.nan
        day_spearman = np.nan
    return {
        "within_day_auc_pair_weighted": within_auc,
        "within_day_gini_pair_weighted": within_gini,
        "within_day_n_days_used": int(n_days_used),
        "n_days": int(len(day_groups)),
        "day_rate_pred_pearson": day_pearson,
        "day_rate_pred_spearman": day_spearman,
    }


def extended_metrics(y_true, y_pred, day_groups):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    n = int(y.size)
    if n == 0:
        return {}
    ap, auc, gini = ranking_metrics(y, p)
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    log_loss_val = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
    bin_ids = quantile_bin_ids(p, n_bins=10)
    ece = ece_from_bins(y, p, bin_ids)
    rel, res, unc, binned_total = brier_decomposition(y, p, bin_ids)
    intercept, slope = calibration_slope_intercept(y, p)
    day_metrics = within_day_and_day_level_metrics(y, p, day_groups)
    return {
        "n": n,
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "average_precision": ap,
        "roc_auc": auc,
        "gini": gini,
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": log_loss_val,
        "ece_10q": ece,
        "calibration_accuracy": float(1.0 - ece) if np.isfinite(ece) else np.nan,
        "brier_reliability_10q": rel,
        "brier_resolution_10q": res,
        "brier_uncertainty": unc,
        "brier_binned_total": binned_total,
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "mean_pred": float(p.mean()),
        "pred_std": float(p.std()),
        "pred_q10": float(np.quantile(p, 0.10)),
        "pred_q50": float(np.quantile(p, 0.50)),
        "pred_q90": float(np.quantile(p, 0.90)),
        "frac_pred_gt_0.95": float((p > 0.95).mean()),
        "frac_pred_lt_0.50": float((p < 0.50).mean()),
        "mean_pred_minus_observed": float(p.mean() - y.mean()),
        **day_metrics,
    }


def calibration_sensitivity_row(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    out = {}
    for name, bins in (
        ("10q", quantile_bin_ids(p, 10)),
        ("100q", quantile_bin_ids(p, 100)),
        ("10uniform", uniform_bin_ids(p, 10)),
    ):
        ece = ece_from_bins(y, p, bins)
        out[f"ece_{name}"] = ece
        out[f"calibration_accuracy_{name}"] = (
            float(1.0 - ece) if np.isfinite(ece) else np.nan
        )
    return out


def calibration_bin_rows(y_true, y_pred, year, entry, entry_type):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    n = int(y.size)
    if n == 0:
        return []
    bin_ids = quantile_bin_ids(p, n_bins=10)
    k = int(bin_ids.max()) + 1 if bin_ids.size else 0
    counts = np.bincount(bin_ids, minlength=k).astype(float)
    sum_p = np.bincount(bin_ids, weights=p, minlength=k).astype(float)
    sum_y = np.bincount(bin_ids, weights=y, minlength=k).astype(float)
    rows = []
    for b in range(k):
        if counts[b] <= 0:
            continue
        mean_p = float(sum_p[b] / counts[b])
        obs = float(sum_y[b] / counts[b])
        gap = abs(mean_p - obs)
        weight = float(counts[b] / n)
        rows.append({
            "year": int(year),
            "entry": entry,
            "entry_type": entry_type,
            "bin_index": int(b),
            "n": int(counts[b]),
            "weight": weight,
            "mean_pred": mean_p,
            "observed_rate": obs,
            "abs_gap": gap,
            "weighted_gap": weight * gap,
        })
    return rows


def metric_bundle(y_true, y_pred, bin_ids):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    both = len(np.unique(y)) > 1
    if both:
        ap, _, gini = ranking_metrics(y, p)
    else:
        ap, gini = np.nan, np.nan
    brier = float(np.mean((p - y) ** 2))
    ece = ece_from_bins(y, p, bin_ids)
    return {
        "average_precision": ap,
        "gini": gini,
        "brier": brier,
        "ece_10q": ece,
        "calibration_accuracy": float(1.0 - ece) if np.isfinite(ece) else np.nan,
    }


def constant_metric_bundle(y_true, constant_pred):
    y = np.asarray(y_true, dtype=float)
    c = float(constant_pred)
    both = len(np.unique(y)) > 1
    base = float(y.mean()) if y.size else np.nan
    brier = float(np.mean((c - y) ** 2)) if y.size else np.nan
    ece = abs(c - base) if np.isfinite(base) else np.nan
    return {
        "average_precision": base if both else np.nan,
        "gini": 0.0 if both else np.nan,
        "brier": brier,
        "ece_10q": ece,
        "calibration_accuracy": float(1.0 - ece) if np.isfinite(ece) else np.nan,
    }


def summarize_bootstrap_array(arr, point_estimate):
    arr = np.asarray(arr, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return (
        float(point_estimate),
        float(np.mean(finite)),
        float(lo),
        float(hi),
    )


def paired_bootstrap_for_year(
    year, y, preds, bin_ids, null_pred, day_ids, entries_to_boot,
    reference_entry, n_boot, seed, block_ids=None
):
    unique_days, _ = day_groups_from_days(day_ids)
    n_days = len(unique_days)
    block_source = day_ids if block_ids is None else block_ids
    unique_blocks, block_groups = day_groups_from_days(block_source)
    n_blocks = len(block_groups)
    if n_blocks < 2 or n_boot <= 0:
        return [], {}
    null_is_constant = bool(np.ptp(null_pred) <= 1e-12)
    null_const = float(np.mean(null_pred)) if null_is_constant else None
    point_null = (
        constant_metric_bundle(y, null_const) if null_is_constant
        else metric_bundle(y, null_pred, bin_ids["__null__"])
    )
    point_models = {
        e: metric_bundle(y, preds[e], bin_ids[e]) for e in entries_to_boot
    }
    comparisons = ["mean_null"]
    if reference_entry in point_models:
        comparisons.append(reference_entry)
    boot_diff = {
        (e, comp, m): []
        for e in entries_to_boot
        for comp in comparisons
        if not (comp == reference_entry and e == reference_entry)
        for m in BOOTSTRAP_METRICS
    }
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        sampled = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_groups[b] for b in sampled])
        yb = y[idx]
        null_m = (
            constant_metric_bundle(yb, null_const) if null_is_constant
            else metric_bundle(yb, null_pred[idx], bin_ids["__null__"][idx])
        )
        core_m = {}
        for e in entries_to_boot:
            core_m[e] = metric_bundle(yb, preds[e][idx], bin_ids[e][idx])
        if reference_entry in core_m:
            ref_m = core_m[reference_entry]
        else:
            ref_m = None
        for e in entries_to_boot:
            for m in BOOTSTRAP_METRICS:
                boot_diff[(e, "mean_null", m)].append(
                    core_m[e][m] - null_m[m]
                )
                if ref_m is not None and e != reference_entry:
                    boot_diff[(e, reference_entry, m)].append(
                        core_m[e][m] - ref_m[m]
                    )
    rows = []
    arrays = {}
    for e in entries_to_boot:
        for comp in comparisons:
            if comp == reference_entry and e == reference_entry:
                continue
            comp_point = point_null if comp == "mean_null" else point_models[reference_entry]
            for m, direction in BOOTSTRAP_METRICS.items():
                point_diff = point_models[e][m] - comp_point[m]
                arr = np.asarray(boot_diff[(e, comp, m)], dtype=float)
                arrays[(e, comp, m)] = arr
                est, boot_mean, lo, hi = summarize_bootstrap_array(arr, point_diff)
                finite = arr[np.isfinite(arr)]
                p_gt_zero = float(np.mean(finite > 0.0)) if finite.size else np.nan
                rows.append({
                    "year": int(year),
                    "entry": e,
                    "comparison": comp,
                    "metric": m,
                    "better_direction": direction,
                    "estimate": est,
                    "boot_mean": boot_mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "p_diff_gt_zero": p_gt_zero,
                    "n_boot": int(n_boot),
                    "n_days": int(n_days),
                    "n_blocks": int(n_blocks),
                    "n": int(len(y)),
                })
    return rows, arrays


def load_reference_predictions(path, entries, years, year_indices):
    """Chunked load of E1-b predictions aligned to feature-table row order."""
    parts = {yr: {e: [] for e in entries} for yr in years}
    task_ok = True
    train_mode_ok = True
    reader = pd.read_csv(
        path,
        usecols=[
            "task", "train_mode", "row_index", "feature_set", "model",
            "fold_test_year", "y_pred",
        ],
        dtype={
            "task": "category",
            "train_mode": "category",
            "row_index": np.int64,
            "feature_set": "category",
            "model": "category",
            "fold_test_year": np.int16,
            "y_pred": np.float32,
        },
        chunksize=1_000_000,
    )
    for chunk in reader:
        task_vals = chunk["task"].astype(str)
        train_vals = chunk["train_mode"].astype(str)
        if not (task_vals == "persistence").all():
            task_ok = False
        if not (train_vals == "leave_one_year_out").all():
            train_mode_ok = False
        fs = chunk["feature_set"].astype(str)
        model = chunk["model"].astype(str)
        entry_raw = fs + "::" + model
        mask = entry_raw.isin(entries).to_numpy()
        if not mask.any():
            continue
        sub = chunk.loc[mask].copy().assign(
            entry_raw=entry_raw[mask].to_numpy()
        )
        for (yr_val, e_val), g in sub.groupby(
            ["fold_test_year", "entry_raw"], sort=False
        ):
            yr_int = int(yr_val)
            if yr_int not in parts:
                continue
            parts[yr_int][e_val].append((
                g["row_index"].to_numpy(dtype=np.int64),
                g["y_pred"].to_numpy(dtype=float),
            ))
    out = {}
    coverage_ok = True
    alignment_ok = True
    finite_ok = True
    for yr in years:
        expected = year_indices[yr]
        out[yr] = {}
        for e_raw in entries:
            pieces = parts[yr][e_raw]
            if not pieces:
                coverage_ok = False
                out[yr][e_raw] = np.full(expected.size, np.nan)
                continue
            ridx = np.concatenate([a for a, _ in pieces])
            p = np.concatenate([b for _, b in pieces])
            order = np.argsort(ridx, kind="mergesort")
            ridx = ridx[order]
            p = p[order]
            if not np.array_equal(ridx, expected):
                alignment_ok = False
            if not np.isfinite(p).all():
                finite_ok = False
            out[yr][e_raw] = p
    return out, {
        "task_ok": task_ok,
        "train_mode_ok": train_mode_ok,
        "coverage_ok": coverage_ok,
        "alignment_ok": alignment_ok,
        "finite_ok": finite_ok,
    }


def add_metric_row(
    rows, year, entry, entry_type, y, pred, day_groups, cfg
):
    row = {
        "task": "persistence",
        "train_mode": "leave_one_year_out",
        "source_w": int(cfg["source_w"]),
        "target_w": int(cfg["target_w"]),
        "h": int(cfg["horizon"]),
        "fold": int(year),
        "year": int(year),
        "entry": entry,
        "entry_type": entry_type,
    }
    row.update(extended_metrics(y, pred, day_groups))
    row.update(calibration_sensitivity_row(y, pred))
    rows.append(row)
