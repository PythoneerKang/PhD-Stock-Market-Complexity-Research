#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
Evaluate saved edge-level same-day cross-scale models.

Four comparison entries:
  all / logistic                  trained full logistic regression
  iqd_only / logistic             trained IQD-only logistic regression
  baseline / all_edge_null        constant prediction 1
  baseline / mean_null            constant training-fold mean label rate

Inputs:
  E1-a_features/edge_features_{task}_q{q}_ws{source}_wt{target}_h{h}.csv
  E1-b_models/predictions_q{q}.csv.gz
  E1-b_models/folds_q{q}.csv
  E1-b_models/logistic_coefficients_q{q}.csv
  E1-b_models/grouped_permutation_importance_q{q}.csv
  E1-b_models/feature_permutation_importance_q{q}.csv

Outputs (in output_dir, default E1-c_evaluation):
  metrics_overall_q{q}.csv         macro average over test years
  metrics_by_fold_q{q}.csv
  bootstrap_ci_q{q}.csv            month-block bootstrap intervals
  success_rule_q{q}.csv
  validation_checks_q{q}.txt
  plots/{task}/*.png

This script never retrains or refits models. It evaluates same-day predictions
(h = 0) against the all_edge_null and mean_null null baselines, and reports
uncertainty by resampling month blocks of test days (not individual pairs).

Headline metrics:
  Gini = 2 * ROC-AUC - 1
  Average precision (AP)
  Calibration accuracy = 1 - ECE (10 quantile bins)
"""

import argparse
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

DEFAULT_Q = 0.01
DEFAULT_SOURCE_W = 120
DEFAULT_TARGET_W = 180
DEFAULT_HORIZON = 0
DEFAULT_TASKS = "persistence"

TRAINED_COLUMNS = ["all::logistic", "iqd_only::logistic"]
BASELINE_MODELS = ["all_edge_null", "mean_null"]
BASELINE_COLUMNS = [f"baseline::{m}" for m in BASELINE_MODELS]
PRIMARY_BASELINE = "mean_null"
TRAIN_MODE_ORDER = ["leave_one_year_out", "expanding", "rolling"]
GROUP_ORDER = [
    "source_pair", "cross_pair",
    "graph_w35", "graph_w70", "graph_w120", "market",
]


def edge_feature_filename(task, q, source_w, target_w, horizon):
    return (
        f"edge_features_{task}_q{q:g}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.csv"
    )


def parse_list_arg(text):
    return [x.strip() for x in str(text).split(",") if x.strip()]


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
        # Only two distinct predicted values: split at the lower value.
        boundaries = edges[:1]
    return np.digitize(p, boundaries, right=True).astype(int)


def ece_from_bins(y_true, y_pred, bin_ids):
    """Expected calibration error for fixed bin assignments."""
    y_true = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    bin_ids = np.asarray(bin_ids)
    n = int(y_true.size)
    if n == 0:
        return np.nan
    ece = 0.0
    for b in np.unique(bin_ids):
        mask = bin_ids == b
        nb = int(mask.sum())
        if nb == 0:
            continue
        ece += (nb / n) * abs(float(np.mean(p[mask])) - float(np.mean(y_true[mask])))
    return float(ece)


def expected_calibration_error(y_true, y_pred, n_bins=10):
    """ECE using equal-frequency (quantile) prediction bins."""
    p = np.clip(np.asarray(y_pred, dtype=float), 0.0, 1.0)
    if p.size == 0:
        return np.nan
    bin_ids = quantile_bin_ids(p, n_bins=n_bins)
    return ece_from_bins(y_true, p, bin_ids)


def binary_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = int(y_true.size)
    out = {
        "n": n,
        "n_positive": int(np.sum(y_true == 1)) if n else 0,
        "positive_rate": float(np.mean(y_true)) if n else np.nan,
        "average_precision": np.nan,
        "roc_auc": np.nan,
        "gini": np.nan,
        "brier": np.nan,
        "log_loss": np.nan,
        "ece_10q": np.nan,
        "calibration_accuracy": np.nan,
        "precision_top10pct": np.nan,
        "recall_top10pct": np.nan,
        "f1_at_0.5": np.nan,
    }
    if n == 0:
        return out
    y_pred = np.clip(y_pred, 0.0, 1.0)
    out["brier"] = float(brier_score_loss(y_true, y_pred))
    out["ece_10q"] = expected_calibration_error(y_true, y_pred, n_bins=10)
    if np.isfinite(out["ece_10q"]):
        out["calibration_accuracy"] = float(1.0 - out["ece_10q"])
    both_classes = len(np.unique(y_true)) > 1
    if both_classes:
        out["average_precision"] = float(average_precision_score(y_true, y_pred))
        out["roc_auc"] = float(roc_auc_score(y_true, y_pred))
        out["gini"] = float(2.0 * out["roc_auc"] - 1.0)
        out["log_loss"] = float(
            log_loss(y_true, np.clip(y_pred, 1e-15, 1.0 - 1e-15), labels=[0, 1])
        )
    k = max(1, int(round(0.10 * n)))
    total_pos = float(np.sum(y_true))
    if np.ptp(y_pred) <= 1e-15:
        # Constant scores have tied rankings. Report expected random-tie metrics
        # instead of allowing row order to choose the top 10%.
        out["precision_top10pct"] = float(out["positive_rate"])
        out["recall_top10pct"] = (
            float(min(1.0, k / n)) if total_pos > 0 else np.nan
        )
    else:
        top_idx = np.argsort(-y_pred, kind="mergesort")[:k]
        tp = float(np.sum(y_true[top_idx]))
        out["precision_top10pct"] = float(tp / k)
        out["recall_top10pct"] = float(tp / total_pos) if total_pos > 0 else np.nan
    out["f1_at_0.5"] = float(f1_score(
        y_true.astype(int), (y_pred >= 0.5).astype(int), zero_division=0
    ))
    return out


def metrics_from_pivot(piv, y_true, metadata):
    """Evaluate every prediction column in a row_index x flat-name pivot."""
    rows = []
    baseline_cols = [c for c in piv.columns if c.startswith("baseline::")]
    base_metric = {c: binary_metrics(y_true, piv[c].to_numpy()) for c in baseline_cols}
    ref = base_metric.get(f"baseline::{PRIMARY_BASELINE}")
    for col in piv.columns:
        feature_set, model = col.split("::", 1)
        pred = piv[col].to_numpy()
        row = dict(metadata)
        row.update({"feature_set": feature_set, "model": model})
        m = binary_metrics(y_true, pred)
        row.update(m)
        if ref is None:
            row["mean_null_ap"] = np.nan
            row["ap_skill_vs_mean_null"] = np.nan
            row["brier_skill_vs_mean_null"] = np.nan
        else:
            row["mean_null_ap"] = ref["average_precision"]
            row["ap_skill_vs_mean_null"] = (
                m["average_precision"] - ref["average_precision"]
                if np.isfinite(m["average_precision"])
                and np.isfinite(ref["average_precision"])
                else np.nan
            )
            row["brier_skill_vs_mean_null"] = (
                1.0 - m["brier"] / ref["brier"]
                if np.isfinite(m["brier"])
                and np.isfinite(ref["brier"])
                and ref["brier"] > 1e-15
                else np.nan
            )
        ref_ap = ref["average_precision"] if ref is not None else np.nan
        ref_brier = ref["brier"] if ref is not None else np.nan
        row["beats_mean_null_ap"] = bool(
            np.isfinite(m["average_precision"]) and np.isfinite(ref_ap)
            and m["average_precision"] > ref_ap
        )
        row["beats_mean_null_brier"] = bool(
            np.isfinite(m["brier"]) and np.isfinite(ref_brier)
            and m["brier"] < ref_brier
        )
        ref_cal = ref["calibration_accuracy"] if ref is not None else np.nan
        row["beats_mean_null_calibration"] = bool(
            np.isfinite(m["calibration_accuracy"])
            and np.isfinite(ref_cal)
            and m["calibration_accuracy"] > ref_cal
        )
        row["beats_both"] = bool(
            row["beats_mean_null_ap"]
            and row["beats_mean_null_brier"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def macro_average_overall(by_fold_df, source_w, target_w, h):
    """Average each metric equally over test years (macro average)."""
    metric_cols = [
        "average_precision", "roc_auc", "gini", "brier", "log_loss",
        "ece_10q", "calibration_accuracy",
        "precision_top10pct", "recall_top10pct", "f1_at_0.5",
        "mean_null_ap",
        "ap_skill_vs_mean_null",
        "brier_skill_vs_mean_null",
    ]
    rows = []
    for (task, mode, fs, model), g in by_fold_df.groupby(
        ["task", "train_mode", "feature_set", "model"], sort=True
    ):
        n = int(g["n"].sum())
        n_pos = int(g["n_positive"].sum())
        row = {
            "task": task,
            "train_mode": mode,
            "source_w": source_w,
            "target_w": target_w,
            "h": h,
            "fold": "macro_average",
            "feature_set": fs,
            "model": model,
            "n": n,
            "n_positive": n_pos,
            "positive_rate": float(n_pos / n) if n else np.nan,
            "n_folds": int(len(g)),
            "n_folds_beating_null_ap": int(g["beats_mean_null_ap"].sum()),
            "n_folds_beating_null_brier": int(g["beats_mean_null_brier"].sum()),
            "n_folds_beating_null_calibration": int(
                g["beats_mean_null_calibration"].sum()
            ),
            "n_folds_beating_both": int(g["beats_both"].sum()),
        }
        for col in metric_cols:
            vals = pd.to_numeric(g[col], errors="coerce")
            row[col] = float(vals.mean()) if vals.notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def make_success_rule_table(overall_df, by_fold_df):
    """Summarize whether each trained model beats the mean_null baseline."""
    model_rows = overall_df[
        ~overall_df["feature_set"].eq("baseline")
    ].copy()
    rows = []
    for _, r in model_rows.iterrows():
        rows.append({
            "task": r["task"],
            "train_mode": r["train_mode"],
            "feature_set": r["feature_set"],
            "model": r["model"],
            "n_folds": int(r["n_folds"]),
            "n_folds_beating_null_ap": int(r["n_folds_beating_null_ap"]),
            "n_folds_beating_null_brier": int(r["n_folds_beating_null_brier"]),
            "n_folds_beating_null_calibration": int(
                r["n_folds_beating_null_calibration"]
            ),
            "n_folds_beating_both": int(r["n_folds_beating_both"]),
            "passes_success_rule": bool(
                int(r["n_folds"]) >= 2 and int(r["n_folds_beating_both"]) >= 2
            ),
            "macro_average_precision": float(r["average_precision"]),
            "macro_gini": float(r["gini"]),
            "macro_ece_10q": float(r["ece_10q"]),
            "macro_calibration_accuracy": float(r["calibration_accuracy"]),
            "macro_brier": float(r["brier"]),
            "macro_ap_skill_vs_mean_null": float(
                r["ap_skill_vs_mean_null"]
            ),
            "macro_brier_skill_vs_mean_null": float(
                r["brier_skill_vs_mean_null"]
            ),
        })
    return pd.DataFrame(rows).sort_values(
        ["task", "train_mode", "passes_success_rule", "macro_average_precision"],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)


def day_bootstrap_ci(piv, y_true, day_ids, metadata, n_boot, seed, block_ids=None):
    """Percentile CI from resampling month blocks of test days."""
    if n_boot is None or n_boot <= 0:
        return []
    day_ids = np.asarray(day_ids)
    y_true = np.asarray(y_true, dtype=float)
    block_source = day_ids if block_ids is None else np.asarray(block_ids)
    unique_blocks = np.unique(block_source)
    block_indices = [np.flatnonzero(block_source == b) for b in unique_blocks]
    n_blocks = len(block_indices)
    if n_blocks < 2:
        return []
    rng = np.random.default_rng(seed)
    cols = list(piv.columns)
    preds = {c: piv[c].to_numpy(dtype=float) for c in cols}
    bin_ids = {c: quantile_bin_ids(preds[c], n_bins=10) for c in cols}
    point = {c: binary_metrics(y_true, preds[c]) for c in cols}
    boot_ap = {c: [] for c in cols}
    boot_brier = {c: [] for c in cols}
    boot_gini = {c: [] for c in cols}
    boot_cal = {c: [] for c in cols}
    for _ in range(n_boot):
        sampled = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[b] for b in sampled])
        yb = y_true[idx]
        both = len(np.unique(yb)) > 1
        for c in cols:
            pb = np.clip(preds[c][idx], 0.0, 1.0)
            boot_brier[c].append(float(brier_score_loss(yb, pb)))
            if both:
                auc_b = float(roc_auc_score(yb, pb))
                boot_gini[c].append(float(2.0 * auc_b - 1.0))
                boot_ap[c].append(float(average_precision_score(yb, pb)))
            else:
                boot_gini[c].append(np.nan)
                boot_ap[c].append(np.nan)
            ece_b = ece_from_bins(yb, pb, bin_ids[c][idx])
            boot_cal[c].append(
                float(1.0 - ece_b) if np.isfinite(ece_b) else np.nan
            )
    rows = []
    for c in cols:
        fs, model = c.split("::", 1)
        for metric_name, values, point_key in (
            ("average_precision", boot_ap[c], "average_precision"),
            ("brier", boot_brier[c], "brier"),
            ("gini", boot_gini[c], "gini"),
            ("calibration_accuracy", boot_cal[c], "calibration_accuracy"),
        ):
            vals = np.asarray(values, dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                lo = hi = np.nan
            else:
                lo, hi = np.percentile(vals, [2.5, 97.5])
            row = dict(metadata)
            row.update({
                "feature_set": fs,
                "model": model,
                "metric": metric_name,
                "estimate": point[c][point_key],
                "ci_low": float(lo),
                "ci_high": float(hi),
                "n_boot": int(n_boot),
                "n_days": int(len(np.unique(day_ids))),
                "n_blocks": int(n_blocks),
            })
            rows.append(row)
    return rows


def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _panel_axes(nf, width=5.6, height=4.8):
    ncols = min(4, max(1, nf))
    nrows = int(np.ceil(nf / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(width * ncols, height * nrows), squeeze=False
    )
    return fig, axes.ravel()


def plot_pr_curves(fold_records, out_dir, qtag, task):
    nf = len(fold_records)
    if nf == 0:
        return
    fig, axes = _panel_axes(nf, width=5.6, height=4.8)
    for idx, (yr, piv, y_true) in enumerate(fold_records):
        ax = axes[idx]
        base_rate = float(np.mean(y_true))
        for col in TRAINED_COLUMNS:
            if col not in piv.columns:
                continue
            p = np.clip(piv[col].to_numpy(dtype=float), 0.0, 1.0)
            precision, recall, _ = precision_recall_curve(y_true, p)
            ap = average_precision_score(y_true, p)
            label = col.replace("::", " / ")
            ax.plot(recall, precision, linewidth=1.7,
                    label=f"{label} (AP={ap:.3f})")
        if "baseline::mean_null" in piv.columns:
            ax.axhline(
                base_rate, color="black", linestyle="--", linewidth=1.1,
                label=f"mean_null level (AP={base_rate:.3f})",
            )
        if "baseline::all_edge_null" in piv.columns:
            ax.scatter(
                [1.0], [base_rate], marker="x", s=60, color="black", zorder=5,
                label="all_edge_null point (same PR point)",
            )
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Test year {yr}", fontsize=9)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.legend(fontsize=6, loc="best")
        ax.grid(alpha=0.25)
    for j in range(nf, len(axes)):
        axes[j].axis("off")
    fig.suptitle(
        f"Precision-recall curves by test year: {task} (q={qtag}, h=0)",
        fontsize=12,
    )
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"pr_curves_q{qtag}.png"))


def plot_model_comparison(overall, out_dir, qtag, task, source_w=120, target_w=180):
    specs = [
        ("all", "logistic", "all_logistic", "#1f77b4"),
        ("baseline", "mean_null", "mean_null", "#2ca02c"),
        ("baseline", "all_edge_null", "all_edge_null", "#d62728"),
    ]
    labels = []
    metric_values = {"average_precision": [], "gini": [],
                     "calibration_accuracy": []}
    colors = []
    for fs, model, label, color in specs:
        cell = overall[
            (overall["feature_set"] == fs) & (overall["model"] == model)
        ]
        if cell.empty:
            continue
        labels.append(label)
        for metric in metric_values:
            metric_values[metric].append(float(cell[metric].iloc[0]))
        colors.append(color)
    if not labels:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.4))
    x = np.arange(len(labels))
    panels = [
        ("average_precision", "Average precision (higher is better)",
         "Average precision"),
        ("gini", "Gini (higher is better)", "Gini"),
        ("calibration_accuracy", "Calibration accuracy (higher is better)",
         "Calibration accuracy = 1 - ECE (10 quantile bins)"),
    ]
    for ax, (metric, ylabel, title) in zip(axes, panels):
        vals = metric_values[metric]
        ax.bar(x, vals, color=colors, alpha=0.88)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        for i, v in enumerate(vals):
            if np.isfinite(v):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        f"Model comparison: {task}, w{source_w} -> w{target_w} same-day (h=0) "
        f"(macro average over test years, q={qtag})",
        fontsize=12,
    )
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"model_comparison_q{qtag}.png"))


def plot_calibration(fold_records, out_dir, qtag, task):
    nf = len(fold_records)
    if nf == 0:
        return
    fig, axes = _panel_axes(nf, width=5.4, height=4.8)
    for idx, (yr, piv, y_true) in enumerate(fold_records):
        ax = axes[idx]
        ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=0.9,
                label="perfect")
        observed_rate = float(np.mean(y_true))
        for col in TRAINED_COLUMNS:
            if col not in piv.columns:
                continue
            p = np.clip(piv[col].to_numpy(dtype=float), 0.0, 1.0)
            if np.std(p) < 1e-12:
                continue
            prob_true, prob_pred = calibration_curve(
                y_true, p, n_bins=10, strategy="quantile"
            )
            ax.plot(prob_pred, prob_true, marker="o", markersize=4,
                    linewidth=1.4, label=col.replace("::", " / "))
        for col, marker in (
            ("baseline::mean_null", "D"),
            ("baseline::all_edge_null", "s"),
        ):
            if col not in piv.columns:
                continue
            p = np.clip(piv[col].to_numpy(dtype=float), 0.0, 1.0)
            ax.plot(
                [float(np.mean(p))], [observed_rate],
                marker=marker, linestyle="none", markersize=7,
                label=col.replace("::", " / "),
            )
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive fraction")
        ax.set_title(f"Test year {yr}", fontsize=9)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.25)
    for j in range(nf, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"Calibration by test year: {task} (q={qtag})", fontsize=12)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"calibration_q{qtag}.png"))


def plot_probability_distribution(fold_records, out_dir, qtag, task):
    nf = len(fold_records)
    if nf == 0:
        return
    fig, axes = _panel_axes(nf, width=5.8, height=4.2)
    for idx, (yr, piv, y_true) in enumerate(fold_records):
        ax = axes[idx]
        col = "all::logistic" if "all::logistic" in piv.columns else "iqd_only::logistic"
        if col not in piv.columns:
            ax.axis("off")
            continue
        p = piv[col].to_numpy(dtype=float)
        bins = np.linspace(0, 1, 41)
        ax.hist(p[y_true == 0], bins=bins, alpha=0.55, density=True,
                label="label=0", color="#d62728")
        ax.hist(p[y_true == 1], bins=bins, alpha=0.55, density=True,
                label="label=1", color="#1f77b4")
        ax.set_yscale("log")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Density (log scale)")
        ax.set_title(f"Test year {yr}: {col}", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)
    for j in range(nf, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"Predicted probability distribution: {task} (q={qtag})", fontsize=12)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"prob_distribution_q{qtag}.png"))


def plot_precision_by_fold(by_fold, out_dir, qtag, task):
    trained = by_fold[
        by_fold["feature_set"].eq("all")
        & by_fold["model"].eq("logistic")
    ].copy()
    if trained.empty:
        return
    base = by_fold[
        by_fold["feature_set"].eq("baseline")
        & by_fold["model"].eq("mean_null")
    ].copy()
    years = sorted(int(y) for y in trained["fold"].unique())
    if not years:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.2))
    series = [("all", "all_logistic")]
    for ax, metric, title in [
        (axes[0], "average_precision", "Average precision by test year"),
        (axes[1], "gini", "Gini by test year"),
        (axes[2], "calibration_accuracy",
         "Calibration accuracy (1 - ECE) by test year"),
    ]:
        x = np.arange(len(years))
        width = 0.36 / max(1, len(series))
        for i, (fs, label) in enumerate(series):
            vals = []
            for yr in years:
                cell = trained[
                    (trained["fold"] == yr) & (trained["feature_set"] == fs)
                ]
                vals.append(float(cell[metric].iloc[0]) if not cell.empty else np.nan)
            ax.bar(x + (i - (len(series) - 1) / 2.0) * width, vals, width=width, label=label)
        base_vals = []
        for yr in years:
            cell = base[base["fold"] == yr]
            base_vals.append(float(cell[metric].iloc[0]) if not cell.empty else np.nan)
        ax.plot(x, base_vals, color="black", linestyle="--", marker="D",
                markersize=4, linewidth=1.1, label="mean_null (base rate)")
        ax.set_xticks(x)
        ax.set_xticklabels([str(y) for y in years], rotation=45, ha="right")
        ax.set_title(title)
        ax.set_ylabel(metric)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Fold metrics: {task} (q={qtag})", fontsize=12)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"fold_metrics_q{qtag}.png"))


def plot_logistic_coefficients(coefs, out_dir, qtag, task):
    if coefs.empty:
        return
    selected = coefs[coefs["feature_set"].eq("all")]
    chosen = "all"
    if selected.empty:
        chosen = sorted(coefs["feature_set"].unique())[0]
        selected = coefs[coefs["feature_set"] == chosen]
    agg = selected.groupby("feature")["coef"].agg(["mean", "std"]).reset_index()
    agg["abs_mean"] = agg["mean"].abs()
    top = agg.sort_values("abs_mean", ascending=False).head(15).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    colors = ["#1f77b4" if v >= 0 else "#d62728" for v in top["mean"]]
    ax.barh(top["feature"], top["mean"], color=colors, alpha=0.85)
    if top["std"].notna().any():
        ax.errorbar(
            top["mean"], top["feature"], xerr=top["std"].fillna(0.0),
            fmt="none", ecolor="black", elinewidth=0.8, capsize=2,
        )
    ax.axvline(0.0, color="black", linewidth=0.7)
    ax.set_xlabel("Standardized logistic coefficient (mean across folds)")
    ax.set_title(f"Top logistic coefficients: {task} ({chosen}, q={qtag})")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"logistic_coefficients_q{qtag}.png"))


def plot_grouped_importance(group_imp, out_dir, qtag, task):
    if group_imp.empty:
        return
    selected = group_imp[group_imp["feature_set"].eq("all")]
    chosen = "all"
    if selected.empty:
        chosen = sorted(group_imp["feature_set"].unique())[0]
        selected = group_imp[group_imp["feature_set"] == chosen]
    present_groups = sorted(selected["group"].unique())
    groups = [g for g in GROUP_ORDER if g in present_groups]
    groups += [g for g in present_groups if g not in set(groups)]
    if not groups:
        groups = present_groups
    agg = selected.groupby("group")["importance_mean"].mean().reindex(
        groups
    ).reset_index()
    vals = agg["importance_mean"].fillna(0.0).to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    colors = ["#1f77b4" if v >= 0 else "#d62728" for v in vals]
    ax.barh(agg["group"], vals, color=colors, alpha=0.85)
    ax.axvline(0.0, color="black", linewidth=0.7)
    ax.set_xlabel("Brier score increase after permutation")
    ax.set_title(f"Grouped permutation importance: {task} ({chosen}, q={qtag})")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"permutation_importance_grouped_q{qtag}.png"))


def plot_feature_importance(feature_imp, out_dir, qtag, task):
    if feature_imp.empty:
        return
    selected = feature_imp[feature_imp["feature_set"].eq("all")]
    chosen = "all"
    if selected.empty:
        chosen = sorted(feature_imp["feature_set"].unique())[0]
        selected = feature_imp[feature_imp["feature_set"] == chosen]
    agg = (
        selected.groupby("feature")["importance_mean"].mean().reset_index()
        .sort_values("importance_mean", ascending=False).head(15)
        .sort_values("importance_mean")
    )
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in agg["importance_mean"]]
    ax.barh(agg["feature"], agg["importance_mean"], color=colors, alpha=0.85)
    ax.axvline(0.0, color="black", linewidth=0.7)
    ax.set_xlabel("Brier score increase after permutation")
    ax.set_title(f"Top feature permutation importance: {task} ({chosen}, q={qtag})")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"top_feature_importance_q{qtag}.png"))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate edge-level same-day cross-scale classification models"
    )
    parser.add_argument("--feature-dir", default="Data/exploratory_studies/E1-a_features")
    parser.add_argument("--model-dir", default="Data/exploratory_studies/E1-b_models")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E1-c_evaluation")
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--source-w", type=int, default=DEFAULT_SOURCE_W)
    parser.add_argument("--target-w", type=int, default=DEFAULT_TARGET_W)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--tasks", default=DEFAULT_TASKS)
    parser.add_argument("--plot-train-mode", default="leave_one_year_out")
    parser.add_argument("--bootstrap-reps", type=int, default=100)
    parser.add_argument("--bootstrap-train-modes", default="leave_one_year_out")
    parser.add_argument("--bootstrap-feature-sets", default="all,iqd_only")
    parser.add_argument("--bootstrap-models", default="logistic")
    parser.add_argument(
        "--bootstrap-baselines", default="all_edge_null,mean_null"
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    t0 = time.time()

    os.makedirs(args.output_dir, exist_ok=True)
    plots_root = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_root, exist_ok=True)
    qtag = f"{args.q:g}"
    tasks = parse_list_arg(args.tasks)

    pred_path = os.path.join(args.model_dir, f"predictions_q{qtag}.csv.gz")
    folds_path = os.path.join(args.model_dir, f"folds_q{qtag}.csv")
    coef_path = os.path.join(args.model_dir, f"logistic_coefficients_q{qtag}.csv")
    group_path = os.path.join(args.model_dir, f"grouped_permutation_importance_q{qtag}.csv")
    feature_path = os.path.join(args.model_dir, f"feature_permutation_importance_q{qtag}.csv")
    for path in (pred_path, folds_path):
        if not os.path.exists(path):
            raise SystemExit(f"Missing input: {path}")

    checks = []

    def add_check(name, passed, detail=""):
        checks.append((name, bool(passed), detail))

    print(f"Loading predictions: {pred_path}")
    pred = pd.read_csv(
        pred_path,
        dtype={
            "task": "category",
            "train_mode": "category",
            "row_index": np.int64,
            "feature_set": "category",
            "model": "category",
            "fold_test_year": np.int16,
            "y_pred": np.float32,
        },
    )
    needed = {
        "task", "train_mode", "row_index", "feature_set",
        "model", "fold_test_year", "y_pred",
    }
    if not needed.issubset(pred.columns):
        raise ValueError(f"Predictions missing columns: {needed - set(pred.columns)}")
    pred["task"] = pred["task"].astype(str)
    pred["train_mode"] = pred["train_mode"].astype(str)
    pred["feature_set"] = pred["feature_set"].astype(str)
    pred["model"] = pred["model"].astype(str)

    meta_by_task = {}
    all_rows_in_range = True
    all_labels_binary = True
    all_meta_shapes = True
    for task in tasks:
        feat_path = os.path.join(
            args.feature_dir,
            edge_feature_filename(task, args.q, args.source_w, args.target_w, args.horizon),
        )
        if not os.path.exists(feat_path):
            raise SystemExit(f"Missing feature metadata: {feat_path}")
        feature_cols = list(pd.read_csv(feat_path, nrows=0).columns)
        meta = pd.read_csv(
            feat_path,
            usecols=[
                "row_index", "task", "year", "t_index", "label",
                "source_w", "target_w", "h", "date",
            ],
        )
        meta = meta.sort_values("row_index").reset_index(drop=True)
        all_meta_shapes &= bool(
            np.array_equal(meta["row_index"].to_numpy(), np.arange(len(meta)))
        )
        labels = pd.to_numeric(meta["label"], errors="coerce").to_numpy(dtype=float)
        all_labels_binary &= bool(set(np.unique(labels[np.isfinite(labels)]).tolist()) <= {0.0, 1.0})
        all_labels_binary &= bool(np.isfinite(labels).all())
        meta_by_task[task] = {
            "labels": labels,
            "years": meta["year"].to_numpy(dtype=int),
            "days": meta["t_index"].to_numpy(dtype=int),
            "months": pd.to_datetime(meta["date"], errors="coerce")
                .dt.to_period("M").astype(str).to_numpy(),
            "source_w": meta["source_w"].to_numpy(),
            "target_w": meta["target_w"].to_numpy(),
            "h": meta["h"].to_numpy(),
            "task_col": meta["task"].astype(str).to_numpy(),
            "feature_cols": feature_cols,
        }

    add_check("labels_binary", all_labels_binary, "all task labels finite and in {0,1}")
    add_check("task_feature_row_indices_sequential", all_meta_shapes,
              "row_index equals positional order for every task")
    task_set_ok = set(pred["task"].unique()) == set(tasks)
    add_check("prediction_tasks_match", task_set_ok,
              f"pred={sorted(pred['task'].unique())}, expected={tasks}")

    pred_labels = np.full(len(pred), np.nan)
    pred_years = np.full(len(pred), -1, dtype=int)
    pred_days = np.full(len(pred), -1, dtype=int)
    in_range = True
    for task in tasks:
        m = meta_by_task[task]
        mask = pred["task"].to_numpy() == task
        ridx = pred.loc[mask, "row_index"].to_numpy(dtype=np.int64)
        if ridx.size == 0:
            continue
        if ridx.min() < 0 or ridx.max() >= len(m["labels"]):
            in_range = False
            continue
        pred_labels[mask] = m["labels"][ridx]
        pred_years[mask] = m["years"][ridx]
        pred_days[mask] = m["days"][ridx]
    add_check("row_index_in_range", in_range, "all task row indices within feature tables")
    pred["y_true"] = pred_labels
    pred["row_year"] = pred_years
    pred["day_id"] = pred_days

    dup = int(pred.duplicated(
        subset=["task", "train_mode", "row_index", "feature_set", "model", "fold_test_year"]
    ).sum())
    add_check("unique_prediction_keys", dup == 0, f"duplicates={dup}")
    year_ok = bool((
        pred["fold_test_year"].to_numpy(dtype=int) == pred["row_year"]
    ).all())
    add_check("fold_year_matches_row_year", year_ok,
              "all prediction rows match their feature-table year")
    finite_pred = np.isfinite(pred["y_pred"].to_numpy(dtype=float))
    add_check("finite_predictions", bool(finite_pred.all()),
              f"nonfinite={int((~finite_pred).sum())}")
    pred = pred[np.isfinite(pred["y_pred"].to_numpy(dtype=float))].copy()

    meta_ok = True
    for task in tasks:
        m = meta_by_task[task]
        meta_ok &= bool(
            set(np.unique(m["source_w"]).tolist()) == {args.source_w}
            and set(np.unique(m["target_w"]).tolist()) == {args.target_w}
            and set(np.unique(m["h"]).tolist()) == {args.horizon}
            and set(np.unique(m["task_col"]).tolist()) == {task}
        )
    add_check("feature_source_target_horizon", meta_ok,
              f"sw={args.source_w}, tw={args.target_w}, h={args.horizon}")
    add_check("same_day_horizon_zero", args.horizon == 0,
              f"h={args.horizon}")

    target_graph_prefix = f"f_graph_w{args.target_w}_"
    target_cross_col = f"f_cross_edge_w{args.target_w}"
    leaky_cols = []
    for task in tasks:
        for c in meta_by_task[task]["feature_cols"]:
            if (
                c.startswith("f_tgt_")
                or c.startswith(target_graph_prefix)
                or c == target_cross_col
            ):
                leaky_cols.append(f"{task}:{c}")
    add_check("no_target_window_leakage", len(leaky_cols) == 0,
              f"leaky_columns={leaky_cols[:5]}")

    folds = pd.read_csv(folds_path)
    add_check("folds_nonempty", not folds.empty, f"n_folds={len(folds)}")
    loyo_leak = 0
    loyo_incomplete = 0
    loyo_coverage = {}
    if not folds.empty:
        for _, fr in folds.iterrows():
            test_year = int(fr["test_year"])
            train_years = {
                int(x) for x in str(fr["train_years"]).split(",") if x.strip()
            }
            if test_year in train_years:
                loyo_leak += 1
            mode = str(fr.get("train_mode", ""))
            if mode == "leave_one_year_out":
                task = str(fr["task"])
                all_years = {
                    int(y) for y in np.unique(meta_by_task[task]["years"]).tolist()
                }
                if (task, mode) not in loyo_coverage:
                    loyo_coverage[(task, mode)] = {"tested": set(), "expected": all_years}
                loyo_coverage[(task, mode)]["tested"].add(test_year)
                if train_years != all_years - {test_year}:
                    loyo_incomplete += 1
    loyo_missing = sum(
        len(expected - tested)
        for tested, expected in (
            (v["tested"], v["expected"]) for v in loyo_coverage.values()
        )
    )
    add_check("held_out_year_not_in_training", loyo_leak == 0,
              f"leaking_folds={loyo_leak}")
    add_check("loyo_uses_all_other_years", loyo_incomplete == 0,
              f"incomplete_loyo_folds={loyo_incomplete}")
    add_check("loyo_covers_all_years", loyo_missing == 0,
              f"loyo_groups={len(loyo_coverage)}, missing_years={loyo_missing}")

    by_fold_frames = []
    primary_records = {}
    bootstrap_rows = []
    baseline_ok = True
    models_ok = True
    coverage_ok = True
    plot_train_mode = args.plot_train_mode
    bootstrap_modes = set(parse_list_arg(args.bootstrap_train_modes))
    bootstrap_feature_sets = set(parse_list_arg(args.bootstrap_feature_sets))
    bootstrap_models = set(parse_list_arg(args.bootstrap_models))
    bootstrap_baselines = set(parse_list_arg(args.bootstrap_baselines))

    tasks_present = [t for t in tasks if (pred["task"] == t).any()]
    modes_present = sorted(pred["train_mode"].unique())
    if plot_train_mode not in modes_present and modes_present:
        plot_train_mode = (
            "leave_one_year_out"
            if "leave_one_year_out" in modes_present
            else modes_present[0]
        )
    seed_counter = 0

    for task in tasks_present:
        for mode in modes_present:
            sub_task_mode = pred[
                (pred["task"] == task) & (pred["train_mode"] == mode)
            ]
            fold_years = sorted(int(x) for x in sub_task_mode["fold_test_year"].unique())
            rec_list = []
            for yr in fold_years:
                fold_pred = sub_task_mode[sub_task_mode["fold_test_year"] == yr]
                if fold_pred.duplicated(
                    subset=["row_index", "feature_set", "model"]
                ).any():
                    baseline_ok = False
                piv = fold_pred.pivot(
                    index="row_index",
                    columns=["feature_set", "model"],
                    values="y_pred",
                )
                piv.columns = [f"{fs}::{m}" for fs, m in piv.columns]
                piv = piv.sort_index()
                fold_cols = set(piv.columns)
                if not set(BASELINE_COLUMNS).issubset(fold_cols):
                    baseline_ok = False
                if not set(TRAINED_COLUMNS).issubset(fold_cols):
                    models_ok = False
                if piv.isna().any().any():
                    coverage_ok = False
                ridx = piv.index.to_numpy(dtype=np.int64)
                y_fold = meta_by_task[task]["labels"][ridx]
                day_ids = meta_by_task[task]["days"][ridx]
                month_ids = meta_by_task[task]["months"][ridx]
                meta_fold = {
                    "task": task,
                    "train_mode": mode,
                    "source_w": args.source_w,
                    "target_w": args.target_w,
                    "h": args.horizon,
                    "fold": int(yr),
                }
                by_fold_frames.append(metrics_from_pivot(piv, y_fold, meta_fold))
                rec_list.append((int(yr), piv.astype(float), y_fold))

                if mode in bootstrap_modes and args.bootstrap_reps > 0:
                    boot_cols = []
                    for c in piv.columns:
                        fs, model = c.split("::", 1)
                        if fs == "baseline":
                            if model in bootstrap_baselines:
                                boot_cols.append(c)
                        elif model in bootstrap_models and fs in bootstrap_feature_sets:
                            boot_cols.append(c)
                    if boot_cols:
                        seed_counter += 1
                        bootstrap_rows.extend(day_bootstrap_ci(
                            piv[boot_cols].astype(float), y_fold, day_ids,
                            metadata={k: meta_fold[k] for k in (
                                "task", "train_mode", "source_w", "target_w",
                                "h", "fold",
                            )},
                            n_boot=args.bootstrap_reps,
                            seed=args.random_state + seed_counter,
                            block_ids=month_ids,
                        ))
            if mode == plot_train_mode:
                primary_records[task] = rec_list

    add_check("baselines_present", baseline_ok,
              "all_edge_null and mean_null in every task/mode/fold")
    add_check("comparison_models_present", models_ok,
              "all/logistic and iqd_only/logistic in every task/mode/fold")
    add_check("all_model_groups_cover_test_rows", coverage_ok,
              "no missing model predictions on test rows")
    if not by_fold_frames:
        raise SystemExit("No prediction folds found.")

    by_fold_df = pd.concat(by_fold_frames, ignore_index=True)
    by_fold_df = by_fold_df.sort_values(
        ["task", "train_mode", "fold", "feature_set", "model"]
    ).reset_index(drop=True)
    overall_df = macro_average_overall(
        by_fold_df, args.source_w, args.target_w, args.horizon
    )
    overall_df = overall_df.sort_values(
        ["task", "train_mode", "feature_set", "model"]
    ).reset_index(drop=True)
    success_df = make_success_rule_table(overall_df, by_fold_df)
    bootstrap_df = pd.DataFrame(bootstrap_rows)

    overall_csv = os.path.join(args.output_dir, f"metrics_overall_q{qtag}.csv")
    by_fold_csv = os.path.join(args.output_dir, f"metrics_by_fold_q{qtag}.csv")
    bootstrap_csv = os.path.join(args.output_dir, f"bootstrap_ci_q{qtag}.csv")
    success_csv = os.path.join(args.output_dir, f"success_rule_q{qtag}.csv")
    overall_df.to_csv(overall_csv, index=False)
    by_fold_df.to_csv(by_fold_csv, index=False)
    bootstrap_df.to_csv(bootstrap_csv, index=False)
    success_df.to_csv(success_csv, index=False)

    coefs = pd.read_csv(coef_path) if os.path.exists(coef_path) else pd.DataFrame()
    group_imp = pd.read_csv(group_path) if os.path.exists(group_path) else pd.DataFrame()
    feature_imp = pd.read_csv(feature_path) if os.path.exists(feature_path) else pd.DataFrame()

    for task in tasks_present:
        task_plots = os.path.join(plots_root, task)
        os.makedirs(task_plots, exist_ok=True)
        overall_task = overall_df[
            (overall_df["task"] == task)
            & (overall_df["train_mode"] == plot_train_mode)
        ].copy()
        by_fold_task = by_fold_df[
            (by_fold_df["task"] == task)
            & (by_fold_df["train_mode"] == plot_train_mode)
        ].copy()
        records = primary_records.get(task, [])
        plot_pr_curves(records, task_plots, qtag, task)
        plot_model_comparison(
            overall_task, task_plots, qtag, task,
            source_w=args.source_w, target_w=args.target_w,
        )
        plot_calibration(records, task_plots, qtag, task)
        plot_probability_distribution(records, task_plots, qtag, task)
        plot_precision_by_fold(by_fold_task, task_plots, qtag, task)
        if not coefs.empty:
            c = coefs[
                (coefs["task"] == task)
                & (coefs["train_mode"] == plot_train_mode)
            ]
            plot_logistic_coefficients(c, task_plots, qtag, task)
        if not group_imp.empty:
            g = group_imp[
                (group_imp["task"] == task)
                & (group_imp["train_mode"] == plot_train_mode)
            ]
            plot_grouped_importance(g, task_plots, qtag, task)
        if not feature_imp.empty:
            f = feature_imp[
                (feature_imp["task"] == task)
                & (feature_imp["train_mode"] == plot_train_mode)
            ]
            plot_feature_importance(f, task_plots, qtag, task)

    add_check(
        "metrics_and_tables_written",
        all(os.path.exists(p) for p in (overall_csv, by_fold_csv, bootstrap_csv, success_csv)),
        f"overall={len(overall_df)}, fold={len(by_fold_df)}, "
        f"bootstrap={len(bootstrap_df)}, success={len(success_df)}",
    )

    n_pass = sum(1 for _, ok, _ in checks if ok)
    lines = [
        f"Edge-level validation checks (q={qtag}, "
        f"w{args.source_w}->w{args.target_w}, h={args.horizon})",
        "=" * 72,
    ]
    for name, ok, detail in checks:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    lines.append("-" * 72)
    lines.append(f"{n_pass}/{len(checks)} checks passed.")
    check_path = os.path.join(args.output_dir, f"validation_checks_q{qtag}.txt")
    with open(check_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print(f"\nSaved: {overall_csv}")
    print(f"Saved: {by_fold_csv}")
    print(f"Saved: {bootstrap_csv}")
    print(f"Saved: {success_csv}")
    print(f"Saved plots to: {plots_root}")
    print(f"Evaluation complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
