#!/usr/bin/env python3
"""
Evaluate saved cross-scale models and make interpretability plots.

Inputs (in model_dir, default R07-0_models):
  predictions_q{q}.csv
  folds_q{q}.csv
  ridge_coefficients_q{q}.csv
  grouped_permutation_importance_q{q}.csv
  feature_permutation_importance_q{q}.csv

Outputs (in output_dir, default R08-0_evaluation):
  metrics_overall_q{q}.csv
  metrics_by_fold_q{q}.csv
  validation_checks_q{q}.txt
  plots/*.png

This script never retrains or refits models. It evaluates saved predictions
and compares every model against the mean baseline on the same test rows.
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

ARCHIVE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "Data", "miscellaneous", "graph_level_pilot",
)
DEFAULT_Q = 0.01


def parse_metric_values(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    n = int(y_true.size)
    out = {
        "n": n,
        "mae": np.nan,
        "rmse": np.nan,
        "r2": np.nan,
        "spearman": np.nan,
        "bias": np.nan,
    }
    if n == 0:
        return out
    err = y_pred - y_true
    out["mae"] = float(np.mean(np.abs(err)))
    out["rmse"] = float(np.sqrt(np.mean(err ** 2)))
    out["bias"] = float(np.mean(err))
    if n >= 2:
        sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
        sse = float(np.sum((y_true - y_pred) ** 2))
        out["r2"] = 1.0 - sse / sst if sst > 1e-15 else np.nan
    if n >= 3 and np.std(y_true) > 1e-15 and np.std(y_pred) > 1e-15:
        try:
            from scipy.stats import spearmanr
            val = spearmanr(y_true, y_pred).statistic
            out["spearman"] = float(val) if np.isfinite(val) else np.nan
        except Exception:
            out["spearman"] = np.nan
    return out


def metric_rows(df, group_cols):
    rows = []
    for key, g in df.groupby(group_cols, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row.update(parse_metric_values(g["y_true"], g["y_pred"]))
        base = parse_metric_values(g["y_true"], g["y_base"])
        row["base_mae"] = base["mae"]
        row["base_rmse"] = base["rmse"]
        row["mae_skill"] = (
            1.0 - row["mae"] / base["mae"]
            if np.isfinite(base["mae"]) and base["mae"] > 1e-15 else np.nan
        )
        row["rmse_skill"] = (
            1.0 - row["rmse"] / base["rmse"]
            if np.isfinite(base["rmse"]) and base["rmse"] > 1e-15 else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows)


def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def get_preferred_feature_set(df, pref=("all", "cross_all", "own")):
    for fs in pref:
        if (df["feature_set"] == fs).any():
            return fs
    return None


def plot_predicted_vs_actual(pred, target_var, out_dir, qtag):
    sub = pred[pred["target_var"] == target_var].copy()
    if sub.empty:
        return
    models = sorted(
        m for m in sub["model"].unique() if m not in ("mean_baseline",)
    )
    if not models:
        models = ["mean_baseline"]
    target_ws = sorted(int(x) for x in sub["target_w"].unique())
    fig, axes = plt.subplots(
        len(target_ws), len(models),
        figsize=(4.5 * len(models), 3.5 * len(target_ws)),
        squeeze=False,
    )
    for r, tw in enumerate(target_ws):
        for c, model in enumerate(models):
            ax = axes[r, c]
            cell = sub[(sub["target_w"] == tw) & (sub["model"] == model)]
            fs = get_preferred_feature_set(cell)
            if fs is None:
                ax.axis("off")
                continue
            cell = cell[cell["feature_set"] == fs]
            if cell.empty:
                ax.axis("off")
                continue
            years = sorted(cell["year"].unique())
            cmap = plt.get_cmap("tab10", max(1, len(years)))
            for idx, yr in enumerate(years):
                pts = cell[cell["year"] == yr]
                ax.scatter(
                    pts["y_true"], pts["y_pred"], s=14, alpha=0.65,
                    color=cmap(idx), label=str(int(yr)),
                )
            lo = min(cell["y_true"].min(), cell["y_pred"].min())
            hi = max(cell["y_true"].max(), cell["y_pred"].max())
            if np.isfinite(lo) and np.isfinite(hi):
                pad = 0.05 * (hi - lo if hi > lo else 1.0)
                ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad],
                        color="black", linewidth=0.8, linestyle="--")
            m = parse_metric_values(cell["y_true"], cell["y_pred"])
            ax.set_title(
                f"tw={tw}, {model}, {fs}\nMAE={m['mae']:.3f}, R2={m['r2']:.3f}",
                fontsize=9,
            )
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            if r == 0 and c == 0:
                ax.legend(title="Year", fontsize=7, loc="best")
    fig.suptitle(f"Predicted vs actual: {target_var} (q={qtag})", fontsize=12)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"predicted_vs_actual_{target_var}_q{qtag}.png"))


def plot_ablation(overall, target_var, out_dir, qtag):
    sub = overall[
        (overall["target_var"] == target_var)
        & (overall["feature_set"].isin(["own", "cross_all", "all"]))
    ].copy()
    if sub.empty:
        return
    models = sorted(sub["model"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(5.5 * len(models), 4.2), squeeze=False
    )
    for idx, model in enumerate(models):
        ax = axes[0, idx]
        cell = sub[sub["model"] == model]
        pivot = cell.pivot_table(
            index="target_w", columns="feature_set", values="mae_skill", aggfunc="mean"
        )
        cols = [c for c in ["own", "cross_all", "all"] if c in pivot.columns]
        if not cols:
            ax.axis("off")
            continue
        pivot = pivot[cols]
        pivot.plot(kind="bar", ax=ax)
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.set_title(f"{model}: MAE skill vs mean baseline")
        ax.set_xlabel("Target window")
        ax.set_ylabel("MAE skill (higher is better)")
        ax.legend(title="Feature set", fontsize=8)
    fig.suptitle(f"Cross-scale ablation: {target_var} (q={qtag})", fontsize=12)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"ablation_cross_scale_{target_var}_q{qtag}.png"))


def plot_ridge_coefficients(coefs, target_var, out_dir, qtag):
    if coefs.empty:
        return
    sub = coefs[
        (coefs["target_var"] == target_var) & (coefs["model"] == "ridge")
    ].copy()
    if sub.empty:
        return
    fs = "all" if (sub["feature_set"] == "all").any() else sorted(sub["feature_set"].unique())[0]
    sub = sub[sub["feature_set"] == fs]
    target_ws = sorted(int(x) for x in sub["target_w"].unique())
    if not target_ws:
        return
    fig, axes = plt.subplots(
        len(target_ws), 1,
        figsize=(9, max(2.6, 2.3 * len(target_ws))),
        squeeze=False,
    )
    for r, tw in enumerate(target_ws):
        ax = axes[r, 0]
        cell = sub[sub["target_w"] == tw]
        agg = cell.groupby("feature")["coef"].agg(["mean", "std"]).reset_index()
        agg["abs_mean"] = agg["mean"].abs()
        top = agg.sort_values("abs_mean", ascending=False).head(12).sort_values("mean")
        if top.empty:
            ax.axis("off")
            continue
        colors = ["#1f77b4" if v >= 0 else "#d62728" for v in top["mean"]]
        ax.barh(top["feature"], top["mean"], color=colors, alpha=0.85)
        if top["std"].notna().any():
            ax.errorbar(
                top["mean"], top["feature"], xerr=top["std"].fillna(0.0),
                fmt="none", ecolor="black", elinewidth=0.8, capsize=2,
            )
        ax.axvline(0.0, color="black", linewidth=0.7)
        ax.set_title(f"target_w={tw} ({fs} features, averaged across folds)")
        ax.set_xlabel("Standardized ridge coefficient")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(f"Ridge coefficients: {target_var} (q={qtag})", fontsize=12)
    fig.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"ridge_coefficients_{target_var}_q{qtag}.png"))


def plot_grouped_importance(group_imp, target_var, out_dir, qtag):
    if group_imp.empty:
        return
    sub = group_imp[group_imp["target_var"] == target_var].copy()
    if sub.empty:
        return
    fs = "all" if (sub["feature_set"] == "all").any() else sorted(sub["feature_set"].unique())[0]
    sub = sub[sub["feature_set"] == fs]
    models = sorted(sub["model"].unique())
    if not models:
        return
    groups = sorted(sub["group"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(5.5 * len(models), 4.2), squeeze=False
    )
    for idx, model in enumerate(models):
        ax = axes[0, idx]
        cell = sub[sub["model"] == model]
        pivot = cell.pivot_table(
            index="target_w", columns="group", values="importance_mean", aggfunc="mean"
        )
        cols = [g for g in groups if g in pivot.columns]
        if not cols:
            ax.axis("off")
            continue
        pivot = pivot[cols]
        pivot.plot(kind="bar", ax=ax)
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.set_title(f"{model}: grouped permutation importance")
        ax.set_xlabel("Target window")
        ax.set_ylabel("MAE increase after permutation")
        ax.legend(title="Feature group", fontsize=8)
    fig.suptitle(
        f"Grouped permutation importance: {target_var} (q={qtag})", fontsize=12
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(out_dir, f"permutation_importance_grouped_{target_var}_q{qtag}.png"),
    )


def plot_feature_importance(feature_imp, target_var, out_dir, qtag):
    if feature_imp.empty:
        return
    sub = feature_imp[feature_imp["target_var"] == target_var].copy()
    if sub.empty:
        return
    fs = "all" if (sub["feature_set"] == "all").any() else sorted(sub["feature_set"].unique())[0]
    sub = sub[sub["feature_set"] == fs]
    target_ws = sorted(int(x) for x in sub["target_w"].unique())
    if not target_ws:
        return
    fig, axes = plt.subplots(
        len(target_ws), 1,
        figsize=(9, max(2.6, 2.3 * len(target_ws))),
        squeeze=False,
    )
    for r, tw in enumerate(target_ws):
        ax = axes[r, 0]
        cell = sub[sub["target_w"] == tw]
        agg = (
            cell.groupby("feature")["importance_mean"]
            .mean().reset_index()
            .sort_values("importance_mean", ascending=False)
            .head(8)
            .sort_values("importance_mean")
        )
        if agg.empty:
            ax.axis("off")
            continue
        ax.barh(agg["feature"], agg["importance_mean"], color="#2ca02c", alpha=0.85)
        ax.axvline(0.0, color="black", linewidth=0.7)
        ax.set_title(f"target_w={tw} ({fs} features, RF top features)")
        ax.set_xlabel("MAE increase after permutation")
        ax.tick_params(axis="y", labelsize=7)
    fig.suptitle(
        f"Top feature permutation importance: {target_var} (q={qtag})", fontsize=12
    )
    fig.tight_layout()
    save_plot(
        fig,
        os.path.join(out_dir, f"top_feature_importance_{target_var}_q{qtag}.png"),
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved cross-scale models")
    parser.add_argument("--model-dir", default=os.path.join(ARCHIVE_DIR, "R07-0_models"))
    parser.add_argument("--output-dir", default=os.path.join(ARCHIVE_DIR, "R08-0_evaluation"))
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--plot-target", default="y_jaccard")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    plot_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    qtag = f"{args.q:g}"

    pred_path = os.path.join(args.model_dir, f"predictions_q{qtag}.csv")
    folds_path = os.path.join(args.model_dir, f"folds_q{qtag}.csv")
    if not os.path.exists(pred_path):
        raise SystemExit(f"Missing predictions file: {pred_path}")

    pred = pd.read_csv(pred_path)
    if pred.empty:
        raise SystemExit("Predictions file is empty.")

    checks = []
    failures = []

    # Baseline merge by row_id, target variable, and test fold.
    base = pred[
        (pred["feature_set"] == "baseline") & (pred["model"] == "mean_baseline")
    ][["row_id", "target_var", "fold_test_year", "y_pred"]].rename(
        columns={"y_pred": "y_base"}
    )
    dup_base = base.duplicated(["row_id", "target_var", "fold_test_year"]).sum()
    if dup_base:
        failures.append(f"Duplicate baseline prediction rows: {int(dup_base)}")
        base = base.drop_duplicates(["row_id", "target_var", "fold_test_year"])
    else:
        checks.append("PASS: baseline predictions are unique per row and fold")

    eval_df = pred.merge(
        base, on=["row_id", "target_var", "fold_test_year"], how="left",
    )
    missing_base = eval_df["y_base"].isna().sum()
    if missing_base:
        failures.append(f"Rows missing baseline prediction: {int(missing_base)}")
    else:
        checks.append("PASS: every prediction row has a matching baseline prediction")

    eval_df = eval_df[
        np.isfinite(eval_df["y_true"]) & np.isfinite(eval_df["y_pred"])
        & np.isfinite(eval_df["y_base"])
    ].copy()
    dup_pred = eval_df.duplicated(
        ["row_id", "target_var", "feature_set", "model", "fold_test_year"]
    ).sum()
    if dup_pred:
        failures.append(f"Duplicate prediction keys: {int(dup_pred)}")
    else:
        checks.append("PASS: prediction keys are unique")

    # Fold integrity check: only train on earlier years.
    if os.path.exists(folds_path):
        folds = pd.read_csv(folds_path)
        if folds.empty:
            failures.append("Folds table is empty")
        else:
            bad_folds = folds[folds["max_train_year"] >= folds["test_year"]]
            if len(bad_folds):
                failures.append(
                    f"Fold leakage: {len(bad_folds)} folds train on test year or later"
                )
            else:
                checks.append(
                    f"PASS: all {len(folds)} folds use only earlier years for training"
                )
    else:
        failures.append(f"Missing folds file: {folds_path}")

    wrong_year = eval_df[eval_df["fold_test_year"] != eval_df["year"]]
    if len(wrong_year):
        failures.append(f"Rows with fold_test_year != year: {len(wrong_year)}")
    else:
        checks.append("PASS: every test row belongs to its fold test year")

    # Confirm targets are built with h >= target_w.
    bad_h = eval_df[eval_df["h"] < eval_df["target_w"]]
    if len(bad_h):
        failures.append(f"Rows with h < target_w: {len(bad_h)}")
    else:
        checks.append("PASS: all evaluated rows have h >= target_w")

    overall = metric_rows(
        eval_df,
        ["target_w", "h", "target_var", "feature_set", "model"],
    )
    by_fold = metric_rows(
        eval_df,
        ["target_w", "h", "target_var", "feature_set", "model", "fold_test_year"],
    )
    overall.to_csv(
        os.path.join(args.output_dir, f"metrics_overall_q{qtag}.csv"), index=False
    )
    by_fold.to_csv(
        os.path.join(args.output_dir, f"metrics_by_fold_q{qtag}.csv"), index=False
    )

    # Plots
    plot_target = args.plot_target
    if plot_target not in pred["target_var"].unique():
        fallback = sorted(pred["target_var"].unique())[0]
        print(
            f"Plot target {plot_target} not found; using {fallback} for plots."
        )
        plot_target = fallback

    plot_predicted_vs_actual(pred, plot_target, plot_dir, qtag)
    plot_ablation(overall, plot_target, plot_dir, qtag)

    def read_optional_csv(path):
        if not os.path.exists(path):
            print(f"Missing optional file: {path}")
            return None
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            print(f"Empty optional file: {path}")
            return pd.DataFrame()

    coef_path = os.path.join(args.model_dir, f"ridge_coefficients_q{qtag}.csv")
    coefs = read_optional_csv(coef_path)
    if coefs is not None:
        plot_ridge_coefficients(coefs, plot_target, plot_dir, qtag)

    group_path = os.path.join(args.model_dir, f"grouped_permutation_importance_q{qtag}.csv")
    group_imp = read_optional_csv(group_path)
    if group_imp is not None:
        plot_grouped_importance(group_imp, plot_target, plot_dir, qtag)

    feat_path = os.path.join(args.model_dir, f"feature_permutation_importance_q{qtag}.csv")
    feat_imp = read_optional_csv(feat_path)
    if feat_imp is not None:
        plot_feature_importance(feat_imp, plot_target, plot_dir, qtag)

    checks_text = "\n".join(checks + (["FAIL: " + x for x in failures] if failures else []))
    check_path = os.path.join(args.output_dir, f"validation_checks_q{qtag}.txt")
    with open(check_path, "w") as f:
        f.write(checks_text + "\n")
    print(checks_text)
    print(
        f"Saved metrics, checks, and plots for q={qtag} in {args.output_dir}/"
    )
    if failures:
        raise SystemExit("Evaluation validation checks failed.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
