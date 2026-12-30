#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E2-b: evaluate E2 tree models against the fixed E1 comparison entries.

Fixed main comparison entries (loaded from E1-b predictions):
  all / logistic
  iqd_only / logistic
  baseline / all_edge_null
  baseline / mean_null

Tree entries (loaded from E2-a predictions):
  lightgbm_baseline / logistic-style baseline features
  xgboost_baseline
  lightgbm_extended
  xgboost_extended

Main comparison tables and plots keep only all_logistic, mean_null,
all_edge_null, lightgbm_extended and xgboost_extended. The other entries stay
in the raw fold/overall CSV files.

Metrics, calibration diagnostics, stress/calm split, paired month-block bootstrap and
validation checks mirror E1-g/E1-h. Outputs go to E2-b_tree_evaluation/.
"""

import argparse
import importlib.util
import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline_common import format_q, market_stress_calm_years

DEFAULT_Q = 0.01
DEFAULT_SOURCE_W = 120
DEFAULT_TARGET_W = 180
DEFAULT_HORIZON = 0
DEFAULT_RANDOM_STATE = 42


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def edge_feature_filename(task, q, source_w, target_w, horizon):
    return (
        f"edge_features_{task}_q{format_q(q)}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.csv"
    )


def load_tree_predictions(path, entries, years, year_indices):
    """Chunked load of E2-a tree predictions aligned to E1-a row order."""
    fs_entries = {}
    for e in entries:
        # Entry names are <model>_<feature_set>.
        for fs in ("baseline", "extended"):
            suffix = "_" + fs
            if e.endswith(suffix):
                model = e[: -len(suffix)]
                fs_entries[(model, fs)] = e
                break
    parts = {yr: {e: [] for e in entries} for yr in years}
    coverage_ok = True
    alignment_ok = True
    finite_ok = True
    required_keys = set(fs_entries.keys())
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
        fs_vals = chunk["feature_set"].astype(str)
        model_vals = chunk["model"].astype(str)
        keys = list(zip(model_vals, fs_vals))
        mask = np.fromiter(
            (k in required_keys for k in keys), dtype=bool, count=len(chunk)
        )
        if not mask.any():
            continue
        sub = chunk.loc[mask]
        entry_vals = np.array(
            [fs_entries[(m, f)] for m, f in zip(model_vals[mask], fs_vals[mask])],
            dtype=object,
        )
        yr_vals = sub["fold_test_year"].to_numpy(dtype=np.int64)
        ridx_vals = sub["row_index"].to_numpy(dtype=np.int64)
        p_vals = sub["y_pred"].to_numpy(dtype=float)
        for yr in np.unique(yr_vals):
            if int(yr) not in parts:
                continue
            ymask = yr_vals == yr
            for e in np.unique(entry_vals[ymask]):
                emask = ymask & (entry_vals == e)
                parts[int(yr)][e].append((ridx_vals[emask], p_vals[emask]))
    out = {}
    for yr in years:
        expected = year_indices[yr]
        out[yr] = {}
        for e in entries:
            pieces = parts[yr][e]
            if not pieces:
                coverage_ok = False
                out[yr][e] = np.full(expected.size, np.nan)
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
            out[yr][e] = p
    return out, {
        "coverage_ok": coverage_ok,
        "alignment_ok": alignment_ok,
        "finite_ok": finite_ok,
        "entries_loaded": sorted(entries),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate tree models against fixed reference entries")
    parser.add_argument("--baseline-feature-dir", default="Data/exploratory_studies/E1-a_features")
    parser.add_argument("--tree-model-dir", default="Data/exploratory_studies/E2-a_tree_models")
    parser.add_argument("--e1-model-dir", default="Data/exploratory_studies/E1-b_models")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E2-b_tree_evaluation")
    parser.add_argument("--experiment-label", default="E2-b")
    parser.add_argument("--tree-model-label", default="E2-a")
    parser.add_argument("--reference-label", default="E1")
    parser.add_argument("--reference-model-label", default="E1-b")
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--source-w", type=int, default=DEFAULT_SOURCE_W)
    parser.add_argument("--target-w", type=int, default=DEFAULT_TARGET_W)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--bootstrap-reps", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--test-years", default="")
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.horizon != 0:
        raise SystemExit("E2-b requires --horizon 0.")
    os.makedirs(args.output_dir, exist_ok=True)
    qtag = format_q(args.q)
    t0 = time.time()
    checks = []

    def add_check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    e1e = load_module(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_metrics.py"), "e1e_helpers_e2b")

    feat_path = os.path.join(
        args.baseline_feature_dir,
        edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0),
    )
    e1_pred_path = os.path.join(args.e1_model_dir, f"predictions_q{qtag}.csv.gz")
    tree_pred_path = os.path.join(args.tree_model_dir, f"predictions_q{qtag}.csv.gz")
    tree_manifest_path = os.path.join(
        args.tree_model_dir, f"run_manifest_q{qtag}.json"
    )
    for p in (feat_path, e1_pred_path, tree_pred_path):
        if not os.path.exists(p):
            raise SystemExit(f"Missing input: {p}")

    print(f"Loading baseline keys/labels: {feat_path}")
    df = pd.read_csv(
        feat_path,
        usecols=["row_index", "year", "t_index", "label", "date"],
        dtype={
            "row_index": np.int64, "year": np.int16,
            "t_index": np.int32, "label": np.int8,
        },
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    all_years = sorted(int(y) for y in df["year"].unique())
    requested = [int(x) for x in str(args.test_years).split(",") if x.strip()]
    test_years = all_years if not requested else requested
    missing = [y for y in test_years if y not in all_years]
    if missing:
        raise SystemExit(f"Requested test years not found: {missing}")

    years_arr = df["year"].to_numpy(dtype=np.int64)
    tidx_arr = df["t_index"].to_numpy(dtype=np.int64)
    labels = df["label"].to_numpy(dtype=np.float64)
    year_indices = {yr: np.flatnonzero(years_arr == yr) for yr in all_years}
    row_index = df["row_index"].to_numpy(dtype=np.int64)
    add_check(
        "row_index_sequential",
        np.array_equal(row_index, np.arange(len(df), dtype=np.int64)),
        f"n_rows={len(df)}",
    )

    with open(tree_manifest_path) as f:
        tree_manifest = json.load(f)
    models = list(tree_manifest.get("models", []))
    feature_sets = list(tree_manifest.get("feature_sets", []))
    tree_entries = []
    for fs in feature_sets:
        for m in models:
            tree_entries.append(f"{m}_{fs}")
    add_check(
        "target_window_not_used",
        tree_manifest.get("target_window_used_for_features") is False,
        f"manifest target_window_used_for_features={tree_manifest.get('target_window_used_for_features')}",
    )
    leaky_cols = []
    for fs, cols in tree_manifest.get("feature_columns", {}).items():
        for c in cols:
            if (
                c.startswith("f_tgt_")
                or c.startswith(f"f_graph_w{args.target_w}_")
                or c == f"f_cross_edge_w{args.target_w}"
                or c.endswith(f"_w{args.target_w}")
                or f"_w{args.target_w}_" in c
            ):
                leaky_cols.append(c)
    add_check("no_target_window_feature_columns", len(leaky_cols) == 0,
              f"leaky={leaky_cols[:5]}")

    ref_names = [
        "all::logistic", "iqd_only::logistic",
        "baseline::mean_null", "baseline::all_edge_null",
    ]
    ref_map = {
        "all::logistic": "reference_full",
        "iqd_only::logistic": "reference_iqd_only",
        "baseline::mean_null": "mean_null",
        "baseline::all_edge_null": "all_edge_null",
    }
    print(f"Loading {args.reference_model_label} reference predictions: {e1_pred_path}")
    ref_raw, ref_info = e1e.load_reference_predictions(
        e1_pred_path, ref_names, all_years, year_indices
    )
    ref_preds = {
        yr: {ref_map[k]: v for k, v in ref_raw[yr].items()} for yr in all_years
    }
    del ref_raw
    add_check("reference_predictions_aligned", ref_info["alignment_ok"],
              f"{args.reference_model_label} predictions align with feature row_index")
    add_check("reference_predictions_finite", ref_info["finite_ok"],
              f"all {args.reference_model_label} reference predictions finite")

    print(f"Loading {args.tree_model_label} tree predictions: {tree_pred_path} entries={tree_entries}")
    tree_preds, tree_info = load_tree_predictions(
        tree_pred_path, tree_entries, all_years, year_indices
    )
    add_check("tree_predictions_present", tree_info["coverage_ok"],
              f"entries={tree_info['entries_loaded']}")
    add_check("tree_predictions_aligned", tree_info["alignment_ok"],
              f"{args.tree_model_label} predictions align with feature row_index")
    add_check("tree_predictions_finite", tree_info["finite_ok"],
              "all tree predictions finite")

    all_entries = [
        "reference_full", "reference_iqd_only",
        "mean_null", "all_edge_null",
    ] + tree_entries
    entry_types = {
        "reference_full": "reference",
        "reference_iqd_only": "reference",
        "mean_null": "baseline",
        "all_edge_null": "baseline",
    }
    for e in tree_entries:
        entry_types[e] = "tree_ablation"
    main_tree_entries = [
        e for e in ("lightgbm_extended", "xgboost_extended")
        if e in tree_entries
    ]
    main_entries = [
        "reference_full", "mean_null", "all_edge_null",
    ] + main_tree_entries
    MAIN_REQUIRED_ENTRIES = [
        "reference_full", "mean_null", "all_edge_null",
        "lightgbm_extended", "xgboost_extended",
    ]

    metric_rows = []
    bootstrap_by_year_rows = []
    bootstrap_arrays_by_year = {}
    coverage_ok = True
    finite_ok = True

    for test_year in test_years:
        t_fold = time.time()
        print(f"\n=== {args.experiment_label} evaluate test_year={test_year} ===")
        test_pos = year_indices[test_year]
        y_test = labels[test_pos]
        day_ids_test = tidx_arr[test_pos]
        _, test_day_groups = e1e.day_groups_from_days(day_ids_test)
        preds = {}
        for e in (
            "reference_full", "reference_iqd_only",
            "mean_null", "all_edge_null",
        ):
            p = ref_preds[test_year][e]
            preds[e] = p
            if p.size != test_pos.size or not np.isfinite(p).all():
                finite_ok = False
        for e in tree_entries:
            p = tree_preds[test_year][e]
            preds[e] = p
            if p.size != test_pos.size:
                coverage_ok = False
            if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
                finite_ok = False
        for e in all_entries:
            e1e.add_metric_row(
                metric_rows, int(test_year), e, entry_types[e],
                y_test, preds[e], test_day_groups,
                {
                    "source_w": args.source_w,
                    "target_w": args.target_w,
                    "horizon": args.horizon,
                },
            )
        if not args.skip_bootstrap and args.bootstrap_reps > 0:
            boot_entries = ["reference_full"] + main_tree_entries
            bin_ids = {
                e: e1e.quantile_bin_ids(preds[e], 10) for e in boot_entries
            }
            bin_ids["__null__"] = e1e.quantile_bin_ids(
                preds["mean_null"], 10
            )
            month_ids_test = df.iloc[test_pos]["date"].dt.to_period("M").astype(str).to_numpy()
            rows_boot, arrays_boot = e1e.paired_bootstrap_for_year(
                int(test_year), y_test, preds, bin_ids,
                preds["mean_null"],
                day_ids_test, boot_entries, "reference_full",
                n_boot=args.bootstrap_reps,
                seed=args.random_state + int(test_year),
                block_ids=month_ids_test,
            )
            bootstrap_by_year_rows.extend(rows_boot)
            bootstrap_arrays_by_year[int(test_year)] = arrays_boot
        print(f"  fold done in {time.time() - t_fold:.1f}s")

    by_fold_df = pd.DataFrame(metric_rows)
    if by_fold_df.empty:
        raise SystemExit("No metric rows produced.")

    # Per-fold prevalence-aware skill metrics against the candidate-prevalence null.
    base_null = by_fold_df[
        by_fold_df["entry"].eq("mean_null")
    ][["fold", "average_precision", "brier"]].rename(
        columns={
            "average_precision": "mean_null_ap",
            "brier": "mean_null_brier",
        }
    )
    by_fold_df = by_fold_df.merge(base_null, on="fold", how="left", validate="many_to_one")
    by_fold_df["ap_skill_vs_mean_null"] = (
        by_fold_df["average_precision"] - by_fold_df["mean_null_ap"]
    )
    prev_ap = by_fold_df["mean_null_ap"].to_numpy(dtype=float)
    by_fold_df["ap_lift_vs_mean_null"] = np.where(
        np.isfinite(prev_ap) & (prev_ap > 1e-15),
        by_fold_df["average_precision"].to_numpy(dtype=float) / np.where(prev_ap > 1e-15, prev_ap, 1.0),
        np.nan,
    )
    prev_brier = by_fold_df["mean_null_brier"].to_numpy(dtype=float)
    by_fold_df["brier_skill_vs_mean_null"] = np.where(
        np.isfinite(prev_brier) & (prev_brier > 1e-15),
        1.0 - by_fold_df["brier"].to_numpy(dtype=float) / np.where(prev_brier > 1e-15, prev_brier, 1.0),
        np.nan,
    )
    add_check("predictions_coverage", coverage_ok, "all entries full coverage")
    add_check("predictions_finite", finite_ok, "finite probs in [0,1]")
    dup = int(by_fold_df.duplicated(subset=["entry", "fold"]).sum())
    add_check("unique_entry_fold", dup == 0, f"duplicates={dup}")

    metric_cols = [
        "average_precision", "roc_auc", "gini", "within_day_auc_pair_weighted",
        "within_day_gini_pair_weighted", "brier", "log_loss", "ece_10q",
        "calibration_accuracy", "ece_100q", "calibration_accuracy_100q",
        "ece_10uniform", "calibration_accuracy_10uniform",
        "brier_reliability_10q", "brier_resolution_10q", "brier_uncertainty",
        "calibration_intercept", "calibration_slope", "mean_pred",
        "mean_pred_minus_observed", "day_rate_pred_pearson",
        "day_rate_pred_spearman",
        "mean_null_ap",
        "mean_null_brier",
        "ap_skill_vs_mean_null",
        "ap_lift_vs_mean_null",
        "brier_skill_vs_mean_null",
    ]
    macro_rows = []
    for entry in all_entries:
        g = by_fold_df[by_fold_df["entry"].eq(entry)]
        if g.empty:
            continue
        row = {
            "task": "persistence",
            "train_mode": "leave_one_year_out",
            "source_w": int(args.source_w),
            "target_w": int(args.target_w),
            "h": int(args.horizon),
            "entry": entry,
            "entry_type": entry_types[entry],
            "n_years": int(len(g)),
            "n_rows": int(g["n"].sum()),
            "n_positive": int(g["n_positive"].sum()),
        }
        for c in metric_cols:
            vals = pd.to_numeric(g[c], errors="coerce")
            row[c] = float(vals.mean()) if vals.notna().any() else np.nan
        macro_rows.append(row)
    overall_df = pd.DataFrame(macro_rows)

    boot_by_year_df = pd.DataFrame(bootstrap_by_year_rows)
    boot_macro_rows = []
    if not boot_by_year_df.empty and bootstrap_arrays_by_year:
        keys = set()
        for arrs in bootstrap_arrays_by_year.values():
            keys.update(arrs.keys())
        for (entry, comp, metric) in sorted(keys):
            year_arrays = []
            point_ests = []
            for yr in test_years:
                arr = bootstrap_arrays_by_year.get(int(yr), {}).get(
                    (entry, comp, metric)
                )
                if arr is not None:
                    year_arrays.append(np.asarray(arr, dtype=float))
                cell = boot_by_year_df[
                    boot_by_year_df["year"].eq(int(yr))
                    & boot_by_year_df["entry"].eq(entry)
                    & boot_by_year_df["comparison"].eq(comp)
                    & boot_by_year_df["metric"].eq(metric)
                ]
                if not cell.empty:
                    point_ests.append(float(cell["estimate"].iloc[0]))
            if not year_arrays:
                continue
            stacked = np.vstack(year_arrays)
            finite = np.isfinite(stacked)
            counts = finite.sum(axis=0)
            sums = np.where(finite, stacked, 0.0).sum(axis=0)
            macro_arr = np.divide(
                sums, counts,
                out=np.full(stacked.shape[1], np.nan, dtype=float),
                where=counts > 0,
            )
            finite_macro = macro_arr[np.isfinite(macro_arr)]
            point_est = float(np.mean(point_ests)) if point_ests else np.nan
            if finite_macro.size:
                lo, hi = np.percentile(finite_macro, [2.5, 97.5])
                boot_mean = float(np.mean(finite_macro))
                p_gt0 = float(np.mean(finite_macro > 0.0))
            else:
                lo = hi = boot_mean = p_gt0 = np.nan
            boot_macro_rows.append({
                "entry": entry, "comparison": comp, "metric": metric,
                "better_direction": e1e.BOOTSTRAP_METRICS[metric],
                "estimate": point_est, "boot_mean": boot_mean,
                "ci_low": float(lo) if np.isfinite(lo) else np.nan,
                "ci_high": float(hi) if np.isfinite(hi) else np.nan,
                "p_diff_gt_zero": p_gt0, "n_years": int(len(point_ests)),
                "n_boot": int(args.bootstrap_reps),
            })
    boot_macro_df = pd.DataFrame(boot_macro_rows)

    # Stress/calm years from market data (mean VIX), not model performance.
    stress_years, calm_years = market_stress_calm_years(test_years, n=3)

    add_check(
        "nonbaseline_macro_metrics_finite",
        all(
            np.isfinite(float(r[m]))
            for _, r in overall_df[
                ~overall_df["entry_type"].eq("baseline")
            ].iterrows()
            for m in ("average_precision", "gini", "calibration_accuracy", "brier")
        ),
        f"rows={len(overall_df)}",
    )

    paths = {
        "by_fold": os.path.join(args.output_dir, f"metrics_by_fold_q{qtag}.csv"),
        "overall": os.path.join(args.output_dir, f"metrics_overall_q{qtag}.csv"),
        "boot_year": os.path.join(args.output_dir, f"paired_bootstrap_by_year_q{qtag}.csv"),
        "boot_macro": os.path.join(args.output_dir, f"paired_bootstrap_macro_q{qtag}.csv"),
    }
    by_fold_df.to_csv(paths["by_fold"], index=False)
    overall_df.to_csv(paths["overall"], index=False)
    boot_by_year_df.to_csv(paths["boot_year"], index=False)
    boot_macro_df.to_csv(paths["boot_macro"], index=False)

    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    order = main_entries
    sub = overall_df.set_index("entry").reindex(
        [e for e in order if e in set(overall_df["entry"])]
    ).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    ypos = np.arange(len(sub))
    for ax, metric, title in [
        (axes[0, 0], "average_precision", "AP"),
        (axes[0, 1], "gini", "Gini"),
        (axes[1, 0], "calibration_accuracy", "Calibration accuracy (1-ECE)"),
        (axes[1, 1], "brier", "Brier"),
    ]:
        ax.barh(ypos, sub[metric].to_numpy(dtype=float))
        ax.set_yticks(ypos)
        ax.set_yticklabels(sub["entry"], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.25)
        for i, v in enumerate(sub[metric].to_numpy(dtype=float)):
            if np.isfinite(v):
                ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
    fig.suptitle(f"{args.experiment_label} tree models: macro metrics over LOYO test years", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"tree_macro_q{qtag}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    for entry in ["reference_full"] + main_tree_entries:
        s = by_fold_df[by_fold_df["entry"].eq(entry)].sort_values("year")
        if s.empty:
            continue
        for ax, metric in zip(axes.ravel(), ["gini", "ece_10q", "brier", "calibration_slope"]):
            ax.plot(s["year"], s[metric], marker="o", markersize=3, label=entry)
    for ax, title in zip(axes.ravel(), ["Gini by test year", "ECE 10q by test year", "Brier by test year", "Calibration slope by test year"]):
        ax.set_xticks(sorted(by_fold_df["year"].unique()))
        ax.set_xticklabels(
            [str(int(y)) for y in sorted(by_fold_df["year"].unique())],
            rotation=45, ha="right",
        )
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.25)
    axes.ravel()[-1].axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    fig.suptitle(f"{args.experiment_label} tree models vs {args.reference_label} reference by test year", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"tree_by_year_q{qtag}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    def fmt(v, nd=4):
        try:
            f = float(v)
        except Exception:
            return str(v)
        return f"{f:.{nd}f}" if np.isfinite(f) else "nan"

    lines = []
    lines.append(f"# {args.experiment_label} tree model evaluation (q={qtag}, w{args.source_w}->w{args.target_w}, h={args.horizon})")
    lines.append("")
    lines.append(
        f"LightGBM and XGBoost extended models trained with the same {args.reference_label} LOYO folds, "
        "same 500-row/day training cap and same seed logic. Main comparison "
        f"entries are all_logistic, mean_null, all_edge_null, lightgbm_extended and "
        f"xgboost_extended; the reference entries come from {args.reference_model_label} predictions."
    )
    lines.append("")
    lines.append("## Macro metrics")
    lines.append("")
    cols = [
        "entry", "average_precision", "gini", "within_day_gini_pair_weighted",
        "ece_10q", "calibration_accuracy", "brier", "calibration_slope",
        "mean_pred_minus_observed",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, r in sub.iterrows():
        lines.append(
            "| " + str(r["entry"]) + " | "
            + " | ".join(fmt(r[c]) for c in cols[1:]) + " |"
        )
    lines.append("")
    lines.append("## Prevalence-adjusted macro skill")
    lines.append("")
    skill_cols = [
        "entry", "average_precision", "mean_null_ap",
        "ap_skill_vs_mean_null", "ap_lift_vs_mean_null",
        "brier", "mean_null_brier",
        "brier_skill_vs_mean_null",
    ]
    lines.append("| " + " | ".join(skill_cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(skill_cols)) + " |")
    for _, r in sub.iterrows():
        lines.append(
            "| " + str(r["entry"]) + " | "
            + " | ".join(fmt(r[c]) for c in skill_cols[1:]) + " |"
        )
    lines.append("")
    lines.append(f"Stress years: {stress_years}; calm years: {calm_years}.")
    lines.append("")
    lines.append("## Stress vs calm behavior")
    lines.append("")
    lines.append("| entry | stress Gini | calm Gini | stress ECE | calm ECE | stress slope | calm slope | stress bias | calm bias |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in main_entries:
        if entry not in set(overall_df["entry"]):
            continue
        s = by_fold_df[by_fold_df["entry"].eq(entry)]
        ss = s[s["year"].isin(stress_years)]
        cc = s[s["year"].isin(calm_years)]
        lines.append(
            f"| {entry} | {fmt(ss['gini'].mean(), 3)} | {fmt(cc['gini'].mean(), 3)} | "
            f"{fmt(ss['ece_10q'].mean(), 3)} | {fmt(cc['ece_10q'].mean(), 3)} | "
            f"{fmt(ss['calibration_slope'].mean(), 3)} | {fmt(cc['calibration_slope'].mean(), 3)} | "
            f"{fmt(ss['mean_pred_minus_observed'].mean(), 3)} | "
            f"{fmt(cc['mean_pred_minus_observed'].mean(), 3)} |"
        )
    lines.append("")
    if not boot_macro_df.empty:
        lines.append("## Paired month-block bootstrap macro differences")
        lines.append("")
        lines.append("| entry | comparison | metric | estimate | 95% CI low | 95% CI high |")
        lines.append("|---|---|---|---:|---:|---:|")
        for _, r in boot_macro_df.iterrows():
            if r["entry"] not in main_tree_entries:
                continue
            if r["comparison"] not in ("mean_null", "reference_full"):
                continue
            lines.append(
                f"| {r['entry']} | {r['comparison']} | {r['metric']} | "
                f"{fmt(r['estimate'])} | {fmt(r['ci_low'])} | {fmt(r['ci_high'])} |"
            )
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Main entries: `all_logistic`, `mean_null` (constant training-fold "
        "mean label rate), `all_edge_null` (constant 1), `lightgbm_extended` and "
        "`xgboost_extended`."
    )
    lines.append(
        "- `iqd_only_logistic`, `lightgbm_baseline` and `xgboost_baseline` stay "
        "in the raw fold and overall CSV tables, but are not in the main tables or plots."
    )
    lines.append(
        "- Tree models use only non-target-window features; the target window "
        f"(`w{args.target_w}`) is excluded by construction and verified in validation checks."
    )
    summary_path = os.path.join(args.output_dir, f"tree_evaluation_summary_q{qtag}.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    skill_cols_check = [
        "ap_skill_vs_mean_null",
        "ap_lift_vs_mean_null",
        "brier_skill_vs_mean_null",
    ]
    add_check(
        "prevalence_skill_metrics_finite",
        all(np.isfinite(float(r[c])) for _, r in overall_df.iterrows() for c in skill_cols_check),
        f"rows={len(overall_df)}",
    )
    add_check(
        "all_tables_written",
        all(os.path.exists(p) for p in paths.values()) and os.path.exists(summary_path),
        f"tables={len(paths)}, summary={os.path.basename(summary_path)}",
    )
    add_check(
        "bootstrap_rows_nonempty",
        args.skip_bootstrap or (not boot_by_year_df.empty and not boot_macro_df.empty),
        f"by_year={len(boot_by_year_df)}, macro={len(boot_macro_df)}",
    )
    add_check(
        "metric_rows_expected",
        len(by_fold_df) == len(test_years) * len(all_entries),
        f"rows={len(by_fold_df)}, expected={len(test_years) * len(all_entries)}",
    )
    add_check(
        "main_comparison_entries_present",
        all(e in set(overall_df["entry"]) for e in MAIN_REQUIRED_ENTRIES),
        "all main comparison entries present",
    )

    n_pass = sum(1 for _, ok, _ in checks if ok)
    check_lines = [
        f"{args.experiment_label} validation checks (q={qtag}, w{args.source_w}->w{args.target_w}, h={args.horizon})",
        "=" * 78,
    ]
    for name, ok, detail in checks:
        check_lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    check_lines.append("-" * 78)
    check_lines.append(f"{n_pass}/{len(checks)} checks passed.")
    check_path = os.path.join(args.output_dir, f"validation_checks_q{qtag}.txt")
    with open(check_path, "w") as f:
        f.write("\n".join(check_lines) + "\n")
    print("\n".join(check_lines))
    print(f"\nSaved outputs to: {args.output_dir}")
    print(f"Summary: {summary_path}")
    print(f"{args.experiment_label} complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
