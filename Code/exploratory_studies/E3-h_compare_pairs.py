#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E3-h: compare tree models, logistic references and null baselines across
alternative source->target window pairs.

Reads E3-f tree evaluations (which include the fixed four E3 baseline entries)
and, when requested, the E1 w120->w180 anchor (E2-b tree evaluation plus the
E1-g extended logistic entry). Computes prevalence-adjusted skill metrics
consistently per test year, paired-bootstrap summaries, validation checks,
summary Markdown and comparison plots.

Outputs (default E3-h_pair_comparison):
  pair_comparison_macro_q{q}.csv
  pair_comparison_core_macro_q{q}.csv
  pair_comparison_by_year_q{q}.csv
  tree_gain_vs_logistic_q{q}.csv
  paired_bootstrap_q{q}.csv
  pair_comparison_summary_q{q}.md
  validation_checks_q{q}.txt
  plots/*.png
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

from pipeline_common import format_q

DEFAULT_Q = 0.01

CORE_ENTRIES = [
    "mean_null",
    "all_edge_null",
    "all_logistic",
    "lightgbm_extended",
    "xgboost_extended",
]
TREE_ENTRIES = [
    "lightgbm_extended",
    "xgboost_extended",
]
ENTRY_ORDER = [
    "mean_null", "all_edge_null", "all_logistic", "extended_logistic",
    "lightgbm_extended", "xgboost_extended",
]
ENTRY_META = {
    "mean_null": ("baseline", "mean_null", "null_baseline"),
    "all_edge_null": ("baseline", "all_edge_null", "null_baseline"),
    "all_logistic": ("all", "logistic", "logistic_baseline"),
    "iqd_only_logistic": ("iqd_only", "logistic", "logistic_iqd_only"),
    "lightgbm_baseline": ("baseline", "lightgbm", "tree_baseline"),
    "xgboost_baseline": ("baseline", "xgboost", "tree_baseline"),
    "lightgbm_extended": ("extended", "lightgbm", "tree_extended"),
    "xgboost_extended": ("extended", "xgboost", "tree_extended"),
    "extended_logistic": ("extended", "logistic", "logistic_extended"),
}
TREE_ENTRY_MAP = {
    "reference_full": "all_logistic",
    "reference_iqd_only": "iqd_only_logistic",
    "baseline_mean_null": "mean_null",
    "baseline_all_edge_null": "all_edge_null",
    "mean_null": "mean_null",
    "all_edge_null": "all_edge_null",
    "lightgbm_baseline": "lightgbm_baseline",
    "xgboost_baseline": "xgboost_baseline",
    "lightgbm_extended": "lightgbm_extended",
    "xgboost_extended": "xgboost_extended",
}
MACRO_AVG_COLS = [
    "average_precision", "roc_auc", "gini",
    "within_day_auc_pair_weighted", "within_day_gini_pair_weighted",
    "brier", "log_loss", "ece_10q", "calibration_accuracy",
    "calibration_intercept", "calibration_slope", "mean_pred",
    "mean_pred_minus_observed", "day_rate_pred_pearson",
    "day_rate_pred_spearman", "mean_null_ap",
    "mean_null_brier",
    "ap_skill_vs_mean_null", "ap_lift_vs_mean_null",
    "brier_skill_vs_mean_null",
]
SKILL_COLS = [
    "mean_null_ap",
    "mean_null_brier",
    "ap_skill_vs_mean_null",
    "ap_lift_vs_mean_null",
    "brier_skill_vs_mean_null",
]


def parse_pairs(text):
    pairs = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.replace("->", ":").replace(">", ":").split(":")
        if len(parts) != 2:
            raise SystemExit(f"Invalid pair '{item}'; expected SOURCE:TARGET")
        ws, wt = int(parts[0].lstrip("w")), int(parts[1].lstrip("w"))
        if ws == wt:
            raise SystemExit(f"source and target must differ: {item}")
        pairs.append((ws, wt))
    if not pairs:
        raise SystemExit("No window pairs supplied.")
    return pairs


def standardize_tree_eval(df, pair, ws, wt):
    """Map evaluator entry labels to common comparison entries."""
    out = df.copy()
    out["entry"] = out["entry"].map(TREE_ENTRY_MAP)
    if out["entry"].isna().any():
        unknown = sorted(set(df.loc[out["entry"].isna(), "entry"].astype(str)))
        raise SystemExit(f"Unrecognized tree-evaluator entries for {pair}: {unknown}")
    out["feature_set"] = out["entry"].map(lambda e: ENTRY_META[e][0])
    out["model"] = out["entry"].map(lambda e: ENTRY_META[e][1])
    out["entry_type"] = out["entry"].map(lambda e: ENTRY_META[e][2])
    out["pair"] = pair
    out["source_w"] = int(ws)
    out["target_w"] = int(wt)
    return out


def add_prevalence_skill(fold_df):
    """Compute per-fold skill metrics against the per-fold prevalence null."""
    out = fold_df.copy()
    for c in SKILL_COLS:
        if c in out.columns:
            out = out.drop(columns=[c])
    null = out[out["entry"].eq("mean_null")][
        ["pair", "year", "average_precision", "brier"]
    ].rename(columns={
        "average_precision": "mean_null_ap",
        "brier": "mean_null_brier",
    })
    out = out.merge(null, on=["pair", "year"], how="left", validate="many_to_one")
    out["ap_skill_vs_mean_null"] = (
        out["average_precision"] - out["mean_null_ap"]
    )
    prev_ap = out["mean_null_ap"].to_numpy(dtype=float)
    out["ap_lift_vs_mean_null"] = np.where(
        np.isfinite(prev_ap) & (prev_ap > 1e-15),
        out["average_precision"].to_numpy(dtype=float)
        / np.where(prev_ap > 1e-15, prev_ap, 1.0),
        np.nan,
    )
    prev_brier = out["mean_null_brier"].to_numpy(dtype=float)
    out["brier_skill_vs_mean_null"] = np.where(
        np.isfinite(prev_brier) & (prev_brier > 1e-15),
        1.0 - out["brier"].to_numpy(dtype=float)
        / np.where(prev_brier > 1e-15, prev_brier, 1.0),
        np.nan,
    )
    return out


def macro_from_folds(fold_df, available_cols):
    avg_cols = [c for c in MACRO_AVG_COLS if c in available_cols]
    rows = []
    group_cols = [
        "pair", "source_w", "target_w", "entry", "feature_set", "model", "entry_type",
    ]
    for keys, g in fold_df.groupby(group_cols, sort=False, dropna=False):
        row = dict(zip(group_cols, keys))
        row["n_years"] = int(g["year"].nunique())
        row["n_rows"] = int(g["n"].sum())
        row["n_positive"] = int(g["n_positive"].sum())
        if row["n_rows"] > 0:
            row["positive_rate"] = float(row["n_positive"] / row["n_rows"])
        else:
            row["positive_rate"] = np.nan
        for c in avg_cols:
            vals = pd.to_numeric(g[c], errors="coerce")
            row[c] = float(vals.mean()) if vals.notna().any() else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out["_entry_order"] = out["entry"].map({e: i for i, e in enumerate(ENTRY_ORDER)})
    out = out.sort_values(
        ["source_w", "target_w", "_entry_order"], kind="mergesort"
    ).drop(columns=["_entry_order"]).reset_index(drop=True)
    return out


def fmt(v, nd=4):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.{nd}f}" if np.isfinite(f) else "nan"


def main():
    parser = argparse.ArgumentParser(description="E3-h compare window pairs and tree models")
    parser.add_argument("--pairs", default="35:70,70:120,35:120,70:180")
    parser.add_argument("--experiment-label", default="E3-h")
    parser.add_argument("--allow-any-direction", action="store_true",
                        help="Allow reverse window pairs (source_w > target_w).")
    parser.add_argument("--tree-eval-root", default="Data/exploratory_studies/E3-f_tree_evaluation_v2")
    parser.add_argument("--baseline-eval-root", default="Data/exploratory_studies/E3-c_evaluation_v2")
    parser.add_argument("--include-e1-reference", action="store_true", default=True)
    parser.add_argument("--no-e1-reference", dest="include_e1_reference", action="store_false")
    parser.add_argument("--e1-pair", default="120:180")
    parser.add_argument("--e1-tree-eval-dir", default="Data/exploratory_studies/E2-b_tree_evaluation")
    parser.add_argument("--e1-baseline-eval-dir", default="Data/exploratory_studies/E1-c_evaluation")
    parser.add_argument("--e1-extended-eval-dir", default="Data/exploratory_studies/E1-g_extended_eval")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E3-h_pair_comparison_v2")
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    qtag = format_q(args.q)
    t0 = time.time()
    checks = []

    def add_check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    pair_specs = []
    for ws, wt in parse_pairs(args.pairs):
        pair_specs.append({
            "ws": ws, "wt": wt, "token": f"ws{ws}_wt{wt}", "is_e1": False,
            "tree_dir": os.path.join(args.tree_eval_root, f"ws{ws}_wt{wt}"),
            "baseline_dir": os.path.join(args.baseline_eval_root, f"ws{ws}_wt{wt}"),
            "extended_dir": None,
        })
    if args.include_e1_reference:
        ws, wt = parse_pairs(args.e1_pair)[0]
        pair_specs.append({
            "ws": ws, "wt": wt, "token": f"ws{ws}_wt{wt}", "is_e1": True,
            "tree_dir": args.e1_tree_eval_dir,
            "baseline_dir": args.e1_baseline_eval_dir,
            "extended_dir": args.e1_extended_eval_dir,
        })
    pair_specs = sorted(pair_specs, key=lambda d: (d["ws"], d["wt"]))

    missing = []
    fold_parts = []
    bootstrap_parts = []
    consistency_max = 0.0
    consistency_ok = True
    consistency_rows = 0
    baseline_entries = [
        ("all_logistic", "all", "logistic"),
        ("iqd_only_logistic", "iqd_only", "logistic"),
        ("mean_null", "baseline", "mean_null"),
        ("all_edge_null", "baseline", "all_edge_null"),
    ]
    for spec in pair_specs:
        td = spec["tree_dir"]
        f_path = os.path.join(td, f"metrics_by_fold_q{qtag}.csv")
        o_path = os.path.join(td, f"metrics_overall_q{qtag}.csv")
        if not (os.path.exists(f_path) and os.path.exists(o_path)):
            missing.append((spec["token"], td))
            continue
        token = spec["token"]
        ws, wt = spec["ws"], spec["wt"]
        folds = pd.read_csv(f_path)
        folds = standardize_tree_eval(folds, token, ws, wt)
        fold_parts.append(folds)

        # Optional E1-only extended logistic reference from E1-g.
        if spec["is_e1"] and spec["extended_dir"]:
            ext_path = os.path.join(
                spec["extended_dir"], f"metrics_by_fold_q{qtag}.csv"
            )
            if os.path.exists(ext_path):
                ext = pd.read_csv(ext_path)
                ext = ext[ext["entry"].eq("extended_logistic")].copy()
                if not ext.empty:
                    ext["entry"] = "extended_logistic"
                    ext["feature_set"] = ENTRY_META["extended_logistic"][0]
                    ext["model"] = ENTRY_META["extended_logistic"][1]
                    ext["entry_type"] = ENTRY_META["extended_logistic"][2]
                    ext["pair"] = token
                    ext["source_w"] = int(ws)
                    ext["target_w"] = int(wt)
                    fold_parts.append(ext)

        # Bootstrap summaries (already pairwise within each evaluation fold).
        b_path = os.path.join(td, f"paired_bootstrap_macro_q{qtag}.csv")
        if os.path.exists(b_path):
            b = pd.read_csv(b_path)
            b["pair"] = token
            b["source_w"] = int(ws)
            b["target_w"] = int(wt)
            b["comparison"] = b["comparison"].replace({
                "reference_full": "all_logistic",
            })
            bootstrap_parts.append(b)

        # Check that evaluator baseline metrics match E3-c/E1-c for fixed entries.
        base_dir = spec["baseline_dir"]
        base_overall = os.path.join(base_dir, f"metrics_overall_q{qtag}.csv")
        if os.path.exists(base_overall):
            bo = pd.read_csv(base_overall)
            to = pd.read_csv(o_path)
            to["entry_std"] = to["entry"].map(TREE_ENTRY_MAP)
            for entry_name, fs, model in baseline_entries:
                a = bo[
                    bo["feature_set"].eq(fs) & bo["model"].eq(model)
                ]
                b_match = to[to["entry_std"].eq(entry_name)]
                if a.empty or b_match.empty:
                    consistency_ok = False
                    continue
                for col in ("average_precision", "brier", "gini"):
                    if col not in a.columns or col not in b_match.columns:
                        continue
                    diff = abs(float(a[col].iloc[0]) - float(b_match[col].iloc[0]))
                    consistency_max = max(consistency_max, diff)
                    consistency_rows += 1
                    if not np.isfinite(diff) or diff > 1e-5:
                        consistency_ok = False

    add_check(
        "all_pairs_evaluated",
        len(missing) == 0 and len(pair_specs) > 0,
        f"missing={missing}, pairs={[s['token'] for s in pair_specs]}",
    )
    if not fold_parts:
        raise SystemExit(f"No pair evaluation metrics found. Missing: {missing}")

    fold_df = pd.concat(fold_parts, ignore_index=True)
    fold_df = add_prevalence_skill(fold_df)
    available_cols = set(fold_df.columns)
    macro_df = macro_from_folds(fold_df, available_cols)

    # Core grid excludes the E1-only extended logistic row.
    core_df = macro_df[macro_df["entry"].isin(CORE_ENTRIES)].copy()
    core_df["_entry_order"] = core_df["entry"].map({e: i for i, e in enumerate(CORE_ENTRIES)})
    core_df = core_df.sort_values(
        ["source_w", "target_w", "_entry_order"], kind="mergesort"
    ).drop(columns=["_entry_order"]).reset_index(drop=True)

    missing_entries = []
    for _, g in core_df.groupby("pair"):
        got = set(g["entry"])
        if got != set(CORE_ENTRIES):
            missing_entries.append((g["pair"].iloc[0], sorted(set(CORE_ENTRIES) - got)))
    add_check(
        "fixed_core_entries_per_pair",
        len(missing_entries) == 0,
        f"missing={missing_entries}",
    )

    pairs_in = core_df[["pair", "source_w", "target_w"]].drop_duplicates()
    direction_ok = bool((pairs_in["source_w"] < pairs_in["target_w"]).all())
    if args.allow_any_direction:
        direction_ok = bool((pairs_in["source_w"] != pairs_in["target_w"]).all())
    add_check(
        "pairs_valid_and_direction",
        direction_ok and pairs_in["pair"].is_unique,
        f"pairs={pairs_in['pair'].tolist()}, allow_any_direction={args.allow_any_direction}",
    )

    metric_check_cols = [
        "average_precision", "gini", "calibration_accuracy", "brier",
        "ap_skill_vs_mean_null", "brier_skill_vs_mean_null",
    ]
    add_check(
        "macro_metrics_finite",
        all(
            np.isfinite(float(r[c]))
            for _, r in core_df.iterrows()
            for c in metric_check_cols
        ),
        f"rows={len(core_df)}",
    )
    add_check(
        "baseline_metrics_consistent_with_reference_eval",
        consistency_ok and consistency_rows > 0,
        f"rows_checked={consistency_rows}, max_abs_diff={consistency_max:.3e}",
    )
    fold_skill = fold_df[fold_df["entry"].isin(CORE_ENTRIES)]
    add_check(
        "prevalence_skill_formula",
        bool(
            np.allclose(
                fold_skill["ap_skill_vs_mean_null"],
                fold_skill["average_precision"] - fold_skill["mean_null_ap"],
                equal_nan=True,
            )
            and np.allclose(
                fold_skill["brier_skill_vs_mean_null"],
                1.0 - fold_skill["brier"] / fold_skill["mean_null_brier"],
                equal_nan=True,
            )
        ),
        "per-fold AP skill = AP - prevalence-null AP; Brier skill = 1 - Brier / prevalence-null Brier",
    )

    # Tree gains vs all/logistic per pair.
    gain_rows = []
    metric_delta_cols = [
        "average_precision", "gini", "brier", "ece_10q", "calibration_accuracy",
        "ap_skill_vs_mean_null", "brier_skill_vs_mean_null",
    ]
    for token, g in macro_df.groupby("pair", sort=False):
        lg = g[g["entry"].eq("all_logistic")]
        if lg.empty:
            continue
        lrow = lg.iloc[0]
        for entry in TREE_ENTRIES + (["extended_logistic"] if (g["entry"] == "extended_logistic").any() else []):
            tr = g[g["entry"].eq(entry)]
            if tr.empty:
                continue
            trow = tr.iloc[0]
            row = {
                "pair": token,
                "source_w": int(trow["source_w"]),
                "target_w": int(trow["target_w"]),
                "entry": entry,
                "comparison": "all_logistic",
                "prevalence": float(trow["positive_rate"]),
            }
            for m in metric_delta_cols:
                row[f"{m}_entry"] = float(trow[m])
                row[f"{m}_logistic"] = float(lrow[m])
                row[f"{m}_delta"] = float(trow[m] - lrow[m])
            gain_rows.append(row)
    gain_df = pd.DataFrame(gain_rows)

    # Bootstrap compile.
    boot_df = pd.DataFrame()
    if bootstrap_parts:
        boot_df = pd.concat(bootstrap_parts, ignore_index=True)
        boot_df["_entry_order"] = boot_df["entry"].map(
            {e: i for i, e in enumerate(ENTRY_ORDER)}
        )
        boot_df = boot_df.sort_values(
            ["source_w", "target_w", "_entry_order", "comparison", "metric"],
            kind="mergesort",
        ).drop(columns=["_entry_order"]).reset_index(drop=True)
    add_check(
        "bootstrap_rows_nonempty",
        len(boot_df) > 0,
        f"rows={len(boot_df)}",
    )

    # Macro CSV columns.
    macro_cols = [
        "pair", "source_w", "target_w", "entry", "feature_set", "model",
        "entry_type", "n_years", "n_rows", "n_positive", "positive_rate",
    ] + [c for c in MACRO_AVG_COLS if c in macro_df.columns]
    macro_out = macro_df[macro_cols].copy()
    core_cols = [c for c in macro_cols if c in core_df.columns]
    paths = {
        "macro": os.path.join(args.output_dir, f"pair_comparison_macro_q{qtag}.csv"),
        "core_macro": os.path.join(args.output_dir, f"pair_comparison_core_macro_q{qtag}.csv"),
        "by_year": os.path.join(args.output_dir, f"pair_comparison_by_year_q{qtag}.csv"),
        "gains": os.path.join(args.output_dir, f"tree_gain_vs_logistic_q{qtag}.csv"),
        "bootstrap": os.path.join(args.output_dir, f"paired_bootstrap_q{qtag}.csv"),
    }
    macro_out.to_csv(paths["macro"], index=False)
    core_df[core_cols].to_csv(paths["core_macro"], index=False)
    fold_sort = fold_df.copy()
    fold_sort["_entry_order"] = fold_sort["entry"].map(
        {e: i for i, e in enumerate(ENTRY_ORDER)}
    )
    fold_out = fold_sort.sort_values(
        ["source_w", "target_w", "_entry_order", "year"], kind="mergesort"
    ).drop(columns=["_entry_order"]).reset_index(drop=True)
    fold_out.to_csv(paths["by_year"], index=False)
    gain_df.to_csv(paths["gains"], index=False)
    boot_df.to_csv(paths["bootstrap"], index=False)

    # ---------------- Plots ----------------
    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    pair_order = list(pairs_in["pair"])
    pair_labels = [f"w{int(r.source_w)}->w{int(r.target_w)}" for r in pairs_in.itertuples()]
    x = np.arange(len(pair_order))

    plot_entries = [
        "mean_null", "all_edge_null", "all_logistic",
        "lightgbm_extended", "xgboost_extended",
    ]
    colors = {
        "mean_null": "#2ca02c",
        "all_edge_null": "#d62728",
        "all_logistic": "#4d4d4d",
        "lightgbm_extended": "#08519c",
        "xgboost_extended": "#e6550d",
    }
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.2))
    for ax, metric, title in [
        (axes[0, 0], "ap_skill_vs_mean_null", "AP skill vs prevalence null"),
        (axes[0, 1], "brier_skill_vs_mean_null", "Brier skill vs prevalence null"),
        (axes[1, 0], "gini", "Gini"),
        (axes[1, 1], "ece_10q", "ECE (10 quantile bins; lower is better)"),
    ]:
        width = 0.8 / len(plot_entries)
        for j, entry in enumerate(plot_entries):
            vals = []
            for token in pair_order:
                s = core_df[core_df["pair"].eq(token) & core_df["entry"].eq(entry)]
                vals.append(float(s[metric].iloc[0]) if not s.empty else np.nan)
            vals = np.asarray(vals, dtype=float)
            ax.bar(
                x + (j - (len(plot_entries) - 1) / 2.0) * width,
                vals, width=width, label=entry, color=colors[entry],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(pair_labels, rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
        ax.axhline(0.0, color="black", linewidth=0.7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(f"Window pairs: tree vs logistic vs null (q={qtag})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(plots_dir, f"pair_comparison_skill_q{qtag}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Tree vs logistic deltas.
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    delta_entries = ["lightgbm_extended", "xgboost_extended"]
    delta_colors = {
        "lightgbm_extended": "#08519c",
        "xgboost_extended": "#e6550d",
    }
    for ax, metric, title in [
        (axes[0], "gini_delta", "Delta Gini vs all/logistic"),
        (axes[1], "ap_skill_vs_mean_null_delta", "Delta AP skill vs all/logistic"),
        (axes[2], "brier_skill_vs_mean_null_delta", "Delta Brier skill vs all/logistic"),
    ]:
        width = 0.8 / len(delta_entries)
        for j, entry in enumerate(delta_entries):
            vals = []
            for token in pair_order:
                s = gain_df[gain_df["pair"].eq(token) & gain_df["entry"].eq(entry)]
                vals.append(float(s[metric].iloc[0]) if not s.empty else np.nan)
            ax.bar(
                x + (j - (len(delta_entries) - 1) / 2.0) * width,
                vals, width=width, label=entry, color=delta_colors[entry],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(pair_labels, rotation=25, ha="right", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"Tree model gain over all/logistic by window pair (q={qtag})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(plots_dir, f"tree_vs_logistic_delta_q{qtag}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Prevalence adjustment scatter.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    scatter_entries = [
        ("all_logistic", "o", "#4d4d4d"),
        ("lightgbm_extended", "s", "#08519c"),
        ("xgboost_extended", "^", "#e6550d"),
    ]
    for ax, metric, title in [
        (axes[0], "average_precision", "AP vs candidate label rate"),
        (axes[1], "brier_skill_vs_mean_null", "Brier skill vs candidate label rate"),
    ]:
        for entry, marker, col in scatter_entries:
            sub = core_df[core_df["entry"].eq(entry)].sort_values("source_w")
            ax.scatter(
                sub["positive_rate"], sub[metric], marker=marker, s=46,
                color=col, label=entry, zorder=3,
            )
        # connect logistic and lightgbm extended for the same pair
        for token in pair_order:
            lg = core_df[core_df["pair"].eq(token) & core_df["entry"].eq("all_logistic")]
            tr = core_df[core_df["pair"].eq(token) & core_df["entry"].eq("lightgbm_extended")]
            if not lg.empty and not tr.empty:
                ax.plot(
                    [float(lg["positive_rate"].iloc[0]), float(tr["positive_rate"].iloc[0])],
                    [float(lg[metric].iloc[0]), float(tr[metric].iloc[0])],
                    color="#bdbdbd", linewidth=1.0, zorder=2,
                )
                ax.annotate(
                    token.replace("ws", "").replace("_wt", "->w"),
                    (float(tr["positive_rate"].iloc[0]), float(tr[metric].iloc[0])),
                    textcoords="offset points", xytext=(4, 3), fontsize=7,
                )
        ax.set_xlabel("Candidate label rate")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Prevalence-aware comparison across window pairs (q={qtag})", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"prevalence_adjustment_q{qtag}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)

    # E1 anchor tree vs logistic focused plot.
    e1 = macro_df.copy()
    e1 = e1[e1["source_w"].eq(120) & e1["target_w"].eq(180)]
    if not e1.empty:
        anchor_entries = [e for e in [
            "mean_null", "all_edge_null", "all_logistic", "extended_logistic",
            "lightgbm_extended", "xgboost_extended",
        ] if e in set(e1["entry"])]
        sub = e1.set_index("entry").reindex(anchor_entries).reset_index()
        fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.5))
        for ax, metric, title in [
            (axes[0, 0], "ap_skill_vs_mean_null", "AP skill vs prevalence null"),
            (axes[0, 1], "brier_skill_vs_mean_null", "Brier skill vs prevalence null"),
            (axes[1, 0], "gini", "Gini"),
            (axes[1, 1], "ece_10q", "ECE (lower is better)"),
        ]:
            vals = sub[metric].to_numpy(dtype=float)
            ax.barh(np.arange(len(sub)), vals, color="#4c78a8")
            ax.set_yticks(np.arange(len(sub)))
            ax.set_yticklabels(sub["entry"], fontsize=8)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=9)
            ax.grid(axis="x", alpha=0.25)
            for i, v in enumerate(vals):
                if np.isfinite(v):
                    ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
        fig.suptitle(f"E1 anchor w120->w180: tree models vs logistic/baseline (q={qtag})", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, f"e1_anchor_tree_vs_logistic_q{qtag}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ---------------- Summary Markdown ----------------
    lines = []
    lines.append(f"# {args.experiment_label} window-pair and tree-model comparison (q={qtag})")
    lines.append("")
    if args.include_e1_reference:
        lines.append(
            "All pairs use the same LOYO logic, 500-row/day cap and target-window "
            "exclusion. Pair tree results come from the pair tree evaluation; "
            "the E1 w120->w180 anchor uses E2-b tree results and the E1-g "
            "extended logistic entry."
        )
    else:
        lines.append(
            "All pairs use the same LOYO logic, 500-row/day cap and target-window "
            "exclusion. Pair tree results come from the pair tree evaluation."
        )
    lines.append("")
    lines.append("## Pair prevalence")
    lines.append("")
    lines.append("| pair | source_w | target_w | n_rows | prevalence |")
    lines.append("|---|---:|---:|---:|---:|")
    prev_df = core_df[core_df["entry"].eq("mean_null")].sort_values(["source_w", "target_w"])
    for _, r in prev_df.iterrows():
        lines.append(
            f"| {r['pair']} | {int(r['source_w'])} | {int(r['target_w'])} | "
            f"{int(r['n_rows'])} | {fmt(r['positive_rate'])} |"
        )
    lines.append("")
    lines.append("## Core macro metrics and prevalence-adjusted skill")
    lines.append("")
    cols = [
        "pair", "entry", "average_precision", "gini", "ece_10q", "calibration_accuracy",
        "brier", "ap_skill_vs_mean_null",
        "brier_skill_vs_mean_null",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, r in core_df.iterrows():
        lines.append(
            "| " + " | ".join(
                str(r[c]) if c in ("pair", "entry") else fmt(r[c]) for c in cols
            ) + " |"
        )
    lines.append("")
    lines.append("## Tree gain over all/logistic")
    lines.append("")
    lines.append(
        "| pair | entry | logistic Gini | tree Gini | delta Gini | "
        "logistic AP skill | tree AP skill | logistic Brier skill | tree Brier skill |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in gain_df.iterrows():
        lines.append(
            f"| {r['pair']} | {r['entry']} | {fmt(r['gini_logistic'])} | "
            f"{fmt(r['gini_entry'])} | {fmt(r['gini_delta'])} | "
            f"{fmt(r['ap_skill_vs_mean_null_logistic'])} | "
            f"{fmt(r['ap_skill_vs_mean_null_entry'])} | "
            f"{fmt(r['brier_skill_vs_mean_null_logistic'])} | "
            f"{fmt(r['brier_skill_vs_mean_null_entry'])} |"
        )
    lines.append("")
    # Paired bootstrap selected table.
    if not boot_df.empty:
        bsel = boot_df[
            boot_df["entry"].isin(["lightgbm_extended", "xgboost_extended"])
            & boot_df["comparison"].isin(["all_logistic", "mean_null"])
            & boot_df["metric"].isin(["gini", "average_precision", "brier"])
        ].copy()
        if not bsel.empty:
            lines.append("## Paired month-block bootstrap intervals (extended trees)")
            lines.append("")
            lines.append("| pair | entry | comparison | metric | estimate | 95% CI low | 95% CI high |")
            lines.append("|---|---|---|---|---:|---:|---:|")
            for _, r in bsel.iterrows():
                lines.append(
                    f"| {r['pair']} | {r['entry']} | {r['comparison']} | {r['metric']} | "
                    f"{fmt(r['estimate'])} | {fmt(r['ci_low'])} | {fmt(r['ci_high'])} |"
                )
            lines.append("")
    if not e1.empty:
        lines.append("## E1 anchor: w120->w180")
        lines.append("")
        anchor_entries = [e for e in [
            "mean_null", "all_edge_null", "all_logistic", "extended_logistic",
            "lightgbm_extended", "xgboost_extended",
        ] if e in set(e1["entry"])]
        lines.append("| entry | AP | Gini | ECE | Brier | AP skill | Brier skill |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for entry in anchor_entries:
            r = e1[e1["entry"].eq(entry)].iloc[0]
            lines.append(
                f"| {entry} | {fmt(r['average_precision'])} | {fmt(r['gini'])} | "
                f"{fmt(r['ece_10q'])} | {fmt(r['brier'])} | "
                f"{fmt(r['ap_skill_vs_mean_null'])} | "
                f"{fmt(r['brier_skill_vs_mean_null'])} |"
            )
        lines.append("")
    lines.append("## Plots")
    lines.append("")
    lines.append(f"- `plots/pair_comparison_skill_q{qtag}.png`")
    lines.append(f"- `plots/tree_vs_logistic_delta_q{qtag}.png`")
    lines.append(f"- `plots/prevalence_adjustment_q{qtag}.png`")
    if not e1.empty:
        lines.append(f"- `plots/e1_anchor_tree_vs_logistic_q{qtag}.png`")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Main comparison entries: `mean_null`, `all_edge_null`, `all_logistic`, "
        "`lightgbm_extended` and `xgboost_extended` (plus `extended_logistic` at the "
        "E1 anchor)."
    )
    lines.append(
        "- `mean_null` is the constant training-fold mean label rate. "
        "`all_edge_null` is the constant prediction 1 (every candidate is a target edge). "
        "`iqd_only_logistic`, `lightgbm_baseline` and `xgboost_baseline` stay in the "
        "raw pair CSV tables but not in the main tables or plots."
    )
    lines.append(
        "- `mean_null` and `all_edge_null` are fixed null baselines. "
        "AP skill = AP minus the mean-null AP; Brier skill = 1 minus "
        "Brier divided by the mean-null Brier. Both are computed per fold "
        "then macro-averaged over test years."
    )
    lines.append(
        "- Comparing raw AP/Gini across pairs is confounded by differing "
        "candidate prevalence; use the skill columns and prevalence-adjusted plots."
    )
    lines.append(
        "- Paired month-block bootstrap intervals are within pair. Cross-pair differences "
        "are descriptive because candidate sets differ."
    )
    summary_path = os.path.join(args.output_dir, f"pair_comparison_summary_q{qtag}.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    add_check(
        "outputs_written",
        all(os.path.exists(p) for p in paths.values()) and os.path.exists(summary_path),
        f"tables={len(paths)}, summary={os.path.basename(summary_path)}",
    )
    n_pass = sum(1 for _, ok, _ in checks if ok)
    check_lines = [
        f"{args.experiment_label} validation checks (q={qtag})",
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
    print(f"Saved: {paths['macro']}")
    print(f"Saved: {summary_path}")
    print(f"{args.experiment_label} complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
