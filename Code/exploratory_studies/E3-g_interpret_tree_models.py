#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E3-g: exact TreeSHAP interpretability for E3 tree models across window pairs.

Runs the shared E2-c interpretability analysis for each E3 pair using saved
E3-e models and E3-f evaluation splits, then compiles a cross-pair
feature-family comparison for the extended tree models.

Default pairs:
  w35 -> w70, w70 -> w120, w35 -> w120, w70 -> w180

Outputs:
  E3-g_tree_interpretability/ws{source}_wt{target}/...
  E3-g_tree_interpretability/cross_pair_family_share_q{q}.csv
  E3-g_tree_interpretability/cross_pair_family_share_q{q}.png
  E3-g_tree_interpretability/cross_pair_summary_q{q}.md
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from interpretability_common import (
    DEFAULT_DEPENDENCE_SAMPLE_PER_FOLD,
    DEFAULT_Q,
    DEFAULT_RANDOM_STATE,
    DEFAULT_SAMPLE_PER_FOLD,
    FAMILY_COLORS,
    FAMILY_ORDER,
    fmt,
    run_pair_interpretability,
)
from pipeline_common import format_q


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


def plot_cross_pair(cross_df, out_path, qtag, models):
    ext = cross_df[cross_df["feature_set"].eq("extended")].copy()
    if ext.empty:
        ext = cross_df.copy()
    models_present = [m for m in models if m in set(ext["model"])]
    if not models_present:
        models_present = sorted(ext["model"].unique().tolist())
    pair_order = list(dict.fromkeys(ext["pair"].tolist()))
    families = [f for f in FAMILY_ORDER if f in set(ext["family"])]
    n = len(models_present)
    fig, axes = plt.subplots(1, n, figsize=(6.3 * n, 5.0), squeeze=False)
    for j, m in enumerate(models_present):
        ax = axes[0][j]
        sub = ext[ext["model"].eq(m)]
        bottom = np.zeros(len(pair_order), dtype=float)
        x = np.arange(len(pair_order))
        for fam in families:
            vals = []
            for token in pair_order:
                s = sub[sub["pair"].eq(token) & sub["family"].eq(fam)]["share"]
                vals.append(float(s.iloc[0]) if not s.empty else 0.0)
            vals = np.asarray(vals, dtype=float)
            ax.bar(x, vals, bottom=bottom, label=fam, color=FAMILY_COLORS.get(fam, None))
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(pair_order, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Share of mean |SHAP|")
        ax.set_title(f"extended / {m}", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        if j == 0:
            ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(
        f"Cross-pair TreeSHAP family shares for extended tree models (q={qtag})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="E3-g tree-model SHAP interpretability")
    parser.add_argument("--pairs", default="35:70,70:120,35:120,70:180")
    parser.add_argument("--baseline-feature-root", default="Data/exploratory_studies/E3-a_features_v2")
    parser.add_argument("--extended-feature-root", default="Data/exploratory_studies/E3-d_features_extended_v2")
    parser.add_argument("--model-root", default="Data/exploratory_studies/E3-e_tree_models_v2")
    parser.add_argument("--eval-root", default="Data/exploratory_studies/E3-f_tree_evaluation_v2")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E3-g_tree_interpretability_v2")
    parser.add_argument("--e1-interpret-dir", default="Data/exploratory_studies/E2-c_tree_interpretability")
    parser.add_argument(
        "--include-e1-anchor", action="store_true", default=True,
    )
    parser.add_argument(
        "--no-e1-anchor", dest="include_e1_anchor", action="store_false",
    )
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--sample-per-fold", type=int, default=DEFAULT_SAMPLE_PER_FOLD)
    parser.add_argument(
        "--dependence-sample-per-fold", type=int,
        default=DEFAULT_DEPENDENCE_SAMPLE_PER_FOLD,
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    args = parser.parse_args()

    if args.sample_per_fold <= 0:
        raise SystemExit("--sample-per-fold must be positive.")
    if args.dependence_sample_per_fold <= 0:
        raise SystemExit("--dependence-sample-per-fold must be positive.")

    pairs = parse_pairs(args.pairs)
    qtag = format_q(args.q)
    os.makedirs(args.output_dir, exist_ok=True)
    pair_results = {}
    for ws, wt in pairs:
        token = f"ws{ws}_wt{wt}"
        base_dir = os.path.join(args.baseline_feature_root, token)
        ext_dir = os.path.join(args.extended_feature_root, token)
        model_dir = os.path.join(args.model_root, token)
        eval_dir = os.path.join(args.eval_root, token)
        pair_out = os.path.join(args.output_dir, token)
        for p in (base_dir, ext_dir, model_dir, eval_dir):
            if not os.path.isdir(p):
                raise SystemExit(f"Missing input directory for {token}: {p}")
        pair_results[token] = run_pair_interpretability(
            experiment_label=f"E3-g {token}",
            baseline_feature_dir=base_dir,
            extended_feature_dir=ext_dir,
            model_dir=model_dir,
            eval_dir=eval_dir,
            output_dir=pair_out,
            source_w=ws,
            target_w=wt,
            q=args.q,
            horizon=0,
            sample_per_fold=args.sample_per_fold,
            dependence_sample_per_fold=args.dependence_sample_per_fold,
            random_state=args.random_state,
        )

    # Cross-pair family-share comparison.
    cross_parts = []
    models = []
    expected_pairs = [f"ws{ws}_wt{wt}" for ws, wt in pairs]
    for ws, wt in pairs:
        token = f"ws{ws}_wt{wt}"
        fam = pair_results[token]["family_importance"].copy()
        for m in fam["model"].unique().tolist():
            if m not in models:
                models.append(m)
        fam["pair"] = token
        fam["source_w"] = int(ws)
        fam["target_w"] = int(wt)
        cross_parts.append(fam)
    anchor_used = False
    if args.include_e1_anchor and os.path.isdir(args.e1_interpret_dir):
        e1_fam_path = os.path.join(
            args.e1_interpret_dir, f"shap_family_importance_q{qtag}.csv"
        )
        if os.path.exists(e1_fam_path):
            e1_fam = pd.read_csv(e1_fam_path)
            if not e1_fam.empty:
                for m in e1_fam["model"].unique().tolist():
                    if m not in models:
                        models.append(m)
                e1_fam["pair"] = "ws120_wt180"
                e1_fam["source_w"] = 120
                e1_fam["target_w"] = 180
                cross_parts.append(e1_fam)
                expected_pairs.append("ws120_wt180")
                anchor_used = True
    checks = []

    def add_check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    cross_df = pd.concat(cross_parts, ignore_index=True)
    cross_df = cross_df.sort_values(["source_w", "target_w", "feature_set", "model", "mean_abs_shap"],
                                    ascending=[True, True, True, True, False]).reset_index(drop=True)
    cross_csv = os.path.join(args.output_dir, f"cross_pair_family_share_q{qtag}.csv")
    cross_png = os.path.join(args.output_dir, f"cross_pair_family_share_q{qtag}.png")
    cross_md = os.path.join(args.output_dir, f"cross_pair_summary_q{qtag}.md")
    cross_df.to_csv(cross_csv, index=False)
    plot_cross_pair(cross_df, cross_png, qtag, models)

    ext = cross_df[cross_df["feature_set"].eq("extended")].copy()
    lines = [
        f"# E3-g cross-pair TreeSHAP family-share summary (q={qtag})",
        "",
        "Shares are computed from exact TreeSHAP contributions of the saved E3-e "
        "extended tree models on deterministic held-out samples. Stress/calm "
        "splits and per-pair details are in each pair subdirectory.",
        "",
    ]
    if anchor_used:
        lines.append(
            "The E1 anchor `ws120_wt180` is included from E2-c for direct "
            "comparison."
        )
        lines.append("")
    for m in [x for x in models if x in set(ext["model"])] or sorted(ext["model"].unique().tolist()):
        lines.append(f"## Extended / {m}")
        lines.append("")
        lines.append("| pair | family | mean \\|SHAP\\| | share | built-in share |")
        lines.append("|---|---|---:|---:|---:|")
        sub = ext[ext["model"].eq(m)].sort_values(
            ["source_w", "target_w", "mean_abs_shap"], ascending=[True, True, False]
        )
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['pair']} | {r['family']} | {fmt(r['mean_abs_shap'])} | "
                f"{fmt(r['share'])} | {fmt(r['builtin_share'])} |"
            )
        lines.append("")
    lines.append("## Plots")
    lines.append("")
    lines.append(f"- `{os.path.basename(cross_png)}`")
    lines.append("")
    with open(cross_md, "w") as f:
        f.write("\n".join(lines) + "\n")

    add_check(
        "all_pairs_present_in_cross_table",
        set(expected_pairs).issubset(set(cross_df["pair"])),
        f"expected={expected_pairs}, got={sorted(cross_df['pair'].unique().tolist())}",
    )
    ext_share_sums = ext.groupby(["pair", "model"])["share"].sum()
    add_check(
        "cross_pair_extended_shares_sum_to_one",
        len(ext_share_sums) == len(expected_pairs) * len(models)
        and np.allclose(ext_share_sums.to_numpy(dtype=float), 1.0, atol=1e-9),
        f"groups={len(ext_share_sums)}, models={models}",
    )
    add_check(
        "cross_pair_six_family_buckets",
        bool((ext.groupby(["pair", "model"])["family"].nunique() == len(FAMILY_ORDER)).all())
        and (cross_df.groupby(["pair", "feature_set", "model"])["family"].nunique() == len(FAMILY_ORDER)).all(),
        f"families={len(FAMILY_ORDER)}",
    )
    add_check(
        "cross_pair_outputs_written",
        all(os.path.exists(p) for p in [cross_csv, cross_png, cross_md]),
        f"csv={os.path.basename(cross_csv)}, png={os.path.basename(cross_png)}",
    )
    check_lines = [f"E3-g cross-pair validation checks (q={qtag})", "=" * 78]
    for name, ok, detail in checks:
        check_lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    check_lines.append("-" * 78)
    n_pass = sum(1 for _, ok, _ in checks if ok)
    check_lines.append(f"{n_pass}/{len(checks)} checks passed.")
    check_path = os.path.join(args.output_dir, f"validation_checks_q{qtag}.txt")
    with open(check_path, "w") as f:
        f.write("\n".join(check_lines) + "\n")
    print("\n".join(check_lines))
    print(f"Saved cross-pair family table: {cross_csv}")
    print(f"Saved cross-pair summary: {cross_md}")
    print("E3-g complete.")


if __name__ == "__main__":
    main()
