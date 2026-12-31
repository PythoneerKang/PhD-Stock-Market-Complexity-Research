#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E3-e: train LightGBM and XGBoost models for E3 window pairs.

Wraps the validated E2-a tree trainer per pair with the same LOYO folds,
500-row/day cap, seed formula, feature sets and target-window exclusion.
Models are saved for interpretability.

Default pairs:
  w35 -> w70, w70 -> w120, w35 -> w120, w70 -> w180

Outputs:
  E3-e_tree_models/ws{source}_wt{target}/
    predictions_q{q}.csv.gz, folds_q{q}.csv, run_manifest_q{q}.json,
    feature_importance_q{q}.csv, models/*.joblib
"""

import argparse
import os
import subprocess
import sys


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


def main():
    parser = argparse.ArgumentParser(description="E3-e train tree models for pairs")
    parser.add_argument("--pairs", default="35:70,70:120,35:120,70:180")
    parser.add_argument("--baseline-feature-root", default="Data/exploratory_studies/E3-a_features_v2")
    parser.add_argument("--extended-feature-root", default="Data/exploratory_studies/E3-d_features_extended_v2")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E3-e_tree_models_v2")
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument("--max-train-per-day", type=int, default=500)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--loyo-buffer-days", type=int, default=180)
    parser.add_argument("--test-years", default="")
    parser.add_argument("--feature-sets", default="baseline,extended")
    parser.add_argument("--models", default="lightgbm,xgboost")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--lgbm-n-estimators", type=int, default=250)
    parser.add_argument("--lgbm-learning-rate", type=float, default=0.05)
    parser.add_argument("--lgbm-num-leaves", type=int, default=31)
    parser.add_argument("--lgbm-min-child-samples", type=int, default=50)
    parser.add_argument("--lgbm-subsample", type=float, default=0.8)
    parser.add_argument("--lgbm-colsample", type=float, default=0.8)
    parser.add_argument("--lgbm-reg-lambda", type=float, default=5.0)
    parser.add_argument("--xgb-n-estimators", type=int, default=250)
    parser.add_argument("--xgb-max-depth", type=int, default=6)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--xgb-min-child-weight", type=float, default=5.0)
    parser.add_argument("--xgb-subsample", type=float, default=0.8)
    parser.add_argument("--xgb-colsample", type=float, default=0.8)
    parser.add_argument("--xgb-reg-lambda", type=float, default=5.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "E2-a_train_tree_models.py")
    if not os.path.exists(script):
        raise SystemExit(f"Missing E2-a trainer: {script}")
    os.makedirs(args.output_dir, exist_ok=True)
    for ws, wt in parse_pairs(args.pairs):
        token = f"ws{ws}_wt{wt}"
        base_dir = os.path.join(args.baseline_feature_root, token)
        ext_dir = os.path.join(args.extended_feature_root, token)
        pair_out = os.path.join(args.output_dir, token)
        if not os.path.isdir(base_dir):
            raise SystemExit(f"Missing baseline feature dir for {token}: {base_dir}")
        if "extended" in [x.strip() for x in args.feature_sets.split(",")] and not os.path.isdir(ext_dir):
            raise SystemExit(f"Missing extended feature dir for {token}: {ext_dir}")
        os.makedirs(pair_out, exist_ok=True)
        cmd = [
            sys.executable, script,
            "--experiment-tag", "E3-e",
            "--baseline-feature-dir", base_dir,
            "--extended-feature-dir", ext_dir,
            "--output-dir", pair_out,
            "--q", str(args.q),
            "--source-w", str(ws),
            "--target-w", str(wt),
            "--horizon", "0",
            "--max-train-per-day", str(args.max_train_per_day),
            "--random-state", str(args.random_state),
            "--loyo-buffer-days", str(args.loyo_buffer_days),
            "--feature-sets", args.feature_sets,
            "--models", args.models,
            "--n-jobs", str(args.n_jobs),
            "--lgbm-n-estimators", str(args.lgbm_n_estimators),
            "--lgbm-learning-rate", str(args.lgbm_learning_rate),
            "--lgbm-num-leaves", str(args.lgbm_num_leaves),
            "--lgbm-min-child-samples", str(args.lgbm_min_child_samples),
            "--lgbm-subsample", str(args.lgbm_subsample),
            "--lgbm-colsample", str(args.lgbm_colsample),
            "--lgbm-reg-lambda", str(args.lgbm_reg_lambda),
            "--xgb-n-estimators", str(args.xgb_n_estimators),
            "--xgb-max-depth", str(args.xgb_max_depth),
            "--xgb-learning-rate", str(args.xgb_learning_rate),
            "--xgb-min-child-weight", str(args.xgb_min_child_weight),
            "--xgb-subsample", str(args.xgb_subsample),
            "--xgb-colsample", str(args.xgb_colsample),
            "--xgb-reg-lambda", str(args.xgb_reg_lambda),
            "--save-models",
        ]
        if args.test_years:
            cmd += ["--test-years", args.test_years]
        if args.overwrite:
            cmd += ["--overwrite"]
        print(f"\n=== E3-e training tree models {token} ===")
        subprocess.run(cmd, check=True)
    print("\nE3-e complete.")


if __name__ == "__main__":
    main()
