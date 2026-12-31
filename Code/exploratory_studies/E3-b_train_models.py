#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E3-b: train logistic models for alternative source->target window pairs.

Thin parameterized wrapper around E1-b so E3 uses the same four fixed model
entries, LOYO folds, 500-row/day cap, seed and target-window exclusion:

  all / logistic
  iqd_only / logistic  (exactly f_src_iqd and f_src_iqd_excess)
  baseline / all_edge_null  (constant 1)
  baseline / mean_null      (constant training-fold mean label rate)

Outputs:
  E3-b_models/ws{source}_wt{target}/predictions_q{q}.csv.gz
  E3-b_models/ws{source}_wt{target}/folds_q{q}.csv
  E3-b_models/ws{source}_wt{target}/run_manifest_q{q}.json
  E3-b_models/ws{source}_wt{target}/models/*.joblib
  ... plus coefficients/importances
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
        pairs.append((ws, wt))
    if not pairs:
        raise SystemExit("No window pairs supplied.")
    return pairs


def main():
    parser = argparse.ArgumentParser(description="E3-b train logistic models for pairs")
    parser.add_argument("--pairs", default="35:70,70:120,35:120,70:180")
    parser.add_argument("--feature-root", default="Data/exploratory_studies/E3-a_features_v2")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E3-b_models_v2")
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument("--max-train-per-day", type=int, default=500)
    parser.add_argument("--logreg-max-iter", type=int, default=150)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--loyo-buffer-days", type=int, default=180)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "E1-b_train_models.py")
    if not os.path.exists(script):
        raise SystemExit(f"Missing E1-b trainer: {script}")
    os.makedirs(args.output_dir, exist_ok=True)
    for ws, wt in parse_pairs(args.pairs):
        token = f"ws{ws}_wt{wt}"
        feat_dir = os.path.join(args.feature_root, token)
        pair_out = os.path.join(args.output_dir, token)
        if not os.path.isdir(feat_dir):
            raise SystemExit(f"Missing feature directory for {token}: {feat_dir}")
        os.makedirs(pair_out, exist_ok=True)
        cmd = [
            sys.executable, script,
            "--feature-dir", feat_dir,
            "--output-dir", pair_out,
            "--q", str(args.q),
            "--source-w", str(ws),
            "--target-w", str(wt),
            "--horizon", "0",
            "--max-train-per-day", str(args.max_train_per_day),
            "--logreg-max-iter", str(args.logreg_max_iter),
            "--random-state", str(args.random_state),
            "--loyo-buffer-days", str(args.loyo_buffer_days),
            "--tasks", "persistence",
            "--models", "logistic",
            "--feature-sets", "all,iqd_only",
            "--train-windows", "leave_one_year_out",
        ]
        if args.overwrite:
            cmd += ["--overwrite"]
        print(f"\n=== E3-b training {token} ===")
        subprocess.run(cmd, check=True)
    print("\nE3-b complete.")


if __name__ == "__main__":
    main()
