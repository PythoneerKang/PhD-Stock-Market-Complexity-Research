#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E3-c: evaluate logistic models for alternative window pairs.

Thin wrapper around E1-c, evaluating the fixed four comparison entries with the
same metrics, month-block bootstrap intervals and validation checks as E1.

Outputs:
  E3-c_evaluation/ws{source}_wt{target}/metrics_overall_q{q}.csv
  E3-c_evaluation/ws{source}_wt{target}/metrics_by_fold_q{q}.csv
  E3-c_evaluation/ws{source}_wt{target}/bootstrap_ci_q{q}.csv
  E3-c_evaluation/ws{source}_wt{target}/success_rule_q{q}.csv
  E3-c_evaluation/ws{source}_wt{target}/validation_checks_q{q}.txt
  E3-c_evaluation/ws{source}_wt{target}/plots/persistence/*.png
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
    parser = argparse.ArgumentParser(description="E3-c evaluate logistic models for pairs")
    parser.add_argument("--pairs", default="35:70,70:120,35:120,70:180")
    parser.add_argument("--feature-root", default="Data/exploratory_studies/E3-a_features_v2")
    parser.add_argument("--model-root", default="Data/exploratory_studies/E3-b_models_v2")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E3-c_evaluation_v2")
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument("--bootstrap-reps", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "E1-c_evaluate_models.py")
    if not os.path.exists(script):
        raise SystemExit(f"Missing E1-c evaluator: {script}")
    os.makedirs(args.output_dir, exist_ok=True)
    for ws, wt in parse_pairs(args.pairs):
        token = f"ws{ws}_wt{wt}"
        feat_dir = os.path.join(args.feature_root, token)
        model_dir = os.path.join(args.model_root, token)
        pair_out = os.path.join(args.output_dir, token)
        if not os.path.isdir(feat_dir) or not os.path.isdir(model_dir):
            raise SystemExit(
                f"Missing inputs for {token}: feature_dir={feat_dir}, model_dir={model_dir}"
            )
        os.makedirs(pair_out, exist_ok=True)
        cmd = [
            sys.executable, script,
            "--feature-dir", feat_dir,
            "--model-dir", model_dir,
            "--output-dir", pair_out,
            "--q", str(args.q),
            "--source-w", str(ws),
            "--target-w", str(wt),
            "--horizon", "0",
            "--tasks", "persistence",
            "--bootstrap-reps", str(args.bootstrap_reps),
            "--random-state", str(args.random_state),
        ]
        print(f"\n=== E3-c evaluating {token} ===")
        subprocess.run(cmd, check=True)
    print("\nE3-c complete.")


if __name__ == "__main__":
    main()
