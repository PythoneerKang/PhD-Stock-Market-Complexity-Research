#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E3-f: evaluate E3 tree models against the fixed four E3 baseline entries.

Wraps the validated E2-b evaluator with E3 paths and labels. Outputs include
macro/fold metrics, prevalence-adjusted skill metrics, paired month-block bootstrap
intervals, stress/calm summaries, plots and validation checks.

Default pairs:
  w35 -> w70, w70 -> w120, w35 -> w120, w70 -> w180

Outputs:
  E3-f_tree_evaluation/ws{source}_wt{target}/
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
    parser = argparse.ArgumentParser(description="E3-f evaluate tree models for pairs")
    parser.add_argument("--pairs", default="35:70,70:120,35:120,70:180")
    parser.add_argument("--baseline-feature-root", default="Data/exploratory_studies/E3-a_features_v2")
    parser.add_argument("--tree-model-root", default="Data/exploratory_studies/E3-e_tree_models_v2")
    parser.add_argument("--reference-model-root", default="Data/exploratory_studies/E3-b_models_v2")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E3-f_tree_evaluation_v2")
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument("--bootstrap-reps", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-years", default="")
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "E2-b_evaluate_tree_models.py")
    if not os.path.exists(script):
        raise SystemExit(f"Missing E2-b evaluator: {script}")
    os.makedirs(args.output_dir, exist_ok=True)
    for ws, wt in parse_pairs(args.pairs):
        token = f"ws{ws}_wt{wt}"
        base_dir = os.path.join(args.baseline_feature_root, token)
        tree_dir = os.path.join(args.tree_model_root, token)
        ref_dir = os.path.join(args.reference_model_root, token)
        pair_out = os.path.join(args.output_dir, token)
        for p in (base_dir, tree_dir, ref_dir):
            if not os.path.isdir(p):
                raise SystemExit(f"Missing input directory for {token}: {p}")
        os.makedirs(pair_out, exist_ok=True)
        cmd = [
            sys.executable, script,
            "--baseline-feature-dir", base_dir,
            "--tree-model-dir", tree_dir,
            "--e1-model-dir", ref_dir,
            "--output-dir", pair_out,
            "--q", str(args.q),
            "--source-w", str(ws),
            "--target-w", str(wt),
            "--horizon", "0",
            "--bootstrap-reps", str(args.bootstrap_reps),
            "--random-state", str(args.random_state),
            "--experiment-label", "E3-f",
            "--tree-model-label", "E3-e",
            "--reference-label", "E3 baseline",
            "--reference-model-label", "E3-b",
        ]
        if args.test_years:
            cmd += ["--test-years", args.test_years]
        if args.skip_bootstrap:
            cmd += ["--skip-bootstrap"]
        print(f"\n=== E3-f evaluating tree models {token} ===")
        subprocess.run(cmd, check=True)
    print("\nE3-f complete.")


if __name__ == "__main__":
    main()
