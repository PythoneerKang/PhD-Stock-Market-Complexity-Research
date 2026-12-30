#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E2-c: exact TreeSHAP interpretability for the E1 w120->w180 tree models.

Uses the saved LightGBM/XGBoost fold models from E2-a and the E2-b evaluation
reference split. Outputs go to E2-c_tree_interpretability/.

Outputs:
  shap_feature_importance_q{q}.csv
  shap_family_importance_q{q}.csv
  shap_importance_by_fold_q{q}.csv
  shap_stress_calm_family_q{q}.csv
  shap_stress_calm_feature_q{q}.csv
  shap_stability_and_agreement_q{q}.csv
  shap_interpretability_summary_q{q}.md
  interpretability_manifest_q{q}.json
  validation_checks_q{q}.txt
  plots/*.png
"""

import argparse
import os

from interpretability_common import (
    DEFAULT_DEPENDENCE_SAMPLE_PER_FOLD,
    DEFAULT_Q,
    DEFAULT_RANDOM_STATE,
    DEFAULT_SAMPLE_PER_FOLD,
    run_pair_interpretability,
)


def main():
    parser = argparse.ArgumentParser(description="E2-c tree-model SHAP interpretability")
    parser.add_argument("--baseline-feature-dir", default="Data/exploratory_studies/E1-a_features")
    parser.add_argument("--extended-feature-dir", default="Data/exploratory_studies/E1-f_features_extended")
    parser.add_argument("--model-dir", default="Data/exploratory_studies/E2-a_tree_models")
    parser.add_argument("--eval-dir", default="Data/exploratory_studies/E2-b_tree_evaluation")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E2-c_tree_interpretability")
    parser.add_argument("--source-w", type=int, default=120)
    parser.add_argument("--target-w", type=int, default=180)
    parser.add_argument("--horizon", type=int, default=0)
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--sample-per-fold", type=int, default=DEFAULT_SAMPLE_PER_FOLD)
    parser.add_argument(
        "--dependence-sample-per-fold", type=int,
        default=DEFAULT_DEPENDENCE_SAMPLE_PER_FOLD,
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    args = parser.parse_args()

    if args.horizon != 0:
        raise SystemExit("E2-c requires --horizon 0.")
    if args.source_w == args.target_w:
        raise SystemExit("source_w and target_w must differ.")
    if args.sample_per_fold <= 0:
        raise SystemExit("--sample-per-fold must be positive.")
    if args.dependence_sample_per_fold <= 0:
        raise SystemExit("--dependence-sample-per-fold must be positive.")

    run_pair_interpretability(
        experiment_label="E2-c",
        baseline_feature_dir=args.baseline_feature_dir,
        extended_feature_dir=args.extended_feature_dir,
        model_dir=args.model_dir,
        eval_dir=args.eval_dir,
        output_dir=args.output_dir,
        source_w=args.source_w,
        target_w=args.target_w,
        q=args.q,
        horizon=args.horizon,
        sample_per_fold=args.sample_per_fold,
        dependence_sample_per_fold=args.dependence_sample_per_fold,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
