#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E2-a: train tree-boosting models (LightGBM and XGBoost) for E1.

Task definition is unchanged from E1:
  predict w=180 edge persistence from w=120 candidate edges on the same day,
  q=0.01, h=0, LOYO across the 12 years.

Feature sets:
  baseline : E1-a 37 features
  extended : E1-a 37 features + E1-f 31 candidate-level features

Training uses the same LOYO fold assignment, per-day 500-row cap and seed
formula as E1-b. No target-window (w180) feature is read or used.

Outputs (default E2-a_tree_models):
  predictions_q{q}.csv.gz
  folds_q{q}.csv
  run_manifest_q{q}.json
"""

import argparse
import importlib.util
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from pipeline_common import buffered_train_mask, format_q

DEFAULT_Q = 0.01
DEFAULT_SOURCE_W = 120
DEFAULT_TARGET_W = 180
DEFAULT_HORIZON = 0
DEFAULT_MAX_TRAIN_PER_DAY = 500
DEFAULT_RANDOM_STATE = 42


def load_e1g_module():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "E1-g_evaluate_extended_features.py")
    spec = importlib.util.spec_from_file_location("e1g_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def edge_feature_filename(task, q, source_w, target_w, horizon):
    return (
        f"edge_features_{task}_q{format_q(q)}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.csv"
    )


def predict_prob(fitted, X):
    p = np.asarray(fitted.predict_proba(X)[:, 1], dtype=float)
    return np.clip(np.nan_to_num(p, nan=0.5), 0.0, 1.0)


def make_lightgbm(args):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(
        n_estimators=args.lgbm_n_estimators,
        learning_rate=args.lgbm_learning_rate,
        num_leaves=args.lgbm_num_leaves,
        min_child_samples=args.lgbm_min_child_samples,
        subsample=args.lgbm_subsample,
        subsample_freq=1,
        colsample_bytree=args.lgbm_colsample,
        reg_lambda=args.lgbm_reg_lambda,
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        verbose=-1,
    )


def make_xgboost(args):
    from xgboost import XGBClassifier
    return XGBClassifier(
        n_estimators=args.xgb_n_estimators,
        max_depth=args.xgb_max_depth,
        learning_rate=args.xgb_learning_rate,
        min_child_weight=args.xgb_min_child_weight,
        subsample=args.xgb_subsample,
        colsample_bytree=args.xgb_colsample,
        reg_lambda=args.xgb_reg_lambda,
        tree_method="hist",
        eval_metric="logloss",
        random_state=args.random_state,
        n_jobs=args.n_jobs,
        verbosity=0,
    )


def main():
    parser = argparse.ArgumentParser(description="E2-a tree models for E1 persistence")
    parser.add_argument("--baseline-feature-dir", default="Data/exploratory_studies/E1-a_features")
    parser.add_argument("--extended-feature-dir", default="Data/exploratory_studies/E1-f_features_extended")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E2-a_tree_models")
    parser.add_argument("--experiment-tag", default="E2-a")
    parser.add_argument("--save-models", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--source-w", type=int, default=DEFAULT_SOURCE_W)
    parser.add_argument("--target-w", type=int, default=DEFAULT_TARGET_W)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--max-train-per-day", type=int, default=DEFAULT_MAX_TRAIN_PER_DAY)
    parser.add_argument("--loyo-buffer-days", type=int, default=180,
                        help="Exclude training rows within this many trading days "
                             "of the test year (centred-window buffer).")
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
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

    if args.horizon != 0:
        raise SystemExit("E2-a requires --horizon 0.")
    if args.source_w == args.target_w:
        raise SystemExit("source_w and target_w must differ.")
    os.makedirs(args.output_dir, exist_ok=True)
    models_dir = os.path.join(args.output_dir, "models")
    if args.save_models:
        os.makedirs(models_dir, exist_ok=True)
    qtag = format_q(args.q)
    t0 = time.time()

    feature_sets = [x.strip() for x in args.feature_sets.split(",") if x.strip()]
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    valid_fs = {"baseline", "extended"}
    valid_models = {"lightgbm", "xgboost"}
    if not feature_sets or any(x not in valid_fs for x in feature_sets):
        raise SystemExit(f"Invalid --feature-sets: {feature_sets}; allowed {sorted(valid_fs)}")
    if not models or any(x not in valid_models for x in models):
        raise SystemExit(f"Invalid --models: {models}; allowed {sorted(valid_models)}")

    e1g = load_e1g_module()
    base_path = os.path.join(
        args.baseline_feature_dir,
        edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0),
    )
    if not os.path.exists(base_path):
        raise SystemExit(f"Missing baseline feature table: {base_path}")
    ext_path = os.path.join(
        args.extended_feature_dir,
        edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0)
        .replace("edge_features_", "edge_features_extended_only_"),
    )

    print(f"Loading baseline features: {base_path}")
    base_df = pd.read_csv(base_path)
    print(f"  baseline shape={base_df.shape}")
    if "row_index" not in base_df.columns:
        raise SystemExit("Baseline feature table lacks row_index.")
    row_index = base_df["row_index"].to_numpy(dtype=np.int64)
    if not np.array_equal(row_index, np.arange(len(base_df), dtype=np.int64)):
        print("Warning: row_index is not sequential; prediction alignment uses row_index.")

    baseline_cols = sorted(
        c for c in base_df.columns if c.startswith("f_") and not c.startswith("f_x_")
    )
    leaky = [
        c for c in baseline_cols
        if c.startswith("f_tgt_")
        or c.startswith(f"f_graph_w{args.target_w}_")
        or c == f"f_cross_edge_w{args.target_w}"
        or c.endswith(f"_w{args.target_w}")
        or f"_w{args.target_w}_" in c
    ]
    if leaky:
        raise SystemExit(f"Target-window feature token detected: {leaky[:5]}")

    ext_cols = []
    if "extended" in feature_sets:
        if not os.path.exists(ext_path):
            raise SystemExit(f"Missing extended feature table: {ext_path}")
        ext_manifest_path = os.path.join(
            args.extended_feature_dir,
            edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0)
            .replace("edge_features_", "manifest_extended_")
            .replace(".csv", ".json"),
        )
        if os.path.exists(ext_manifest_path):
            with open(ext_manifest_path) as f:
                ext_cols = list(json.load(f).get("extended_feature_columns", []))
        if not ext_cols:
            hdr = pd.read_csv(ext_path, nrows=0).columns.tolist()
            ext_cols = sorted(c for c in hdr if c.startswith("f_x_"))
        print(f"Loading extended features: {ext_path} ({len(ext_cols)} cols)")
        ext_df = pd.read_csv(
            ext_path, usecols=["row_index"] + ext_cols,
            dtype={c: np.float32 for c in ext_cols},
        )
        if len(ext_df) != len(base_df) or not np.array_equal(
            ext_df["row_index"].to_numpy(dtype=np.int64), row_index
        ):
            raise SystemExit("Extended feature table row alignment mismatch.")
        for c in ext_cols:
            base_df[c] = ext_df[c].to_numpy(dtype=np.float32)
        del ext_df
        ext_leaky = [
            c for c in ext_cols
            if c.startswith("f_tgt_")
            or c.endswith(f"_w{args.target_w}")
            or f"_w{args.target_w}_" in c
        ]
        if ext_leaky:
            raise SystemExit(f"Target-window extended feature detected: {ext_leaky[:5]}")

    feature_lookup = {
        "baseline": baseline_cols,
        "extended": baseline_cols + ext_cols,
    }

    years_arr = base_df["year"].to_numpy(dtype=np.int64)
    tidx_arr = base_df["t_index"].to_numpy(dtype=np.int64)
    labels = base_df["label"].to_numpy(dtype=np.float64)
    all_years = sorted(int(y) for y in np.unique(years_arr))
    requested_years = [int(x) for x in str(args.test_years).split(",") if x.strip()]
    test_years = all_years if not requested_years else requested_years
    missing = [y for y in test_years if y not in all_years]
    if missing:
        raise SystemExit(f"Requested test years not found: {missing}")

    pred_path = os.path.join(args.output_dir, f"predictions_q{qtag}.csv.gz")
    fold_path = os.path.join(args.output_dir, f"folds_q{qtag}.csv")
    manifest_path = os.path.join(args.output_dir, f"run_manifest_q{qtag}.json")
    if os.path.exists(pred_path) and not args.overwrite:
        print(f"Output exists: {pred_path}. Use --overwrite to rebuild.")
        return

    pred_frames = []
    fold_rows = []
    importance_rows = []

    for test_year in test_years:
        t_fold = time.time()
        print(f"\n=== E2-a fold test_year={test_year} ===")
        test_mask = years_arr == test_year
        test_pos = np.flatnonzero(test_mask)
        buffer_mask = np.ones(len(base_df), dtype=bool)
        if args.loyo_buffer_days > 0:
            keep = buffered_train_mask(
                base_df.loc[~test_mask, "date"],
                base_df.loc[test_mask, "date"],
                args.loyo_buffer_days,
            )
            buffer_mask[~test_mask] = keep
        train_full_pos = np.flatnonzero((~test_mask) & buffer_mask)
        train_model_pos = e1g.sample_training_positions(
            years_arr, tidx_arr, test_year,
            args.max_train_per_day, args.random_state + int(test_year),
            allowed_mask=buffer_mask,
        )
        y_test = labels[test_pos]
        y_train = labels[train_model_pos]
        if np.unique(y_train).size < 2:
            raise RuntimeError(f"Training sample one class for test year {test_year}")
        train_years = sorted(int(y) for y in np.unique(years_arr[train_full_pos]))
        print(
            f"  train_full={len(train_full_pos)}, train_model={len(train_model_pos)}, "
            f"test={len(test_pos)}, positive_rate_train_model={y_train.mean():.4f}"
        )

        for fs in feature_sets:
            cols = feature_lookup[fs]
            X_train = base_df.iloc[train_model_pos][cols].to_numpy(dtype=np.float32)
            X_test = base_df.iloc[test_pos][cols].to_numpy(dtype=np.float32)
            for model_name in models:
                t_fit = time.time()
                if model_name == "lightgbm":
                    fitted = make_lightgbm(args)
                else:
                    fitted = make_xgboost(args)
                fitted.fit(X_train, y_train.astype(int))
                if args.save_models:
                    model_path = os.path.join(
                        models_dir,
                        f"{fs}_{model_name}_year{int(test_year)}.joblib",
                    )
                    joblib.dump(fitted, model_path, compress=3)
                p = predict_prob(fitted, X_test)
                if p.size != test_pos.size or not (
                    np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
                ):
                    raise RuntimeError(f"Invalid predictions for {fs}/{model_name}/{test_year}")
                pred_frames.append(pd.DataFrame({
                    "task": "persistence",
                    "train_mode": "leave_one_year_out",
                    "row_index": row_index[test_pos],
                    "feature_set": fs,
                    "model": model_name,
                    "fold_test_year": int(test_year),
                    "y_pred": p.astype(np.float32),
                }))
                fold_rows.append({
                    "task": "persistence",
                    "train_mode": "leave_one_year_out",
                    "source_w": int(args.source_w),
                    "target_w": int(args.target_w),
                    "h": int(args.horizon),
                    "feature_set": fs,
                    "model": model_name,
                    "test_year": int(test_year),
                    "train_years": ",".join(str(y) for y in train_years),
                    "n_train": int(len(train_full_pos)),
                    "n_train_model": int(len(train_model_pos)),
                    "n_test": int(len(test_pos)),
                    "n_features_used": int(len(cols)),
                    "positive_rate_train": float(labels[train_full_pos].mean()),
                    "positive_rate_train_model": float(y_train.mean()),
                    "positive_rate_test": float(y_test.mean()),
                    "mean_pred_test": float(p.mean()),
                    "seconds": round(time.time() - t_fit, 2),
                })
                try:
                    imp = np.asarray(fitted.feature_importances_, dtype=float)
                    if imp.size == len(cols):
                        for c, v in zip(cols, imp):
                            importance_rows.append({
                                "feature_set": fs,
                                "model": model_name,
                                "year": int(test_year),
                                "feature": c,
                                "importance": float(v),
                            })
                except Exception:
                    pass
                print(
                    f"  {fs}/{model_name}: n_features={len(cols)}, "
                    f"p_mean={float(p.mean()):.4f}, {time.time() - t_fit:.1f}s"
                )
                del fitted, p
            del X_train, X_test
        print(f"  fold done in {time.time() - t_fold:.1f}s")

    pred_df = pd.concat(pred_frames, ignore_index=True)
    pred_df = pred_df.sort_values(
        ["feature_set", "model", "fold_test_year", "row_index"],
        kind="mergesort",
    ).reset_index(drop=True)
    pred_df.to_csv(pred_path, index=False, compression="gzip")
    pd.DataFrame(fold_rows).to_csv(fold_path, index=False)
    imp_path = os.path.join(args.output_dir, f"feature_importance_q{qtag}.csv")
    pd.DataFrame(importance_rows).to_csv(imp_path, index=False)

    manifest = {
        "experiment": args.experiment_tag,
        "task": "persistence",
        "q": args.q,
        "source_w": int(args.source_w),
        "target_w": int(args.target_w),
        "horizon": int(args.horizon),
        "feature_sets": feature_sets,
        "models": models,
        "feature_columns": {
            fs: feature_lookup[fs] for fs in feature_sets
        },
        "n_features": {fs: len(feature_lookup[fs]) for fs in feature_sets},
        "target_window_used_for_features": False,
        "baseline_feature_table": base_path,
        "models_dir": models_dir if args.save_models else None,
        "save_models": bool(args.save_models),
        "model_filename_pattern": "{feature_set}_{model}_year{test_year}.joblib" if args.save_models else None,
        "extended_feature_table": ext_path if "extended" in feature_sets else None,
        "evaluation_scheme": "leave_one_year_out",
        "loyo_buffer_days": int(args.loyo_buffer_days),
        "max_train_per_day": int(args.max_train_per_day),
        "random_state": int(args.random_state),
        "sample_seed_formula": "random_state + test_year (same as E1-b/E1-g)",
        "lightgbm_params": {
            "n_estimators": args.lgbm_n_estimators,
            "learning_rate": args.lgbm_learning_rate,
            "num_leaves": args.lgbm_num_leaves,
            "min_child_samples": args.lgbm_min_child_samples,
            "subsample": args.lgbm_subsample,
            "colsample_bytree": args.lgbm_colsample,
            "reg_lambda": args.lgbm_reg_lambda,
        },
        "xgboost_params": {
            "n_estimators": args.xgb_n_estimators,
            "max_depth": args.xgb_max_depth,
            "learning_rate": args.xgb_learning_rate,
            "min_child_weight": args.xgb_min_child_weight,
            "subsample": args.xgb_subsample,
            "colsample_bytree": args.xgb_colsample,
            "reg_lambda": args.xgb_reg_lambda,
        },
        "years": test_years,
        "n_prediction_blocks": int(len(fold_rows)),
        "n_prediction_rows": int(len(pred_df)),
        "seconds_total": round(time.time() - t0, 2),
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {pred_path}: {pred_df.shape}")
    print(f"Saved {fold_path}: {len(fold_rows)} rows")
    print(f"E2-a complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
