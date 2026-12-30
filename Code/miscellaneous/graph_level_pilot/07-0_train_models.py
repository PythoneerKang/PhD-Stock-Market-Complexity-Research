#!/usr/bin/env python3
"""
Train cross-scale graph-change models with walk-forward yearly folds.

Inputs:
  R06-0_features/features_q{q}.csv
  R06-0_features/targets_q{q}.csv

Outputs (in output_dir, default R07-0_models):
  predictions_q{q}.csv
  folds_q{q}.csv
  run_manifest_q{q}.json
  models/*.joblib
  ridge_coefficients_q{q}.csv
  grouped_permutation_importance_q{q}.csv
  rf_impurity_importance_q{q}.csv
  feature_permutation_importance_q{q}.csv

Training scheme:
  - Test years are all years after the first available year.
  - For each test year, train only on targets from earlier years.
  - Since targets are built within each yearly block and look ahead h days,
    earlier-year training labels never use any test-year data.
  - Three feature sets are compared for every target window:
      own       : target window features + market controls
      cross_all : all other window features + market controls
      all       : all window features + market controls
  - Models: mean baseline, ridge regression, and random forest regression.
"""

import argparse
import json
import os
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ARCHIVE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "Data", "miscellaneous", "graph_level_pilot",
)

DEFAULT_Q = 0.01
DEFAULT_TARGET_VARS = ["y_jaccard", "y_new_frac", "y_lost_frac", "y_ari"]
DEFAULT_MODELS = ["ridge", "random_forest"]


def parse_int_list_arg(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def get_feature_windows(columns):
    windows = set()
    for col in columns:
        m = re.match(r"^w(\d+)_", col)
        if m:
            windows.add(int(m.group(1)))
    return sorted(windows)


def make_model(name, args):
    if name == "ridge":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=args.ridge_alpha)),
        ])
    if name == "random_forest":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=args.rf_trees,
                max_depth=args.rf_max_depth,
                min_samples_leaf=args.rf_min_leaf,
                random_state=args.random_state,
                n_jobs=args.rf_jobs,
            )),
        ])
    raise ValueError(f"Unknown model: {name}")


def mean_abs_error(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def permutation_group_importance(fitted, X, y, groups, n_repeats, rng):
    """Permute each feature group together and measure MAE increase."""
    if len(y) < 2:
        return []
    base_mae = mean_abs_error(y, fitted.predict(X))
    rows = []
    for group, cols in groups.items():
        idx = [i for i, c in enumerate(X.columns) if c in set(cols)]
        if not idx:
            continue
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            for j in idx:
                Xp.iloc[:, j] = X.iloc[perm, j].to_numpy()
            perm_mae = mean_abs_error(y, fitted.predict(Xp))
            scores.append(perm_mae - base_mae)
        rows.append({
            "group": group,
            "importance_mean": float(np.mean(scores)),
            "importance_std": float(np.std(scores)),
            "base_mae": base_mae,
            "n_test": int(len(y)),
        })
    return rows


def single_feature_importance(fitted, X, y, features, n_repeats, rng):
    """Permute selected features one at a time and measure MAE increase."""
    if len(y) < 2:
        return []
    base_mae = mean_abs_error(y, fitted.predict(X))
    rows = []
    for feature in features:
        if feature not in X.columns:
            continue
        j = X.columns.get_loc(feature)
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            Xp.iloc[:, j] = X.iloc[perm, j].to_numpy()
            perm_mae = mean_abs_error(y, fitted.predict(Xp))
            scores.append(perm_mae - base_mae)
        rows.append({
            "feature": feature,
            "importance_mean": float(np.mean(scores)),
            "importance_std": float(np.std(scores)),
            "base_mae": base_mae,
            "n_test": int(len(y)),
        })
    return rows


def build_groups(usable_cols, windows):
    groups = {}
    for w in windows:
        cols = [c for c in usable_cols if c.startswith(f"w{w}_")]
        if cols:
            groups[f"w{w}"] = cols
    market_cols = [c for c in usable_cols if c.startswith("mkt_")]
    if market_cols:
        groups["market"] = market_cols
    return groups


def main():
    parser = argparse.ArgumentParser(description="Train cross-scale graph-change models")
    parser.add_argument("--feature-dir", default=os.path.join(ARCHIVE_DIR, "R06-0_features"))
    parser.add_argument("--output-dir", default=os.path.join(ARCHIVE_DIR, "R07-0_models"))
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--target-w", default=None,
                        help="Comma list of target windows; default all in targets")
    parser.add_argument("--horizons", default=None,
                        help="Comma list of horizons to select; default all in targets")
    parser.add_argument("--target-vars", default=",".join(DEFAULT_TARGET_VARS))
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--rf-trees", type=int, default=200)
    parser.add_argument("--rf-max-depth", type=int, default=4)
    parser.add_argument("--rf-min-leaf", type=int, default=5)
    parser.add_argument("--rf-jobs", type=int, default=-1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--importance-target", default="y_jaccard")
    parser.add_argument("--importance-repeats", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    models_dir = os.path.join(args.output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    qtag = f"{args.q:g}"
    feat_path = os.path.join(args.feature_dir, f"features_q{qtag}.csv")
    targ_path = os.path.join(args.feature_dir, f"targets_q{qtag}.csv")
    pred_path = os.path.join(args.output_dir, f"predictions_q{qtag}.csv")
    if not args.overwrite and os.path.exists(pred_path):
        print(f"Output exists: {pred_path}. Use --overwrite to retrain.")
        return
    if not os.path.exists(feat_path) or not os.path.exists(targ_path):
        raise SystemExit(f"Missing feature/target files for q={qtag}: {feat_path}, {targ_path}")

    features = pd.read_csv(feat_path)
    targets = pd.read_csv(targ_path)
    if "q" in features.columns:
        features = features.drop(columns=["q"])
    if "q" in targets.columns:
        targets = targets.drop(columns=["q"])

    merge_keys = ["base", "year", "date", "t_index"]
    if not targets.empty:
        dup = targets.duplicated(subset=merge_keys + ["target_w", "h"]).sum()
        if dup:
            raise ValueError(f"Duplicate target rows: {dup}")
    data = targets.merge(
        features, on=merge_keys, how="inner", validate="many_to_one"
    )
    if len(data) != len(targets):
        print(f"Warning: merged rows {len(data)} vs targets {len(targets)}")
    if data.empty:
        raise SystemExit("Merged feature/target table is empty.")

    window_cols = get_feature_windows(features.columns)
    if not window_cols:
        raise SystemExit("No w<number>_ feature columns found.")

    requested_target_w = parse_int_list_arg(args.target_w) if args.target_w else None
    requested_h = parse_int_list_arg(args.horizons) if args.horizons else None
    target_vars = [x.strip() for x in args.target_vars.split(",") if x.strip()]
    model_names = [x.strip() for x in args.models.split(",") if x.strip()]
    for model_name in model_names:
        if model_name not in ("ridge", "random_forest"):
            raise ValueError(f"Unsupported model: {model_name}")
    for tv in target_vars:
        if tv not in data.columns:
            raise ValueError(f"Target variable not found: {tv}")

    all_years = sorted(int(x) for x in data["year"].dropna().unique())
    if len(all_years) < 2:
        raise SystemExit("Need at least two years for forward-chaining validation.")
    test_years = all_years[1:]
    print(f"Years: {all_years}; forward test years: {test_years}")

    available_target_w = sorted(int(x) for x in data["target_w"].dropna().unique())
    if requested_target_w is not None:
        target_ws = [w for w in requested_target_w if w in available_target_w]
    else:
        target_ws = available_target_w
    if not target_ws:
        raise SystemExit("No requested target windows found in targets table.")

    e = 1e-12
    pred_rows = []
    coef_rows = []
    group_imp_rows = []
    feature_imp_rows = []
    rf_impurity_rows = []
    fold_rows = []

    t0_all = time.time()
    for target_w in target_ws:
        tw_data = data[data["target_w"] == target_w]
        horizons_present = sorted(int(x) for x in tw_data["h"].dropna().unique())
        if requested_h is not None:
            horizons = [h for h in requested_h if h in horizons_present and h >= target_w]
        else:
            horizons = [h for h in horizons_present if h >= target_w]
        if not horizons:
            print(f"target_w={target_w}: no valid horizons, skipping.")
            continue

        own_cols = [c for c in features.columns if c.startswith(f"w{target_w}_")]
        market_cols = [c for c in features.columns if c.startswith("mkt_")]
        other_cols = [
            c for w in window_cols if w != target_w
            for c in features.columns if c.startswith(f"w{w}_")
        ]
        feature_sets = {
            "own": own_cols + market_cols,
            "cross_all": other_cols + market_cols,
            "all": own_cols + other_cols + market_cols,
        }

        for h in horizons:
            sub = tw_data[tw_data["h"] == h].copy()
            if sub.empty:
                continue
            sub["row_id"] = (
                sub["base"].astype(str) + "_t" + sub["t_index"].astype(int).astype(str)
                + "_tw" + str(int(target_w)) + "_h" + str(int(h))
            )
            for target_var in target_vars:
                sub_y = sub[np.isfinite(pd.to_numeric(sub[target_var], errors="coerce"))].copy()
                if sub_y.empty:
                    print(f"target_w={target_w} h={h} {target_var}: no finite targets, skipping.")
                    continue
                sub_y[target_var] = pd.to_numeric(sub_y[target_var], errors="coerce")

                for test_year in test_years:
                    train = sub_y[sub_y["year"] < test_year].copy()
                    test = sub_y[sub_y["year"] == test_year].copy()
                    if train.empty or test.empty:
                        continue
                    train = train[np.isfinite(train[target_var])].copy()
                    test = test[np.isfinite(test[target_var])].copy()
                    if len(train) < 5 or len(test) < 1:
                        continue

                    train_years = sorted(int(x) for x in train["year"].unique())
                    if max(train_years) >= test_year:
                        raise RuntimeError(
                            f"Fold leakage: train years {train_years}, test year {test_year}"
                        )

                    fold_rows.append({
                        "target_w": int(target_w),
                        "h": int(h),
                        "target_var": target_var,
                        "test_year": int(test_year),
                        "train_years": ",".join(str(x) for x in train_years),
                        "min_train_year": min(train_years),
                        "max_train_year": max(train_years),
                        "n_train": int(len(train)),
                        "n_test": int(len(test)),
                        "n_features_available": int(len(features.columns)),
                    })

                    y_train = train[target_var].to_numpy(dtype=float)
                    y_test = test[target_var].to_numpy(dtype=float)

                    def base_prediction_row():
                        return {
                            "row_id": test["row_id"].astype(str).iloc[i],
                            "base": test["base"].astype(str).iloc[i],
                            "year": int(test["year"].iloc[i]),
                            "date": str(test["date"].iloc[i]),
                            "target_date": str(test["target_date"].iloc[i]),
                            "t_index": int(test["t_index"].iloc[i]),
                            "target_w": int(target_w),
                            "h": int(h),
                            "target_var": target_var,
                            "fold_test_year": int(test_year),
                            "n_train": int(len(train)),
                            "y_true": float(y_test[i]),
                        }

                    # Mean baseline
                    mean_pred = float(np.mean(y_train))
                    for i in range(len(test)):
                        row = base_prediction_row()
                        row.update({
                            "feature_set": "baseline",
                            "model": "mean_baseline",
                            "y_pred": mean_pred,
                        })
                        pred_rows.append(row)

                    for fset_name, candidate_cols in feature_sets.items():
                        cols = [c for c in candidate_cols if c in test.columns]
                        if not cols:
                            continue
                        # Drop columns that are all NaN in this training fold.
                        usable = [
                            c for c in cols
                            if train[c].notna().any() and pd.api.types.is_numeric_dtype(train[c])
                        ]
                        if not usable:
                            continue
                        X_train = train[usable].astype(float)
                        X_test = test[usable].astype(float)

                        for model_name in model_names:
                            fitted = make_model(model_name, args)
                            fitted.fit(X_train, y_train)
                            preds = np.asarray(fitted.predict(X_test), dtype=float)
                            if not np.all(np.isfinite(preds)):
                                preds = np.nan_to_num(preds, nan=float(np.mean(y_train)))
                            for i in range(len(test)):
                                row = base_prediction_row()
                                row.update({
                                    "feature_set": fset_name,
                                    "model": model_name,
                                    "y_pred": float(preds[i]),
                                })
                                pred_rows.append(row)

                            model_file = os.path.join(
                                models_dir,
                                f"model_tw{target_w}_h{h}_{fset_name}_{model_name}"
                                f"_{target_var}_test{test_year}.joblib",
                            )
                            joblib.dump(fitted, model_file)

                            if model_name == "ridge":
                                step = fitted.named_steps["model"]
                                intercept = float(step.intercept_)
                                for feature, coef in zip(usable, step.coef_):
                                    coef_rows.append({
                                        "target_w": int(target_w),
                                        "h": int(h),
                                        "target_var": target_var,
                                        "feature_set": fset_name,
                                        "model": model_name,
                                        "fold_test_year": int(test_year),
                                        "feature": feature,
                                        "coef": float(coef),
                                        "intercept": intercept,
                                        "n_train": int(len(train)),
                                        "n_test": int(len(test)),
                                    })

                            groups = build_groups(usable, window_cols)
                            rng_imp = np.random.default_rng(args.random_state + test_year)
                            if target_var == args.importance_target:
                                for imp_row in permutation_group_importance(
                                    fitted, X_test, y_test, groups,
                                    args.importance_repeats, rng_imp,
                                ):
                                    imp_row.update({
                                        "target_w": int(target_w),
                                        "h": int(h),
                                        "target_var": target_var,
                                        "feature_set": fset_name,
                                        "model": model_name,
                                        "fold_test_year": int(test_year),
                                    })
                                    group_imp_rows.append(imp_row)

                            if model_name == "random_forest":
                                imp_step = fitted.named_steps["model"]
                                imps = imp_step.feature_importances_
                                for feature, val in zip(usable, imps):
                                    rf_impurity_rows.append({
                                        "target_w": int(target_w),
                                        "h": int(h),
                                        "target_var": target_var,
                                        "feature_set": fset_name,
                                        "fold_test_year": int(test_year),
                                        "feature": feature,
                                        "impurity_importance": float(val),
                                    })

                                if target_var == args.importance_target:
                                    top_idx = np.argsort(-imps)[: min(8, len(usable))]
                                    top_features = [usable[j] for j in top_idx]
                                    for imp_row in single_feature_importance(
                                        fitted, X_test, y_test, top_features,
                                        args.importance_repeats,
                                        np.random.default_rng(args.random_state + test_year),
                                    ):
                                        imp_row.update({
                                            "target_w": int(target_w),
                                            "h": int(h),
                                            "target_var": target_var,
                                            "feature_set": fset_name,
                                            "model": model_name,
                                            "fold_test_year": int(test_year),
                                        })
                                        feature_imp_rows.append(imp_row)

            print(f"  done target_w={target_w}, h={sorted(horizons)}")

    predictions = pd.DataFrame(pred_rows)
    folds = pd.DataFrame(fold_rows)
    coefs = pd.DataFrame(coef_rows)
    group_imp = pd.DataFrame(group_imp_rows)
    feature_imp = pd.DataFrame(feature_imp_rows)
    rf_impurity = pd.DataFrame(rf_impurity_rows)

    pred_path = os.path.join(args.output_dir, f"predictions_q{qtag}.csv")
    predictions.to_csv(pred_path, index=False)
    folds.to_csv(os.path.join(args.output_dir, f"folds_q{qtag}.csv"), index=False)
    coefs.to_csv(
        os.path.join(args.output_dir, f"ridge_coefficients_q{qtag}.csv"), index=False
    )
    group_imp.to_csv(
        os.path.join(args.output_dir, f"grouped_permutation_importance_q{qtag}.csv"),
        index=False,
    )
    feature_imp.to_csv(
        os.path.join(args.output_dir, f"feature_permutation_importance_q{qtag}.csv"),
        index=False,
    )
    rf_impurity.to_csv(
        os.path.join(args.output_dir, f"rf_impurity_importance_q{qtag}.csv"), index=False
    )

    manifest = {
        "q": args.q,
        "target_windows": target_ws,
        "years": all_years,
        "test_years": test_years,
        "target_vars": target_vars,
        "models": model_names,
        "feature_sets": ["own", "cross_all", "all"],
        "ridge_alpha": args.ridge_alpha,
        "rf_trees": args.rf_trees,
        "rf_max_depth": args.rf_max_depth,
        "rf_min_leaf": args.rf_min_leaf,
        "random_state": args.random_state,
        "importance_target": args.importance_target,
        "importance_repeats": args.importance_repeats,
        "n_predictions": int(len(predictions)),
        "n_folds": int(len(folds)),
    }
    with open(os.path.join(args.output_dir, f"run_manifest_q{qtag}.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"Saved {pred_path}: {len(predictions)} prediction rows; "
        f"{len(folds)} folds in {time.time() - t0_all:.1f}s"
    )
    print("Training complete.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
