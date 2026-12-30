#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
Train edge-level same-day cross-scale classification models.

Task:
  persistence : candidates are source w=120 edges at day t;
                label = 1 if the pair is also an edge in target w=180 at day t.

Comparison models:
  all / logistic            : logistic regression on all non-target features.
  iqd_only / logistic       : logistic regression on source IQD features only.
  baseline / all_edge_null  : constant prediction 1 (every candidate is a
                              target-window edge).
  baseline / mean_null      :
                              constant prediction equal to the training-fold
                              mean label rate among candidate edges.

Evaluation design:
  Leave-one-year-out. For each test year, train on all other years.
  Target-window features are excluded from the input tables.

Outputs (in output_dir, default E1-b_models):
  predictions_q{q}.csv.gz
  folds_q{q}.csv
  run_manifest_q{q}.json
  models/*.joblib
  logistic_coefficients_q{q}.csv
  grouped_permutation_importance_q{q}.csv
  feature_permutation_importance_q{q}.csv
"""

import argparse
import gzip
import json
import os
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline_common import buffered_train_mask, format_q

DEFAULT_Q = 0.01
DEFAULT_SOURCE_W = 120
DEFAULT_TARGET_W = 180
DEFAULT_HORIZON = 0
DEFAULT_TASKS = "persistence"
DEFAULT_MODELS = "logistic"
DEFAULT_FEATURE_SETS = "all,iqd_only"
DEFAULT_TRAIN_WINDOWS = "leave_one_year_out"
IQD_ONLY_COLUMNS = ["f_src_iqd", "f_src_iqd_excess"]


def edge_feature_filename(task, q, source_w, target_w, horizon):
    return (
        f"edge_features_{task}_q{format_q(q)}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.csv"
    )


def parse_list_arg(text):
    return [x.strip() for x in str(text).split(",") if x.strip()]


def make_logistic_model(args):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=args.logreg_max_iter,
            solver="lbfgs",
            random_state=args.random_state,
        )),
    ])


def brier_score(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))


def predict_prob(fitted, X):
    p = np.asarray(fitted.predict_proba(X)[:, 1], dtype=float)
    return np.clip(np.nan_to_num(p, nan=0.5), 0.0, 1.0)


def build_groups(usable_cols, windows):
    groups = {}
    source_cols = [c for c in usable_cols if c.startswith("f_src_")]
    if source_cols:
        groups["source_pair"] = source_cols
    cross_cols = [c for c in usable_cols if c.startswith("f_cross_")]
    if cross_cols:
        groups["cross_pair"] = cross_cols
    for w in windows:
        cols = [c for c in usable_cols if c.startswith(f"f_graph_w{w}_")]
        if cols:
            groups[f"graph_w{w}"] = cols
    market_cols = [c for c in usable_cols if c.startswith("f_mkt_")]
    if market_cols:
        groups["market"] = market_cols
    return groups


def grouped_permutation_importance(
    fitted, X, y, groups, n_repeats, rng, max_rows
):
    n = len(y)
    if n < 2:
        return []
    if max_rows is not None and n > max_rows:
        idx = rng.choice(n, size=max_rows, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        y = np.asarray(y)[idx]
    base_brier = brier_score(y, predict_prob(fitted, X))
    rows = []
    for group, cols in groups.items():
        idx_cols = [i for i, c in enumerate(X.columns) if c in set(cols)]
        if not idx_cols:
            continue
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(Xp))
            for j in idx_cols:
                Xp.iloc[:, j] = X.iloc[perm, j].to_numpy()
            scores.append(brier_score(y, predict_prob(fitted, Xp)) - base_brier)
        rows.append({
            "group": group,
            "importance_mean": float(np.mean(scores)),
            "importance_std": float(np.std(scores)),
            "base_brier": base_brier,
            "n_sample": int(len(y)),
            "n_group_features": int(len(idx_cols)),
        })
    return rows


def feature_permutation_importance(
    fitted, X, y, features, n_repeats, rng, max_rows
):
    n = len(y)
    if n < 2:
        return []
    if max_rows is not None and n > max_rows:
        idx = rng.choice(n, size=max_rows, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        y = np.asarray(y)[idx]
    base_brier = brier_score(y, predict_prob(fitted, X))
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
            scores.append(brier_score(y, predict_prob(fitted, Xp)) - base_brier)
        rows.append({
            "feature": feature,
            "importance_mean": float(np.mean(scores)),
            "importance_std": float(np.std(scores)),
            "base_brier": base_brier,
            "n_sample": int(len(y)),
        })
    return rows


def make_feature_sets(feature_cols):
    available = set(feature_cols)
    iqd_only = [c for c in IQD_ONLY_COLUMNS if c in available]
    return {
        "all": list(feature_cols),
        "iqd_only": iqd_only,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train edge-level same-day cross-scale classification models"
    )
    parser.add_argument("--feature-dir", default="Data/exploratory_studies/E1-a_features")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E1-b_models")
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--source-w", type=int, default=DEFAULT_SOURCE_W)
    parser.add_argument("--target-w", type=int, default=DEFAULT_TARGET_W)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--tasks", default=DEFAULT_TASKS)
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--feature-sets", default=DEFAULT_FEATURE_SETS)
    parser.add_argument("--train-windows", default=DEFAULT_TRAIN_WINDOWS,
                        help="Comma list; default leave_one_year_out")
    parser.add_argument("--rolling-years", type=int, default=3)
    parser.add_argument("--loyo-buffer-days", type=int, default=180,
                        help="Exclude training rows within this many trading days "
                             "of the test year (centred-window buffer).")
    parser.add_argument("--max-train-per-day", type=int, default=500,
                        help="Cap training candidate rows per day; 0 uses all rows.")
    parser.add_argument("--logreg-max-iter", type=int, default=150)
    parser.add_argument("--importance-sample", type=int, default=6000)
    parser.add_argument("--importance-repeats", type=int, default=2)
    parser.add_argument("--feature-repeats", type=int, default=2)
    parser.add_argument("--importance-feature-sets", default="all")
    parser.add_argument("--importance-train-mode", default="leave_one_year_out")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.horizon != 0:
        raise SystemExit("Same-day cross-scale pilot requires --horizon 0.")
    if args.source_w == args.target_w:
        raise SystemExit("source_w and target_w must differ.")

    os.makedirs(args.output_dir, exist_ok=True)
    models_dir = os.path.join(args.output_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    qtag = format_q(args.q)
    pred_path = os.path.join(args.output_dir, f"predictions_q{qtag}.csv.gz")
    manifest_path = os.path.join(args.output_dir, f"run_manifest_q{qtag}.json")
    if not args.overwrite and (os.path.exists(pred_path) or os.path.exists(manifest_path)):
        print(f"Output exists: {pred_path}. Use --overwrite to retrain.")
        return

    tasks = parse_list_arg(args.tasks)
    model_names = parse_list_arg(args.models)
    feature_set_names = parse_list_arg(args.feature_sets)
    train_modes = parse_list_arg(args.train_windows)
    importance_sets = set(parse_list_arg(args.importance_feature_sets))

    for task in tasks:
        if task != "persistence":
            raise ValueError("Same-day cross-scale pilot supports only persistence.")
    for model_name in model_names:
        if model_name != "logistic":
            raise ValueError(f"Unsupported model: {model_name}")
    for fs in feature_set_names:
        if fs not in ("all", "iqd_only"):
            raise ValueError(f"Unsupported feature set: {fs}")
    for mode in train_modes:
        if mode not in ("leave_one_year_out", "expanding", "rolling"):
            raise ValueError(f"Unsupported train window mode: {mode}")
    if args.rolling_years < 1:
        raise ValueError("rolling_years must be >= 1.")

    feature_files = {}
    for task in tasks:
        path = os.path.join(
            args.feature_dir,
            edge_feature_filename(task, args.q, args.source_w, args.target_w, args.horizon),
        )
        if not os.path.exists(path):
            raise SystemExit(f"Missing edge feature file: {path}")
        feature_files[task] = path

    if args.overwrite:
        for name in os.listdir(models_dir):
            if name.endswith(".joblib"):
                os.remove(os.path.join(models_dir, name))

    folds = []
    coef_rows = []
    group_imp_rows = []
    feature_imp_rows = []
    n_pred_blocks = 0
    task_summaries = {}
    t0_all = time.time()

    pred_handle = gzip.open(pred_path, "wt", compresslevel=4)
    wrote_pred_header = False

    def write_predictions(task, train_mode, row_index, feature_set,
                          model_name, fold_year, y_pred):
        nonlocal wrote_pred_header, n_pred_blocks
        payload = pd.DataFrame({
            "task": task,
            "train_mode": train_mode,
            "row_index": np.asarray(row_index, dtype=np.int64),
            "feature_set": feature_set,
            "model": model_name,
            "fold_test_year": int(fold_year),
            "y_pred": np.asarray(y_pred, dtype=float),
        })
        payload.to_csv(pred_handle, index=False, header=not wrote_pred_header)
        wrote_pred_header = True
        n_pred_blocks += 1

    try:
        for task in tasks:
            print(f"\n=== TASK: {task} ===")
            print(f"Loading {feature_files[task]}")
            data = pd.read_csv(feature_files[task])
            if data.empty:
                raise SystemExit(f"Feature table is empty: {feature_files[task]}")
            if "task" in data.columns and set(data["task"].astype(str).unique()) != {task}:
                raise ValueError(f"Task column mismatch in {feature_files[task]}")
            for col, expected in (
                ("source_w", int(args.source_w)),
                ("target_w", int(args.target_w)),
                ("h", int(args.horizon)),
            ):
                vals = sorted(int(x) for x in data[col].dropna().unique())
                if vals != [expected]:
                    raise ValueError(f"{task}: {col} values {vals} != {expected}")

            data["label"] = pd.to_numeric(data["label"], errors="coerce")
            data = data[np.isfinite(data["label"])].copy()
            data["label"] = data["label"].astype(int)
            data["year"] = data["year"].astype(int)
            data["row_index"] = data["row_index"].astype(np.int64)
            data = data.reset_index(drop=True)
            if not np.array_equal(data["row_index"].to_numpy(), np.arange(len(data))):
                raise ValueError("row_index must equal positional row order.")
            if data["label"].nunique() < 2:
                raise SystemExit(f"{task}: labels have only one class.")

            feature_cols = sorted(c for c in data.columns if c.startswith("f_"))
            feature_sets = make_feature_sets(feature_cols)
            for name in feature_set_names:
                if not feature_sets[name]:
                    raise SystemExit(f"{task}: feature set {name} is empty.")
            windows = sorted({
                int(m.group(1))
                for c in feature_cols
                for m in [re.match(r"^f_graph_w(\d+)_", c)]
                if m
            })

            all_years = sorted(int(x) for x in data["year"].unique())
            if len(all_years) < 2:
                raise SystemExit(f"{task}: need at least two years.")
            test_years = all_years
            task_summaries[task] = {
                "n_rows": int(len(data)),
                "positive_rate": float(data["label"].mean()),
                "years": all_years,
                "rows_by_year": {
                    str(int(k)): int(v)
                    for k, v in data.groupby("year").size().items()
                },
                "positive_rate_by_year": {
                    str(int(k)): float(v)
                    for k, v in data.groupby("year")["label"].mean().items()
                },
            }
            print(
                f"Rows={len(data)}, years={all_years}, test_years={test_years}, "
                f"positive_rate={data['label'].mean():.4f}"
            )
            print(
                "Feature counts:",
                {name: len(feature_sets[name]) for name in feature_set_names},
            )

            for test_year in test_years:
                earlier_years = [y for y in all_years if y < test_year]

                for train_mode in train_modes:
                    if train_mode == "leave_one_year_out":
                        chosen_years = [y for y in all_years if y != test_year]
                    elif train_mode == "expanding":
                        if not earlier_years:
                            continue
                        chosen_years = earlier_years
                    else:
                        if not earlier_years:
                            continue
                        chosen_years = earlier_years[-args.rolling_years:]

                    train = data[data["year"].isin(chosen_years)].copy()
                    test = data[data["year"] == test_year].copy()
                    if args.loyo_buffer_days > 0 and not train.empty and not test.empty:
                        keep = buffered_train_mask(
                            train["date"], test["date"], args.loyo_buffer_days
                        )
                        train = train[keep].copy()
                    if train.empty or test.empty:
                        continue
                    train_years = sorted(int(x) for x in train["year"].unique())
                    if test_year in train_years:
                        raise RuntimeError(
                            f"Fold leakage: test year {test_year} is in train years"
                        )

                    y_train = train["label"].to_numpy(dtype=int)
                    y_test = test["label"].to_numpy(dtype=int)
                    test_row_index = test["row_index"].to_numpy(dtype=np.int64)
                    if len(np.unique(y_train)) < 2:
                        print(
                            f"Skipping {task}/{train_mode} test {test_year}: "
                            "training labels have one class."
                        )
                        continue

                    # Optional balanced-by-day training cap. Baselines and evaluation
                    # still use every available row; the cap only limits model fitting.
                    train_model = train
                    if args.max_train_per_day > 0:
                        sample_seed = (
                            args.random_state + int(test_year)
                            + (500 if train_mode == "rolling" else 0)
                        )
                        rng_sample = np.random.default_rng(sample_seed)
                        pieces = []
                        for _, day_group in train.groupby(["year", "t_index"], sort=True):
                            if len(day_group) > args.max_train_per_day:
                                day_group = day_group.sample(
                                    n=args.max_train_per_day,
                                    random_state=int(rng_sample.integers(0, 2**31 - 1)),
                                )
                            pieces.append(day_group)
                        if pieces:
                            cand_train = pd.concat(pieces, ignore_index=True)
                            if cand_train["label"].nunique() >= 2:
                                train_model = cand_train
                    y_train_model = train_model["label"].to_numpy(dtype=int)

                    fold_row = {
                        "task": task,
                        "train_mode": train_mode,
                        "source_w": int(args.source_w),
                        "target_w": int(args.target_w),
                        "h": int(args.horizon),
                        "test_year": int(test_year),
                        "train_years": ",".join(str(x) for x in train_years),
                        "min_train_year": min(train_years),
                        "max_train_year": max(train_years),
                        "n_train_years": len(train_years),
                        "n_train": int(len(train)),
                        "n_train_model": int(len(train_model)),
                        "n_test": int(len(test)),
                        "positive_rate_train": float(np.mean(y_train)),
                        "positive_rate_train_model": float(np.mean(y_train_model)),
                        "positive_rate_test": float(np.mean(y_test)),
                        "n_test_positive": int(np.sum(y_test)),
                    }
                    folds.append(fold_row)
                    print(
                        f"Fold {task}/{train_mode} test={test_year}: "
                        f"train_years={train_years}, n_train={len(train)}, "
                        f"n_test={len(test)}, pos_rate train/test="
                        f"{fold_row['positive_rate_train']:.3f}/"
                        f"{fold_row['positive_rate_test']:.3f}"
                    )

                    # Null baseline 1: assume every candidate is a target edge.
                    write_predictions(
                        task, train_mode, test_row_index, "baseline",
                        "all_edge_null", test_year,
                        np.ones(len(test), dtype=float),
                    )

                    # Null baseline 2: constant training-fold mean label rate.
                    write_predictions(
                        task, train_mode, test_row_index, "baseline",
                        "mean_null", test_year,
                        np.full(len(test), float(np.mean(y_train)), dtype=float),
                    )

                    for fset_name in feature_set_names:
                        candidate_cols = feature_sets[fset_name]
                        usable = [
                            c for c in candidate_cols
                            if c in test.columns and train[c].notna().any()
                        ]
                        if not usable:
                            print(
                                f"Skipping {task}/{train_mode} test {test_year} "
                                f"{fset_name}: no usable features."
                            )
                            continue
                        X_train = train_model[usable].astype(np.float32)
                        X_test = test[usable].astype(np.float32)

                        for model_name in model_names:
                            t_fit = time.time()
                            fitted = make_logistic_model(args)
                            fitted.fit(X_train, y_train_model)
                            preds = predict_prob(fitted, X_test)
                            write_predictions(
                                task, train_mode, test_row_index, fset_name,
                                model_name, test_year, preds,
                            )

                            model_file = os.path.join(
                                models_dir,
                                f"edge_{task}_ws{args.source_w}_wt{args.target_w}"
                                f"_h{args.horizon}_{train_mode}_{fset_name}_"
                                f"{model_name}_test{test_year}.joblib",
                            )
                            joblib.dump(fitted, model_file)

                            if model_name == "logistic":
                                step = fitted.named_steps["model"]
                                intercept = float(step.intercept_[0])
                                coefs = np.asarray(step.coef_).ravel()
                                for feature, coef in zip(usable, coefs):
                                    coef_rows.append({
                                        "task": task,
                                        "train_mode": train_mode,
                                        "source_w": int(args.source_w),
                                        "target_w": int(args.target_w),
                                        "h": int(args.horizon),
                                        "feature_set": fset_name,
                                        "model": model_name,
                                        "fold_test_year": int(test_year),
                                        "feature": feature,
                                        "coef": float(coef),
                                        "intercept": intercept,
                                        "n_train": int(len(train_model)),
                                        "n_train_full": int(len(train)),
                                        "n_test": int(len(test)),
                                        "positive_rate_train": fold_row["positive_rate_train"],
                                        "positive_rate_train_model": fold_row["positive_rate_train_model"],
                                        "positive_rate_test": fold_row["positive_rate_test"],
                                    })

                            do_group_imp = (
                                fset_name in importance_sets
                                and train_mode == args.importance_train_mode
                            )
                            if do_group_imp:
                                rng_imp = np.random.default_rng(
                                    args.random_state + int(test_year)
                                    + (1000 if fset_name == "iqd_only" else 0)
                                    + (500 if train_mode == "rolling" else 0)
                                )
                                groups = build_groups(usable, windows)
                                for imp_row in grouped_permutation_importance(
                                    fitted, X_test, y_test, groups,
                                    args.importance_repeats, rng_imp,
                                    args.importance_sample,
                                ):
                                    imp_row.update({
                                        "task": task,
                                        "train_mode": train_mode,
                                        "source_w": int(args.source_w),
                                        "target_w": int(args.target_w),
                                        "h": int(args.horizon),
                                        "feature_set": fset_name,
                                        "model": model_name,
                                        "fold_test_year": int(test_year),
                                    })
                                    group_imp_rows.append(imp_row)

                            if (
                                model_name == "logistic"
                                and fset_name == "all"
                                and train_mode == args.importance_train_mode
                            ):
                                rng_feat = np.random.default_rng(
                                    args.random_state + int(test_year)
                                    + 2000
                                    + (500 if train_mode == "rolling" else 0)
                                )
                                for imp_row in feature_permutation_importance(
                                    fitted, X_test, y_test, usable,
                                    args.feature_repeats, rng_feat,
                                    args.importance_sample,
                                ):
                                    imp_row.update({
                                        "task": task,
                                        "train_mode": train_mode,
                                        "source_w": int(args.source_w),
                                        "target_w": int(args.target_w),
                                        "h": int(args.horizon),
                                        "feature_set": fset_name,
                                        "model": model_name,
                                        "fold_test_year": int(test_year),
                                    })
                                    feature_imp_rows.append(imp_row)

                            print(
                                f"  {fset_name}/{model_name}: "
                                f"{len(usable)} features, {time.time() - t_fit:.1f}s"
                            )
    finally:
        pred_handle.close()

    folds_df = pd.DataFrame(folds)
    coefs_df = pd.DataFrame(coef_rows)
    group_imp_df = pd.DataFrame(group_imp_rows)
    feature_imp_df = pd.DataFrame(feature_imp_rows)

    folds_df.to_csv(os.path.join(args.output_dir, f"folds_q{qtag}.csv"), index=False)
    coefs_df.to_csv(
        os.path.join(args.output_dir, f"logistic_coefficients_q{qtag}.csv"),
        index=False,
    )
    group_imp_df.to_csv(
        os.path.join(args.output_dir, f"grouped_permutation_importance_q{qtag}.csv"),
        index=False,
    )
    feature_imp_df.to_csv(
        os.path.join(args.output_dir, f"feature_permutation_importance_q{qtag}.csv"),
        index=False,
    )

    manifest = {
        "q": args.q,
        "source_w": int(args.source_w),
        "target_w": int(args.target_w),
        "horizon": int(args.horizon),
        "feature_files": {task: os.path.abspath(p) for task, p in feature_files.items()},
        "tasks": tasks,
        "same_day": True,
        "evaluation_scheme": "leave_one_year_out",
        "baselines": ["all_edge_null", "mean_null"],
        "train_modes": train_modes,
        "rolling_years": int(args.rolling_years),
        "loyo_buffer_days": int(args.loyo_buffer_days),
        "max_train_per_day": int(args.max_train_per_day),
        "models": model_names,
        "primary_model": "logistic",
        "feature_sets": feature_set_names,
        "iqd_only_columns": IQD_ONLY_COLUMNS,
        "feature_groups_note": {
            "source_pair": "f_src_* including relative/rank features",
            "cross_pair": "edge status in non-source, non-target windows",
            "graph_summary": "f_graph_w* summaries at t, excluding target window",
            "market": "f_mkt_* daily controls",
        },
        "logreg_max_iter": args.logreg_max_iter,
        "random_state": args.random_state,
        "importance_sample": args.importance_sample,
        "importance_repeats": args.importance_repeats,
        "feature_repeats": args.feature_repeats,
        "importance_feature_sets": sorted(importance_sets),
        "importance_train_mode": args.importance_train_mode,
        "task_summaries": task_summaries,
        "n_predictions_blocks": int(n_pred_blocks),
        "n_folds": int(len(folds_df)),
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\nSaved {pred_path} ({n_pred_blocks} prediction blocks), "
        f"{len(folds_df)} folds, {len(coefs_df)} coefficients, "
        f"{len(group_imp_df)} grouped importance rows, "
        f"{len(feature_imp_df)} feature importance rows "
        f"in {time.time() - t0_all:.1f}s"
    )
    print("Edge training complete.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
