#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E5-b: LOYO pilot for the all-pairs same-day task (weighted evaluation).

Reads the sampled all-pairs table from E5-a and its extended features from
E5-d. Trains weighted logistic regression and extended LightGBM/XGBoost on
each leave-one-year-out fold. Evaluation uses the inverse-probability sample
weights, so metrics refer to the full pair population.

Outputs (default E5-b_pilot):
  metrics_overall_q{q}.csv
  metrics_by_fold_q{q}.csv
  paired_bootstrap_macro_q{q}.csv
  all_pairs_pilot_summary_q{q}.md
  validation_checks_q{q}.txt
"""

import argparse
import importlib.util
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipeline_common import buffered_train_mask, format_q

DEFAULT_Q = 0.01
DEFAULT_SOURCE_W = 120
DEFAULT_TARGET_W = 180
DEFAULT_RANDOM_STATE = 42


def load_e1a_module():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "E1-a_build_features.py")
    spec = importlib.util.spec_from_file_location("e1a_e5b", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def weighted_ap(y, score, w):
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    w = np.asarray(w, dtype=float)
    total_pos = float(np.sum(w * y))
    if total_pos <= 0 or y.size == 0:
        return np.nan
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    score = score[order]
    w = w[order]
    distinct_last = np.r_[np.flatnonzero(np.diff(score) != 0), len(score) - 1]
    cum_tp = np.cumsum(w * y)[distinct_last]
    cum_w = np.cumsum(w)[distinct_last]
    precision = cum_tp / cum_w
    recall = cum_tp / total_pos
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))


def weighted_quantile_bin_ids(p, w, n_bins=10):
    p = np.asarray(p, dtype=float)
    w = np.asarray(w, dtype=float)
    if p.size == 0:
        return np.array([], dtype=int)
    if np.ptp(p) <= 1e-15:
        return np.zeros(p.size, dtype=int)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    cw = np.cumsum(w[order])
    total = cw[-1] if cw.size else 0.0
    if total <= 0:
        return np.zeros(p.size, dtype=int)
    edges = []
    for frac in np.linspace(0.0, 1.0, n_bins + 1):
        pos = int(np.searchsorted(cw, frac * total, side="left"))
        pos = min(pos, p_sorted.size - 1)
        edges.append(p_sorted[pos])
    edges = np.unique(np.asarray(edges, dtype=float))
    if edges.size <= 1:
        return np.zeros(p.size, dtype=int)
    boundaries = edges[1:-1]
    if boundaries.size == 0:
        boundaries = edges[:1]
    return np.digitize(p, boundaries, right=True).astype(int)


def weighted_ece(y, p, w, n_bins=10):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    w = np.asarray(w, dtype=float)
    total = float(np.sum(w))
    if total <= 0 or y.size == 0:
        return np.nan
    bin_ids = weighted_quantile_bin_ids(p, w, n_bins=n_bins)
    ece = 0.0
    for b in np.unique(bin_ids):
        mask = bin_ids == b
        wb = float(np.sum(w[mask]))
        if wb <= 0:
            continue
        ece += (wb / total) * abs(
            float(np.sum(w[mask] * p[mask]) / wb)
            - float(np.sum(w[mask] * y[mask]) / wb)
        )
    return float(ece)


def weighted_metrics(y, p, w):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    w = np.asarray(w, dtype=float)
    total = float(np.sum(w))
    out = {
        "n": int(y.size),
        "n_positive": int(np.sum(y == 1)),
        "n_valid": int(total),
        "positive_rate": float(np.sum(w * y) / total) if total > 0 else np.nan,
        "average_precision": np.nan,
        "roc_auc": np.nan,
        "gini": np.nan,
        "brier": np.nan,
        "log_loss": np.nan,
        "ece_10q": np.nan,
        "calibration_accuracy": np.nan,
        "mean_pred": np.nan,
        "mean_pred_minus_observed": np.nan,
        "precision_top10pct": np.nan,
        "recall_top10pct": np.nan,
    }
    if y.size == 0 or total <= 0:
        return out
    out["brier"] = float(np.sum(w * (p - y) ** 2) / total)
    out["ece_10q"] = weighted_ece(y, p, w, n_bins=10)
    if np.isfinite(out["ece_10q"]):
        out["calibration_accuracy"] = float(1.0 - out["ece_10q"])
    out["mean_pred"] = float(np.sum(w * p) / total)
    out["mean_pred_minus_observed"] = float(out["mean_pred"] - out["positive_rate"])
    pc = np.clip(p, 1e-15, 1.0 - 1e-15)
    out["log_loss"] = float(
        -np.sum(w * (y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))) / total
    )
    classes = np.unique(y)
    if classes.size > 1:
        out["roc_auc"] = float(roc_auc_score(y, p, sample_weight=w))
        out["gini"] = float(2.0 * out["roc_auc"] - 1.0)
    out["average_precision"] = weighted_ap(y, p, w)
    # Weighted top-10% precision and recall.
    target_w = 0.10 * total
    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    w_sorted = w[order]
    if np.ptp(p) <= 1e-15:
        out["precision_top10pct"] = float(out["positive_rate"])
        out["recall_top10pct"] = float(min(1.0, 0.10))
    else:
        cw = np.cumsum(w_sorted)
        k = int(np.searchsorted(cw, target_w, side="left")) + 1
        k = min(max(k, 1), y.size)
        top_w = float(np.sum(w_sorted[:k]))
        tp_w = float(np.sum(w_sorted[:k] * y_sorted[:k]))
        out["precision_top10pct"] = float(tp_w / top_w) if top_w > 0 else np.nan
        pos_w = float(np.sum(w_sorted * y_sorted))
        out["recall_top10pct"] = float(tp_w / pos_w) if pos_w > 0 else np.nan
    return out


def make_logistic(max_iter, random_state):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=max_iter, solver="lbfgs", random_state=random_state,
        )),
    ])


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


def predict_prob(fitted, X):
    p = np.asarray(fitted.predict_proba(X)[:, 1], dtype=float)
    return np.clip(np.nan_to_num(p, nan=0.5), 0.0, 1.0)


def fmt(v, nd=4):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.{nd}f}" if np.isfinite(f) else "nan"


def main():
    parser = argparse.ArgumentParser(description="E5-b all-pairs weighted LOYO pilot")
    parser.add_argument("--feature-dir", default="Data/exploratory_studies/E5-a_features")
    parser.add_argument("--extended-feature-dir", default="Data/exploratory_studies/E5-d_features_extended")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E5-b_pilot")
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--source-w", type=int, default=DEFAULT_SOURCE_W)
    parser.add_argument("--target-w", type=int, default=DEFAULT_TARGET_W)
    parser.add_argument("--horizon", type=int, default=0)
    parser.add_argument("--test-years", default="")
    parser.add_argument("--bootstrap-reps", type=int, default=50)
    parser.add_argument("--loyo-buffer-days", type=int, default=180,
                        help="Exclude training rows within this many trading days "
                             "of the test year (centred-window buffer).")
    parser.add_argument("--near-threshold-rel-band", type=float, default=0.05,
                        help="Near-threshold pairs have |IQD - threshold| <= band * threshold.")
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--logreg-max-iter", type=int, default=150)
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
    args = parser.parse_args()

    if args.horizon != 0:
        raise SystemExit("E5-b requires --horizon 0.")
    os.makedirs(args.output_dir, exist_ok=True)
    qtag = format_q(args.q)
    t0 = time.time()
    checks = []

    def add_check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    e1a = load_e1a_module()
    feat_path = os.path.join(
        args.feature_dir,
        e1a.edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0),
    )
    manifest_path = os.path.join(
        args.feature_dir,
        e1a.edge_manifest_filename("persistence", args.q, args.source_w, args.target_w, 0),
    )
    ext_path = os.path.join(
        args.extended_feature_dir,
        e1a.edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0)
        .replace("edge_features_", "edge_features_extended_only_"),
    )
    ext_manifest_path = os.path.join(
        args.extended_feature_dir,
        e1a.edge_manifest_filename("persistence", args.q, args.source_w, args.target_w, 0)
        .replace("manifest_", "manifest_extended_"),
    )
    for p in (feat_path, manifest_path, ext_path):
        if not os.path.exists(p):
            raise SystemExit(f"Missing input: {p}")

    with open(manifest_path) as f:
        manifest = json.load(f)
    add_check(
        "manifest_task_matches",
        manifest.get("source_w") == args.source_w
        and manifest.get("target_w") == args.target_w
        and manifest.get("q") == args.q,
        f"w{manifest.get('source_w')}->w{manifest.get('target_w')}, q={manifest.get('q')}",
    )

    print(f"Loading sampled all-pairs table: {feat_path}")
    df = pd.read_csv(feat_path)
    print(f"  shape={df.shape}")
    for col, expected in (
        ("source_w", args.source_w), ("target_w", args.target_w), ("h", args.horizon),
    ):
        vals = sorted(int(x) for x in df[col].dropna().unique())
        add_check(f"{col}_values", vals == [expected], f"values={vals}")

    label = pd.to_numeric(df["label"], errors="coerce")
    add_check(
        "labels_binary",
        bool(np.isfinite(label).all() and set(label.unique().tolist()) <= {0, 1}),
        "labels in {0,1}",
    )
    df["label"] = label.astype(np.int8)
    w = pd.to_numeric(df["sample_weight"], errors="coerce").to_numpy(dtype=float)
    add_check(
        "sample_weights_positive",
        bool(np.isfinite(w).all() and (w > 0).all()),
        f"min={np.nanmin(w):.4g}, max={np.nanmax(w):.4g}",
    )
    add_check(
        "row_index_sequential",
        np.array_equal(
            df["row_index"].to_numpy(dtype=np.int64),
            np.arange(len(df), dtype=np.int64),
        ),
        f"n_rows={len(df)}",
    )
    weighted_rate = float(np.sum(w * df["label"].to_numpy(dtype=float)) / np.sum(w))
    add_check(
        "weighted_positive_rate_matches_manifest",
        abs(weighted_rate - float(manifest.get("weighted_positive_rate", np.nan))) < 1e-6,
        f"loaded={weighted_rate:.6f}, manifest={manifest.get('weighted_positive_rate')}",
    )

    base_cols = sorted(c for c in df.columns if c.startswith("f_"))
    leaky = [
        c for c in base_cols
        if c.startswith("f_tgt_")
        or c.startswith(f"f_graph_w{args.target_w}_")
        or c == f"f_cross_edge_w{args.target_w}"
        or c.endswith(f"_w{args.target_w}")
        or f"_w{args.target_w}_" in c
    ]
    add_check("no_target_window_feature_columns", len(leaky) == 0, f"leaky={leaky[:5]}")
    if leaky:
        raise SystemExit(f"Target-window feature token detected: {leaky[:5]}")

    ext_cols = []
    if os.path.exists(ext_path):
        with open(ext_manifest_path) as f:
            ext_manifest = json.load(f)
        ext_cols = list(ext_manifest.get("extended_feature_columns", []))
        if not ext_cols:
            ext_cols = sorted(
                c for c in pd.read_csv(ext_path, nrows=0).columns if c.startswith("f_x_")
            )
        add_check(
            "target_window_used_for_extended_features",
            ext_manifest.get("target_window_used_for_features") is False,
            f"manifest flag={ext_manifest.get('target_window_used_for_features')}",
        )
        print(f"Loading extended features: {ext_path} ({len(ext_cols)} cols)")
        ext_df = pd.read_csv(
            ext_path, usecols=["row_index"] + ext_cols,
            dtype={c: np.float32 for c in ext_cols},
        )
        if len(ext_df) != len(df) or not np.array_equal(
            ext_df["row_index"].to_numpy(dtype=np.int64),
            df["row_index"].to_numpy(dtype=np.int64),
        ):
            raise SystemExit("Extended feature row alignment mismatch.")
        for c in ext_cols:
            df[c] = ext_df[c].to_numpy(dtype=np.float32)
        del ext_df
        ext_leaky = [
            c for c in ext_cols
            if c.startswith("f_tgt_")
            or c.endswith(f"_w{args.target_w}")
            or f"_w{args.target_w}_" in c
        ]
        add_check("no_target_window_extended_columns", len(ext_leaky) == 0,
                  f"leaky={ext_leaky[:5]}")
        if ext_leaky:
            raise SystemExit(f"Target-window extended feature detected: {ext_leaky[:5]}")

    years_arr = df["year"].to_numpy(dtype=np.int64)
    t_arr = df["t_index"].to_numpy(dtype=np.int64)
    all_years = sorted(int(y) for y in np.unique(years_arr))
    requested = [int(x) for x in str(args.test_years).split(",") if x.strip()]
    test_years = all_years if not requested else requested
    missing_years = [y for y in test_years if y not in all_years]
    if missing_years:
        raise SystemExit(f"Requested test years not found: {missing_years}")
    add_check("years_cover_all_manifest", sorted(all_years) == sorted(
        int(y) for y in manifest.get("years_processed", [])
    ), f"years={all_years}")

    feature_sets = {"baseline": base_cols}
    if ext_cols:
        feature_sets["extended"] = base_cols + ext_cols
    else:
        add_check("extended_features_present", False, "missing extended table")
    y_all = df["label"].to_numpy(dtype=np.int8)
    print(f"Rows={len(df)}, years={all_years}, weighted positive rate={weighted_rate:.5f}")
    print(f"Feature counts={ {k: len(v) for k, v in feature_sets.items()} }")

    entries = ["mean_null", "all_edge_null", "all_logistic"]
    if "extended" in feature_sets:
        entries += ["extended_logistic", "lightgbm_extended", "xgboost_extended"]

    fold_rows = []
    near_rows = []
    boot_arrays = {}
    coverage_ok = True
    finite_ok = True
    dates_all = pd.to_datetime(df["date"], errors="coerce")
    iqd_all_col = pd.to_numeric(df["f_src_iqd"], errors="coerce")
    excess_all_col = pd.to_numeric(df["f_src_iqd_excess"], errors="coerce")
    threshold_all_col = iqd_all_col - excess_all_col
    near_mask = (
        threshold_all_col.notna() & excess_all_col.notna()
        & (excess_all_col.abs() <= float(args.near_threshold_rel_band) * threshold_all_col.abs())
    ).to_numpy()

    for test_year in test_years:
        t_fold = time.time()
        print(f"\n=== E5-b fold test_year={test_year} ===")
        test_mask = years_arr == test_year
        test_pos = np.flatnonzero(test_mask)
        train_pos = np.flatnonzero(~test_mask)
        if args.loyo_buffer_days > 0 and train_pos.size and test_pos.size:
            keep = buffered_train_mask(
                dates_all.iloc[train_pos], dates_all.iloc[test_pos], args.loyo_buffer_days
            )
            train_pos = train_pos[keep]
        train_years = sorted(int(y) for y in np.unique(years_arr[train_pos]))
        if test_year in train_years:
            raise RuntimeError(f"Fold leakage: test year {test_year} in train years")
        y_test = y_all[test_pos]
        w_test = w[test_pos]
        if np.unique(y_test).size < 2:
            print(f"  test year {test_year}: one class in test, metrics may be NaN")
        y_train = y_all[train_pos]
        w_train = w[train_pos]
        mean_null_p = float(np.sum(w_train * y_train) / np.sum(w_train))
        preds = {
            "mean_null": np.full(test_pos.size, mean_null_p, dtype=float),
            "all_edge_null": np.ones(test_pos.size, dtype=float),
        }
        print(
            f"  train={len(train_pos)}, test={len(test_pos)}, "
            f"mean_null={mean_null_p:.5f}, test weighted rate="
            f"{np.sum(w_test * y_test) / np.sum(w_test):.5f}"
        )

        for fs_name, cols in feature_sets.items():
            if fs_name == "baseline":
                models = ["logistic"]
            else:
                models = ["logistic", "lightgbm", "xgboost"]
            cols_all = cols
            X_train = df.iloc[train_pos][cols_all].to_numpy(dtype=np.float32)
            X_test = df.iloc[test_pos][cols_all].to_numpy(dtype=np.float32)
            for model_name in models:
                t_fit = time.time()
                if model_name == "logistic":
                    fitted = make_logistic(args.logreg_max_iter, args.random_state)
                    fitted.fit(X_train, y_train, model__sample_weight=w_train)
                elif model_name == "lightgbm":
                    fitted = make_lightgbm(args)
                    fitted.fit(X_train, y_train, sample_weight=w_train)
                else:
                    fitted = make_xgboost(args)
                    fitted.fit(X_train, y_train, sample_weight=w_train)
                p = predict_prob(fitted, X_test)
                if fs_name == "baseline":
                    entry = "all_logistic"
                elif model_name == "logistic":
                    entry = "extended_logistic"
                else:
                    entry = f"{model_name}_extended"
                preds[entry] = p
                if p.size != test_pos.size:
                    coverage_ok = False
                if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
                    finite_ok = False
                print(
                    f"  {entry}: n_features={len(cols_all)}, p_mean={float(p.mean()):.4f}, "
                    f"{time.time() - t_fit:.1f}s"
                )
                del fitted
            del X_train, X_test

        null_m = weighted_metrics(y_test, preds["mean_null"], w_test)
        for entry in entries:
            m = weighted_metrics(y_test, preds[entry], w_test)
            row = {
                "task": "persistence", "train_mode": "leave_one_year_out",
                "source_w": args.source_w, "target_w": args.target_w,
                "h": args.horizon, "fold": int(test_year), "year": int(test_year),
                "entry": entry,
                "entry_type": (
                    "null_baseline" if entry in ("mean_null", "all_edge_null")
                    else ("logistic" if "logistic" in entry else "tree")
                ),
                "n_train_model": int(len(train_pos)),
                "positive_rate_train_model": float(np.sum(w_train * y_train) / np.sum(w_train)),
            }
            row.update(m)
            row["ap_skill_vs_mean_null"] = (
                m["average_precision"] - null_m["average_precision"]
                if np.isfinite(m["average_precision"]) else np.nan
            )
            row["brier_skill_vs_mean_null"] = (
                1.0 - m["brier"] / null_m["brier"]
                if np.isfinite(m["brier"]) and null_m["brier"] > 1e-15 else np.nan
            )
            fold_rows.append(row)

        near_local = near_mask[test_pos]
        if near_local.any():
            y_near = y_test[near_local]
            w_near = w_test[near_local]
            null_near = weighted_metrics(y_near, preds["mean_null"][near_local], w_near)
            for entry in entries:
                nm = weighted_metrics(y_near, preds[entry][near_local], w_near)
                near_row = {
                    "fold": int(test_year), "year": int(test_year),
                    "entry": entry,
                }
                near_row.update(nm)
                near_row["ap_skill_vs_mean_null"] = (
                    nm["average_precision"] - null_near["average_precision"]
                    if np.isfinite(nm["average_precision"]) else np.nan
                )
                near_row["brier_skill_vs_mean_null"] = (
                    1.0 - nm["brier"] / null_near["brier"]
                    if np.isfinite(nm["brier"]) and null_near["brier"] > 1e-15 else np.nan
                )
                near_rows.append(near_row)

        if args.bootstrap_reps > 0:
            month_ids = dates_all.iloc[test_pos].dt.to_period("M").astype(str).to_numpy()
            unique_months = np.unique(month_ids)
            month_pos_map = {m: np.flatnonzero(month_ids == m) for m in unique_months}
            boot_entries = [e for e in entries if e != "all_edge_null"]
            rng = np.random.default_rng(args.random_state + int(test_year))
            boot_metrics = {
                (e, comp, metric): []
                for e in boot_entries
                for comp in ("all_logistic", "mean_null")
                if not (e == "all_logistic" and comp == "all_logistic")
                for metric in ("gini", "average_precision", "brier")
            }
            for _ in range(args.bootstrap_reps):
                sampled_months = rng.choice(unique_months, size=len(unique_months), replace=True)
                idx_local = np.concatenate([month_pos_map[m] for m in sampled_months])
                yb = y_test[idx_local]
                wb = w_test[idx_local]
                cache = {
                    e: weighted_metrics(yb, preds[e][idx_local], wb)
                    for e in boot_entries
                }
                for e in boot_entries:
                    for comp in ("all_logistic", "mean_null"):
                        if e == comp:
                            continue
                        for metric in ("gini", "average_precision", "brier"):
                            boot_metrics[(e, comp, metric)].append(
                                cache[e][metric] - cache[comp][metric]
                            )
            for key, vals in boot_metrics.items():
                boot_arrays[(int(test_year),) + key] = np.asarray(vals, dtype=float)
        print(f"  fold done in {time.time() - t_fold:.1f}s")

    by_fold_df = pd.DataFrame(fold_rows)
    metric_cols = [
        "average_precision", "roc_auc", "gini", "brier", "log_loss", "ece_10q",
        "calibration_accuracy", "mean_pred", "mean_pred_minus_observed",
        "precision_top10pct", "recall_top10pct", "positive_rate",
        "ap_skill_vs_mean_null", "brier_skill_vs_mean_null",
    ]
    macro_rows = []
    for entry in entries:
        g = by_fold_df[by_fold_df["entry"].eq(entry)]
        if g.empty:
            continue
        row = {
            "task": "persistence", "train_mode": "leave_one_year_out",
            "source_w": args.source_w, "target_w": args.target_w, "h": args.horizon,
            "entry": entry, "entry_type": g["entry_type"].iloc[0],
            "n_years": int(len(g)), "n_rows": int(g["n"].sum()),
            "n_positive": int(g["n_positive"].sum()),
            "n_valid_pair_days": int(g["n_valid"].sum()),
        }
        for c in metric_cols:
            vals = pd.to_numeric(g[c], errors="coerce")
            row[c] = float(vals.mean()) if vals.notna().any() else np.nan
        macro_rows.append(row)
    overall_df = pd.DataFrame(macro_rows)

    boot_macro_rows = []
    if boot_arrays:
        keys = sorted(set((e, comp, m) for (_, e, comp, m) in boot_arrays.keys()))
        for e, comp, metric in keys:
            year_arrays = []
            for yr in test_years:
                arr = boot_arrays.get((int(yr), e, comp, metric))
                if arr is not None:
                    year_arrays.append(arr)
            if not year_arrays:
                continue
            stacked = np.vstack(year_arrays)
            finite = np.isfinite(stacked)
            counts = finite.sum(axis=0)
            sums = np.where(finite, stacked, 0.0).sum(axis=0)
            macro_arr = np.divide(
                sums, counts, out=np.full(stacked.shape[1], np.nan), where=counts > 0
            )
            finite_macro = macro_arr[np.isfinite(macro_arr)]
            if finite_macro.size:
                lo, hi = np.percentile(finite_macro, [2.5, 97.5])
                point = float(np.mean(finite_macro))
            else:
                lo = hi = point = np.nan
            boot_macro_rows.append({
                "entry": e, "comparison": comp, "metric": metric,
                "estimate": point, "ci_low": float(lo), "ci_high": float(hi),
                "n_years": int(len(year_arrays)), "n_boot": int(args.bootstrap_reps),
            })
    boot_df = pd.DataFrame(boot_macro_rows)

    near_df = pd.DataFrame(near_rows)
    near_macro_rows = []
    if not near_df.empty:
        for entry in entries:
            g = near_df[near_df["entry"].eq(entry)]
            if g.empty:
                continue
            row = {
                "entry": entry, "n_years": int(len(g)),
                "n_near_rows_total": int(g["n"].sum()),
                "n_near_positive_total": int(g["n_positive"].sum()),
            }
            for c in metric_cols:
                vals = pd.to_numeric(g[c], errors="coerce")
                row[c] = float(vals.mean()) if vals.notna().any() else np.nan
            near_macro_rows.append(row)
    near_overall_df = pd.DataFrame(near_macro_rows)

    paths = {
        "overall": os.path.join(args.output_dir, f"metrics_overall_q{qtag}.csv"),
        "by_fold": os.path.join(args.output_dir, f"metrics_by_fold_q{qtag}.csv"),
        "boot": os.path.join(args.output_dir, f"paired_bootstrap_macro_q{qtag}.csv"),
        "near_threshold": os.path.join(args.output_dir, f"near_threshold_metrics_q{qtag}.csv"),
    }
    overall_df.to_csv(paths["overall"], index=False)
    by_fold_df.to_csv(paths["by_fold"], index=False)
    boot_df.to_csv(paths["boot"], index=False)
    near_overall_df.to_csv(paths["near_threshold"], index=False)

    lines = [
        f"# E5-b all-pairs weighted pilot (q={qtag}, w{args.source_w}->w{args.target_w})",
        "",
        "Candidates are all valid stock pairs at day t. All target-edge positives "
        "and a fixed random sample of negatives per day are kept. Every metric "
        "uses inverse-probability weights, so values refer to the full pair "
        f"population (weighted positive rate {weighted_rate:.5f}).",
        "",
        f"Negatives per day: {manifest.get('sampling', {}).get('negatives_per_day')}; "
        f"sample rows: {len(df)}; weighted positive rate: {weighted_rate:.5f}.",
        "",
        "## Macro weighted metrics",
        "",
        "| entry | AP | Gini | ECE-10q | Brier | AP skill | Brier skill | "
        "precision@10% | recall@10% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in overall_df.iterrows():
        lines.append(
            f"| {r['entry']} | {fmt(r['average_precision'])} | {fmt(r['gini'])} | "
            f"{fmt(r['ece_10q'])} | {fmt(r['brier'])} | "
            f"{fmt(r['ap_skill_vs_mean_null'])} | {fmt(r['brier_skill_vs_mean_null'])} | "
            f"{fmt(r['precision_top10pct'])} | {fmt(r['recall_top10pct'])} |"
        )
    lines.append("")
    if not near_overall_df.empty:
        lines += [
            "## Near-threshold pairs only",
            "",
            f"Near-threshold means |IQD - threshold| <= {float(args.near_threshold_rel_band):.2f} x threshold.",
            "",
            "| entry | AP | Gini | ECE-10q | Brier | AP skill | Brier skill |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for _, r in near_overall_df.iterrows():
            lines.append(
                f"| {r['entry']} | {fmt(r['average_precision'])} | {fmt(r['gini'])} | "
                f"{fmt(r['ece_10q'])} | {fmt(r['brier'])} | "
                f"{fmt(r['ap_skill_vs_mean_null'])} | {fmt(r['brier_skill_vs_mean_null'])} |"
            )
        lines.append("")
    if not boot_df.empty:
        lines += [
            "## Paired month-block bootstrap macro differences",
            "",
            "| entry | comparison | metric | estimate | 95% CI low | 95% CI high |",
            "|---|---|---|---:|---:|---:|",
        ]
        for _, r in boot_df.iterrows():
            if r["metric"] not in ("gini", "average_precision", "brier"):
                continue
            lines.append(
                f"| {r['entry']} | {r['comparison']} | {r['metric']} | "
                f"{fmt(r['estimate'])} | {fmt(r['ci_low'])} | {fmt(r['ci_high'])} |"
            )
        lines.append("")
    lines += [
        "## Notes",
        "",
        "- `mean_null` is the weighted training-fold mean label rate; `all_edge_null` is constant 1.",
        "- Pairwise bootstrap resamples whole calendar-month blocks within each year, then macro-averages.",
        f"- Leave-one-year-out folds drop a {args.loyo_buffer_days}-trading-day buffer around the test year.",
        "- Metrics are weighted; raw unweighted sample rates are not population rates.",
        "",
    ]
    summary_path = os.path.join(args.output_dir, f"all_pairs_pilot_summary_q{qtag}.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    # Validation checks.
    add_check("predictions_coverage", coverage_ok, "all entries cover test rows")
    add_check("predictions_finite", finite_ok, "finite probabilities in [0,1]")
    add_check(
        "fold_design_valid",
        all(
            set(int(y) for y in np.unique(years_arr[years_arr != yr])) ==
            set(all_years) - {int(yr)}
            for yr in test_years
        ),
        f"test_years={test_years}",
    )
    add_check(
        "fold_rows_expected",
        len(by_fold_df) == len(test_years) * len(entries),
        f"rows={len(by_fold_df)}, expected={len(test_years) * len(entries)}",
    )
    finite_metrics = [
        "average_precision", "gini", "brier", "ece_10q", "ap_skill_vs_mean_null",
        "brier_skill_vs_mean_null",
    ]
    add_check(
        "macro_metrics_finite",
        all(
            np.isfinite(float(r[c])) for _, r in overall_df.iterrows() for c in finite_metrics
        ),
        f"rows={len(overall_df)}",
    )
    add_check("bootstrap_rows_nonempty", args.bootstrap_reps == 0 or not boot_df.empty,
              f"rows={len(boot_df)}")
    add_check("near_threshold_rows_nonempty", not near_overall_df.empty,
              f"rows={len(near_overall_df)}, band={args.near_threshold_rel_band}")
    add_check("outputs_written", all(os.path.exists(p) for p in paths.values())
              and os.path.exists(summary_path), f"files={len(paths) + 1}")

    n_pass = sum(1 for _, ok, _ in checks if ok)
    check_lines = [
        f"E5-b validation checks (q={qtag}, w{args.source_w}->w{args.target_w})",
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
    print(f"Saved outputs to: {args.output_dir}")
    print(f"E5-b complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
