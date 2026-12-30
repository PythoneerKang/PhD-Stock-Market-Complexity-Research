#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E1-g: train/evaluate logistic models with and without E1-f extended features.

Comparison entries:
  reference_full                 saved E1-b all/logistic predictions
  reference_iqd_only             saved E1-b iqd_only/logistic predictions
  mean_null                      saved E1-b mean_null baseline
  all_edge_null                  saved E1-b all_edge_null baseline
  e1_baseline_retrained          logistic trained here on E1-a features
  extended_logistic              logistic trained on E1-a + E1-f features

The LOYO sampling scheme mirrors E1-b exactly: same seed formula, same
500-row-per-day cap, same day ordering. Outputs go to E1-g_extended_eval/.
"""

import argparse
import importlib.util
import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from pipeline_common import (
    buffered_train_mask,
    format_q,
    market_stress_calm_years,
)

DEFAULT_Q = 0.01
DEFAULT_SOURCE_W = 120
DEFAULT_TARGET_W = 180
DEFAULT_HORIZON = 0
DEFAULT_MAX_TRAIN_PER_DAY = 500


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def edge_feature_filename(task, q, source_w, target_w, horizon):
    return (
        f"edge_features_{task}_q{format_q(q)}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.csv"
    )


def make_logistic_model(max_iter, random_state):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=max_iter, solver="lbfgs", random_state=random_state,
        )),
    ])


def predict_prob(fitted, X):
    p = np.asarray(fitted.predict_proba(X)[:, 1], dtype=float)
    return np.clip(np.nan_to_num(p, nan=0.5), 0.0, 1.0)


def sample_training_positions(years_arr, tidx_arr, test_year, max_per_day, seed,
                              allowed_mask=None):
    """Mirror E1-b's per-day pandas sample using sorted day groups."""
    train_pos = np.flatnonzero(years_arr != int(test_year))
    if allowed_mask is not None:
        train_pos = train_pos[np.asarray(allowed_mask, dtype=bool)[train_pos]]
    if train_pos.size == 0:
        return train_pos
    key = (
        years_arr[train_pos].astype(np.int64) * 1_000_000
        + tidx_arr[train_pos].astype(np.int64)
    )
    order = np.argsort(key, kind="mergesort")
    sorted_pos = train_pos[order]
    sorted_key = key[order]
    boundaries = np.r_[
        0, np.flatnonzero(np.diff(sorted_key) != 0) + 1, sorted_pos.size
    ]
    rng = np.random.default_rng(seed)
    pieces = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        pos = sorted_pos[s:e]
        if max_per_day > 0 and pos.size > max_per_day:
            seed_i = int(rng.integers(0, 2**31 - 1))
            chosen = np.random.RandomState(seed_i).choice(
                pos.size, size=max_per_day, replace=False
            )
            pieces.append(pos[chosen])
        else:
            pieces.append(pos)
    return np.concatenate(pieces) if pieces else train_pos


def usable_features(df, cols):
    """Features with at least one non-missing value in the loaded table."""
    return [c for c in cols if c in df.columns and df[c].notna().any()]


def feature_screen(df, feature_cols, day_codes, years_arr, sample_size=300000):
    rows = []
    n = len(df)
    sample_idx = np.random.default_rng(42).choice(
        n, size=min(n, sample_size), replace=False
    )
    for c in feature_cols:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        finite = np.isfinite(x)
        nan_frac = float(1.0 - finite.mean())
        if not finite.any():
            rows.append({
                "feature": c, "nan_fraction": nan_frac, "std_overall": 0.0,
                "within_day_variance_share": np.nan,
                "year_mean_range_over_std": np.nan,
                "psi_mean": np.nan, "psi_max": np.nan,
            })
            continue
        xf = x[finite]
        mean = float(xf.mean())
        std = float(xf.std())
        ss_total = float(np.sum((xf - mean) ** 2))
        # Within-day variance share using day sums on finite rows.
        inv = day_codes[finite]
        counts = np.bincount(inv).astype(float)
        sums = np.bincount(inv, weights=xf)
        sums2 = np.bincount(inv, weights=xf * xf)
        nz = counts > 0
        within_ss = float(np.sum(
            sums2[nz] - (sums[nz] ** 2) / counts[nz]
        ))
        share = within_ss / ss_total if ss_total > 1e-18 else 0.0
        year_means = []
        for yr in sorted(np.unique(years_arr)):
            yv = x[(years_arr == yr) & finite]
            year_means.append(float(yv.mean()) if yv.size else np.nan)
        ym = np.asarray(year_means, dtype=float)
        ym = ym[np.isfinite(ym)]
        year_range = (
            float((ym.max() - ym.min()) / std)
            if ym.size and std > 1e-15 else np.nan
        )
        # Simple PSI across years using deciles from a deterministic sample.
        xs = x[sample_idx]
        xs = xs[np.isfinite(xs)]
        edges = np.unique(np.nanquantile(xs, np.linspace(0, 1, 11)))
        if edges.size >= 3 and std > 1e-15:
            b_all = np.digitize(xs, edges[1:-1], right=True)
            p_all = np.bincount(b_all, minlength=edges.size - 1).astype(float)
            p_all = np.maximum(p_all / max(p_all.sum(), 1), 1e-9)
            psis = []
            for yr in sorted(np.unique(years_arr)):
                xv = x[(years_arr == yr) & finite]
                if xv.size == 0:
                    continue
                bv = np.digitize(xv, edges[1:-1], right=True)
                pv = np.bincount(bv, minlength=edges.size - 1).astype(float)
                pv = np.maximum(pv / max(pv.sum(), 1), 1e-9)
                psis.append(float(np.sum((pv - p_all) * np.log(pv / p_all))))
            psi_mean = float(np.mean(psis)) if psis else np.nan
            psi_max = float(np.max(psis)) if psis else np.nan
        else:
            psi_mean = psi_max = 0.0
        rows.append({
            "feature": c,
            "nan_fraction": nan_frac,
            "std_overall": std,
            "within_day_variance_share": share,
            "year_mean_range_over_std": year_range,
            "psi_mean": psi_mean,
            "psi_max": psi_max,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="E1-g extended feature logistic evaluation")
    parser.add_argument("--baseline-feature-dir", default="Data/exploratory_studies/E1-a_features")
    parser.add_argument("--extended-feature-dir", default="Data/exploratory_studies/E1-f_features_extended")
    parser.add_argument("--model-dir", default="Data/exploratory_studies/E1-b_models")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E1-g_extended_eval")
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--source-w", type=int, default=DEFAULT_SOURCE_W)
    parser.add_argument("--target-w", type=int, default=DEFAULT_TARGET_W)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--max-train-per-day", type=int, default=DEFAULT_MAX_TRAIN_PER_DAY)
    parser.add_argument("--loyo-buffer-days", type=int, default=180,
                        help="Exclude training rows within this many trading days "
                             "of the test year (centred-window buffer).")
    parser.add_argument("--logreg-max-iter", type=int, default=150)
    parser.add_argument("--bootstrap-reps", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-years", default="")
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.horizon != 0:
        raise SystemExit("E1-g requires --horizon 0.")
    os.makedirs(args.output_dir, exist_ok=True)
    qtag = format_q(args.q)
    t0 = time.time()

    e1e = load_module(os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiment_metrics.py"), "e1e_helpers")
    checks = []

    def add_check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    base_path = os.path.join(
        args.baseline_feature_dir,
        edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0),
    )
    ext_path = os.path.join(
        args.extended_feature_dir,
        edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0)
        .replace("edge_features_", "edge_features_extended_only_"),
    )
    pred_path = os.path.join(args.model_dir, f"predictions_q{qtag}.csv.gz")
    for p in (base_path, ext_path, pred_path):
        if not os.path.exists(p):
            raise SystemExit(f"Missing input: {p}")

    ext_manifest_path = os.path.join(
        args.extended_feature_dir,
        edge_feature_filename("persistence", args.q, args.source_w, args.target_w, 0)
        .replace("edge_features_", "manifest_extended_")
        .replace(".csv", ".json"),
    )
    ext_cols = None
    if os.path.exists(ext_manifest_path):
        with open(ext_manifest_path) as f:
            ext_manifest = json.load(f)
        ext_cols = list(ext_manifest.get("extended_feature_columns", []))
    print(f"Loading baseline features: {base_path}")
    df = pd.read_csv(base_path)
    print(f"  baseline shape={df.shape}")
    ext_usecols = ["row_index"] + (ext_cols or [])
    if ext_cols is None:
        # fallback: read header to discover f_x_* columns
        hdr = pd.read_csv(ext_path, nrows=0).columns.tolist()
        ext_cols = sorted(c for c in hdr if c.startswith("f_x_"))
        ext_usecols = ["row_index"] + ext_cols
    print(f"Loading extended features: {ext_path} ({len(ext_cols)} cols)")
    ext_df = pd.read_csv(
        ext_path, usecols=ext_usecols,
        dtype={c: np.float32 for c in ext_cols},
    )
    add_check(
        "extended_row_count_matches_baseline",
        len(ext_df) == len(df),
        f"baseline={len(df)}, extended={len(ext_df)}",
    )
    if len(ext_df) != len(df):
        raise SystemExit("Extended feature row count mismatch.")
    row_ok = bool(
        np.array_equal(
            ext_df["row_index"].to_numpy(dtype=np.int64),
            df["row_index"].to_numpy(dtype=np.int64),
        )
    )
    add_check("extended_row_index_aligned", row_ok, "row_index exact match")
    if not row_ok:
        raise SystemExit("Extended row_index mismatch.")
    for c in ext_cols:
        df[c] = ext_df[c].to_numpy(dtype=np.float32)
    del ext_df

    baseline_feature_cols = sorted(
        c for c in df.columns if c.startswith("f_") and not c.startswith("f_x_")
    )
    extended_feature_cols = sorted(c for c in df.columns if c.startswith("f_"))
    add_check("baseline_features_37", len(baseline_feature_cols) == 37,
              f"n={len(baseline_feature_cols)}")
    add_check("extended_features_present", len(ext_cols) == 31,
              f"n={len(ext_cols)}")
    leaky = [
        c for c in extended_feature_cols
        if c.startswith("f_tgt_")
        or c.startswith(f"f_graph_w{args.target_w}_")
        or c == f"f_cross_edge_w{args.target_w}"
        or f"w{args.target_w}" in c.split("_")[-1:]
    ]
    # Explicit check for any target-window token in extended names.
    target_tokens = [
        c for c in extended_feature_cols
        if c.endswith(f"_w{args.target_w}") or f"_w{args.target_w}_" in c
    ]
    add_check(
        "no_target_window_features",
        len(leaky) == 0 and len(target_tokens) == 0,
        f"leaky={leaky[:3]}, target_tokens={target_tokens[:3]}",
    )
    if leaky or target_tokens:
        raise SystemExit("Target-window feature token detected.")

    years_arr = df["year"].to_numpy(dtype=np.int64)
    tidx_arr = df["t_index"].to_numpy(dtype=np.int64)
    labels = df["label"].to_numpy(dtype=np.float64)
    all_years = sorted(int(y) for y in np.unique(years_arr))
    requested_years = [
        int(x) for x in str(args.test_years).split(",") if x.strip()
    ]
    test_years = all_years if not requested_years else requested_years
    missing = [y for y in test_years if y not in all_years]
    if missing:
        raise SystemExit(f"Requested test years not found: {missing}")

    # Load saved E1-b reference predictions, aligned by row_index.
    print(f"Loading reference predictions: {pred_path}")
    ref_names = [
        "all::logistic", "iqd_only::logistic",
        "baseline::mean_null", "baseline::all_edge_null",
    ]
    ref_entry_map = {
        "all::logistic": "reference_full",
        "iqd_only::logistic": "reference_iqd_only",
        "baseline::mean_null": "mean_null",
        "baseline::all_edge_null": "all_edge_null",
    }
    year_indices = {yr: np.flatnonzero(years_arr == yr) for yr in all_years}
    ref_raw, ref_info = e1e.load_reference_predictions(
        pred_path, ref_names, all_years, year_indices
    )
    ref_preds = {
        yr: {ref_entry_map[k]: v for k, v in ref_raw[yr].items()}
        for yr in all_years
    }
    del ref_raw
    add_check("reference_predictions_aligned", ref_info["alignment_ok"],
              "E1-b predictions align with feature row_index")
    add_check("reference_predictions_finite", ref_info["finite_ok"],
              "all reference predictions finite")

    # Feature screening table (all loaded years).
    print("Computing feature screening table...")
    day_key = years_arr * 1_000_000 + tidx_arr
    day_codes = pd.factorize(day_key, sort=True)[0]
    screen_df = feature_screen(
        df, baseline_feature_cols + ext_cols, day_codes, years_arr
    )
    # Extended-only summary flags in the table.
    screen_df["is_extended"] = screen_df["feature"].str.startswith("f_x_")
    invalid_ext = screen_df[
        screen_df["is_extended"]
        & (
            (screen_df["nan_fraction"] >= 0.99)
            | (screen_df["std_overall"] <= 1e-12)
            | (screen_df["within_day_variance_share"].fillna(0) <= 1e-10)
        )
    ]
    add_check(
        "extended_features_nonconstant_within_day",
        invalid_ext.empty,
        f"invalid_extended={invalid_ext['feature'].tolist()[:5]}",
    )
    print("Top extended features by within-day variance share:")
    print(
        screen_df[screen_df["is_extended"]]
        .sort_values("within_day_variance_share", ascending=False)
        .head(10)[
            ["feature", "nan_fraction", "within_day_variance_share",
             "year_mean_range_over_std", "psi_max"]
        ].round(3).to_string(index=False)
    )

    metric_rows = []
    bootstrap_by_year_rows = []
    bootstrap_arrays_by_year = {}
    coef_rows = []
    fold_rows = []
    coverage_ok = True
    finite_ok = True
    retrain_max_diff = 0.0

    for test_year in test_years:
        t_fold = time.time()
        print(f"\n=== E1-g fold test_year={test_year} ===")
        test_mask = years_arr == test_year
        test_pos = np.flatnonzero(test_mask)
        y_test = labels[test_pos]
        day_ids_test = tidx_arr[test_pos]
        month_ids_test = pd.to_datetime(
            df.iloc[test_pos]["date"], errors="coerce"
        ).dt.to_period("M").astype(str).to_numpy()
        unique_test_days, test_day_groups = e1e.day_groups_from_days(day_ids_test)
        buffer_mask = np.ones(len(df), dtype=bool)
        if args.loyo_buffer_days > 0:
            keep = buffered_train_mask(
                df.loc[years_arr != test_year, "date"],
                df.loc[years_arr == test_year, "date"],
                args.loyo_buffer_days,
            )
            buffer_mask[years_arr != test_year] = keep
        train_full_mask = (~test_mask) & buffer_mask
        train_model_pos = sample_training_positions(
            years_arr, tidx_arr, test_year,
            args.max_train_per_day, args.random_state + int(test_year),
            allowed_mask=buffer_mask,
        )
        y_train_model = labels[train_model_pos]
        if np.unique(y_train_model).size < 2:
            raise RuntimeError(f"Training sample one class for {test_year}")

        preds = {}
        for e in (
            "reference_full", "reference_iqd_only",
            "mean_null", "all_edge_null",
        ):
            p = ref_preds[test_year][e]
            preds[e] = p
            if p.size != test_pos.size or not np.isfinite(p).all():
                finite_ok = False

        entry_types = {
            "reference_full": "reference",
            "reference_iqd_only": "reference",
            "mean_null": "baseline",
            "all_edge_null": "baseline",
            "e1_baseline_retrained": "ablation",
            "extended_logistic": "ablation",
        }
        for entry, cols in (
            ("e1_baseline_retrained", baseline_feature_cols),
            ("extended_logistic", extended_feature_cols),
        ):
            usable = usable_features(df, cols)
            X_train = df.iloc[train_model_pos][usable].astype(np.float32)
            X_test = df.iloc[test_pos][usable].astype(np.float32)
            t_fit = time.time()
            fitted = make_logistic_model(args.logreg_max_iter, args.random_state)
            fitted.fit(X_train, y_train_model)
            p = predict_prob(fitted, X_test)
            preds[entry] = p
            if p.size != test_pos.size:
                coverage_ok = False
            if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
                finite_ok = False
            step = fitted.named_steps["model"]
            for f, coef in zip(usable, np.asarray(step.coef_).ravel()):
                coef_rows.append({
                    "year": int(test_year),
                    "entry": entry,
                    "feature": f,
                    "coef": float(coef),
                })
            fold_rows.append({
                "year": int(test_year),
                "entry": entry,
                "n_train_model": int(len(train_model_pos)),
                "n_test": int(len(test_pos)),
                "n_features_used": int(len(usable)),
                "n_features_total": int(len(cols)),
                "positive_rate_train_model": float(np.mean(y_train_model)),
                "positive_rate_test": float(np.mean(y_test)),
                "seconds": round(time.time() - t_fit, 2),
            })
            if entry == "e1_baseline_retrained":
                diff = float(np.max(np.abs(p - preds["reference_full"])))
                retrain_max_diff = max(retrain_max_diff, diff)
                print(
                    f"  baseline retrained: n_features={len(usable)}, "
                    f"max|p-ref|={diff:.3e}, {time.time() - t_fit:.1f}s"
                )
            else:
                print(
                    f"  extended logistic: n_features={len(usable)}, "
                    f"p_mean={float(p.mean()):.4f}, {time.time() - t_fit:.1f}s"
                )

        for e in (
            "reference_full", "reference_iqd_only",
            "mean_null", "all_edge_null",
            "e1_baseline_retrained", "extended_logistic",
        ):
            p = preds[e]
            if p.size != test_pos.size:
                continue
            e1e.add_metric_row(
                metric_rows, int(test_year), e, entry_types[e],
                y_test, p, test_day_groups,
                {
                    "source_w": args.source_w,
                    "target_w": args.target_w,
                    "horizon": args.horizon,
                },
            )

        if not args.skip_bootstrap and args.bootstrap_reps > 0:
            boot_entries = [
                "reference_full", "e1_baseline_retrained", "extended_logistic"
            ]
            bin_ids = {
                e: e1e.quantile_bin_ids(preds[e], 10) for e in boot_entries
            }
            bin_ids["__null__"] = e1e.quantile_bin_ids(
                preds["mean_null"], 10
            )
            rows_boot, arrays_boot = e1e.paired_bootstrap_for_year(
                int(test_year), y_test, preds, bin_ids,
                preds["mean_null"],
                day_ids_test, boot_entries, "reference_full",
                n_boot=args.bootstrap_reps,
                seed=args.random_state + int(test_year),
                block_ids=month_ids_test,
            )
            bootstrap_by_year_rows.extend(rows_boot)
            bootstrap_arrays_by_year[int(test_year)] = arrays_boot
        print(f"  fold done in {time.time() - t_fold:.1f}s")

    by_fold_df = pd.DataFrame(metric_rows)
    if by_fold_df.empty:
        raise SystemExit("No metric rows produced.")
    add_check("predictions_coverage", coverage_ok, "all entries full coverage")
    add_check("predictions_finite", finite_ok, "finite probs in [0,1]")
    add_check(
        "baseline_retrain_matches_e1_b",
        retrain_max_diff < 1e-5,
        f"max_abs_prob_diff={retrain_max_diff:.3e}",
    )
    dup = int(by_fold_df.duplicated(subset=["entry", "fold"]).sum())
    add_check("unique_entry_fold", dup == 0, f"duplicates={dup}")

    all_entries = [
        "reference_full", "reference_iqd_only",
        "mean_null", "all_edge_null",
        "e1_baseline_retrained", "extended_logistic",
    ]
    metric_cols = [
        "average_precision", "roc_auc", "gini", "within_day_auc_pair_weighted",
        "within_day_gini_pair_weighted", "brier", "log_loss", "ece_10q",
        "calibration_accuracy", "ece_100q", "calibration_accuracy_100q",
        "ece_10uniform", "calibration_accuracy_10uniform",
        "brier_reliability_10q", "brier_resolution_10q", "brier_uncertainty",
        "calibration_intercept", "calibration_slope", "mean_pred",
        "mean_pred_minus_observed", "day_rate_pred_pearson",
        "day_rate_pred_spearman",
    ]
    macro_rows = []
    for entry in all_entries:
        g = by_fold_df[by_fold_df["entry"].eq(entry)]
        if g.empty:
            continue
        row = {
            "task": "persistence",
            "train_mode": "leave_one_year_out",
            "source_w": int(args.source_w),
            "target_w": int(args.target_w),
            "h": int(args.horizon),
            "entry": entry,
            "entry_type": entry_types[entry],
            "n_years": int(len(g)),
            "n_rows": int(g["n"].sum()),
            "n_positive": int(g["n_positive"].sum()),
        }
        for c in metric_cols:
            vals = pd.to_numeric(g[c], errors="coerce")
            row[c] = float(vals.mean()) if vals.notna().any() else np.nan
        macro_rows.append(row)
    overall_df = pd.DataFrame(macro_rows)

    # Paired bootstrap macro aggregation (same method as E1-e).
    boot_by_year_df = pd.DataFrame(bootstrap_by_year_rows)
    boot_macro_rows = []
    if not boot_by_year_df.empty and bootstrap_arrays_by_year:
        keys = set()
        for arrs in bootstrap_arrays_by_year.values():
            keys.update(arrs.keys())
        for (entry, comp, metric) in sorted(keys):
            year_arrays = []
            point_ests = []
            for yr in test_years:
                arr = bootstrap_arrays_by_year.get(int(yr), {}).get(
                    (entry, comp, metric)
                )
                if arr is not None:
                    year_arrays.append(np.asarray(arr, dtype=float))
                cell = boot_by_year_df[
                    boot_by_year_df["year"].eq(int(yr))
                    & boot_by_year_df["entry"].eq(entry)
                    & boot_by_year_df["comparison"].eq(comp)
                    & boot_by_year_df["metric"].eq(metric)
                ]
                if not cell.empty:
                    point_ests.append(float(cell["estimate"].iloc[0]))
            if not year_arrays:
                continue
            stacked = np.vstack(year_arrays)
            finite = np.isfinite(stacked)
            counts = finite.sum(axis=0)
            sums = np.where(finite, stacked, 0.0).sum(axis=0)
            macro_arr = np.divide(
                sums, counts,
                out=np.full(stacked.shape[1], np.nan, dtype=float),
                where=counts > 0,
            )
            finite_macro = macro_arr[np.isfinite(macro_arr)]
            point_est = float(np.mean(point_ests)) if point_ests else np.nan
            if finite_macro.size:
                lo, hi = np.percentile(finite_macro, [2.5, 97.5])
                boot_mean = float(np.mean(finite_macro))
                p_gt0 = float(np.mean(finite_macro > 0.0))
            else:
                lo = hi = boot_mean = p_gt0 = np.nan
            boot_macro_rows.append({
                "entry": entry, "comparison": comp, "metric": metric,
                "better_direction": e1e.BOOTSTRAP_METRICS[metric],
                "estimate": point_est, "boot_mean": boot_mean,
                "ci_low": float(lo) if np.isfinite(lo) else np.nan,
                "ci_high": float(hi) if np.isfinite(hi) else np.nan,
                "p_diff_gt_zero": p_gt0, "n_years": int(len(point_ests)),
                "n_boot": int(args.bootstrap_reps),
            })
    boot_macro_df = pd.DataFrame(boot_macro_rows)

    # Stress/calm years from market data (mean VIX), not model performance.
    stress_years, calm_years = market_stress_calm_years(test_years, n=3)

    # Extended vs baseline macro deltas and bootstrap check.
    def get_overall(entry):
        c = overall_df[overall_df["entry"].eq(entry)]
        return c.iloc[0] if not c.empty else None

    ext_row = get_overall("extended_logistic")
    base_row = get_overall("e1_baseline_retrained")
    ref_row = get_overall("reference_full")
    delta_ext_base = {}
    if ext_row is not None and base_row is not None:
        for m in ("average_precision", "gini", "calibration_accuracy", "brier", "ece_10q"):
            delta_ext_base[m] = float(ext_row[m] - base_row[m])
    add_check(
        "nonbaseline_macro_metrics_finite",
        all(
            np.isfinite(float(r[m]))
            for _, r in overall_df[
                ~overall_df["entry_type"].eq("baseline")
            ].iterrows()
            for m in ("average_precision", "gini", "calibration_accuracy", "brier")
        ),
        f"rows={len(overall_df)}",
    )

    # Save tables.
    by_fold_path = os.path.join(args.output_dir, f"metrics_by_fold_q{qtag}.csv")
    overall_path = os.path.join(args.output_dir, f"metrics_overall_q{qtag}.csv")
    screen_path = os.path.join(args.output_dir, f"feature_screen_q{qtag}.csv")
    coef_path = os.path.join(args.output_dir, f"logistic_coefficients_q{qtag}.csv")
    fold_path = os.path.join(args.output_dir, f"fold_design_q{qtag}.csv")
    boot_year_path = os.path.join(args.output_dir, f"paired_bootstrap_by_year_q{qtag}.csv")
    boot_macro_path = os.path.join(args.output_dir, f"paired_bootstrap_macro_q{qtag}.csv")
    by_fold_df.to_csv(by_fold_path, index=False)
    overall_df.to_csv(overall_path, index=False)
    screen_df.to_csv(screen_path, index=False)
    pd.DataFrame(coef_rows).to_csv(coef_path, index=False)
    pd.DataFrame(fold_rows).to_csv(fold_path, index=False)
    boot_by_year_df.to_csv(boot_year_path, index=False)
    boot_macro_df.to_csv(boot_macro_path, index=False)

    # Plots.
    plots_dir = os.path.join(args.output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    main_entries = ["reference_full", "extended_logistic", "mean_null", "all_edge_null"]
    order = main_entries
    sub = overall_df.set_index("entry").reindex(
        [e for e in order if e in set(overall_df["entry"])]
    ).reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    ypos = np.arange(len(sub))
    for ax, metric, title in [
        (axes[0, 0], "average_precision", "AP"),
        (axes[0, 1], "gini", "Gini"),
        (axes[1, 0], "calibration_accuracy", "Calibration accuracy (1-ECE)"),
        (axes[1, 1], "brier", "Brier"),
    ]:
        ax.barh(ypos, sub[metric].to_numpy(dtype=float))
        ax.set_yticks(ypos)
        ax.set_yticklabels(sub["entry"], fontsize=7)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.25)
        for i, v in enumerate(sub[metric].to_numpy(dtype=float)):
            if np.isfinite(v):
                ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
    fig.suptitle("E1-g extended features: macro metrics over LOYO test years", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"extended_macro_q{qtag}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    for entry in ("reference_full", "e1_baseline_retrained", "extended_logistic"):
        s = by_fold_df[by_fold_df["entry"].eq(entry)].sort_values("year")
        if s.empty:
            continue
        axes[0].plot(s["year"], s["gini"], marker="o", markersize=3, label=entry)
        axes[1].plot(s["year"], s["ece_10q"], marker="o", markersize=3, label=entry)
    for ax, title in zip(axes, ["Gini by test year", "ECE 10q by test year"]):
        ax.set_xticks(sorted(by_fold_df["year"].unique()))
        ax.set_xticklabels(
            [str(int(y)) for y in sorted(by_fold_df["year"].unique())],
            rotation=45, ha="right",
        )
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=6.5)
        ax.grid(alpha=0.25)
    fig.suptitle("E1-g extended vs baseline by year", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, f"extended_by_year_q{qtag}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Summary Markdown.
    def fmt(v, nd=4):
        try:
            f = float(v)
        except Exception:
            return str(v)
        return f"{f:.{nd}f}" if np.isfinite(f) else "nan"

    lines = []
    lines.append(f"# E1-g extended-feature logistic evaluation (q={qtag}, w{args.source_w}->w{args.target_w}, h={args.horizon})")
    lines.append("")
    lines.append(
        "E1-a baseline features (37) vs E1-f extended candidate-level features "
        "(37 + 31 = 68). Same LOYO folds, same 500-row/day cap, same seed logic as E1-b."
    )
    lines.append("")
    lines.append("## Macro metrics")
    lines.append("")
    cols = [
        "entry", "average_precision", "gini", "within_day_gini_pair_weighted",
        "ece_10q", "calibration_accuracy", "brier", "calibration_slope",
        "mean_pred_minus_observed",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, r in sub.iterrows():
        lines.append(
            "| " + str(r["entry"]) + " | "
            + " | ".join(fmt(r[c]) for c in cols[1:]) + " |"
        )
    lines.append("")
    if delta_ext_base:
        lines.append("## Extended vs retrained E1-a baseline")
        lines.append("")
        lines.append(
            "| metric | extended - baseline |\n|---|---:|\n"
            + "\n".join(
                f"| {k} | {fmt(v, 5)} |" for k, v in delta_ext_base.items()
            )
        )
        lines.append("")
    lines.append(f"Stress years: {stress_years}; calm years: {calm_years}.")
    lines.append("")
    lines.append("## Stress vs calm behavior")
    lines.append("")
    lines.append("| entry | stress Gini | calm Gini | stress ECE | calm ECE | stress slope | calm slope |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for entry in main_entries:
        if entry not in set(overall_df["entry"]):
            continue
        s = by_fold_df[by_fold_df["entry"].eq(entry)]
        ss = s[s["year"].isin(stress_years)]
        cc = s[s["year"].isin(calm_years)]
        lines.append(
            f"| {entry} | {fmt(ss['gini'].mean(), 3)} | {fmt(cc['gini'].mean(), 3)} | "
            f"{fmt(ss['ece_10q'].mean(), 3)} | {fmt(cc['ece_10q'].mean(), 3)} | "
            f"{fmt(ss['calibration_slope'].mean(), 3)} | {fmt(cc['calibration_slope'].mean(), 3)} |"
        )
    lines.append("")
    if not boot_macro_df.empty:
        lines.append("## Paired month-block bootstrap macro differences")
        lines.append("")
        lines.append("| entry | comparison | metric | estimate | 95% CI low | 95% CI high |")
        lines.append("|---|---|---|---:|---:|---:|")
        for _, r in boot_macro_df.iterrows():
            if r["entry"] != "extended_logistic":
                continue
            if r["comparison"] not in ("mean_null", "reference_full"):
                continue
            lines.append(
                f"| {r['entry']} | {r['comparison']} | {r['metric']} | "
                f"{fmt(r['estimate'])} | {fmt(r['ci_low'])} | {fmt(r['ci_high'])} |"
            )
        lines.append("")
    lines.append("## Top extended features by within-day variance share")
    lines.append("")
    top_ext = screen_df[screen_df["is_extended"]].sort_values(
        "within_day_variance_share", ascending=False
    ).head(15)
    lines.append("| feature | nan frac | within-day var share | year mean range/std | psi max |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in top_ext.iterrows():
        lines.append(
            f"| {r['feature']} | {fmt(r['nan_fraction'], 3)} | "
            f"{fmt(r['within_day_variance_share'], 3)} | "
            f"{fmt(r['year_mean_range_over_std'], 3)} | {fmt(r['psi_max'], 3)} |"
        )
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Extended features use only source-window and non-target cross-window "
        "cubes and strictly earlier days t-k within each base year; no target-window "
        "features are read or used."
    )
    lines.append(
        "- `e1_baseline_retrained` validates the replicated LOYO sampling and "
        "training pipeline against saved E1-b predictions."
    )
    summary_path = os.path.join(args.output_dir, f"extended_feature_summary_q{qtag}.md")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    paths = [
        by_fold_path, overall_path, screen_path, coef_path, fold_path,
        boot_year_path, boot_macro_path, summary_path,
    ]
    add_check("all_tables_written", all(os.path.exists(p) for p in paths),
              f"n={len(paths)}")
    add_check(
        "bootstrap_rows_nonempty",
        args.skip_bootstrap or (not boot_by_year_df.empty and not boot_macro_df.empty),
        f"by_year={len(boot_by_year_df)}, macro={len(boot_macro_df)}",
    )
    add_check(
        "metric_rows_expected",
        len(by_fold_df) == len(test_years) * len(all_entries),
        f"rows={len(by_fold_df)}, expected={len(test_years) * len(all_entries)}",
    )

    n_pass = sum(1 for _, ok, _ in checks if ok)
    check_lines = [
        f"E1-g validation checks (q={qtag}, w{args.source_w}->w{args.target_w}, h={args.horizon})",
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
    print(f"\nSaved outputs to: {args.output_dir}")
    print(f"Summary: {summary_path}")
    print(f"E1-g complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
