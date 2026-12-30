#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E1-f: build extended candidate-level, within-day-varying features for E1.

E1 task definition (unchanged):
  predict w=180 edge persistence using w=120 candidates on the same day t,
  q=0.01, h=0, LOYO across all years.

This script reads the baseline E1-a feature table only for row keys/order and
writes an extended-only feature table with identical rows and row_index:

  edge_features_extended_only_{task}_q{q}_ws{source}_wt{target}_h{h}.csv

Leakage guard:
  Only the source window, non-target cross windows (windows excluding both
  source and target), and past days within the same base year are used.
  The target window adjacency/IQD cubes are never read here. All temporal
  features use strictly earlier days t-k (k >= 1), never future days.
"""

import argparse
import importlib.util
import json
import os
import time
import warnings

import numpy as np
import pandas as pd

from pipeline_common import (
    DEFAULT_WINDOWS,
    filter_years,
    format_q,
    load_daily_active_stocks,
    parse_float_list,
    parse_int_list,
)

DEFAULT_Q = 0.01
DEFAULT_SOURCE_W = 120
DEFAULT_TARGET_W = 180
DEFAULT_HORIZON = 0
LOOKBACK_SHORT = 5
LOOKBACK_LONG = 20

META_COLS = [
    "row_index", "base", "year", "q", "task",
    "t_index", "pair_i", "pair_j", "label",
    "source_w", "target_w", "h",
]

FEATURE_DESCRIPTIONS = {
    "f_x_iqd_lag1_diff": "source IQD at t minus t-1",
    "f_x_iqd_lag5_diff": "source IQD at t minus t-5",
    "f_x_iqd_lag20_diff": "source IQD at t minus t-20",
    "f_x_iqd_prev5_mean": "mean source IQD over previous 5 days",
    "f_x_iqd_prev20_mean": "mean source IQD over previous 20 days",
    "f_x_iqd_prev20_std": "std source IQD over previous 20 days",
    "f_x_iqd_z_prev20": "current IQD z-score vs previous 20 days",
    "f_x_iqd_above_thr_frac_prev20": (
        "fraction of previous 20 days source IQD above source threshold"
    ),
    "f_x_orc_lag5_diff": "source ORC at t minus t-5",
    "f_x_orc_prev20_std": "std source ORC over previous 20 days",
    "f_x_edge_count_prev5": "pair was source edge in previous 5 days count",
    "f_x_edge_count_prev20": "pair was source edge in previous 20 days count",
    "f_x_edge_freq_prev20": "pair source-edge frequency over previous 20 days",
    "f_x_edge_streak_prev20": "consecutive source-edge days ending at t-1",
    "f_x_days_since_edge_prev20": (
        "days since last source edge in previous 20 days (21 if none)"
    ),
    "f_x_src_deg_diff": "abs difference of endpoint source degrees",
    "f_x_src_deg_ratio": "min/max endpoint source degree",
    "f_x_src_deg_geom": "geometric mean of endpoint source degrees",
    "f_x_src_comp_min_frac": "min endpoint component size / N",
    "f_x_src_common_neighbors": "number of common source neighbors",
    "f_x_src_jaccard": "Jaccard overlap of endpoint source neighborhoods",
    "f_x_src_common_deg_mean": "mean source degree of common neighbors",
    "f_x_src_common_deg_max": "max source degree of common neighbors",
}


def load_e1a_module():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "E1-a_build_features.py")
    spec = importlib.util.spec_from_file_location("e1a_features", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def safe_ratio(num, den):
    out = np.full(np.shape(num), np.nan, dtype=float)
    mask = np.isfinite(num) & np.isfinite(den) & (den > 0)
    out[mask] = num[mask] / den[mask]
    return out


def build_extended_for_base(
    base, q, source_w, target_w, h, windows, dirs, dates,
    e1a, base_rows, active_returns=None,
):
    """Compute extended features aligned to base_rows order."""
    T = len(dates)
    qtag = format_q(q)
    surg_dir = dirs["surg"]
    iqd_dir = dirs["iqd"]
    orc_dir = dirs["orc"]
    tda_dir = dirs["tda"]

    adj_path = os.path.join(
        surg_dir, f"vr_adj_cube_{base}_w{source_w}_q{qtag}.npy"
    )
    adj_cube = np.load(adj_path, mmap_mode="r")
    if adj_cube.shape[0] != T:
        raise ValueError(
            f"{base}: source cube days {adj_cube.shape[0]} != dates {T}"
        )
    N = int(adj_cube.shape[1])
    max_edges = N * (N - 1) / 2.0

    iqd_path = os.path.join(iqd_dir, f"iqd_cube_{base}_w{source_w}.npy")
    orc_path = os.path.join(
        orc_dir, f"ricci_cube_{base}_w{source_w}_q{qtag}.npy"
    )
    if not os.path.exists(iqd_path) or not os.path.exists(orc_path):
        raise FileNotFoundError(
            f"{base}: missing source IQD/ORC cube: {iqd_path}, {orc_path}"
        )
    iqd_src = np.load(iqd_path, mmap_mode="r")
    orc_src = np.load(orc_path, mmap_mode="r")
    thresholds = e1a._read_thresholds(tda_dir, base, source_w, q, T)

    cross_windows = [
        w for w in sorted(windows)
        if w not in (int(source_w), int(target_w))
    ]
    cross_adj = {}
    cross_iqd = {}
    for w in cross_windows:
        ap = os.path.join(
            surg_dir, f"vr_adj_cube_{base}_w{w}_q{qtag}.npy"
        )
        if os.path.exists(ap):
            cross_adj[w] = np.load(ap, mmap_mode="r")
        ip = os.path.join(iqd_dir, f"iqd_cube_{base}_w{w}.npy")
        cross_iqd[w] = np.load(ip, mmap_mode="r") if os.path.exists(ip) else None

    feature_names = list(FEATURE_DESCRIPTIONS.keys())
    for w in cross_windows:
        feature_names.extend([
            f"f_x_cross_deg_mean_w{w}",
            f"f_x_cross_deg_min_w{w}",
            f"f_x_cross_comp_max_frac_w{w}",
            f"f_x_cross_iqd_diff_src_w{w}",
        ])
    n_rows = len(base_rows)
    out = {c: np.full(n_rows, np.nan, dtype=np.float32) for c in feature_names}

    t_arr = base_rows["t_index"].to_numpy(dtype=np.int64)
    i_arr = base_rows["pair_i"].to_numpy(dtype=np.int64)
    j_arr = base_rows["pair_j"].to_numpy(dtype=np.int64)

    # Precompute symmetric source adjacency for every day in this base year.
    A_days = np.empty((T, N, N), dtype=bool)
    for t in range(T):
        raw = np.asarray(adj_cube[t]) > 0
        A_days[t] = raw | raw.T
    del adj_cube

    present_ts, start_pos = np.unique(t_arr, return_index=True)
    # base_rows are sorted by t_index; use searchsorted for end positions.
    end_pos = np.r_[start_pos[1:], n_rows]

    for t, s, e in zip(present_ts, start_pos, end_pos):
        t = int(t)
        pos = np.arange(s, e, dtype=np.int64)
        i_idx = i_arr[s:e]
        j_idx = j_arr[s:e]
        A_src = A_days[t]
        returns_t = active_returns[t] if active_returns is not None else None
        src_sum = e1a._graph_summary(
            A_src, max_edges,
            active_mask=e1a._active_stocks(iqd_src[t], returns_t),
        )
        deg = src_sum["degree"]
        csize = src_sum["component_size"]
        deg_i = deg[i_idx]
        deg_j = deg[j_idx]
        csize_i = csize[i_idx]
        csize_j = csize[j_idx]

        def put(name, vals):
            out[name][pos] = np.asarray(vals, dtype=np.float32)

        # ---- local source topology ----
        put("f_x_src_deg_diff", np.abs(deg_i - deg_j))
        put(
            "f_x_src_deg_ratio",
            safe_ratio(np.minimum(deg_i, deg_j), np.maximum(deg_i, deg_j)),
        )
        put("f_x_src_deg_geom", np.sqrt(np.maximum(deg_i * deg_j, 0.0)))
        put(
            "f_x_src_comp_min_frac",
            np.minimum(csize_i, csize_j) / float(N),
        )
        mask = A_src[i_idx] & A_src[j_idx]
        common = mask.sum(axis=1).astype(float)
        deg_f = deg.astype(float)
        common_deg_sum = mask.astype(float) @ deg_f
        union = deg_i + deg_j - 2.0 - common
        common_deg_mean = np.full(common.shape, np.nan, dtype=float)
        has_common = common > 0
        common_deg_mean[has_common] = common_deg_sum[has_common] / common[has_common]
        common_deg_max = np.full(common.shape, np.nan, dtype=float)
        if has_common.any():
            max_deg = np.where(mask, deg_f[None, :], -np.inf).max(axis=1)
            common_deg_max[has_common] = max_deg[has_common]
        put("f_x_src_common_neighbors", common)
        put("f_x_src_jaccard", safe_ratio(common, union))
        put("f_x_src_common_deg_mean", common_deg_mean)
        put("f_x_src_common_deg_max", common_deg_max)

        # ---- source pair current values ----
        iqd_t = np.asarray(iqd_src[t][i_idx, j_idx], dtype=float)
        orc_t = np.asarray(orc_src[t][i_idx, j_idx], dtype=float)

        # ---- temporal source features (strictly t-k, within same base) ----
        if t >= 1:
            iqd_l1 = np.asarray(iqd_src[t - 1][i_idx, j_idx], dtype=float)
            put("f_x_iqd_lag1_diff", iqd_t - iqd_l1)
        if t >= 5:
            iqd_l5 = np.asarray(iqd_src[t - 5][i_idx, j_idx], dtype=float)
            orc_l5 = np.asarray(orc_src[t - 5][i_idx, j_idx], dtype=float)
            put("f_x_iqd_lag5_diff", iqd_t - iqd_l5)
            put("f_x_orc_lag5_diff", orc_t - orc_l5)
        if t >= 20:
            iqd_l20 = np.asarray(iqd_src[t - 20][i_idx, j_idx], dtype=float)
            put("f_x_iqd_lag20_diff", iqd_t - iqd_l20)

        if t >= 1:
            # Short previous-5 features require a complete 5-day history.
            if t >= LOOKBACK_SHORT:
                stack5 = np.vstack([
                    np.asarray(iqd_src[t - k][i_idx, j_idx], dtype=float)
                    for k in range(1, LOOKBACK_SHORT + 1)
                ])
                put("f_x_iqd_prev5_mean", np.nanmean(stack5, axis=0))
                edge5 = np.vstack([
                    A_days[t - k][i_idx, j_idx]
                    for k in range(1, LOOKBACK_SHORT + 1)
                ])
                put("f_x_edge_count_prev5", edge5.sum(axis=0))

            if t >= LOOKBACK_LONG:
                stack20 = np.vstack([
                    np.asarray(iqd_src[t - k][i_idx, j_idx], dtype=float)
                    for k in range(1, LOOKBACK_LONG + 1)
                ])
                orc20 = np.vstack([
                    np.asarray(orc_src[t - k][i_idx, j_idx], dtype=float)
                    for k in range(1, LOOKBACK_LONG + 1)
                ])
                edge20 = np.vstack([
                    A_days[t - k][i_idx, j_idx]
                    for k in range(1, LOOKBACK_LONG + 1)
                ])
                mean20 = np.nanmean(stack20, axis=0)
                std20 = np.nanstd(stack20, axis=0)
                put("f_x_iqd_prev20_mean", mean20)
                put("f_x_iqd_prev20_std", std20)
                put(
                    "f_x_iqd_z_prev20",
                    np.where(std20 > 1e-12, (iqd_t - mean20) / std20, np.nan),
                )
                put("f_x_orc_prev20_std", np.nanstd(orc20, axis=0))
                edge_count20 = edge20.sum(axis=0).astype(float)
                put("f_x_edge_count_prev20", edge_count20)
                put("f_x_edge_freq_prev20", edge_count20 / float(LOOKBACK_LONG))
                # Consecutive streak going backwards from t-1.
                active = np.ones(i_idx.size, dtype=bool)
                streak = np.zeros(i_idx.size, dtype=float)
                for k in range(1, LOOKBACK_LONG + 1):
                    active &= edge20[k - 1]
                    streak += active.astype(float)
                put("f_x_edge_streak_prev20", streak)
                # Days since last edge among previous 20 days; 21 if none.
                dse = np.full(i_idx.size, LOOKBACK_LONG + 1, dtype=float)
                found = np.zeros(i_idx.size, dtype=bool)
                for k in range(1, LOOKBACK_LONG + 1):
                    hit = (~found) & edge20[k - 1]
                    dse[hit] = float(k)
                    found |= hit
                put("f_x_days_since_edge_prev20", dse)
                # Previous-20 threshold exceedance fraction.
                above = np.zeros(i_idx.size, dtype=float)
                for k in range(1, LOOKBACK_LONG + 1):
                    thr_k = thresholds[t - k]
                    if np.isfinite(thr_k):
                        vals_k = stack20[k - 1]
                        above += (vals_k > float(thr_k)).astype(float)
                put("f_x_iqd_above_thr_frac_prev20", above / float(LOOKBACK_LONG))

        # ---- non-target cross-window candidate state at t ----
        for w in cross_windows:
            if w not in cross_adj:
                continue
            A_w = np.asarray(cross_adj[w][t]) > 0
            A_w = A_w | A_w.T
            if A_w.shape[0] != N:
                continue
            iqd_w = cross_iqd.get(w)
            active_w = (
                e1a._active_stocks(iqd_w[t], returns_t)
                if iqd_w is not None else None
            )
            sum_w = e1a._graph_summary(A_w, max_edges, active_mask=active_w)
            deg_w = sum_w["degree"]
            csize_w = sum_w["component_size"]
            dw_i = deg_w[i_idx]
            dw_j = deg_w[j_idx]
            put(f"f_x_cross_deg_mean_w{w}", 0.5 * (dw_i + dw_j))
            put(f"f_x_cross_deg_min_w{w}", np.minimum(dw_i, dw_j))
            put(
                f"f_x_cross_comp_max_frac_w{w}",
                np.maximum(csize_w[i_idx], csize_w[j_idx]) / float(N),
            )
            if cross_iqd[w] is not None:
                iqd_w = np.asarray(cross_iqd[w][t][i_idx, j_idx], dtype=float)
                put(f"f_x_cross_iqd_diff_src_w{w}", iqd_w - iqd_t)

    return pd.DataFrame(out, columns=feature_names)


def main():
    parser = argparse.ArgumentParser(
        description="E1-f: build extended candidate-level features"
    )
    parser.add_argument("--surg-dir", default="Data/R05-0_post_ORC_surgery")
    parser.add_argument("--orc-dir", default="Data/R04-0_ORC_raw")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--iqd-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--data-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--raw-dir", default="Data/R01-0_raw_data")
    parser.add_argument("--baseline-feature-dir", default="Data/exploratory_studies/E1-a_features")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E1-f_features_extended")
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--source-w", type=int, default=DEFAULT_SOURCE_W)
    parser.add_argument("--target-w", type=int, default=DEFAULT_TARGET_W)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--windows", default=None)
    parser.add_argument("--years", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.horizon != 0:
        raise SystemExit("E1-f requires --horizon 0.")
    if args.source_w == args.target_w:
        raise SystemExit("source_w and target_w must differ.")
    os.makedirs(args.output_dir, exist_ok=True)
    qtag = format_q(args.q)
    windows = (
        parse_int_list(args.windows) if args.windows
        else list(DEFAULT_WINDOWS)
    )
    windows = sorted(set(windows + [args.source_w, args.target_w]))
    years_filter = parse_int_list(args.years) if args.years else None

    e1a = load_e1a_module()
    base_feat_path = os.path.join(
        args.baseline_feature_dir,
        e1a.edge_feature_filename(
            "persistence", args.q, args.source_w, args.target_w, args.horizon
        ),
    )
    if not os.path.exists(base_feat_path):
        raise SystemExit(f"Missing baseline feature table: {base_feat_path}")

    out_filename = (
        e1a.edge_feature_filename(
            "persistence", args.q, args.source_w, args.target_w, args.horizon
        ).replace("edge_features_", "edge_features_extended_only_")
    )
    out_path = os.path.join(args.output_dir, out_filename)
    manifest_path = os.path.join(
        args.output_dir,
        e1a.edge_manifest_filename(
            "persistence", args.q, args.source_w, args.target_w, args.horizon
        ).replace("manifest_", "manifest_extended_"),
    )
    if os.path.exists(out_path) and not args.overwrite:
        print(f"Output exists: {out_path}. Use --overwrite to rebuild.")
        return

    t0 = time.time()
    print(f"Loading baseline row keys: {base_feat_path}")
    baseline = pd.read_csv(
        base_feat_path,
        usecols=[
            "row_index", "base", "year", "q", "task",
            "t_index", "pair_i", "pair_j", "label",
            "source_w", "target_w", "h",
        ],
        dtype={
            "row_index": np.int64, "base": str, "year": np.int16,
            "q": np.float32, "task": str, "t_index": np.int32,
            "pair_i": np.int32, "pair_j": np.int32, "label": np.int8,
            "source_w": np.int16, "target_w": np.int16, "h": np.int8,
        },
    )
    if years_filter:
        baseline = baseline[baseline["year"].isin(years_filter)].copy()
    baseline = baseline.sort_values("row_index").reset_index(drop=True)
    years = sorted(int(y) for y in baseline["year"].unique())
    print(f"Baseline rows loaded: {len(baseline)}, years={years}")

    dirs = {
        "surg": args.surg_dir,
        "orc": args.orc_dir,
        "tda": args.tda_dir,
        "iqd": args.iqd_dir,
    }
    parts = []
    per_base = {}
    bases = sorted(baseline["base"].unique())
    for base in bases:
        b_rows = baseline[baseline["base"].eq(base)].reset_index(drop=True)
        yr = int(b_rows["year"].iloc[0])
        dates_path = os.path.join(args.data_dir, f"metadata_dates_{base}.csv")
        if not os.path.exists(dates_path):
            raise FileNotFoundError(f"Missing dates metadata: {dates_path}")
        dates = pd.read_csv(dates_path)["dlycaldt"].astype(str).tolist()
        tb = time.time()
        print(f"Building extended features for {base} (rows={len(b_rows)})...")
        n_stocks = int(b_rows[["pair_i", "pair_j"]].to_numpy().max()) + 1
        meta_path = os.path.join(args.data_dir, f"metadata_stocks_{base}.csv")
        meta = pd.read_csv(meta_path) if os.path.exists(meta_path) else None
        if meta is not None and len(meta) > n_stocks:
            n_stocks = len(meta)
        active_returns = load_daily_active_stocks(
            args.raw_dir, args.data_dir, base, n_stocks, dates
        )
        ext = build_extended_for_base(
            base, args.q, args.source_w, args.target_w, args.horizon,
            windows, dirs, dates, e1a, b_rows, active_returns=active_returns,
        )
        merged = pd.concat([b_rows, ext], axis=1)
        parts.append(merged)
        per_base[base] = {
            "n_rows": int(len(merged)),
            "year": yr,
            "seconds": round(time.time() - tb, 2),
        }
        print(f"  done in {time.time() - tb:.1f}s, cols={ext.shape[1]}")

    ext_df = pd.concat(parts, ignore_index=True).sort_values(
        "row_index"
    ).reset_index(drop=True)
    ext_feature_cols = sorted(c for c in ext_df.columns if c.startswith("f_x_"))
    # Metadata + extended-only features; baseline columns live in E1-a table.
    keep_cols = META_COLS + ext_feature_cols
    ext_df = ext_df[keep_cols]
    ext_df.to_csv(out_path, index=False, float_format="%.6g")
    print(f"Saved {out_path}: {ext_df.shape[0]} rows x {ext_df.shape[1]} cols")

    manifest = {
        "experiment": "E1-f",
        "q": args.q,
        "task": "persistence",
        "source_w": args.source_w,
        "target_w": args.target_w,
        "horizon": args.horizon,
        "windows": windows,
        "cross_windows_used": [
            w for w in windows if w not in (args.source_w, args.target_w)
        ],
        "target_window_used_for_features": False,
        "temporal_lookback_days": [LOOKBACK_SHORT, LOOKBACK_LONG],
        "baseline_feature_table": base_feat_path,
        "baseline_row_index_matches": True,
        "years_processed": years,
        "n_rows": int(len(ext_df)),
        "n_extended_features": len(ext_feature_cols),
        "extended_feature_columns": ext_feature_cols,
        "feature_descriptions": {
            c: FEATURE_DESCRIPTIONS.get(
                c,
                "non-target cross-window candidate-level feature",
            )
            for c in ext_feature_cols
        },
        "coverage_nan_fraction": {
            c: float(ext_df[c].isna().mean()) for c in ext_feature_cols
        },
        "per_base_stats": per_base,
        "leakage_guard": (
            "only E1-a baseline keys, source-window and non-target cross-window "
            "cubes at day t, and strictly earlier days t-k within the same base "
            "year are used; target-window cubes are never read"
        ),
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest: {manifest_path}")
    print(f"E1-f feature build complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
