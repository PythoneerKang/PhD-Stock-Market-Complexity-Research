#!/usr/bin/env python3
"""
Build graph-level features and future targets for cross-scale forecasting.

Inputs:
  R05-0_post_ORC_surgery/  post-ORC adjacency cubes (primary graphs)
  R04-0_ORC_raw/           Ollivier-Ricci curvature cubes
  R03-0_TDA_filtered/      pre-surgery adjacency cubes + q_thresholds CSVs
  R02-0_IQD_data/          metadata dates and stock sector metadata
  R01-0_raw_data/          Fama-French and CBOE market controls

Outputs (in output_dir):
  features_q{q}.csv  one row per (base, date) with wide features for every w
  targets_q{q}.csv   one row per (base, date, target_w, h) with future change targets

Targets compare the target graph at day t with the same graph at day t+h.
The default horizon is h = target_w, so the target window at t+h does not
overlap day t. Use --horizons to request other valid horizons h >= target_w.
No feature uses data after day t.
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARCHIVE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    "Data", "miscellaneous", "graph_level_pilot",
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline_common import (
    DEFAULT_WINDOWS,
    filter_years,
    format_q,
    has_q,
    parse_float_list,
    parse_int_list,
    parse_w_q_files,
    thresholds_filename,
)

DEFAULT_Q = 0.01
DEFAULT_TARGET_VARS = ["y_jaccard", "y_new_frac", "y_lost_frac", "y_ari"]

MARKET_COLUMNS = [
    "mkt_mktrf",
    "mkt_smb",
    "mkt_hml",
    "mkt_umd",
    "mkt_rf",
    "mkt_realized_vol_20",
    "mkt_vix",
    "mkt_vix_chg_1d",
    "mkt_vix_chg_5d",
]


def parse_bool_int_list(text):
    return parse_int_list(text)


def _sic_to_sector(value):
    """Map a SIC code to a broad 10-sector division; return -1 if unknown."""
    try:
        code = int(float(value))
    except (TypeError, ValueError):
        return -1
    if 100 <= code <= 999:
        return 0   # Agriculture
    if 1000 <= code <= 1499:
        return 1   # Mining & Energy
    if 1500 <= code <= 1799:
        return 2   # Construction
    if 2000 <= code <= 3999:
        return 3   # Manufacturing
    if 4000 <= code <= 4999:
        return 4   # Transport & Utilities
    if 5000 <= code <= 5199:
        return 5   # Wholesale Trade
    if 5200 <= code <= 5999:
        return 6   # Retail Trade
    if 6000 <= code <= 6799:
        return 7   # Finance & Real Estate
    if 7000 <= code <= 8999:
        return 8   # Services & Tech
    if 9000 <= code <= 9999:
        return 9   # Public Admin
    return -1


def load_sector_codes(data_dir, base, n_stocks):
    path = os.path.join(data_dir, f"metadata_stocks_{base}.csv")
    if not os.path.exists(path):
        return np.full(n_stocks, -1, dtype=np.int16)
    df = pd.read_csv(path)
    if "matrix_index" in df.columns:
        df = df.set_index("matrix_index").reindex(range(n_stocks))
    if len(df) != n_stocks:
        return np.full(n_stocks, -1, dtype=np.int16)
    if "siccd" not in df.columns:
        return np.full(n_stocks, -1, dtype=np.int16)
    return np.array([_sic_to_sector(x) for x in df["siccd"].tolist()], dtype=np.int16)


def load_market_features(raw_dir):
    """Load daily FF factors and CBOE VIX controls indexed by normalized date."""
    frames = []

    ff_path = os.path.join(raw_dir, "ff_daily.csv")
    if os.path.exists(ff_path):
        ff = pd.read_csv(ff_path)
        if "date" in ff.columns and not ff.empty:
            ff["_date"] = pd.to_datetime(ff["date"], errors="coerce").dt.normalize()
            ff = ff.dropna(subset=["_date"])
            rename = {
                "mktrf": "mkt_mktrf",
                "smb": "mkt_smb",
                "hml": "mkt_hml",
                "umd": "mkt_umd",
                "rf": "mkt_rf",
            }
            keep = ["_date"]
            for src, dst in rename.items():
                if src in ff.columns:
                    ff[dst] = pd.to_numeric(ff[src], errors="coerce")
                    keep.append(dst)
            ff = ff[keep].drop_duplicates("_date", keep="last")
            if "mkt_mktrf" in ff.columns:
                ff["mkt_realized_vol_20"] = (
                    ff["mkt_mktrf"].rolling(20, min_periods=10).std()
                )
            frames.append(ff)

    cboe_path = os.path.join(raw_dir, "cboe_daily.csv")
    if os.path.exists(cboe_path):
        cboe = pd.read_csv(cboe_path)
        if "date" in cboe.columns and not cboe.empty:
            cboe["_date"] = pd.to_datetime(cboe["date"], errors="coerce").dt.normalize()
            cboe = cboe.dropna(subset=["_date"])
            vix_col = None
            if "vix" in cboe.columns:
                vix_col = "vix"
            else:
                for col in cboe.columns:
                    if str(col).lower() == "vix":
                        vix_col = col
                        break
            if vix_col is None:
                for col in cboe.columns:
                    if str(col).lower().startswith("vix"):
                        vix_col = col
                        break
            if vix_col is not None:
                cboe["mkt_vix"] = pd.to_numeric(cboe[vix_col], errors="coerce")
                cboe = cboe[["_date", "mkt_vix"]].drop_duplicates("_date", keep="last")
                cboe = cboe.sort_values("_date")
                cboe["mkt_vix_chg_1d"] = cboe["mkt_vix"].diff(1)
                cboe["mkt_vix_chg_5d"] = cboe["mkt_vix"].diff(5)
                frames.append(cboe)

    if not frames:
        return pd.DataFrame(columns=["_date_dt"] + MARKET_COLUMNS)

    market = frames[0]
    for frame in frames[1:]:
        market = market.merge(frame, on="_date", how="outer")
    for col in MARKET_COLUMNS:
        if col not in market.columns:
            market[col] = np.nan
        market[col] = pd.to_numeric(market[col], errors="coerce")
    market = market[["_date"] + MARKET_COLUMNS].sort_values("_date")
    market = market.drop_duplicates("_date", keep="last")
    market = market.rename(columns={"_date": "_date_dt"})
    return market


def adjusted_rand_index(labels_a, labels_b):
    """Adjusted Rand index for two label vectors; invariant to label names."""
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    n = a.size
    if n < 2:
        return 1.0
    _, a_inv = np.unique(a, return_inverse=True)
    _, b_inv = np.unique(b, return_inverse=True)
    n_a = int(a_inv.max()) + 1
    n_b = int(b_inv.max()) + 1
    cont = np.zeros((n_a, n_b), dtype=np.int64)
    np.add.at(cont, (a_inv, b_inv), 1)

    def comb2(x):
        return x * (x - 1) / 2.0

    sum_ij = comb2(cont).sum()
    sum_i = comb2(cont.sum(axis=1)).sum()
    sum_j = comb2(cont.sum(axis=0)).sum()
    total = comb2(n)
    if total == 0:
        return 1.0
    expected = sum_i * sum_j / total
    max_index = 0.5 * (sum_i + sum_j)
    denom = max_index - expected
    if abs(denom) < 1e-15:
        return 1.0
    return float((sum_ij - expected) / denom)


def _jaccard(a, b):
    union = np.count_nonzero(a | b)
    if union == 0:
        return np.nan
    return float(np.count_nonzero(a & b) / union)


def build_for_base(base, q, windows, dirs, sector_codes, dates, horizons=None):
    """Compute wide daily features and targets for one base year and one q."""
    T = len(dates)
    surg_dir = dirs["surg"]
    orc_dir = dirs["orc"]
    tda_dir = dirs["tda"]

    adj_paths = {}
    orc_paths = {}
    tda_paths = {}
    adj_cubes = {}
    for w in windows:
        ap = os.path.join(surg_dir, f"vr_adj_cube_{base}_w{w}_q{format_q(q)}.npy")
        op = os.path.join(orc_dir, f"ricci_cube_{base}_w{w}_q{format_q(q)}.npy")
        tp = os.path.join(tda_dir, f"vr_adj_cube_{base}_w{w}_q{format_q(q)}.npy")
        for p in (ap, op, tp):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing input cube: {p}")
        adj_paths[w] = ap
        orc_paths[w] = op
        tda_paths[w] = tp
        cube = np.load(ap, mmap_mode="r")
        if cube.shape[0] != T:
            raise ValueError(
                f"{base} q={format_q(q)} w={w}: cube has {cube.shape[0]} days, "
                f"dates metadata has {T}."
            )
        adj_cubes[w] = cube
        orc_cube = np.load(op, mmap_mode="r")
        tda_cube = np.load(tp, mmap_mode="r")
        if orc_cube.shape != cube.shape or tda_cube.shape != cube.shape:
            raise ValueError(
                f"{base} q={format_q(q)} w={w}: shape mismatch "
                f"surgery={cube.shape}, ORC={orc_cube.shape}, TDA={tda_cube.shape}."
            )

    N = adj_cubes[windows[0]].shape[1]
    for w in windows:
        if adj_cubes[w].shape[1] != N:
            raise ValueError(f"{base} q={format_q(q)}: stock count differs across w.")
    iu = np.triu_indices(N, 1)
    max_edges = N * (N - 1) / 2.0

    sec = np.asarray(sector_codes)
    sec_valid = sec >= 0
    sec_u = sec[iu[0]] if sec_valid.any() else np.full(iu[0].size, -1)
    sec_v = sec[iu[1]] if sec_valid.any() else np.full(iu[1].size, -1)
    sector_usable = sec_valid[iu[0]] & sec_valid[iu[1]]

    feat_cols = {}
    labels_by_w = {}
    adj_values = {}

    for w in windows:
        adj_mm = adj_cubes[w]
        orc_mm = np.load(orc_paths[w], mmap_mode="r")
        tda_mm = np.load(tda_paths[w], mmap_mode="r")

        meta_path = os.path.join(tda_dir, thresholds_filename(base, w, q))
        thresholds = np.full(T, np.nan)
        j_values = np.full(T, np.nan)
        if os.path.exists(meta_path):
            meta = pd.read_csv(meta_path)
            if "matrix_index" in meta.columns:
                meta = meta.set_index("matrix_index").reindex(range(T))
            if "corr_threshold" in meta.columns:
                thresholds = pd.to_numeric(
                    meta["corr_threshold"], errors="coerce"
                ).to_numpy(dtype=float)
            if "j" in meta.columns:
                j_values = pd.to_numeric(
                    meta["j"], errors="coerce"
                ).to_numpy(dtype=float)

        cols = {
            "n_edges": np.full(T, np.nan),
            "density": np.full(T, np.nan),
            "n_components": np.full(T, np.nan),
            "giant_frac": np.full(T, np.nan),
            "nonisolated_frac": np.full(T, np.nan),
            "degree_mean": np.full(T, np.nan),
            "degree_std": np.full(T, np.nan),
            "degree_q50": np.full(T, np.nan),
            "degree_q90": np.full(T, np.nan),
            "degree_max": np.full(T, np.nan),
            "sector_homophily": np.full(T, np.nan),
            "orc_mean": np.full(T, np.nan),
            "orc_std": np.full(T, np.nan),
            "orc_q10": np.full(T, np.nan),
            "orc_q50": np.full(T, np.nan),
            "orc_q90": np.full(T, np.nan),
            "orc_nan_frac": np.full(T, np.nan),
            "cut_frac": np.full(T, np.nan),
            "corr_threshold": thresholds,
            "j": j_values,
            "edge_jaccard_lag1": np.full(T, np.nan),
            "edge_jaccard_lag_w": np.full(T, np.nan),
        }
        labels = np.empty((T, N), dtype=np.int32)
        prev_vec = None

        for t in range(T):
            A = np.asarray(adj_mm[t]) > 0
            A = np.triu(A, 1)
            A = A | A.T
            cur_vec = A[iu]
            edge_count = int(np.count_nonzero(cur_vec))

            n_comp, comp_labels = connected_components(
                csr_matrix(A), directed=False, return_labels=True
            )
            labels[t] = comp_labels.astype(np.int32, copy=False)
            deg = A.sum(axis=1)

            cols["n_edges"][t] = edge_count
            cols["density"][t] = edge_count / max_edges if max_edges > 0 else np.nan
            cols["n_components"][t] = n_comp
            comp_sizes = np.bincount(comp_labels)
            cols["giant_frac"][t] = float(comp_sizes.max() / N) if N > 0 else np.nan
            cols["nonisolated_frac"][t] = float(np.mean(deg > 0))
            cols["degree_mean"][t] = float(np.mean(deg))
            cols["degree_std"][t] = float(np.std(deg))
            cols["degree_q50"][t] = float(np.percentile(deg, 50))
            cols["degree_q90"][t] = float(np.percentile(deg, 90))
            cols["degree_max"][t] = float(np.max(deg))

            if edge_count > 0 and sector_usable.any():
                usable_edges = sector_usable & cur_vec
                if usable_edges.any():
                    same = (sec_u == sec_v) & usable_edges
                    cols["sector_homophily"][t] = float(
                        np.count_nonzero(same) / np.count_nonzero(usable_edges)
                    )

            if edge_count > 0:
                orc_t = np.asarray(orc_mm[t])
                vals = orc_t[iu][cur_vec]
                finite = vals[np.isfinite(vals)]
                cols["orc_nan_frac"][t] = float(1.0 - finite.size / vals.size)
                if finite.size > 0:
                    cols["orc_mean"][t] = float(np.mean(finite))
                    cols["orc_std"][t] = float(np.std(finite))
                    q10, q50, q90 = np.percentile(finite, [10, 50, 90])
                    cols["orc_q10"][t] = float(q10)
                    cols["orc_q50"][t] = float(q50)
                    cols["orc_q90"][t] = float(q90)

            tda_t = np.asarray(tda_mm[t]) > 0
            tda_vec = np.triu(tda_t, 1)[iu]
            orig_edges = int(np.count_nonzero(tda_vec))
            if orig_edges > 0:
                cols["cut_frac"][t] = float((orig_edges - edge_count) / orig_edges)

            if prev_vec is not None:
                cols["edge_jaccard_lag1"][t] = _jaccard(cur_vec, prev_vec)
            prev_vec = cur_vec

            if t >= w:
                past = np.asarray(adj_mm[t - w]) > 0
                past = np.triu(past, 1)
                past = past | past.T
                cols["edge_jaccard_lag_w"][t] = _jaccard(cur_vec, past[iu])

        labels_by_w[w] = labels
        adj_values[w] = adj_mm
        for name, arr in cols.items():
            feat_cols[f"w{w}_{name}"] = arr

    feat = pd.DataFrame({
        "base": base,
        "year": int(base.split("_")[-1]),
        "date": list(dates),
        "t_index": np.arange(T),
    })
    for name in sorted(feat_cols):
        feat[name] = feat_cols[name]

    # Targets: compare target_w graph at t with the same graph at t+h.
    target_rows = []
    for target_w in windows:
        horizons_to_use = [target_w] if horizons is None else [
            h for h in horizons if h >= target_w
        ]
        adj_t = adj_values[target_w]
        lab_t = labels_by_w[target_w]
        for h in horizons_to_use:
            if h <= 0 or h >= T:
                continue
            for t in range(0, T - h):
                A_now = np.asarray(adj_t[t]) > 0
                A_now = np.triu(A_now, 1)
                A_now = A_now | A_now.T
                A_future = np.asarray(adj_t[t + h]) > 0
                A_future = np.triu(A_future, 1)
                A_future = A_future | A_future.T
                cur = A_now[iu]
                fut = A_future[iu]
                src_edges = int(np.count_nonzero(cur))
                tgt_edges = int(np.count_nonzero(fut))
                comp_now = int(lab_t[t].max()) + 1
                comp_future = int(lab_t[t + h].max()) + 1

                # An empty source or target graph at a data boundary is not a
                # real market state. Mark all targets missing for that row.
                if src_edges == 0 or tgt_edges == 0:
                    y_jaccard = np.nan
                    y_new_frac = np.nan
                    y_lost_frac = np.nan
                    y_ari = np.nan
                    y_component_delta = np.nan
                else:
                    inter = np.count_nonzero(cur & fut)
                    union = np.count_nonzero(cur | fut)
                    new_edges = np.count_nonzero(~cur & fut)
                    lost_edges = np.count_nonzero(cur & ~fut)
                    y_jaccard = inter / union if union > 0 else np.nan
                    y_new_frac = new_edges / tgt_edges
                    y_lost_frac = lost_edges / src_edges
                    y_ari = adjusted_rand_index(lab_t[t], lab_t[t + h])
                    y_component_delta = comp_future - comp_now

                target_rows.append({
                    "base": base,
                    "year": int(base.split("_")[-1]),
                    "date": dates[t],
                    "target_date": dates[t + h],
                    "t_index": t,
                    "target_index": t + h,
                    "target_w": target_w,
                    "h": h,
                    "source_edges": src_edges,
                    "target_edges": tgt_edges,
                    "y_jaccard": y_jaccard,
                    "y_new_frac": y_new_frac,
                    "y_lost_frac": y_lost_frac,
                    "y_ari": y_ari,
                    "source_components": comp_now,
                    "target_components": comp_future,
                    "y_component_delta": y_component_delta,
                })

    target_columns = [
        "base", "year", "date", "target_date", "t_index", "target_index",
        "target_w", "h", "source_edges", "target_edges", "y_jaccard",
        "y_new_frac", "y_lost_frac", "y_ari", "source_components",
        "target_components", "y_component_delta",
    ]
    targets = pd.DataFrame(target_rows, columns=target_columns)
    return feat, targets


def main():
    parser = argparse.ArgumentParser(
        description="Build graph-level features and future targets"
    )
    parser.add_argument("--surg-dir", default="Data/R05-0_post_ORC_surgery")
    parser.add_argument("--orc-dir", default="Data/R04-0_ORC_raw")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--data-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--raw-dir", default="Data/R01-0_raw_data")
    parser.add_argument("--output-dir", default=os.path.join(ARCHIVE_DIR, "R06-0_features"))
    parser.add_argument("--years", default=None, help="Comma list, e.g. 2008,2017,2020,2025")
    parser.add_argument("--windows", default=None, help="Comma list, default 35,70,120,180")
    parser.add_argument("--qs", default=None, help="Comma list of q values, default 0.01")
    parser.add_argument("--horizons", default=None,
                        help="Comma list of horizons h >= target_w; default h=target_w")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    windows = parse_int_list(args.windows) if args.windows else list(DEFAULT_WINDOWS)
    q_values = parse_float_list(args.qs) if args.qs else [DEFAULT_Q]
    horizons = parse_int_list(args.horizons) if args.horizons else None
    years = parse_int_list(args.years) if args.years else None

    dirs = {
        "surg": args.surg_dir,
        "orc": args.orc_dir,
        "tda": args.tda_dir,
    }
    market = load_market_features(args.raw_dir)

    entries = parse_w_q_files(args.surg_dir, prefix="vr_adj_cube", suffix=".npy")
    if not entries:
        raise SystemExit(f"No post-ORC adjacency cubes found in {args.surg_dir}/")

    for q in q_values:
        qtag = format_q(q)
        feat_out = os.path.join(args.output_dir, f"features_q{qtag}.csv")
        targ_out = os.path.join(args.output_dir, f"targets_q{qtag}.csv")
        if not args.overwrite and os.path.exists(feat_out) and os.path.exists(targ_out):
            print(f"q={qtag}: outputs exist, skipping. Use --overwrite to rebuild.")
            continue

        q_entries = [e for e in entries if has_q([q], e["q"])]
        bases = filter_years({e["base"] for e in q_entries}, years)
        if not bases:
            print(f"q={qtag}: no matching cubes for selected years/windows.")
            continue

        all_feat = []
        all_targets = []
        t0 = time.time()
        for base in bases:
            avail = {e["w"] for e in q_entries if e["base"] == base}
            missing = [w for w in windows if w not in avail]
            if missing:
                print(f"q={qtag} {base}: missing windows {missing}, skipping base.")
                continue

            dates_path = os.path.join(args.data_dir, f"metadata_dates_{base}.csv")
            if not os.path.exists(dates_path):
                raise FileNotFoundError(f"Missing dates metadata: {dates_path}")
            dates_df = pd.read_csv(dates_path)
            if "dlycaldt" not in dates_df.columns:
                raise ValueError(f"{dates_path} has no dlycaldt column.")
            dates = dates_df["dlycaldt"].astype(str).tolist()

            first_cube = np.load(
                os.path.join(
                    args.surg_dir,
                    f"vr_adj_cube_{base}_w{windows[0]}_q{qtag}.npy",
                ),
                mmap_mode="r",
            )
            n_stocks = first_cube.shape[1]
            if len(dates) != first_cube.shape[0]:
                raise ValueError(
                    f"{base}: metadata dates ({len(dates)}) and cube days "
                    f"({first_cube.shape[0]}) differ."
                )
            sectors = load_sector_codes(args.data_dir, base, n_stocks)

            print(
                f"q={qtag} {base}: building features for windows {windows}, "
                f"T={len(dates)}, N={n_stocks}"
            )
            feat, targets = build_for_base(
                base, q, windows, dirs, sectors, dates, horizons=horizons
            )
            all_feat.append(feat)
            all_targets.append(targets)

        if not all_feat:
            print(f"q={qtag}: no complete bases processed.")
            continue

        features = pd.concat(all_feat, ignore_index=True)
        targets = pd.concat(all_targets, ignore_index=True)

        features["_date_dt"] = pd.to_datetime(features["date"], errors="coerce").dt.normalize()
        features = features.merge(market, on="_date_dt", how="left")
        features = features.drop(columns=["_date_dt"])
        for col in MARKET_COLUMNS:
            if col not in features.columns:
                features[col] = np.nan
        features = features.sort_values(["year", "t_index"]).reset_index(drop=True)
        if not targets.empty:
            targets = targets.sort_values(
                ["year", "target_w", "h", "t_index"]
            ).reset_index(drop=True)

        features.insert(0, "q", q)
        targets.insert(0, "q", q)
        features.to_csv(feat_out, index=False)
        targets.to_csv(targ_out, index=False)

        print(
            f"Saved {feat_out}: {features.shape[0]} rows x {features.shape[1]} cols"
        )
        if not targets.empty:
            print(
                f"Saved {targ_out}: {targets.shape[0]} rows; "
                f"target_w={sorted(targets['target_w'].unique().tolist())}, "
                f"horizons={sorted(targets['h'].unique().tolist())}"
            )
        else:
            print(f"Saved {targ_out}: empty target table")
        print(f"q={qtag} done in {time.time() - t0:.1f}s")

        manifest = {
            "q": q,
            "windows": windows,
            "years_processed": sorted(features["year"].unique().tolist()),
            "horizons": horizons if horizons is not None else "h=target_w",
            "feature_columns": [c for c in features.columns if c.startswith(("w", "mkt_"))],
            "target_columns": DEFAULT_TARGET_VARS,
            "leakage_guard": "features use data up to day t; targets compare target graph at t and t+h",
        }
        with open(os.path.join(args.output_dir, f"manifest_q{qtag}.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    print("\nFeature construction complete.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
