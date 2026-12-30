#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
Build edge-level cross-scale features and binary labels.

Same-day cross-scale comparison:
  q = 0.01
  source window w_s = 120
  target window w_t = 180
  horizon h = 0 (target graph is on the same day t)

Task:
  persistence:
    candidates are edges of the post-ORC w_s graph at day t;
    label = 1 if the pair is also an edge in the post-ORC w_t graph at day t.

Leakage guard:
  IQD is centered around day t, so both source and target graphs use data
  before and after t. Therefore all target-window features at day t are
  excluded from the predictor columns. Features only come from the source
  window, other non-target windows, graph summaries (excluding the target
  window), and market controls.

Outputs (in output_dir, default E1-a_features):
  edge_features_persistence_q{q}_ws{source_w}_wt{target_w}_h0.csv
  manifest_persistence_q{q}_ws{source_w}_wt{target_w}_h0.json
"""

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from pipeline_common import (
    DEFAULT_WINDOWS,
    filter_years,
    format_q,
    has_q,
    load_daily_active_stocks,
    parse_float_list,
    parse_int_list,
    parse_w_q_files,
    thresholds_filename,
)

DEFAULT_Q = 0.01
DEFAULT_SOURCE_W = 120
DEFAULT_TARGET_W = 180
DEFAULT_HORIZON = 0
TASKS = ("persistence",)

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


def edge_feature_filename(task, q, source_w, target_w, horizon):
    return (
        f"edge_features_{task}_q{format_q(q)}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.csv"
    )


def edge_manifest_filename(task, q, source_w, target_w, horizon):
    return (
        f"manifest_{task}_q{format_q(q)}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.json"
    )


def _sic_to_sector(value):
    """Map a SIC code to a broad 10-sector division; return -1 if unknown."""
    try:
        code = int(float(value))
    except (TypeError, ValueError):
        return -1
    if 100 <= code <= 999:
        return 0
    if 1000 <= code <= 1499:
        return 1
    if 1500 <= code <= 1799:
        return 2
    if 2000 <= code <= 3999:
        return 3
    if 4000 <= code <= 4999:
        return 4
    if 5000 <= code <= 5199:
        return 5
    if 5200 <= code <= 5999:
        return 6
    if 6000 <= code <= 6799:
        return 7
    if 7000 <= code <= 8999:
        return 8
    if 9000 <= code <= 9999:
        return 9
    return -1


def load_sector_codes(data_dir, base, n_stocks):
    path = os.path.join(data_dir, f"metadata_stocks_{base}.csv")
    if not os.path.exists(path):
        return np.full(n_stocks, -1, dtype=np.int16)
    df = pd.read_csv(path)
    if "matrix_index" in df.columns:
        df = df.set_index("matrix_index").reindex(range(n_stocks))
    if len(df) != n_stocks or "siccd" not in df.columns:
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
        return pd.DataFrame(columns=["_date_dt"] + [f"f_{c}" for c in MARKET_COLUMNS])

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


def _sym_adj(raw):
    A = np.asarray(raw) > 0
    A = np.triu(A, 1)
    return A | A.T


def _active_stocks(iqd_matrix, valid_returns=None):
    """Stocks with at least one finite pair on the day, and a return that day."""
    M = np.asarray(iqd_matrix)
    off = np.isfinite(M)
    np.fill_diagonal(off, False)
    active = off.any(axis=1)
    if valid_returns is not None:
        active = active & np.asarray(valid_returns, dtype=bool)
    return active


def _graph_summary(A, max_edges=None, active_mask=None):
    N = A.shape[0]
    # Node-level values for pair features use the full graph.
    deg = A.sum(axis=1)
    n_comp_full, comp_labels_full = connected_components(
        csr_matrix(A), directed=False, return_labels=True
    )
    if N > 0:
        comp_sizes_full = np.bincount(comp_labels_full)
        comp_size = comp_sizes_full[comp_labels_full].astype(float)
    else:
        comp_size = np.full(0, np.nan)

    # Graph summary measures use active stocks only.
    if active_mask is None:
        active = np.ones(N, dtype=bool)
    else:
        active = np.asarray(active_mask, dtype=bool)
    idx = np.flatnonzero(active)
    n_active = int(idx.size)
    if n_active > 0:
        A_act = A[np.ix_(idx, idx)]
        n_edges = int(np.count_nonzero(np.triu(A_act, 1)))
        deg_act = A_act.sum(axis=1)
        n_comp, comp_labels = connected_components(
            csr_matrix(A_act), directed=False, return_labels=True
        )
        comp_sizes = np.bincount(comp_labels)
        giant_frac = float(comp_sizes.max() / n_active)
        nonisolated_frac = float(np.mean(deg_act > 0))
        max_edges_active = n_active * (n_active - 1) / 2.0
        density = (
            float(n_edges / max_edges_active)
            if max_edges_active > 0 else np.nan
        )
    else:
        n_edges = 0
        n_comp = 0
        giant_frac = np.nan
        nonisolated_frac = np.nan
        density = np.nan
    return {
        "n_edges": n_edges,
        "density": density,
        "n_components": float(n_comp),
        "giant_frac": giant_frac,
        "nonisolated_frac": nonisolated_frac,
        "n_active_stocks": n_active,
        "degree": deg,
        "component_size": comp_size,
    }


def _percentile_against(values, reference):
    """Percentile rank of values against finite reference values, in [0, 1]."""
    ref = np.asarray(reference, dtype=float)
    ref = ref[np.isfinite(ref)]
    out = np.full(np.shape(values), np.nan, dtype=float)
    if ref.size == 0:
        return out
    ref_sorted = np.sort(ref)
    vals = np.asarray(values, dtype=float)
    mask = np.isfinite(vals)
    if mask.any():
        out[mask] = np.searchsorted(ref_sorted, vals[mask], side="right") / ref_sorted.size
    return out


def _read_thresholds(tda_dir, base, w, q, T):
    path = os.path.join(tda_dir, thresholds_filename(base, w, q))
    vals = np.full(T, np.nan)
    if os.path.exists(path):
        meta = pd.read_csv(path)
        if "matrix_index" in meta.columns:
            meta = meta.set_index("matrix_index").reindex(range(T))
        if "corr_threshold" in meta.columns:
            vals = pd.to_numeric(meta["corr_threshold"], errors="coerce").to_numpy(float)
    return vals


def build_for_base(base, q, source_w, target_w, h, windows, dirs,
                   sector_codes, dates, market_aligned, task,
                   active_returns=None):
    """Build edge-level rows for one base year, task and source->target pair."""
    T = len(dates)
    qtag = format_q(q)
    surg_dir, orc_dir, tda_dir, iqd_dir = (
        dirs["surg"], dirs["orc"], dirs["tda"], dirs["iqd"]
    )

    adj_cubes = {}
    for w in windows:
        ap = os.path.join(surg_dir, f"vr_adj_cube_{base}_w{w}_q{qtag}.npy")
        if not os.path.exists(ap):
            raise FileNotFoundError(f"Missing post-ORC cube: {ap}")
        cube = np.load(ap, mmap_mode="r")
        if cube.shape[0] != T:
            raise ValueError(
                f"{base} w={w} q={qtag}: cube has {cube.shape[0]} days; "
                f"dates metadata has {T}."
            )
        adj_cubes[w] = cube

    N = adj_cubes[source_w].shape[1]
    for w in windows:
        if adj_cubes[w].shape[1] != N:
            raise ValueError(f"{base} q={qtag}: stock count differs across windows.")

    iqd_path = os.path.join(iqd_dir, f"iqd_cube_{base}_w{source_w}.npy")
    orc_path = os.path.join(
        orc_dir, f"ricci_cube_{base}_w{source_w}_q{qtag}.npy"
    )
    if not os.path.exists(iqd_path):
        raise FileNotFoundError(f"Missing IQD cube: {iqd_path}")
    if not os.path.exists(orc_path):
        raise FileNotFoundError(f"Missing ORC cube: {orc_path}")
    iqd_src = np.load(iqd_path, mmap_mode="r")
    orc_src = np.load(orc_path, mmap_mode="r")
    if iqd_src.shape != adj_cubes[source_w].shape:
        raise ValueError(
            f"{base}: IQD shape {iqd_src.shape} != adjacency shape "
            f"{adj_cubes[source_w].shape}"
        )
    if orc_src.shape != adj_cubes[source_w].shape:
        raise ValueError(
            f"{base}: ORC shape {orc_src.shape} != adjacency shape "
            f"{adj_cubes[source_w].shape}"
        )
    iqd_tgt_path = os.path.join(iqd_dir, f"iqd_cube_{base}_w{target_w}.npy")
    if not os.path.exists(iqd_tgt_path):
        raise FileNotFoundError(f"Missing target IQD cube: {iqd_tgt_path}")
    iqd_tgt = np.load(iqd_tgt_path, mmap_mode="r")
    if iqd_tgt.shape != adj_cubes[source_w].shape:
        raise ValueError(
            f"{base}: target IQD shape {iqd_tgt.shape} != adjacency shape "
            f"{adj_cubes[source_w].shape}"
        )

    iqd_cubes = {source_w: iqd_src, target_w: iqd_tgt}
    for w in windows:
        if w in iqd_cubes:
            continue
        ip = os.path.join(iqd_dir, f"iqd_cube_{base}_w{w}.npy")
        iqd_cubes[w] = np.load(ip, mmap_mode="r") if os.path.exists(ip) else None

    thresholds_src = _read_thresholds(tda_dir, base, source_w, q, T)
    iu = np.triu_indices(N, 1)
    max_edges = N * (N - 1) / 2.0
    sec = np.asarray(sector_codes)
    cross_windows = [w for w in windows if w not in (source_w, target_w)]

    days = []
    skipped_source_empty = 0
    skipped_target_empty = 0
    skipped_candidate_empty = 0
    dropped_target_missing = 0

    for t in range(T):
        A_src = _sym_adj(adj_cubes[source_w][t])
        A_tgt_now = _sym_adj(adj_cubes[target_w][t])
        A_tgt_eval = A_tgt_now

        A_windows = {source_w: A_src, target_w: A_tgt_now}
        for w in windows:
            if w not in A_windows:
                A_windows[w] = _sym_adj(adj_cubes[w][t])

        if task != "persistence":
            raise ValueError("Same-day cross-scale pilot supports only persistence task.")
        src_edges_vec = np.triu(A_src, 1)[iu]
        cand = np.flatnonzero(src_edges_vec)
        if cand.size == 0:
            skipped_source_empty += 1
            continue
        # Drop pairs with no valid target-window IQD (data missing, not a 0 label).
        tgt_iqd_vals = np.asarray(iqd_tgt[t])[iu[0][cand], iu[1][cand]]
        valid_target = np.isfinite(tgt_iqd_vals)
        if not np.all(valid_target):
            dropped_target_missing += int((~valid_target).sum())
            cand = cand[valid_target]
            if cand.size == 0:
                skipped_candidate_empty += 1
                continue

        if np.count_nonzero(np.triu(A_tgt_eval, 1)) == 0:
            skipped_target_empty += 1
            continue

        i_idx = iu[0][cand]
        j_idx = iu[1][cand]

        # Graph summaries and node features at day t, over active stocks only.
        returns_t = active_returns[t] if active_returns is not None else None
        active_masks = {}
        for w in windows:
            cube_w = iqd_cubes.get(w)
            active_masks[w] = (
                _active_stocks(cube_w[t], returns_t)
                if cube_w is not None else None
            )
        summaries = {}
        for w in windows:
            if w == source_w:
                summaries[w] = _graph_summary(
                    A_src, max_edges, active_mask=active_masks[w]
                )
            elif w == target_w:
                summaries[w] = _graph_summary(
                    A_tgt_now, max_edges, active_mask=active_masks[w]
                )
            else:
                summaries[w] = _graph_summary(
                    A_windows[w], max_edges, active_mask=active_masks[w]
                )
        src_sum = summaries[source_w]
        deg_s = src_sum["degree"]
        csize_s = src_sum["component_size"]

        # Pair-level source features.
        iqd_t = np.asarray(iqd_src[t])
        orc_t = np.asarray(orc_src[t])
        iqd_vals = iqd_t[i_idx, j_idx].astype(float)
        orc_vals = orc_t[i_idx, j_idx].astype(float)
        thr = thresholds_src[t]
        excess = iqd_vals - thr if np.isfinite(thr) else np.full(iqd_vals.shape, np.nan)

        # Day-relative features: rank/scale compared with the same day's market graph.
        iqd_pct = _percentile_against(iqd_vals, iqd_t[iu])
        orc_pct = _percentile_against(orc_vals, orc_t[iu])
        deg_s_max = np.maximum(deg_s[i_idx], deg_s[j_idx])
        deg_s_pct = _percentile_against(deg_s_max, deg_s)
        comp_s_max = np.maximum(csize_s[i_idx], csize_s[j_idx])
        comp_s_frac = comp_s_max / N if N > 0 else np.full(comp_s_max.shape, np.nan)

        same_sec = np.where(
            (sec[i_idx] >= 0) & (sec[j_idx] >= 0) & (sec[i_idx] == sec[j_idx]),
            1.0,
            0.0,
        )
        unknown_sec = (sec[i_idx] < 0) | (sec[j_idx] < 0)
        same_sec = same_sec.astype(float)
        same_sec[unknown_sec] = np.nan

        # Same-day target label: edge membership in post-ORC target window at t.
        # Target-window features are excluded to prevent direct leakage.
        tgt_label = A_tgt_eval[i_idx, j_idx].astype(np.int8)

        n_cand = cand.size
        cols = {
            "label": tgt_label,
            "f_src_iqd": iqd_vals,
            "f_src_iqd_excess": excess,
            "f_src_orc": orc_vals,
            "f_src_orc_nan": (~np.isfinite(orc_vals)).astype(float),
            "f_src_deg_min": np.minimum(deg_s[i_idx], deg_s[j_idx]),
            "f_src_deg_max": deg_s_max,
            "f_src_deg_mean": 0.5 * (deg_s[i_idx] + deg_s[j_idx]),
            "f_src_comp_size_min": np.minimum(csize_s[i_idx], csize_s[j_idx]),
            "f_src_comp_size_max": comp_s_max,
            "f_src_sector_match": same_sec,
            "f_src_rel_iqd_pct": iqd_pct,
            "f_src_rel_orc_pct": orc_pct,
            "f_src_rel_deg_max_pct": deg_s_pct,
            "f_src_rel_comp_max_frac": comp_s_frac,
        }

        # Edge membership in other windows at day t (cross-scale state).
        for w in cross_windows:
            A_cross = A_windows[w]
            cols[f"f_cross_edge_w{w}"] = A_cross[i_idx, j_idx].astype(float)

        # Graph-level summaries for every window except the target window.
        for w in windows:
            if w == target_w:
                continue
            summary = summaries[w]
            for key in ("density", "n_components", "giant_frac", "nonisolated_frac"):
                cols[f"f_graph_w{w}_{key}"] = np.full(
                    n_cand, summary[key], dtype=float
                )

        # Market controls aligned to day t.
        for col in MARKET_COLUMNS:
            cols[f"f_mkt_{col.replace('mkt_', '')}"] = np.full(
                n_cand, market_aligned[col][t], dtype=float
            )

        day = pd.DataFrame(cols)
        day.insert(0, "h", h)
        day.insert(0, "target_w", target_w)
        day.insert(0, "source_w", source_w)
        day.insert(0, "pair_j", j_idx.astype(np.int32))
        day.insert(0, "pair_i", i_idx.astype(np.int32))
        day.insert(0, "target_index", t)
        day.insert(0, "t_index", t)
        day.insert(0, "target_date", dates[t])
        day.insert(0, "date", dates[t])
        day.insert(0, "task", task)
        day.insert(0, "q", q)
        day.insert(0, "year", int(base.split("_")[-1]))
        day.insert(0, "base", base)
        days.append(day)

    if not days:
        print(
            f"{base} [{task}]: no valid edge rows "
            f"(source-empty={skipped_source_empty}, "
            f"candidate-empty={skipped_candidate_empty}, "
            f"target-empty={skipped_target_empty})"
        )
        empty = pd.DataFrame()
        return empty, {
            "skipped_source_empty": int(skipped_source_empty),
            "skipped_candidate_empty": int(skipped_candidate_empty),
            "skipped_target_empty": int(skipped_target_empty),
            "dropped_target_missing_pairs": int(dropped_target_missing),
        }

    out = pd.concat(days, ignore_index=True)
    stats = {
        "skipped_source_empty": int(skipped_source_empty),
        "skipped_candidate_empty": int(skipped_candidate_empty),
        "skipped_target_empty": int(skipped_target_empty),
        "dropped_target_missing_pairs": int(dropped_target_missing),
        "n_rows": int(len(out)),
        "n_positive": int(out["label"].sum()),
    }
    print(
        f"{base} [{task}]: {len(out)} edge rows, positive rate "
        f"{out['label'].mean():.3f}; skipped target-empty days="
        f"{skipped_target_empty}"
    )
    return out, stats


def main():
    parser = argparse.ArgumentParser(
        description="Build edge-level cross-scale features and binary labels"
    )
    parser.add_argument("--surg-dir", default="Data/R05-0_post_ORC_surgery")
    parser.add_argument("--orc-dir", default="Data/R04-0_ORC_raw")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--iqd-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--data-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--raw-dir", default="Data/R01-0_raw_data")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E1-a_features")
    parser.add_argument("--years", default=None,
                        help="Comma list, e.g. 2008,2017,2020,2025")
    parser.add_argument("--windows", default=None,
                        help="Comma list, default 35,70,120,180")
    parser.add_argument("--qs", default=None,
                        help="Comma list of q values, default 0.01")
    parser.add_argument("--source-w", type=int, default=DEFAULT_SOURCE_W)
    parser.add_argument("--target-w", type=int, default=DEFAULT_TARGET_W)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--task", choices=["persistence"], default="persistence")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.horizon != 0:
        raise SystemExit("Same-day cross-scale pilot requires --horizon 0.")
    if args.source_w == args.target_w:
        raise SystemExit("source_w and target_w must differ for cross-scale pilot.")

    os.makedirs(args.output_dir, exist_ok=True)
    windows = parse_int_list(args.windows) if args.windows else list(DEFAULT_WINDOWS)
    windows = sorted(set(windows + [args.source_w, args.target_w]))
    q_values = parse_float_list(args.qs) if args.qs else [DEFAULT_Q]
    years = parse_int_list(args.years) if args.years else None
    tasks = [args.task]

    dirs = {
        "surg": args.surg_dir,
        "orc": args.orc_dir,
        "tda": args.tda_dir,
        "iqd": args.iqd_dir,
    }
    market = load_market_features(args.raw_dir)

    entries = parse_w_q_files(args.surg_dir, prefix="vr_adj_cube", suffix=".npy")
    if not entries:
        raise SystemExit(f"No post-ORC adjacency cubes found in {args.surg_dir}/")

    for q in q_values:
        qtag = format_q(q)
        q_entries = [e for e in entries if has_q([q], e["q"])]
        bases = filter_years({e["base"] for e in q_entries}, years)
        if not bases:
            print(f"q={qtag}: no matching cubes for selected years/windows.")
            continue

        for task in tasks:
            feat_out = os.path.join(
                args.output_dir,
                edge_feature_filename(task, q, args.source_w, args.target_w, args.horizon),
            )
            manifest_out = os.path.join(
                args.output_dir,
                edge_manifest_filename(task, q, args.source_w, args.target_w, args.horizon),
            )
            if not args.overwrite and os.path.exists(feat_out):
                print(f"Output exists: {feat_out}. Use --overwrite to rebuild.")
                continue

            all_parts = []
            per_base = {}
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
                    raise ValueError(f"{dates_path} has no dlycaldt column")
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
                        f"{base}: dates ({len(dates)}) and cube days "
                        f"({first_cube.shape[0]}) differ."
                    )
                sectors = load_sector_codes(args.data_dir, base, n_stocks)

                dates_norm = pd.to_datetime(
                    pd.Series(dates), errors="coerce"
                ).dt.normalize()
                if market.empty:
                    market_aligned = {
                        col: np.full(len(dates), np.nan) for col in MARKET_COLUMNS
                    }
                else:
                    aligned = market.set_index("_date_dt").reindex(dates_norm)
                    market_aligned = {
                        col: pd.to_numeric(aligned[col], errors="coerce").to_numpy(float)
                        for col in MARKET_COLUMNS
                    }

                print(
                    f"q={qtag} {base} [{task}]: building same-day edge rows "
                    f"(w{args.source_w} -> w{args.target_w} at t), "
                    f"T={len(dates)}, N={n_stocks}"
                )
                active_returns = load_daily_active_stocks(
                    args.raw_dir, args.data_dir, base, n_stocks, dates
                )
                part, stats = build_for_base(
                    base, q, args.source_w, args.target_w, args.horizon,
                    windows, dirs, sectors, dates, market_aligned, task=task,
                    active_returns=active_returns,
                )
                if not part.empty:
                    all_parts.append(part)
                per_base[base] = stats

            if not all_parts:
                print(f"q={qtag} [{task}]: no valid edge rows produced.")
                continue

            features = pd.concat(all_parts, ignore_index=True)
            feature_cols = sorted(c for c in features.columns if c.startswith("f_"))
            features = features.sort_values(
                ["year", "t_index", "pair_i", "pair_j"]
            ).reset_index(drop=True)
            features.insert(0, "row_index", np.arange(len(features), dtype=np.int64))

            meta_cols = [
                "row_index", "base", "year", "q", "task", "date", "target_date",
                "t_index", "target_index", "source_w", "target_w", "h",
                "pair_i", "pair_j", "label",
            ]
            features = features[meta_cols + feature_cols]
            features.to_csv(feat_out, index=False, float_format="%.6g")

            print(f"Saved {feat_out}: {features.shape[0]} rows x {features.shape[1]} cols")
            print(
                f"Positive rate: {features['label'].mean():.4f} "
                f"({int(features['label'].sum())}/{len(features)})"
            )
            print("Rows by year:", features.groupby("year").size().to_dict())
            print(f"q={qtag} [{task}] done in {time.time() - t0:.1f}s")

            manifest = {
                "q": q,
                "task": task,
                "source_w": args.source_w,
                "target_w": args.target_w,
                "horizon": args.horizon,
                "windows": windows,
                "same_day": True,
                "candidate_definition": (
                    "edges in the post-ORC source_w graph at day t"
                ),
                "label_definition": (
                    "1 if candidate pair is an edge in the post-ORC target_w "
                    "graph at the same day t; otherwise 0"
                ),
                "excluded_leaky_features": (
                    "all f_tgt_* features, f_graph_w{target_w}_* summaries, "
                    "and target-window cross-edge indicators"
                ),
                "years_processed": sorted(int(x) for x in features["year"].unique()),
                "feature_columns": feature_cols,
                "feature_groups": {
                    "source_pair": [c for c in feature_cols if c.startswith("f_src_")],
                    "target_own": [c for c in feature_cols if c.startswith("f_tgt_")],
                    "cross_pair": [c for c in feature_cols if c.startswith("f_cross_")],
                    "graph_summary": [c for c in feature_cols if c.startswith("f_graph_")],
                    "market": [c for c in feature_cols if c.startswith("f_mkt_")],
                },
                "n_rows": int(len(features)),
                "n_positive": int(features["label"].sum()),
                "positive_rate": float(features["label"].mean()),
                "rows_by_year": {
                    str(int(k)): int(v)
                    for k, v in features.groupby("year").size().items()
                },
                "positive_rate_by_year": {
                    str(int(k)): float(v)
                    for k, v in features.groupby("year")["label"].mean().items()
                },
                "per_base_stats": per_base,
                "dropped_missing_target_iqd_pairs": int(sum(
                    v.get("dropped_target_missing_pairs", 0)
                    for v in per_base.values()
                )),
                "leakage_guard": (
                    "same-day target label uses centered target graph at t; "
                    "target-window features are excluded; other windows and "
                    "source window are centered at t"
                ),
            }
            with open(manifest_out, "w") as f:
                json.dump(manifest, f, indent=2)

    print("\nEdge feature construction complete.")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
