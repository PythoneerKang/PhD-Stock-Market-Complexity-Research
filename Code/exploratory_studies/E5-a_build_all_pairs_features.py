#!/usr/bin/env python3
import os as _os
import sys as _sys
_CODE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_PROJECT_ROOT = _os.path.dirname(_CODE_ROOT)
_os.chdir(_PROJECT_ROOT)
if _CODE_ROOT not in _sys.path:
    _sys.path.insert(0, _CODE_ROOT)
"""
E5-a: build sampled all-pairs same-day features for the unconditional task.

Task:
  Candidates are all valid stock pairs at day t (pairs with finite source-window
  IQD). The label is 1 if the pair is an edge in the post-ORC target window at
  the same day t.

Sampling (class imbalance):
  Edge density is about 0.7-0.9% of all valid pairs. All target-edge positives
  are kept. For each day, a fixed number of negatives is sampled at random
  without replacement. Each row gets an inverse-probability weight:
    positive: 1
    negative: n_negative_day / n_negative_sampled_day
  Weighted metrics therefore refer to the full pair population.

Leakage guard:
  Same as E1-a: all target-window features and target-window summaries are
  excluded. Features use the source window, non-target windows and market
  controls at day t.

Outputs (default E5-a_features):
  edge_features_persistence_q{q}_ws{source}_wt{target}_h0.csv
  manifest_persistence_q{q}_ws{source}_wt{target}_h0.json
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
    has_q,
    load_daily_active_stocks,
    parse_int_list,
    parse_w_q_files,
)


def load_e1a_module():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "E1-a_build_features.py")
    spec = importlib.util.spec_from_file_location("e1a_all_pairs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser(
        description="E5-a build sampled all-pairs same-day features"
    )
    parser.add_argument("--surg-dir", default="Data/R05-0_post_ORC_surgery")
    parser.add_argument("--orc-dir", default="Data/R04-0_ORC_raw")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--iqd-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--data-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--raw-dir", default="Data/R01-0_raw_data")
    parser.add_argument("--output-dir", default="Data/exploratory_studies/E5-a_features")
    parser.add_argument("--years", default=None)
    parser.add_argument("--windows", default=None)
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument("--source-w", type=int, default=120)
    parser.add_argument("--target-w", type=int, default=180)
    parser.add_argument("--horizon", type=int, default=0)
    parser.add_argument(
        "--negatives-per-day", type=int, default=500,
        help="Random negatives kept per day; all positives are kept.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.horizon != 0:
        raise SystemExit("E5-a requires --horizon 0.")
    if args.source_w == args.target_w:
        raise SystemExit("source_w and target_w must differ.")
    if args.negatives_per_day <= 0:
        raise SystemExit("--negatives-per-day must be positive.")

    e1a = load_e1a_module()
    qtag = format_q(args.q)
    windows = (
        parse_int_list(args.windows) if args.windows
        else list(DEFAULT_WINDOWS)
    )
    windows = sorted(set(windows + [args.source_w, args.target_w]))
    years_filter = parse_int_list(args.years) if args.years else None

    os.makedirs(args.output_dir, exist_ok=True)
    feat_out = os.path.join(
        args.output_dir,
        e1a.edge_feature_filename(
            "persistence", args.q, args.source_w, args.target_w, 0
        ),
    )
    manifest_out = os.path.join(
        args.output_dir,
        e1a.edge_manifest_filename(
            "persistence", args.q, args.source_w, args.target_w, 0
        ),
    )
    if not args.overwrite and os.path.exists(feat_out):
        print(f"Output exists: {feat_out}. Use --overwrite to rebuild.")
        return

    entries = parse_w_q_files(args.surg_dir, prefix="vr_adj_cube", suffix=".npy")
    if not entries:
        raise SystemExit(f"No post-ORC adjacency cubes in {args.surg_dir}/")
    q_entries = [e for e in entries if has_q([args.q], e["q"])]
    bases = filter_years({e["base"] for e in q_entries}, years_filter)
    if not bases:
        raise SystemExit("No matching cubes for the selected q/years.")

    market = e1a.load_market_features(args.raw_dir)
    cross_windows = [w for w in windows if w not in (args.source_w, args.target_w)]
    feature_groups = {
        "source_pair": [],
        "target_own": [],
        "cross_pair": [],
        "graph_summary": [],
        "market": [],
    }
    meta_cols = [
        "row_index", "base", "year", "q", "task", "date", "target_date",
        "t_index", "target_index", "source_w", "target_w", "h",
        "pair_i", "pair_j", "label", "sample_weight",
        "n_valid_pairs_day", "n_positive_day", "n_negative_day",
        "n_negative_sampled_day",
    ]
    feature_cols = None

    rows_by_year = {}
    positive_by_year = {}
    weighted_positive_by_year = {}
    per_base_stats = {}
    n_rows_total = 0
    n_positive_total = 0
    weight_sum_total = 0.0
    weighted_positive_total = 0.0
    valid_pairs_total = 0
    raw_positive_total = 0
    wrote_header = False
    t0 = time.time()
    out_handle = open(feat_out, "w")

    try:
        for base in bases:
            avail = {e["w"] for e in q_entries if e["base"] == base}
            missing_w = [w for w in windows if w not in avail]
            if missing_w:
                print(f"{base}: missing windows {missing_w}, skipping base.")
                continue
            dates_path = os.path.join(args.data_dir, f"metadata_dates_{base}.csv")
            if not os.path.exists(dates_path):
                raise FileNotFoundError(f"Missing dates metadata: {dates_path}")
            dates = pd.read_csv(dates_path)["dlycaldt"].astype(str).tolist()
            year = int(base.split("_")[-1])

            adj_cubes = {}
            for w in windows:
                cube = np.load(
                    os.path.join(
                        args.surg_dir,
                        f"vr_adj_cube_{base}_w{w}_q{qtag}.npy",
                    ),
                    mmap_mode="r",
                )
                if cube.shape[0] != len(dates):
                    raise ValueError(
                        f"{base} w={w}: cube days {cube.shape[0]} != dates {len(dates)}"
                    )
                adj_cubes[w] = cube
            N = adj_cubes[args.source_w].shape[1]
            for w in windows:
                if adj_cubes[w].shape[1] != N:
                    raise ValueError(f"{base}: stock count differs across windows")
            iqd_src = np.load(
                os.path.join(args.iqd_dir, f"iqd_cube_{base}_w{args.source_w}.npy"),
                mmap_mode="r",
            )
            orc_src = np.load(
                os.path.join(
                    args.orc_dir,
                    f"ricci_cube_{base}_w{args.source_w}_q{qtag}.npy",
                ),
                mmap_mode="r",
            )
            if iqd_src.shape != adj_cubes[args.source_w].shape:
                raise ValueError(f"{base}: IQD shape mismatch")
            active_returns = load_daily_active_stocks(
                args.raw_dir, args.data_dir, base, N, dates
            )
            iqd_tgt = np.load(
                os.path.join(args.iqd_dir, f"iqd_cube_{base}_w{args.target_w}.npy"),
                mmap_mode="r",
            )
            iqd_cubes = {args.source_w: iqd_src, args.target_w: iqd_tgt}
            for w in windows:
                if w in iqd_cubes:
                    continue
                ip = os.path.join(args.iqd_dir, f"iqd_cube_{base}_w{w}.npy")
                iqd_cubes[w] = (
                    np.load(ip, mmap_mode="r") if os.path.exists(ip) else None
                )
            if iqd_tgt.shape != adj_cubes[args.source_w].shape:
                raise ValueError(f"{base}: target IQD shape mismatch")
            if orc_src.shape != adj_cubes[args.source_w].shape:
                raise ValueError(f"{base}: ORC shape mismatch")
            thresholds = e1a._read_thresholds(args.tda_dir, base, args.source_w, args.q, len(dates))
            sectors = e1a.load_sector_codes(args.data_dir, base, N)
            dates_norm = pd.to_datetime(pd.Series(dates), errors="coerce").dt.normalize()
            if market.empty:
                market_aligned = {
                    col: np.full(len(dates), np.nan) for col in e1a.MARKET_COLUMNS
                }
            else:
                aligned = market.set_index("_date_dt").reindex(dates_norm)
                market_aligned = {
                    col: pd.to_numeric(aligned[col], errors="coerce").to_numpy(float)
                    for col in e1a.MARKET_COLUMNS
                }

            iu = np.triu_indices(N, 1)
            max_edges = N * (N - 1) / 2.0
            sec = np.asarray(sectors)
            day_frames = []
            skipped_valid_empty = 0
            skipped_target_empty = 0
            dropped_target_missing = 0
            for t in range(len(dates)):
                iqd_t = np.asarray(iqd_src[t])
                orc_t = np.asarray(orc_src[t])
                iqd_all = iqd_t[iu]
                valid = np.isfinite(iqd_all)
                # Drop pairs with no valid target-window IQD, and count them.
                tgt_iqd_all = np.asarray(iqd_tgt[t])[iu]
                tgt_valid = np.isfinite(tgt_iqd_all)
                dropped_target_missing += int((valid & ~tgt_valid).sum())
                valid = valid & tgt_valid
                n_valid = int(valid.sum())
                if n_valid == 0:
                    skipped_valid_empty += 1
                    continue
                A_src = e1a._sym_adj(adj_cubes[args.source_w][t])
                A_tgt = e1a._sym_adj(adj_cubes[args.target_w][t])
                tgt_all = np.triu(A_tgt, 1)[iu]
                valid_idx = np.flatnonzero(valid)
                pos_all = tgt_all[valid_idx]
                pos_idx = valid_idx[pos_all]
                n_pos = int(pos_idx.size)
                if n_pos == 0:
                    skipped_target_empty += 1
                    continue
                n_neg = n_valid - n_pos
                neg_idx = valid_idx[~pos_all]
                k_neg = min(args.negatives_per_day, n_neg)
                if k_neg <= 0:
                    continue
                rng = np.random.default_rng(
                    args.random_state
                    + year * 100000
                    + t * 7
                    + args.source_w * 131
                    + args.target_w * 17
                )
                if k_neg < n_neg:
                    chosen_neg = rng.choice(neg_idx, size=k_neg, replace=False)
                else:
                    chosen_neg = neg_idx
                cand = np.sort(np.concatenate([pos_idx, chosen_neg]))
                labels = tgt_all[cand].astype(np.int8)
                neg_weight = float(n_neg / k_neg)
                weights = np.where(labels == 1, 1.0, neg_weight).astype(float)
                i_idx = iu[0][cand]
                j_idx = iu[1][cand]

                returns_t = active_returns[t]
                src_sum = e1a._graph_summary(
                    A_src, max_edges,
                    active_mask=e1a._active_stocks(iqd_t, returns_t),
                )
                deg_s = src_sum["degree"]
                csize_s = src_sum["component_size"]
                iqd_vals = iqd_t[i_idx, j_idx].astype(float)
                orc_vals = orc_t[i_idx, j_idx].astype(float)
                thr = thresholds[t]
                excess = iqd_vals - thr if np.isfinite(thr) else np.full(iqd_vals.shape, np.nan)
                iqd_pct = e1a._percentile_against(iqd_vals, iqd_all)
                orc_pct = e1a._percentile_against(orc_vals, orc_t[iu])
                deg_s_max = np.maximum(deg_s[i_idx], deg_s[j_idx])
                deg_s_pct = e1a._percentile_against(deg_s_max, deg_s)
                comp_s_max = np.maximum(csize_s[i_idx], csize_s[j_idx])
                comp_s_frac = comp_s_max / N if N > 0 else np.full(comp_s_max.shape, np.nan)
                same_sec = np.where(
                    (sec[i_idx] >= 0) & (sec[j_idx] >= 0) & (sec[i_idx] == sec[j_idx]),
                    1.0,
                    0.0,
                ).astype(float)
                unknown_sec = (sec[i_idx] < 0) | (sec[j_idx] < 0)
                same_sec[unknown_sec] = np.nan

                cols = {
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
                for w in cross_windows:
                    A_w = e1a._sym_adj(adj_cubes[w][t])
                    cols[f"f_cross_edge_w{w}"] = A_w[i_idx, j_idx].astype(float)
                for w in windows:
                    if w == args.target_w:
                        continue
                    if w == args.source_w:
                        summary = src_sum
                    else:
                        A_w = e1a._sym_adj(adj_cubes[w][t])
                        cube_w = iqd_cubes.get(w)
                        active_w = (
                            e1a._active_stocks(cube_w[t], returns_t)
                            if cube_w is not None else None
                        )
                        summary = e1a._graph_summary(
                            A_w, max_edges, active_mask=active_w
                        )
                    for key in ("density", "n_components", "giant_frac", "nonisolated_frac"):
                        cols[f"f_graph_w{w}_{key}"] = np.full(
                            len(cand), summary[key], dtype=float
                        )
                for col in e1a.MARKET_COLUMNS:
                    cols[f"f_mkt_{col.replace('mkt_', '')}"] = np.full(
                        len(cand), market_aligned[col][t], dtype=float
                    )

                day = pd.DataFrame(cols)
                day.insert(0, "label", labels)
                day.insert(0, "pair_j", j_idx.astype(np.int32))
                day.insert(0, "pair_i", i_idx.astype(np.int32))
                day.insert(0, "target_index", np.full(len(cand), t, dtype=np.int32))
                day.insert(0, "t_index", np.full(len(cand), t, dtype=np.int32))
                day.insert(0, "target_date", dates[t])
                day.insert(0, "date", dates[t])
                day.insert(0, "task", "persistence")
                day.insert(0, "q", args.q)
                day.insert(0, "year", year)
                day.insert(0, "base", base)
                day.insert(0, "h", 0)
                day.insert(0, "target_w", int(args.target_w))
                day.insert(0, "source_w", int(args.source_w))
                day["sample_weight"] = weights
                day["n_valid_pairs_day"] = np.full(len(cand), n_valid, dtype=np.int32)
                day["n_positive_day"] = np.full(len(cand), n_pos, dtype=np.int32)
                day["n_negative_day"] = np.full(len(cand), n_neg, dtype=np.int32)
                day["n_negative_sampled_day"] = np.full(len(cand), k_neg, dtype=np.int32)
                day_frames.append(day)

                valid_pairs_total += n_valid
                raw_positive_total += n_pos
                n_positive_total += int(labels.sum())
                weight_sum_total += float(weights.sum())
                weighted_positive_total += float((weights * labels).sum())

            if not day_frames:
                per_base_stats[base] = {
                    "n_rows": 0, "skipped_valid_empty": skipped_valid_empty,
                    "skipped_target_empty": skipped_target_empty,
                }
                continue
            year_df = pd.concat(day_frames, ignore_index=True)
            if feature_cols is None:
                feature_cols = sorted(c for c in year_df.columns if c.startswith("f_"))
                feature_groups = {
                    "source_pair": [c for c in feature_cols if c.startswith("f_src_")],
                    "target_own": [c for c in feature_cols if c.startswith("f_tgt_")],
                    "cross_pair": [c for c in feature_cols if c.startswith("f_cross_")],
                    "graph_summary": [c for c in feature_cols if c.startswith("f_graph_")],
                    "market": [c for c in feature_cols if c.startswith("f_mkt_")],
                }
            year_df = year_df.sort_values(["t_index", "pair_i", "pair_j"]).reset_index(drop=True)
            year_df.insert(0, "row_index", np.arange(n_rows_total, n_rows_total + len(year_df), dtype=np.int64))
            year_df = year_df[meta_cols + feature_cols]
            year_df.to_csv(out_handle, index=False, header=not wrote_header, float_format="%.6g")
            wrote_header = True
            n_year = len(year_df)
            n_rows_total += n_year
            rows_by_year[str(year)] = int(n_year)
            positive_by_year[str(year)] = float(year_df["label"].mean())
            weighted_positive_by_year[str(year)] = float(
                np.sum(year_df["sample_weight"] * year_df["label"])
                / np.sum(year_df["sample_weight"])
            )
            per_base_stats[base] = {
                "n_rows": int(n_year),
                "n_positive": int(year_df["label"].sum()),
                "skipped_valid_empty": int(skipped_valid_empty),
                "skipped_target_empty": int(skipped_target_empty),
                "seconds": None,
            }
            print(
                f"{base}: rows={n_year}, sample_positive_rate="
                f"{year_df['label'].mean():.4f}, weighted_positive_rate="
                f"{weighted_positive_by_year[str(year)]:.5f}, "
                f"skipped_target_empty={skipped_target_empty}"
            )
    finally:
        out_handle.close()

    if not wrote_header or feature_cols is None:
        raise SystemExit("E5-a produced no rows.")

    weighted_rate = (
        weighted_positive_total / weight_sum_total if weight_sum_total > 0 else np.nan
    )
    manifest = {
        "experiment": "E5-a",
        "q": args.q,
        "task": "persistence",
        "source_w": args.source_w,
        "target_w": args.target_w,
        "horizon": 0,
        "windows": windows,
        "same_day": True,
        "candidate_definition": (
            "all valid stock pairs at day t (finite source-window and target-window "
            "IQD), sampled per day: all target-window positives plus a random "
            "negative sample"
        ),
        "label_definition": (
            "1 if candidate pair is an edge in the post-ORC target_w graph "
            "at the same day t; otherwise 0"
        ),
        "sampling": {
            "negatives_per_day": int(args.negatives_per_day),
            "all_positives_kept": True,
            "negative_sampling": "simple random sample without replacement per day",
            "weight_positive": 1.0,
            "weight_negative": "n_negative_day / n_negative_sampled_day",
            "random_state": int(args.random_state),
            "seed_formula": "random_state + year*100000 + t*7 + source_w*131 + target_w*17",
            "sampling_weight_column": "sample_weight",
        },
        "excluded_leaky_features": (
            "all f_tgt_* features, f_graph_w{target_w}_* summaries, "
            "and target-window cross-edge indicators"
        ),
        "years_processed": sorted(int(x) for x in rows_by_year),
        "feature_columns": feature_cols,
        "feature_groups": feature_groups,
        "n_rows": int(n_rows_total),
        "n_positive": int(n_positive_total),
        "sample_positive_rate": float(n_positive_total / n_rows_total),
        "weighted_positive_rate": float(weighted_rate),
        "n_pairs_dropped_missing_target_iqd": int(dropped_target_missing),
        "full_pair_population": {
            "n_valid_pair_days": int(valid_pairs_total),
            "n_target_positive_pair_days": int(raw_positive_total),
            "positive_rate": float(raw_positive_total / valid_pairs_total),
        },
        "rows_by_year": rows_by_year,
        "positive_rate_by_year": positive_by_year,
        "weighted_positive_rate_by_year": weighted_positive_by_year,
        "per_base_stats": per_base_stats,
        "leakage_guard": (
            "same-day target label uses centered target graph at t; "
            "target-window features are excluded; source and other non-target "
            "windows are centered at t"
        ),
    }
    with open(manifest_out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {feat_out}: {n_rows_total} rows, sample positive rate "
          f"{n_positive_total / n_rows_total:.4f}, weighted positive rate {weighted_rate:.5f}")
    print(f"Saved manifest: {manifest_out}")
    print(f"E5-a complete in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
