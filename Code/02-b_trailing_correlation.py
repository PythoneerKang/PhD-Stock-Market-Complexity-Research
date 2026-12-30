#!/usr/bin/env python3
"""
Trailing-Correlation Cube Builder (point-in-time, no future returns)
====================================================================
Builds daily pairwise trailing Pearson correlations for rolling windows w,
using only returns in [t-w+1, t]. This replaces two-sided IQD for the
forecasting studies (P2-a, P2-b, P3). IQD cubes stay in R02-0_IQD_data for
the retrospective studies (E1-E5).

Outputs, for each yearly block and window w, in R02-1_trailing_corr/:
  tcorr_cube_{base_name}_w{w}.npy    float32 (T, N, N), diagonal = 1
  metadata_dates_{base_name}.csv     one row per block day

Missing returns stay NaN. A pair-day value is NaN when the number of common
valid returns in the window is below ceil(w * min_valid_fraction), or when
either stock has no valid return on that day.

Example:
  python 02-b_trailing_correlation.py --windows 35,70,120,180 --workers 16
  python 02-b_trailing_correlation.py --years 2008 --windows 120
"""

import argparse
import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from pipeline_common import DEFAULT_WINDOWS, filter_years, parse_int_list

_X = None


def _init_worker(X):
    global _X
    _X = X


def _prefix_sum(a):
    return np.concatenate(
        [np.zeros((a.shape[0], 1), dtype=a.dtype), np.cumsum(a, axis=1)],
        axis=1,
    )


def compute_trailing_batch(args):
    (pair_list, w, min_obs, worker_id, pad_before, T_block) = args
    X = _X
    T_ext = X.shape[0]
    N_pairs = len(pair_list)
    batch = np.full((N_pairs, T_block), np.nan, dtype=np.float32)

    idx = np.asarray(pair_list, dtype=np.int64)
    xi = X[:, idx[:, 0]].T.astype(np.float64)
    xj = X[:, idx[:, 1]].T.astype(np.float64)
    valid = np.isfinite(xi) & np.isfinite(xj)
    xi = np.where(valid, xi, 0.0)
    xj = np.where(valid, xj, 0.0)
    prod = xi * xj

    csn = _prefix_sum(valid.astype(np.float64))
    csi = _prefix_sum(xi)
    csj = _prefix_sum(xj)
    csij = _prefix_sum(prod)
    csi2 = _prefix_sum(xi * xi)
    csj2 = _prefix_sum(xj * xj)

    # Window ending at e covers [e-w+1, e]. Only windows that end inside
    # the target block are returned.
    e = np.arange(w - 1, T_ext)
    s = e - w + 1
    ee = e + 1

    n = csn[:, ee] - csn[:, s]
    Si = csi[:, ee] - csi[:, s]
    Sj = csj[:, ee] - csj[:, s]
    Sij = csij[:, ee] - csij[:, s]
    Si2 = csi2[:, ee] - csi2[:, s]
    Sj2 = csj2[:, ee] - csj2[:, s]

    num = n * Sij - Si * Sj
    den_i = n * Si2 - Si * Si
    den_j = n * Sj2 - Sj * Sj
    good = (
        (n >= min_obs)
        & (den_i > 1e-15)
        & (den_j > 1e-15)
    )
    rc = np.full(n.shape, np.nan, dtype=np.float64)
    rc[good] = num[good] / np.sqrt(den_i[good] * den_j[good])
    rc = np.clip(rc, -1.0, 1.0)

    keep = (e >= pad_before) & (e < pad_before + T_block)
    if keep.any():
        batch[:, e[keep] - pad_before] = rc[:, keep].astype(np.float32)
    return pair_list, batch


def build_trailing_circles(csv_dir="Data/R01-0_raw_data",
                           output_dir="Data/R02-1_trailing_corr",
                           windows=DEFAULT_WINDOWS,
                           years=None,
                           min_valid_fraction=0.8,
                           num_cpus=16,
                           overwrite=False):
    if not 0.0 < min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must be in (0, 1].")

    os.makedirs(output_dir, exist_ok=True)
    total_t0 = time.time()
    print("=" * 70)
    print("  Trailing-Correlation Cube Builder (past returns only)")
    print(f"  CPUs: {num_cpus}  |  windows: {list(windows)}  |  "
          f"min valid fraction: {min_valid_fraction:.2f}")
    print("=" * 70)

    csv_files = sorted(glob.glob(os.path.join(csv_dir, "sp500_daily_ciz_*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No sp500_daily_ciz_*.csv files found in {csv_dir}/")

    all_dfs = []
    for f in csv_files:
        df = pd.read_csv(f)
        all_dfs.append(df)
        print(f"  Loaded {os.path.basename(f)}: {len(df):,} rows")
    all_data = pd.concat(all_dfs, ignore_index=True)

    if "permno" in all_data.columns:
        id_col, date_col, ret_col = "permno", "dlycaldt", "dlyret"
    else:
        id_col, date_col, ret_col = "gvkey", "datadate", "daily_return"

    required = [id_col, date_col, ret_col]
    missing_cols = [c for c in required if c not in all_data.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")

    all_data[date_col] = pd.to_datetime(all_data[date_col], errors="coerce")
    all_data = all_data.dropna(subset=[date_col, id_col])
    all_data = all_data.sort_values(by=[date_col, id_col])
    all_data = all_data.drop_duplicates(subset=[date_col, id_col], keep="first")

    print("  Pivoting to continuous matrix...")
    return_matrix = all_data.pivot(index=date_col, columns=id_col, values=ret_col)
    return_matrix = return_matrix.sort_index()
    all_dates = return_matrix.index

    max_w = max(windows)
    padding = max_w - 1  # past days only

    for year in range(1984, 2026):
        if years and year not in years:
            continue
        base_name = f"sp500_daily_ciz_{year}"
        if not overwrite and all(
            os.path.exists(
                os.path.join(output_dir, f"tcorr_cube_{base_name}_w{w}.npy")
            )
            for w in windows
        ):
            print(f"\n  {year}: all outputs already exist. Skipping.")
            continue

        t0 = time.time()
        bs = pd.Timestamp(f"{year}-01-01")
        be = pd.Timestamp(f"{year}-12-31")

        block_start_idx = all_dates.searchsorted(bs)
        block_end_idx = all_dates.searchsorted(be, side="right")
        if block_start_idx >= len(all_dates) or block_end_idx == 0:
            print(f"\n  {year}: no data. Skipping.")
            continue

        ext_start_idx = max(0, block_start_idx - padding)
        ext_end_idx = block_end_idx
        pad_before = block_start_idx - ext_start_idx

        block_dates = all_dates[block_start_idx:block_end_idx]
        block_returns_raw = return_matrix.iloc[block_start_idx:block_end_idx]
        block_stocks = block_returns_raw.dropna(how="all", axis=1).columns
        T_block = len(block_dates)
        N = len(block_stocks)
        if T_block == 0 or N < 2:
            print(f"\n  {year}: too few dates or stocks. Skipping.")
            continue

        ext_dates = all_dates[ext_start_idx:ext_end_idx]
        ext_returns = return_matrix.loc[ext_dates, block_stocks]
        X_ext = ext_returns.to_numpy(dtype=np.float64, na_value=np.nan)

        pd.DataFrame({date_col: block_dates}).to_csv(
            os.path.join(output_dir, f"metadata_dates_{base_name}.csv"),
            index=True,
            index_label="matrix_index",
        )

        pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        num_pairs = len(pairs)
        diag_idx = np.arange(N)
        print(f"\n  {year}: {T_block} days × {N} stocks "
              f"(past padding {pad_before} days)")

        for w in windows:
            out_path = os.path.join(
                output_dir, f"tcorr_cube_{base_name}_w{w}.npy"
            )
            if not overwrite and os.path.exists(out_path):
                print(f"    w={w}: exists. Skipping.")
                continue
            if len(ext_dates) < w:
                print(f"    w={w}: not enough past data. Skipping.")
                continue

            min_obs = max(2, int(np.ceil(w * min_valid_fraction)))
            cube = np.full((T_block, N, N), np.nan, dtype=np.float32)
            cube[:, diag_idx, diag_idx] = 1.0

            chunk_size = max(1, min(500, num_pairs // max(1, num_cpus * 8)))
            chunks = []
            for start in range(0, num_pairs, chunk_size):
                end = min(start + chunk_size, num_pairs)
                chunks.append(
                    (pairs[start:end], w, min_obs, 0, pad_before, T_block)
                )

            completed = 0
            with Pool(processes=num_cpus, initializer=_init_worker,
                      initargs=(X_ext,)) as pool:
                for pair_list, batch in pool.imap_unordered(
                    compute_trailing_batch, chunks
                ):
                    idx = np.asarray(pair_list, dtype=np.int64)
                    cube[:, idx[:, 0], idx[:, 1]] = batch.T
                    cube[:, idx[:, 1], idx[:, 0]] = batch.T
                    completed += len(pair_list)

            # Require both stocks to have a valid return on day t.
            block_returns = ext_returns.iloc[
                pad_before:pad_before + T_block
            ].to_numpy(dtype=np.float64, na_value=np.nan)
            present = np.isfinite(block_returns)
            pair_present = present[:, :, None] & present[:, None, :]
            cube[~pair_present] = np.nan

            np.clip(cube, -1.0, 1.0, out=cube)
            cube[:, diag_idx, diag_idx] = 1.0
            np.save(out_path, cube)
            missing_pct = 100.0 * np.isnan(cube).mean()
            print(f"    ✓ {os.path.basename(out_path)} shape={cube.shape} "
                  f"NaN={missing_pct:.2f}%")

        print(f"  {year} total: {time.time() - t0:.1f}s")

    print(f"\nAll trailing-correlation cubes saved in {output_dir}/. "
          f"Total: {time.time() - total_t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(
        description="Build point-in-time trailing-correlation cubes"
    )
    parser.add_argument("--csv-dir", default="Data/R01-0_raw_data")
    parser.add_argument("--output-dir", default="Data/R02-1_trailing_corr")
    parser.add_argument("--windows", default=None,
                        help="Comma list, default 35,70,120,180")
    parser.add_argument("--years", default=None,
                        help="Comma list, e.g. 2008,2020")
    parser.add_argument("--min-valid-fraction", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    default_cpus = int(os.environ.get("PBS_NUM_PPN", os.cpu_count() or 4))
    num_cpus = args.workers if args.workers else min(default_cpus, 16)
    num_cpus = max(1, num_cpus)

    windows = parse_int_list(args.windows) if args.windows else list(DEFAULT_WINDOWS)
    years = parse_int_list(args.years) if args.years else None

    build_trailing_circles(
        csv_dir=args.csv_dir,
        output_dir=args.output_dir,
        windows=windows,
        years=years,
        min_valid_fraction=args.min_valid_fraction,
        num_cpus=num_cpus,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
