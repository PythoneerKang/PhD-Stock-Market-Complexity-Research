#!/usr/bin/env python3
"""
Topological Data Analysis Pipeline: Adaptive q-Filtered Vietoris-Rips Graph
===========================================================================
Converts IQD correlation matrices to graphs using a fixed fraction q of valid
stock pairs kept per day. The correlation threshold is computed per day and
per window from the finite off-diagonal IQD values, so graph density stays
comparable across calm and crisis years.

For each day t and window w:
  1. Collect all finite off-diagonal IQD values (upper triangle).
  2. Sort them. Pick threshold th at index floor((1 - q) * (n - 1)).
  3. Keep the edge where the pair is finite and C >= th.
  4. Remove self-loops (diagonal = 0).

The equivalent distance threshold is j = sqrt(clip(2*(1 - th), 0, None)).
NaN pairs stay missing and never become edges.

Outputs (in output_dir):
  vr_adj_cube_{base_name}_w{w}_q{q}.npy      int8 (T, N, N)
  q_thresholds_{base_name}_w{w}_q{q}.csv     daily threshold, j, density, etc.

Example (sample test years):
  python 03-0_TDA_filtration.py --years 2008,2017,2020,2025 \
      --qs 0.005,0.01,0.02,0.05
"""

import argparse
import csv
import glob
import os
import time

import numpy as np

from pipeline_common import (
    DEFAULT_Q_VALUES,
    DEFAULT_WINDOWS,
    adj_filename,
    filter_years,
    format_q,
    load_daily_active_stocks,
    parse_float_list,
    parse_int_list,
    thresholds_filename,
)


def _read_dates(data_dir, base_name, n_days):
    dates_file = os.path.join(data_dir, f"metadata_dates_{base_name}.csv")
    dates = []
    if os.path.exists(dates_file):
        with open(dates_file, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dates.append(row.get("dlycaldt", ""))
        if len(dates) != n_days:
            print(f"  WARNING: {dates_file} has {len(dates)} dates, cube has {n_days}. Using index.")
            dates = []
    if not dates:
        dates = [str(i) for i in range(n_days)]
    return dates


def apply_q_filtration(base_name, data_dir="Data/R02-0_IQD_data", output_dir="Data/R03-0_TDA_filtered",
                       windows=DEFAULT_WINDOWS, q_values=DEFAULT_Q_VALUES,
                       overwrite=False, raw_dir="Data/R01-0_raw_data"):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 70)
    print("  TDA Pipeline: Adaptive q-Filtering on IQD Cubes")
    print(f"  Block: {base_name}")
    print(f"  Input:  {data_dir}/")
    print(f"  Output: {output_dir}/")
    print(f"  q values: {', '.join(format_q(q) for q in q_values)}")
    print("=" * 70)

    for w in windows:
        cube_file = os.path.join(data_dir, f"iqd_cube_{base_name}_w{w}.npy")
        if not os.path.exists(cube_file):
            print(f"  w={w}: {cube_file} not found. Skipping.")
            continue

        out_files = {
            q: os.path.join(output_dir, adj_filename(base_name, w, q))
            for q in q_values
        }
        meta_files = {
            q: os.path.join(output_dir, thresholds_filename(base_name, w, q))
            for q in q_values
        }
        if not overwrite and all(
            os.path.exists(out_files[q]) and os.path.exists(meta_files[q])
            for q in q_values
        ):
            print(f"  w={w}: all q outputs already exist. Skipping.")
            continue

        t0 = time.time()
        iqd_cube = np.load(cube_file, mmap_mode="r")
        T, N, _ = iqd_cube.shape
        iu = np.triu_indices(N, 1)
        dates = _read_dates(data_dir, base_name, T)
        active_returns = load_daily_active_stocks(
            raw_dir, data_dir, base_name, N, dates
        )

        memmaps = {}
        for q in q_values:
            memmaps[q] = np.lib.format.open_memmap(
                out_files[q], mode="w+", dtype=np.int8, shape=(T, N, N)
            )

        thresholds = {q: np.full(T, np.nan, dtype=np.float64) for q in q_values}
        js = {q: np.full(T, np.nan, dtype=np.float64) for q in q_values}
        valid_counts = np.zeros(T, dtype=np.int64)
        active_counts = np.zeros(T, dtype=np.int64)
        edge_counts = {q: np.zeros(T, dtype=np.int64) for q in q_values}

        print(f"\n  Processing w={w} (T={T}, N={N})...")
        for t in range(T):
            C = np.asarray(iqd_cube[t])
            finite = np.isfinite(C)
            finite_off = finite.copy()
            np.fill_diagonal(finite_off, False)
            active_counts[t] = int(
                (finite_off.any(axis=1) & active_returns[t]).sum()
            )
            vec = C[iu]
            vfin = np.isfinite(vec)
            values = vec[vfin]
            n_valid = values.size
            valid_counts[t] = n_valid

            if n_valid == 0:
                for q in q_values:
                    adj = np.zeros((N, N), dtype=np.int8)
                    memmaps[q][t] = adj
                    edge_counts[q][t] = 0
                continue

            sorted_vals = np.sort(values)
            for q in q_values:
                idx = min(n_valid - 1, int(np.floor((1.0 - q) * (n_valid - 1))))
                th = float(sorted_vals[idx])
                adj = finite & (C >= th)
                np.fill_diagonal(adj, False)
                adj = adj.astype(np.int8, copy=False)
                memmaps[q][t] = adj
                thresholds[q][t] = th
                js[q][t] = float(np.sqrt(max(0.0, 2.0 * (1.0 - th))))
                edge_counts[q][t] = int(adj.sum()) // 2

        for q in q_values:
            memmaps[q].flush()
            del memmaps[q]

        elapsed = time.time() - t0
        max_edges_day = active_counts * (active_counts - 1) / 2.0
        for q in q_values:
            qtag = format_q(q)
            densities = np.where(
                max_edges_day > 0, edge_counts[q] / np.maximum(max_edges_day, 1.0), 0.0
            )
            with open(meta_files[q], "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "matrix_index", "dlycaldt", "q", "n_valid_pairs",
                    "n_active_stocks", "corr_threshold", "j", "edge_count",
                    "density",
                ])
                for t in range(T):
                    writer.writerow([
                        t, dates[t], qtag, int(valid_counts[t]),
                        int(active_counts[t]),
                        f"{thresholds[q][t]:.17g}", f"{js[q][t]:.17g}",
                        int(edge_counts[q][t]), f"{densities[t]:.8f}",
                    ])
            mean_density = float(np.mean(densities))
            print(
                f"  ✓ {os.path.basename(out_files[q])}: "
                f"mean density={100 * mean_density:.3f}%, "
                f"mean C≥{np.nanmean(thresholds[q]):.3f}, "
                f"mean j={np.nanmean(js[q]):.3f} [{elapsed:.1f}s]"
            )


def main():
    parser = argparse.ArgumentParser(description="Adaptive q-filtered TDA graph builder")
    parser.add_argument("--data-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--raw-dir", default="Data/R01-0_raw_data")
    parser.add_argument("--output-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--years", default=None, help="Comma list, e.g. 2008,2017,2020,2025")
    parser.add_argument("--windows", default=None, help="Comma list, default 35,70,120,180")
    parser.add_argument("--qs", default=None, help="Comma list, default 0.005,0.01,0.02,0.05")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    windows = parse_int_list(args.windows) if args.windows else list(DEFAULT_WINDOWS)
    q_values = parse_float_list(args.qs) if args.qs else list(DEFAULT_Q_VALUES)
    years = parse_int_list(args.years) if args.years else None

    search_pattern = os.path.join(data_dir, f"iqd_cube_sp500_daily_ciz_*_w{windows[0]}.npy")
    cubes = sorted(glob.glob(search_pattern))
    base_names = [
        os.path.basename(c).replace("iqd_cube_", "").replace(f"_w{windows[0]}.npy", "")
        for c in cubes
    ]
    base_names = filter_years(base_names, years)

    if not base_names:
        print(f"No IQD cubes found in {data_dir}/ for windows {windows}.")
        return

    print(f"Found {len(base_names)} IQD blocks to process.")
    for base in base_names:
        apply_q_filtration(
            base, data_dir=data_dir, output_dir=output_dir,
            windows=windows, q_values=q_values, overwrite=args.overwrite,
            raw_dir=args.raw_dir,
        )
    print("\nAll q-filtered VR filtration computations complete!")


if __name__ == "__main__":
    main()
