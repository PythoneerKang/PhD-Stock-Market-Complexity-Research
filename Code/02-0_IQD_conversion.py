#!/usr/bin/env python3
"""
IQD Correlation Cube — HPC Parallel with Boundary Smoothing
============================================================
Solves the block-boundary problem by padding each 1-year block
with data from adjacent blocks before computing IQD.

Before: IQD was NaN for the first w and last w days of each block
After: IQD is valid for ALL days in each block (except the very
        start of 1984 and end of 2025 where no padding exists)

Missing returns stay as NaN. Rolling correlations use only dates where
both stocks have a valid return. A window needs a minimum number of
common observations; otherwise its correlation and IQD are NaN.
A gap in the defined steps breaks the integral: each contiguous run starts
from zero and is centred on c_overall, so the level does not jump.
"""

import glob
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

_X = None


def _init_worker(X):
    global _X
    _X = X


def compute_iqd_batch(args):
    (pair_list, w, c_overall_pairs, min_obs, worker_id,
     pad_before, T_block) = args
    T = _X.shape[0]
    K = T - w + 1
    N_pairs = len(pair_list)
    block_slice = slice(pad_before, pad_before + T_block)

    idx_s = np.arange(K)
    idx_e = idx_s + w

    # Only the target block days are returned to the parent process.
    iqd_batch = np.full((N_pairs, T_block), np.nan, dtype=np.float64)

    for k, ((i, j), c_oa) in enumerate(zip(pair_list, c_overall_pairs)):
        if not np.isfinite(c_oa):
            continue
        xi = _X[:, i]
        xj = _X[:, j]
        valid = np.isfinite(xi) & np.isfinite(xj)

        # Temporary zero copies are used only for the rolling arithmetic.
        # The source return matrix keeps its NaNs.
        xi_v = np.where(valid, xi, 0.0)
        xj_v = np.where(valid, xj, 0.0)
        prod = xi_v * xj_v

        csi = np.concatenate(([0.0], np.cumsum(xi_v)))
        csj = np.concatenate(([0.0], np.cumsum(xj_v)))
        csij = np.concatenate(([0.0], np.cumsum(prod)))
        csi2 = np.concatenate(([0.0], np.cumsum(xi_v * xi_v)))
        csj2 = np.concatenate(([0.0], np.cumsum(xj_v * xj_v)))
        csn = np.concatenate(([0.0], np.cumsum(valid)))

        n = csn[idx_e] - csn[idx_s]
        Si = csi[idx_e] - csi[idx_s]
        Sj = csj[idx_e] - csj[idx_s]
        Sij = csij[idx_e] - csij[idx_s]
        Si2 = csi2[idx_e] - csi2[idx_s]
        Sj2 = csj2[idx_e] - csj2[idx_s]

        rc = np.full(K, np.nan)
        enough = n >= min_obs
        num = n * Sij - Si * Sj
        den_i = n * Si2 - Si * Si
        den_j = n * Sj2 - Sj * Sj
        good = enough & (n > 0) & (den_i > 1e-15) & (den_j > 1e-15)
        rc[good] = num[good] / np.sqrt(den_i[good] * den_j[good])
        rc = np.clip(rc, -1.0, 1.0)

        IL = np.full(T, np.nan)
        IR = np.full(T, np.nan)
        IL[w:T] = rc[:T - w]
        IR[:T - w + 1] = rc[:T - w + 1]

        valid_iqd = np.isfinite(IR) & np.isfinite(IL)
        valid_block = valid_iqd[block_slice]
        if not valid_block.any():
            continue

        # Integrate only inside contiguous runs of defined steps. A gap breaks
        # the integral: start a new run at zero after it, so the level cannot
        # jump by an unknown amount. Centre each run on c_overall, the
        # correlation of the target block.
        valid_idx = np.flatnonzero(valid_iqd)
        iqd_full = np.full(T, np.nan, dtype=np.float64)
        split_at = np.flatnonzero(np.diff(valid_idx) > 1) + 1
        run_starts = np.r_[0, split_at]
        run_ends = np.r_[split_at, valid_idx.size]
        for rs, re in zip(run_starts, run_ends):
            run_idx = valid_idx[rs:re]
            if run_idx[-1] < block_slice.start or run_idx[0] >= block_slice.stop:
                continue
            dI_run = (IR[run_idx] - IL[run_idx]) / w
            level = np.cumsum(dI_run)
            in_block = (run_idx >= block_slice.start) & (run_idx < block_slice.stop)
            if not in_block.any():
                continue
            pos = run_idx[in_block] - run_idx[0]
            level_block = level[pos]
            iqd_full[run_idx[in_block]] = (
                level_block - np.mean(level_block) + c_oa
            )

        IQD = iqd_full[block_slice]
        if not np.any(np.isfinite(IQD)):
            continue
        iqd_batch[k] = IQD

    return worker_id, pair_list, iqd_batch


def calculate_iqd_hpc_smooth(csv_dir="Data/R01-0_raw_data",
                              output_dir="Data/R02-0_IQD_data",
                              window_sizes=[35, 70, 120, 180],
                              num_cpus=16,
                              min_valid_fraction=0.8):
    global _X

    if not 0.0 < min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must be in (0, 1].")

    os.makedirs(output_dir, exist_ok=True)
    total_t0 = time.time()
    print("=" * 70)
    print("  IQD Correlation Cube — Boundary-Smoothed (Continuous Data)")
    print(f"  {num_cpus} CPUs  |  Padded from adjacent blocks")
    print(f"  Minimum valid window fraction: {min_valid_fraction:.2f}")
    print("=" * 70)

    # ══════════════════════════════════════════════════════════════
    # PHASE 1: Build ONE continuous return matrix from ALL blocks
    # ══════════════════════════════════════════════════════════════
    print("\n[1/2] Building continuous return matrix from all CSV files...")

    all_dfs = []
    csv_files = sorted(glob.glob(os.path.join(csv_dir, "sp500_daily_ciz_*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No sp500_daily_ciz_*.csv files found in {csv_dir}/")

    for f in csv_files:
        df = pd.read_csv(f)
        all_dfs.append(df)
        print(f"  Loaded {os.path.basename(f)}: {len(df):,} rows")

    all_data = pd.concat(all_dfs, ignore_index=True)

    if 'permno' in all_data.columns:
        id_col, date_col, ret_col, name_col = 'permno', 'dlycaldt', 'dlyret', 'comnam'
    else:
        id_col, date_col, ret_col, name_col = 'gvkey', 'datadate', 'daily_return', 'conm'

    required = [id_col, date_col, ret_col]
    missing_cols = [c for c in required if c not in all_data.columns]
    if missing_cols:
        raise KeyError(f"Missing required columns: {missing_cols}")

    all_data[date_col] = pd.to_datetime(all_data[date_col], errors='coerce')
    all_data = all_data.dropna(subset=[date_col, id_col])
    all_data = all_data.sort_values(by=[date_col, id_col])
    all_data = all_data.drop_duplicates(subset=[date_col, id_col], keep='first')

    # Pivot to continuous matrix: ALL dates × ALL stocks.
    # Missing values stay as NaN.
    print("  Pivoting to continuous matrix...")
    return_matrix = all_data.pivot(index=date_col, columns=id_col, values=ret_col)
    return_matrix = return_matrix.sort_index()

    all_dates = return_matrix.index
    total_days = len(all_dates)
    total_stocks = return_matrix.shape[1]
    print(f"  Continuous matrix: {total_days} trading days × {total_stocks} total stocks")
    print(f"  Date range: {all_dates[0].date()} to {all_dates[-1].date()}")

    # ══════════════════════════════════════════════════════════════
    # PHASE 2: Compute IQD for each block with PADDING
    # ══════════════════════════════════════════════════════════════
    print("\n[2/2] Computing IQD cubes with boundary smoothing...")

    max_w = max(window_sizes)
    padding = max_w * 2  # 360 trading days ≈ 1.4 years

    end_year = 2025
    date_blocks = []
    for year in range(1984, end_year + 1):
        block_start = f"{year}-01-01"
        block_end = f"{year}-12-31"
        date_blocks.append((block_start, block_end))

    for block_start, block_end in date_blocks:
        t0 = time.time()
        bs = pd.Timestamp(block_start)
        be = pd.Timestamp(block_end)

        print(f"\n{'═'*70}")
        print(f"  Block: {block_start} to {block_end}")
        print(f"{'═'*70}")

        # ── Find index positions in continuous matrix ──
        block_start_idx = all_dates.searchsorted(bs)
        block_end_idx = all_dates.searchsorted(be, side='right')

        if block_start_idx >= len(all_dates) or block_end_idx == 0:
            print("  No data for this period. Skipping.")
            continue

        # ── Extend by padding ──
        ext_start_idx = max(0, block_start_idx - padding)
        ext_end_idx = min(len(all_dates), block_end_idx + padding)

        pad_before = block_start_idx - ext_start_idx
        pad_after = ext_end_idx - block_end_idx

        print(f"  Boundary padding: {pad_before} days before, {pad_after} days after")

        # ── Extract block data (for C_overall and stock universe) ──
        block_dates = all_dates[block_start_idx:block_end_idx]
        block_returns_raw = return_matrix.iloc[block_start_idx:block_end_idx]

        # Select stocks with data in this block
        block_stocks = block_returns_raw.dropna(how='all', axis=1).columns
        T_block = len(block_dates)
        N = len(block_stocks)

        if T_block == 0 or N < 2:
            print("  Too few dates or stocks for this period. Skipping.")
            continue

        # ── Extract extended data without filling missing values ──
        ext_dates = all_dates[ext_start_idx:ext_end_idx]
        ext_returns = return_matrix.loc[ext_dates, block_stocks]
        T_ext = len(ext_dates)

        print(f"  Block: {T_block} days × {N} stocks")
        print(f"  Extended: {T_ext} days (for boundary smoothing)")

        # ── Compute C_overall on original block only ──
        overall_min_periods = max(
            2, int(np.ceil(min(window_sizes) * min_valid_fraction))
        )
        c_overall = block_returns_raw[block_stocks].corr(
            min_periods=overall_min_periods
        ).to_numpy(dtype=np.float64)
        c_overall = np.clip(c_overall, -1.0, 1.0)
        diag_idx = np.arange(N)
        c_overall[diag_idx, diag_idx] = 1.0

        # ── Save point-in-time metadata for original block ──
        # Use each stock's last record inside the block, not its first
        # name from the full history. This keeps labels and sector codes
        # close to the block date.
        base_name = f"sp500_daily_ciz_{block_start[:4]}"

        block_rows = all_data[
            (all_data[date_col] >= bs)
            & (all_data[date_col] <= be)
            & (all_data[id_col].isin(block_stocks))
        ].sort_values([id_col, date_col])
        latest_rows = block_rows.drop_duplicates(subset=[id_col], keep='last')
        latest_rows = latest_rows.set_index(id_col)

        meta_df = pd.DataFrame({
            'matrix_index': range(N),
            id_col: block_stocks
        })
        if name_col in latest_rows.columns:
            meta_df['company_name'] = meta_df[id_col].map(latest_rows[name_col])
        else:
            meta_df['company_name'] = np.nan
        meta_df['company_name'] = meta_df['company_name'].fillna("Unknown")

        for column in ['permco', 'ticker', 'naics', 'siccd', 'primaryexch']:
            if column in latest_rows.columns:
                meta_df[column] = meta_df[id_col].map(latest_rows[column])

        meta_df.to_csv(
            os.path.join(output_dir, f"metadata_stocks_{base_name}.csv"),
            index=False
        )

        pd.DataFrame({date_col: block_dates}).to_csv(
            os.path.join(output_dir, f"metadata_dates_{base_name}.csv"),
            index=True,
            index_label='matrix_index'
        )
        np.save(os.path.join(output_dir, f"c_overall_{base_name}.npy"), c_overall)

        # ── Prepare extended return matrix for worker processes ──
        _X = ext_returns.to_numpy(dtype=np.float64, na_value=np.nan)

        pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
        num_pairs = len(pairs)

        # ── Compute IQD for each window size ──
        for w in window_sizes:
            wt0 = time.time()

            # IL is valid from t = w, IR is valid up to t = T_ext - w.
            valid_start = max(pad_before, w)
            valid_end = min(pad_before + T_block - 1, T_ext - w)
            days_with_valid_iqd = max(0, valid_end - valid_start + 1)

            min_obs = max(2, int(np.ceil(w * min_valid_fraction)))
            print(
                f"\n  w = {w}  │  {num_pairs:,} pairs  │  "
                f"min valid obs: {min_obs}  │  "
                f"Valid IQD: {days_with_valid_iqd}/{T_block} block days"
            )

            if T_ext < 2 * w:
                print("       ⚠  Extended window too small. Skipping.")
                continue

            # Allocate the target block cube. NaN stays NaN until we know a value.
            iqd_block = np.full((T_block, N, N), np.nan, dtype=np.float64)
            iqd_block[:, diag_idx, diag_idx] = 1.0

            # Chunk pairs for parallel processing
            chunk_size = max(1, num_pairs // (num_cpus * 4))
            chunks = []
            for start in range(0, num_pairs, chunk_size):
                end = min(start + chunk_size, num_pairs)
                cp = pairs[start:end]
                cc = [c_overall[i, j] for (i, j) in cp]
                chunks.append((cp, w, cc, min_obs, len(chunks),
                               pad_before, T_block))

            completed = 0
            last_print = wt0

            with Pool(processes=num_cpus, initializer=_init_worker,
                      initargs=(_X,)) as pool:
                for wid, pair_list, iqd_batch in pool.imap_unordered(
                    compute_iqd_batch, chunks
                ):
                    for k, (i, j) in enumerate(pair_list):
                        iqd_block[:, i, j] = iqd_batch[k]
                        iqd_block[:, j, i] = iqd_batch[k]

                    completed += len(pair_list)
                    now = time.time()
                    if now - last_print > 5.0 or completed == num_pairs:
                        pct = 100 * completed / num_pairs
                        print(f"       {pct:5.1f}%  ({completed:,}/{num_pairs:,})  "
                              f"[{now - wt0:.1f}s]")
                        last_print = now

            # The cube is already symmetric because pairs are written to both
            # [i, j] and [j, i]. Clip in place and keep the diagonal at 1.
            np.clip(iqd_block, -1.0, 1.0, out=iqd_block)
            iqd_block[:, diag_idx, diag_idx] = 1.0

            # ── Save ──
            fname = os.path.join(output_dir, f"iqd_cube_{base_name}_w{w}.npy")
            np.save(fname, iqd_block)

            cube_gb = iqd_block.nbytes / 1e9
            missing_pct = 100.0 * np.isnan(iqd_block).mean()
            elapsed = time.time() - wt0
            print(
                f"       ✓ {fname}  shape={iqd_block.shape}  "
                f"({cube_gb:.2f} GB)  NaN entries={missing_pct:.2f}%  "
                f"[{elapsed:.1f}s]"
            )

        # Clean up
        _X = None

        block_elapsed = time.time() - t0
        print(f"\n  Block total: {block_elapsed:.1f}s")

    total_elapsed = time.time() - total_t0
    print(f"\n{'='*70}")
    print(f"  All IQD cubes saved.  Total: {total_elapsed:.1f}s")
    print(f"{'='*70}")


if __name__ == "__main__":
    csv_dir = "Data/R01-0_raw_data"
    default_cpus = int(os.environ.get('PBS_NUM_PPN', os.cpu_count() or 4))
    num_cpus = min(default_cpus, 16)

    calculate_iqd_hpc_smooth(
        csv_dir=csv_dir,
        output_dir="Data/R02-0_IQD_data",
        num_cpus=num_cpus
    )
