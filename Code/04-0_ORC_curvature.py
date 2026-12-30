#!/usr/bin/env python3
"""
Ollivier-Ricci Curvature Pipeline for q-Filtered TDA Networks
=============================================================
Reads q-filtered adjacency cubes from R03-0_TDA_filtered/ and writes one curvature
cube per (window w, pair fraction q) to R04-0_ORC_raw/.

Runs locally with multiprocessing. Example:
  python 04-0_ORC_curvature.py --years 2008,2017,2020,2025 \
      --qs 0.005,0.01,0.02,0.05 --workers 16

Each output filename is ricci_cube_{base}_w{w}_q{q}.npy and matches the
adjacency cube name vr_adj_cube_{base}_w{w}_q{q}.npy.
"""

import argparse
import gc
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

from pipeline_common import (
    DEFAULT_Q_VALUES,
    DEFAULT_WINDOWS,
    filter_years,
    format_q,
    has_q,
    parse_float_list,
    parse_int_list,
    parse_w_q_files,
    ricci_filename,
)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def compute_ricci_day(args):
    day_idx, adj_matrix = args
    N = adj_matrix.shape[0]
    curv_matrix = np.full((N, N), np.nan, dtype=np.float32)

    # ── MONKEY-PATCH ──
    import multiprocessing as mp

    class DummyPool:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def imap_unordered(self, func, iterable, **kwargs):
            return [func(item) for item in iterable]
        def map(self, func, iterable, **kwargs):
            return [func(item) for item in iterable]
        def close(self): pass
        def join(self): pass

    class DummyContext:
        def Pool(self, *args, **kwargs):
            return DummyPool()

    original_get_context = mp.get_context
    mp.get_context = lambda method: DummyContext()
    # ──────────────────

    try:
        import networkx as nx
        from GraphRicciCurvature.OllivierRicci import OllivierRicci
        from GraphRicciCurvature import OllivierRicci as orc_module

        # The library caches neighbor distributions and shortest paths in
        # module-level functions. Without a clear, later days can reuse
        # results from an earlier day's graph. Clear before each day.
        for cache_name in (
            "_get_single_node_neighbors_distributions",
            "_source_target_shortest_path",
            "_source_target_shortest_paths",
        ):
            cached = getattr(orc_module, cache_name, None)
            if cached is not None and hasattr(cached, "cache_clear"):
                cached.cache_clear()

        # NaN in adjacency means no edge.
        adj_clean = np.nan_to_num(adj_matrix, nan=0).astype(np.int8)
        G = nx.from_numpy_array(adj_clean)
        if G.number_of_edges() == 0:
            return day_idx, curv_matrix

        orc = OllivierRicci(G, alpha=0.5, verbose="ERROR")
        orc.compute_ricci_curvature()
        for u, v, data in orc.G.edges(data=True):
            curv = data.get("ricciCurvature", np.nan)
            curv_matrix[u, v] = curv
            curv_matrix[v, u] = curv

        del G, orc
        gc.collect()
    except Exception as exc:
        raise RuntimeError(f"ORC curvature failed on day {day_idx}: {exc}") from exc
    finally:
        mp.get_context = original_get_context

    return day_idx, curv_matrix


def run_ricci_pipeline(base_name, tda_dir="Data/R03-0_TDA_filtered", output_dir="Data/R04-0_ORC_raw",
                       windows=DEFAULT_WINDOWS, q_values=DEFAULT_Q_VALUES,
                       num_cpus=4, overwrite=False):
    print("=" * 70)
    print("  Ollivier-Ricci Curvature Pipeline")
    print(f"  Block: {base_name}  |  CPUs: {num_cpus}")
    print("=" * 70)

    for w in windows:
        for q in q_values:
            adj_file = os.path.join(tda_dir, f"vr_adj_cube_{base_name}_w{w}_q{format_q(q)}.npy")
            output_file = os.path.join(output_dir, ricci_filename(base_name, w, q))

            if os.path.exists(output_file) and not overwrite:
                print(f"\n  w={w}, q={format_q(q)}: Output already exists. Skipping.")
                continue
            if not os.path.exists(adj_file):
                print(f"  w={w}, q={format_q(q)}: Input file not found. Skipping.")
                continue

            print(f"\n{'─' * 70}")
            print(f"  Processing w={w}, q={format_q(q)}")
            print(f"{'─' * 70}")
            t0 = time.time()

            adj_cube = np.load(adj_file)
            T, N, _ = adj_cube.shape
            ricci_cube = np.full((T, N, N), np.nan, dtype=np.float32)
            chunks = [(t, adj_cube[t]) for t in range(T)]
            del adj_cube

            completed = 0
            last_print = t0
            with Pool(processes=num_cpus) as pool:
                for day_idx, curv_mat in pool.imap_unordered(compute_ricci_day, chunks):
                    ricci_cube[day_idx] = curv_mat
                    completed += 1
                    now = time.time()
                    if now - last_print > 10.0 or completed == T:
                        pct = 100 * completed / T
                        elapsed = now - t0
                        eta = (elapsed / completed) * (T - completed) if completed > 0 else 0
                        print(
                            f"       {pct:5.1f}%  ({completed}/{T})  "
                            f"[Elapsed: {elapsed/60:.1f}m, ETA: {eta/60:.1f}m]    ",
                            end="\r",
                        )
                        last_print = now
            print()

            np.save(output_file, ricci_cube)
            valid_curvs = ricci_cube[~np.isnan(ricci_cube)]
            if len(valid_curvs) > 0:
                print(f"  ✓ Saved: {os.path.basename(output_file)}")
                print(f"    Curvature range: [{np.min(valid_curvs):.4f}, {np.max(valid_curvs):.4f}]")
                print(f"    Mean curvature:  {np.mean(valid_curvs):.4f}")
            else:
                print(f"  WARNING: No valid curvature values computed for w={w}, q={format_q(q)}!")
                print("     Check that 'pot' is installed and the worker solver works.")
            print(f"  Time for w={w}, q={format_q(q)}: {(time.time() - t0)/60:.1f} minutes")


def main():
    parser = argparse.ArgumentParser(description="ORC on q-filtered TDA graphs")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--output-dir", default="Data/R04-0_ORC_raw")
    parser.add_argument("--years", default=None, help="Comma list, e.g. 2008,2017,2020,2025")
    parser.add_argument("--windows", default=None, help="Comma list, default 35,70,120,180")
    parser.add_argument("--qs", default=None, help="Comma list, default 0.005,0.01,0.02,0.05")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute curvature even when the output file exists.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    windows = parse_int_list(args.windows) if args.windows else list(DEFAULT_WINDOWS)
    q_values = parse_float_list(args.qs) if args.qs else list(DEFAULT_Q_VALUES)
    years = parse_int_list(args.years) if args.years else None

    default_cpus = int(os.environ.get("PBS_NUM_PPN", os.cpu_count() or 4))
    num_cpus = args.workers if args.workers else min(default_cpus, 16)
    num_cpus = max(1, num_cpus)

    try:
        import ot
        print(f"POT (Optimal Transport) version {ot.__version__} detected. Fast mode enabled.")
    except ModuleNotFoundError:
        print("CRITICAL WARNING: 'pot' is NOT installed.")
        print("   Computing ORC will be 100x slower and may fail on large graphs.")
        print("   Install it via: python -m pip install pot")
        print("-" * 70)

    entries = parse_w_q_files(args.tda_dir, prefix="vr_adj_cube", suffix=".npy")
    base_set = {
        e["base"] for e in entries
        if e["w"] in windows and has_q(q_values, e["q"])
    }
    base_names = filter_years(base_set, years)

    if not base_names:
        print(f"No matching q-filtered adjacency cubes found in {args.tda_dir}/")
        sys.exit(1)

    print(f"Found {len(base_names)} blocks to process: {', '.join(base_names)}")
    for base in base_names:
        run_ricci_pipeline(
            base, tda_dir=args.tda_dir, output_dir=args.output_dir,
            windows=windows, q_values=q_values, num_cpus=num_cpus,
            overwrite=args.overwrite,
        )

    print("\nAll Ricci curvature computations complete!")


if __name__ == "__main__":
    main()
