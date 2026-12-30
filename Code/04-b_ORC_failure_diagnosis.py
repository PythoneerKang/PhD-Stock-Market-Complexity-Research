#!/usr/bin/env python3
"""
Diagnostic: Count (Adj=1, ORC=NaN) failures across q-filtered cubes.
"""

import argparse
import os

import numpy as np

from pipeline_common import parse_w_q_files, ricci_filename


def main():
    parser = argparse.ArgumentParser(description="Diagnose ORC NaN failures")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--orc-dir", default="Data/R04-0_ORC_raw")
    args = parser.parse_args()

    entries = parse_w_q_files(args.tda_dir, prefix="vr_adj_cube", suffix=".npy")
    total_edge_days = 0
    total_nan_failures = 0
    stats = {}
    worst_days = []

    for e in entries:
        base, w, q = e["base"], e["w"], e["q"]
        ricci_file = os.path.join(args.orc_dir, ricci_filename(base, w, q))
        if not os.path.exists(ricci_file):
            continue

        adj = np.load(e["path"], mmap_mode="r")
        ricci = np.load(ricci_file, mmap_mode="r")
        if adj.shape != ricci.shape:
            print(f"  Shape mismatch for {base}, w={w}, q={q:g}: {adj.shape} != {ricci.shape}")
            continue

        key = (w, q)
        stats.setdefault(key, [0, 0])
        T = adj.shape[0]
        for t in range(T):
            upper_tri = np.triu(adj[t], k=1)
            edge_mask = upper_tri > 0
            edge_count = int(np.count_nonzero(edge_mask))
            if edge_count == 0:
                continue
            nan_count = int(np.count_nonzero(np.isnan(ricci[t][edge_mask])))
            stats[key][0] += nan_count
            stats[key][1] += edge_count
            total_nan_failures += nan_count
            total_edge_days += edge_count
            if nan_count > 0:
                worst_days.append((nan_count, edge_count, base, w, q, t))

    print("=" * 60)
    print("  ORC Solver Failure Report")
    print("=" * 60)
    print(f"  Total edge-days:      {total_edge_days:,}")
    print(f"  Solver failures:      {total_nan_failures:,}")
    if total_edge_days > 0:
        print(f"  Failure rate:         {100 * total_nan_failures / total_edge_days:.4f}%")
    print()

    for (w, q), (w_fails, w_edges) in sorted(stats.items()):
        rate = 100 * w_fails / w_edges if w_edges > 0 else 0
        print(f"  w={w:>3d}, q={q:<6g}: {w_fails:,} failures / {w_edges:,} edges ({rate:.4f}%)")

    print("\n  Worst single days (most failures):")
    worst_days.sort(reverse=True)
    for nan_cnt, edge_cnt, base, w, q, t in worst_days[:10]:
        print(
            f"    Day {t}: {nan_cnt} failures / {edge_cnt} edges "
            f"({base}, w={w}, q={q:g})"
        )


if __name__ == "__main__":
    main()
