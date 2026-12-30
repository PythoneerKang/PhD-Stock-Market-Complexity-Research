#!/usr/bin/env python3
"""
ORC Surgery: Topological Pruning via Ricci Curvature
=====================================================
For each edge in the q-filtered TDA adjacency cubes:
  - ORC < 0: bridge between clusters. Cut the edge.
  - ORC >= 0: cohesive link inside a cluster. Keep the edge.
  - ORC is NaN: no evidence to cut. Keep the edge.

Reads vr_adj_cube_{base}_w{w}_q{q}.npy from R03-0_TDA_filtered/ and
ricci_cube_{base}_w{w}_q{q}.npy from R04-0_ORC_raw/.
Writes vr_adj_cube_{base}_w{w}_q{q}.npy to R05-0_post_ORC_surgery/.
"""

import argparse
import os
import time

import numpy as np

from pipeline_common import parse_w_q_files, ricci_filename


def perform_orc_surgery(tda_dir="Data/R03-0_TDA_filtered", orc_dir="Data/R04-0_ORC_raw",
                        output_dir="Data/R05-0_post_ORC_surgery"):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 70)
    print("  ORC Surgery: Cutting Edges with Negative Curvature")
    print(f"  Input adjacency:  {tda_dir}/")
    print(f"  Input curvature:  {orc_dir}/")
    print(f"  Output:           {output_dir}/")
    print("=" * 70)

    entries = parse_w_q_files(tda_dir, prefix="vr_adj_cube", suffix=".npy")
    if not entries:
        print("No q-filtered blocks found.")
        return

    for e in entries:
        base, w, q = e["base"], e["w"], e["q"]
        adj_file = e["path"]
        ricci_file = os.path.join(orc_dir, ricci_filename(base, w, q))
        output_file = os.path.join(output_dir, os.path.basename(adj_file))

        if not os.path.exists(ricci_file):
            raise SystemExit(
                f"{base} w={w}, q={q:g}: Curvature missing ({ricci_file}). "
                "Run 04-0 and 04-b first."
            )

        t0 = time.time()
        adj_cube = np.load(adj_file)
        ricci_cube = np.load(ricci_file)
        if adj_cube.shape != ricci_cube.shape:
            raise SystemExit(
                f"{base} w={w}, q={q:g}: Shape mismatch "
                f"{adj_cube.shape} != {ricci_cube.shape}. Run 04-0 and 04-b first."
            )

        T, N, _ = adj_cube.shape
        original_edges_per_day = np.array(
            [np.sum(np.triu(adj_cube[t]) > 0) for t in range(T)]
        )
        total_original = int(np.sum(original_edges_per_day))
        if total_original == 0:
            np.save(output_file, adj_cube)
            print(f"  {base} w={w}, q={q:g}: No edges to cut. Copied directly.")
            continue

        cut_mask = ricci_cube < 0
        adj_cube[cut_mask] = 0
        diag_idx = np.arange(N)
        adj_cube[:, diag_idx, diag_idx] = 0

        remaining_edges_per_day = np.array(
            [np.sum(np.triu(adj_cube[t]) > 0) for t in range(T)]
        )
        total_remaining = int(np.sum(remaining_edges_per_day))
        total_cut = total_original - total_remaining
        np.save(output_file, adj_cube)

        pct_cut = 100 * total_cut / total_original if total_original > 0 else 0
        print(
            f"  {base} w={w}, q={q:g}: {total_original:,} total edges -> "
            f"CUT {total_cut:,} ({pct_cut:.1f}%) -> Remaining {total_remaining:,} "
            f"[{time.time() - t0:.1f}s]"
        )
        print(
            f"         Avg edges/day: {np.mean(original_edges_per_day):.1f} -> "
            f"{np.mean(remaining_edges_per_day):.1f}"
        )

    print("\n" + "=" * 70)
    print("  ORC Surgery complete!")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ORC surgery on q-filtered graphs")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    parser.add_argument("--orc-dir", default="Data/R04-0_ORC_raw")
    parser.add_argument("--output-dir", default="Data/R05-0_post_ORC_surgery")
    args = parser.parse_args()
    perform_orc_surgery(tda_dir=args.tda_dir, orc_dir=args.orc_dir,
                        output_dir=args.output_dir)
