#!/usr/bin/env python3
"""
Temporal Cascade Map Generator (CORRECTED Logic)
==================================================
Strictly follows the split/merge logic to define core cascades, then propagates
lineages along 1-to-1 continuations.

Reads post-ORC q-filtered adjacency cubes named vr_adj_cube_{base}_w{w}_q{q}.npy
and writes cascade_map_{base}_w{w}_q{q}.npy to output_dir.
"""

import argparse
import os
import sys
import time
from collections import deque

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from pipeline_common import cascade_filename, parse_w_q_files


def generate_maps(data_dir="Data/R05-0_post_ORC_surgery", output_dir="Data/R_optional_cascade_maps", alpha=0.1):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 70)
    print("  Temporal Cascade Map Generator (Corrected Split/Merge Logic)")
    print("=" * 70)

    entries = parse_w_q_files(data_dir, prefix="vr_adj_cube", suffix=".npy")
    if not entries:
        print(f"No q-filtered post-ORC cubes found in {data_dir}/")
        return

    for e in entries:
        base_name, w, q = e["base"], e["w"], e["q"]
        f = e["path"]
        out_file = os.path.join(output_dir, cascade_filename(base_name, w, q))
        if os.path.exists(out_file):
            print(f"  Already exists: {os.path.basename(out_file)}")
            continue

        t0 = time.time()
        print(f"  Processing {base_name} (w={w}, q={q:g})...")
        adj_cube = np.load(f, mmap_mode="r")
        T, N, _ = adj_cube.shape

        clusters = []
        membership_matrices = []
        K = []

        print("    Extracting daily spatial components...")
        for t in range(T):
            adj = adj_cube[t]
            graph = csr_matrix(adj)
            n_components, labels = connected_components(
                csgraph=graph, directed=False, return_labels=True
            )
            daily_clusters = [[] for _ in range(n_components)]
            rows, cols = [], []
            for node_id, comp_id in enumerate(labels):
                daily_clusters[comp_id].append(node_id)
                rows.append(comp_id)
                cols.append(node_id)
            clusters.append(daily_clusters)
            K.append(n_components)
            S_t = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_components, N))
            membership_matrices.append(S_t)

        min_cluster_size = float("inf")
        for t in range(T):
            for k in range(K[t]):
                if len(clusters[t][k]) < min_cluster_size:
                    min_cluster_size = len(clusters[t][k])
        overlap_threshold = alpha * min_cluster_size

        offsets = np.cumsum([0] + K)
        total_clusters = offsets[-1]
        cascade_ids = np.full(total_clusters, -1, dtype=np.int32)

        print("    Identifying splits, merges, and 1-to-1 continuations...")
        one_to_one_edges = []
        core_graph_rows, core_graph_cols = [], []

        for t in range(T - 1):
            overlap_sizes = membership_matrices[t].dot(membership_matrices[t + 1].T)
            k_indices, l_indices = (overlap_sizes > overlap_threshold).nonzero()

            k_event_counts = np.zeros(K[t], dtype=int)
            l_event_counts = np.zeros(K[t + 1], dtype=int)
            for k, l in zip(k_indices, l_indices):
                k_event_counts[k] += 1
                l_event_counts[l] += 1

            for k, l in zip(k_indices, l_indices):
                is_split = k_event_counts[k] > 1
                is_merge = l_event_counts[l] > 1
                global_k = offsets[t] + k
                global_l = offsets[t + 1] + l
                if is_split or is_merge:
                    core_graph_rows.extend([global_k, global_l])
                    core_graph_cols.extend([global_l, global_k])
                else:
                    one_to_one_edges.append((global_k, global_l))

        print("    Finding core cascades...")
        if len(core_graph_rows) > 0:
            core_graph = csr_matrix(
                (np.ones(len(core_graph_rows)), (core_graph_rows, core_graph_cols)),
                shape=(total_clusters, total_clusters),
            )
            n_core, core_labels = connected_components(
                csgraph=core_graph, directed=False, return_labels=True
            )
        else:
            core_labels = np.arange(total_clusters)
            n_core = total_clusters

        current_id = 0
        core_id_map = {}
        for i in range(total_clusters):
            if core_labels[i] not in core_id_map:
                core_id_map[core_labels[i]] = current_id
                current_id += 1
            cascade_ids[i] = core_id_map[core_labels[i]]
        print(f"    Found {current_id} core event cascades.")

        print("    Propagating lineages along stable paths...")
        adj_1to1 = {i: [] for i in range(total_clusters)}
        for u, v in one_to_one_edges:
            adj_1to1[u].append(v)
            adj_1to1[v].append(u)
        visited_propagation = set()
        for node in range(total_clusters):
            if cascade_ids[node] != -1 and node not in visited_propagation:
                queue = deque([node])
                visited_propagation.add(node)
                while queue:
                    curr = queue.popleft()
                    for neighbor in adj_1to1[curr]:
                        if neighbor not in visited_propagation:
                            cascade_ids[neighbor] = cascade_ids[curr]
                            visited_propagation.add(neighbor)
                            queue.append(neighbor)

        unassigned_offset = current_id
        for i in range(total_clusters):
            if cascade_ids[i] == -1:
                cascade_ids[i] = unassigned_offset + i

        print("    Mapping IDs back to stocks...")
        cascade_map = np.full((T, N), -1, dtype=np.int32)
        for t in range(T):
            for k in range(K[t]):
                global_id = offsets[t] + k
                c_id = cascade_ids[global_id]
                nodes = clusters[t][k]
                cascade_map[t, nodes] = c_id
        np.save(out_file, cascade_map)
        print(f"    ✓ Saved {os.path.basename(out_file)} [{time.time() - t0:.1f}s]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate temporal cascade maps")
    parser.add_argument("--data-dir", default="Data/R05-0_post_ORC_surgery")
    parser.add_argument("--output-dir", default="Data/R_optional_cascade_maps")
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()
    generate_maps(data_dir=args.data_dir, output_dir=args.output_dir, alpha=args.alpha)
