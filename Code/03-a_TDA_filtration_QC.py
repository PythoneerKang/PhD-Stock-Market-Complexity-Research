#!/usr/bin/env python3
"""
Quality Control & Visualization for q-Filtered TDA Adjacency Cubes
==================================================================
1. Verifies mathematical properties (values 0/1, symmetric, diagonal 0).
2. Calculates edge density time series for every (w, q) file.
3. Reports mean daily correlation threshold and j from q_thresholds metadata.
4. Generates plots:
   - Edge density over time for all windows and q values
   - Adjacency matrix snapshots at the peak-connectivity day for the largest w
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pipeline_common import parse_w_q_files, thresholds_filename


COLORS = {35: "#1f77b4", 70: "#ff7f0e", 120: "#2ca02c", 180: "#d62728"}
Q_LINESTYLES = ["-", "--", ":", "-."]


def qc_and_plot_tda(data_dir="Data/R02-0_IQD_data", tda_dir="Data/R03-0_TDA_filtered"):
    entries = parse_w_q_files(tda_dir, prefix="vr_adj_cube", suffix=".npy")
    if not entries:
        print(f"No q-filtered VR adjacency cubes found in {tda_dir}/")
        return

    bases = sorted({e["base"] for e in entries})
    plot_dir = os.path.join(tda_dir, "qc_plots")
    os.makedirs(plot_dir, exist_ok=True)

    for base_name in bases:
        print("\n" + "=" * 70)
        print(f"  QC & Visualization: {base_name}")
        print("=" * 70)

        dates_file = os.path.join(data_dir, f"metadata_dates_{base_name}.csv")
        dates_df = None
        if os.path.exists(dates_file):
            dates_df = pd.read_csv(dates_file)
        else:
            print("  WARNING: Metadata dates file missing. Skipping plots.")

        base_entries = [e for e in entries if e["base"] == base_name]
        base_entries.sort(key=lambda e: (e["w"], e["q"]))

        densities = {}
        expected_shape = None
        all_pass = True
        qs = sorted({e["q"] for e in base_entries})
        q_style = {q: Q_LINESTYLES[i % len(Q_LINESTYLES)] for i, q in enumerate(qs)}

        for e in base_entries:
            w, q = e["w"], e["q"]
            fname = e["path"]
            adj = np.load(fname, mmap_mode="r")
            if adj.ndim != 3 or adj.shape[1] != adj.shape[2]:
                print(f"  w={w}, q={q}: Invalid cube shape {adj.shape}. FAIL")
                all_pass = False
                continue

            T, N, _ = adj.shape
            if expected_shape is None:
                expected_shape = (T, N)
            elif (T, N) != expected_shape:
                print(f"  w={w}, q={q}: Shape {adj.shape} does not match {expected_shape}. FAIL")
                all_pass = False
                continue

            mean_th, mean_j = np.nan, np.nan
            meta = os.path.join(tda_dir, thresholds_filename(base_name, w, q))
            if os.path.exists(meta):
                meta_df = pd.read_csv(meta)
                mean_th = meta_df["corr_threshold"].mean()
                mean_j = meta_df["j"].mean()

            passed = True
            if adj.dtype != np.int8:
                passed = False
            if not np.isin(adj, [0, 1]).all():
                passed = False
            if not np.array_equal(adj, np.swapaxes(adj, 1, 2)):
                passed = False
            if not np.all(np.diagonal(adj, axis1=1, axis2=2) == 0):
                passed = False

            max_edges = N * (N - 1) / 2
            if max_edges == 0:
                print(f"  w={w}, q={q}: Too few stocks for density. FAIL")
                all_pass = False
                continue

            edges_per_day = np.count_nonzero(np.triu(adj, k=1), axis=(1, 2))
            density_per_day = edges_per_day / max_edges
            densities[(w, q)] = density_per_day

            status = "PASS" if passed else "FAIL"
            if not passed:
                all_pass = False
            print(
                f"  w={w:>3d}, q={q:<6g} (mean C≥{mean_th:.3f}, mean j={mean_j:.3f}): "
                f"{status} | Avg Density: {np.mean(density_per_day):.4f}"
            )

        if not all_pass:
            print("\n  Mathematical QC FAILED. Check data generation.")
            continue
        print("\n  All mathematical properties verified correctly.")

        if dates_df is None or not densities:
            continue

        dates = pd.to_datetime(dates_df["dlycaldt"])
        n_days = len(dates)
        if any(len(dens) != n_days for dens in densities.values()):
            print("  WARNING: Metadata dates do not match cube length. Skipping plots.")
            continue

        # PLOT A: density time series for all (w, q)
        fig, ax = plt.subplots(figsize=(14, 5))
        for (w, q), dens in sorted(densities.items()):
            ax.plot(
                dates, dens,
                color=COLORS.get(w),
                linestyle=q_style[q],
                linewidth=0.8, alpha=0.8,
                label=f"w={w}, q={q:g}",
            )
        ax.set_title(f"Market Topology Density Over Time — {base_name}")
        ax.set_ylabel("Edge Density (Fraction of Connected Pairs)")
        ax.set_xlabel("Date")
        ax.legend(loc="upper left", ncol=2, fontsize=8)
        ax.set_ylim(bottom=0)
        plt.tight_layout()
        plot1_file = os.path.join(plot_dir, f"qc_density_{base_name}.pdf")
        plt.savefig(plot1_file, bbox_inches="tight")
        print(f"  Saved density time series: {plot1_file}")
        plt.close()

        # PLOT B: snapshots for the largest available w, one panel per q
        peak_w = max(w for (w, _) in densities)
        peak_q = sorted(q for (w, q) in densities if w == peak_w)[0]
        peak_idx = int(np.argmax(densities[(peak_w, peak_q)]))
        peak_date = dates.iloc[peak_idx].strftime("%Y-%m-%d")
        available = sorted((w, q) for (w, q) in densities if w == peak_w)

        n_plots = len(available)
        fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5), squeeze=False)
        axes = axes.flatten()
        for ax_idx, (w, q) in enumerate(available):
            adj = np.load(
                os.path.join(tda_dir, f"vr_adj_cube_{base_name}_w{w}_q{q:g}.npy"),
                mmap_mode="r",
            )
            axes[ax_idx].imshow(adj[peak_idx], cmap="Greys", interpolation="none", aspect="equal")
            axes[ax_idx].set_title(
                f"w={w}, q={q:g}\nDensity: {densities[(w, q)][peak_idx]:.3f}", fontsize=10
            )
            axes[ax_idx].set_xlabel("Stock Index")
            axes[ax_idx].set_ylabel("Stock Index")
        fig.suptitle(
            f"VR Adjacency Matrices on {peak_date} (Peak Connectivity)\n{base_name}",
            fontsize=14, fontweight="bold",
        )
        plt.tight_layout()
        plot2_file = os.path.join(plot_dir, f"qc_adjacency_snapshot_{base_name}.pdf")
        plt.savefig(plot2_file, bbox_inches="tight")
        print(f"  Saved adjacency snapshots: {plot2_file}")
        plt.close()

    print("\nQC and Plotting complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QC for q-filtered TDA cubes")
    parser.add_argument("--data-dir", default="Data/R02-0_IQD_data")
    parser.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
    args = parser.parse_args()
    qc_and_plot_tda(data_dir=args.data_dir, tda_dir=args.tda_dir)
