#!/usr/bin/env python3
"""
Side-by-Side Network Topology Snapshot: Static Threshold vs. Adaptive q-Filtering
=================================================================================
Visualizes the actual graph topology (clusters, bridges, and isolated nodes)
on a specific crisis date (e.g., 2020-03-16 or 2008-10-16) with stock ticker labels
and clean 10-sector industry coloring.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

# --- Configuration ---
CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = os.path.dirname(CODE_DIR)
IQD_DIR = os.path.join(BASE_DIR, "Data/R02-0_IQD_data")
TDA_DIR = os.path.join(BASE_DIR, "Data/R03-0_TDA_filtered")

YEAR = 2020
TARGET_DATE = "2020-03-16"   # Peak COVID-19 crash day (or use "2008-10-16" for 2008)
WINDOW = 120                 # w=120 or w=180
TARGET_Q = 0.01              # Top 1% edges
CALIBRATION_YEAR = 2017      # Calm year used to set the static cutoff
LABELS_PER_CLUSTER = 2       # Label top 2 hub stocks in each distinct cluster
MAX_TOTAL_LABELS = 30        # Cap total labels so the plot stays clean

OUT_FILE = os.path.join(BASE_DIR, "Data", "miscellaneous", f"topology_snapshot_labeled_{TARGET_DATE}_w{WINDOW}_q{TARGET_Q}.png")


def sic_to_sector(sic):
    """Map 4-digit SIC code to 10 broad standard industry divisions."""
    try:
        code = int(float(sic))
    except (ValueError, TypeError):
        return "Other"
    if 100 <= code <= 999:
        return "Agriculture"
    elif 1000 <= code <= 1499:
        return "Mining & Energy"
    elif 1500 <= code <= 1799:
        return "Construction"
    elif 2000 <= code <= 3999:
        return "Manufacturing"
    elif 4000 <= code <= 4999:
        return "Transport & Utilities"
    elif 5000 <= code <= 5199:
        return "Wholesale Trade"
    elif 5200 <= code <= 5999:
        return "Retail Trade"
    elif 6000 <= code <= 6799:
        return "Finance & Real Estate"
    elif 7000 <= code <= 8999:
        return "Services & Tech"
    elif 9000 <= code <= 9999:
        return "Public Admin"
    return "Other"


def get_calm_static_threshold(cal_year, w, q):
    """Find the median correlation threshold in a calm year (2017) to use as the static cutoff."""
    iqd_path = os.path.join(IQD_DIR, f"iqd_cube_sp500_daily_ciz_{cal_year}_w{w}.npy")
    cube = np.load(iqd_path, mmap_mode="r")
    T, N, _ = cube.shape
    iu = np.triu_indices(N, 1)
    daily_ths = []
    for t in range(T):
        vals = cube[t][iu]
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            s = np.sort(vals)
            idx = min(vals.size - 1, int(np.floor((1.0 - q) * (vals.size - 1))))
            daily_ths.append(s[idx])
    return float(np.median(daily_ths))


def get_day_index(year, target_date):
    meta_path = os.path.join(IQD_DIR, f"metadata_dates_sp500_daily_ciz_{year}.csv")
    df = pd.read_csv(meta_path)
    matches = df.index[df["dlycaldt"].astype(str) == target_date].tolist()
    if not matches:
        raise ValueError(f"Date {target_date} not found in {meta_path}")
    return int(matches[0])


def load_stock_metadata(year, n_nodes):
    """Load stock tickers/labels and mapped industry sector colors from metadata CSV."""
    stock_meta = os.path.join(IQD_DIR, f"metadata_stocks_sp500_daily_ciz_{year}.csv")
    labels = [str(i) for i in range(n_nodes)]
    node_colors = None
    color_map = None

    if not os.path.exists(stock_meta):
        return labels, node_colors, color_map

    df = pd.read_csv(stock_meta)
    if len(df) != n_nodes:
        return labels, node_colors, color_map

    for label_col in ["ticker", "tic", "symbol", "tsymbol", "permno"]:
        if label_col in df.columns:
            labels = df[label_col].fillna("").astype(str).tolist()
            break

    if "gsector" in df.columns or "gicdesc" in df.columns:
        col = "gsector" if "gsector" in df.columns else "gicdesc"
        sectors = df[col].fillna("Other").astype(str)
    elif "siccd" in df.columns:
        sectors = df["siccd"].apply(sic_to_sector)
    else:
        return labels, None, None

    unique_secs = sorted(sectors.unique())
    cmap = plt.get_cmap("tab10", len(unique_secs))
    color_map = {sec: cmap(i) for i, sec in enumerate(unique_secs)}
    node_colors = [color_map[s] for s in sectors]
    return labels, node_colors, color_map


def draw_graph_panel(ax, adj, active_mask, stock_labels, node_colors, title, subtitle, seed=42):
    """Build and draw a NetworkX graph with ticker labels on the given Matplotlib axis."""
    idx = np.where(active_mask)[0]
    A_sub = adj[np.ix_(idx, idx)]
    G = nx.from_numpy_array(A_sub)

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    density = (2.0 * n_edges / (n_nodes * (n_nodes - 1))) * 100.0 if n_nodes > 1 else 0.0
    comps_sorted = sorted(nx.connected_components(G), key=len, reverse=True)
    n_comps = len(comps_sorted)
    gcc_size = len(comps_sorted[0]) if n_nodes > 0 else 0

    pos = nx.spring_layout(G, k=0.38, iterations=70, seed=seed)

    if node_colors is not None:
        colors = [node_colors[i] for i in idx]
    else:
        comp_map = {}
        for cid, comp in enumerate(comps_sorted):
            for node in comp:
                comp_map[node] = cid
        cmap = plt.get_cmap("tab20", max(1, min(20, n_comps)))
        colors = [cmap(comp_map[n] % 20) if G.degree(n) > 0 else "#cccccc" for n in G.nodes()]

    degrees = np.array([G.degree(n) for n in G.nodes()])
    node_sizes = 22 + 1.8 * np.sqrt(degrees)

    edge_alpha = 0.04 if n_edges > 5000 else 0.25
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=edge_alpha, width=0.5, edge_color="#444444")
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=colors, node_size=node_sizes,
        edgecolors="black", linewidths=0.35, alpha=0.92
    )

    # Select top hub tickers in each distinct cluster (ordered largest cluster first)
    nodes_to_label = []
    for comp in comps_sorted:
        connected_members = [n for n in comp if G.degree(n) > 0]
        if not connected_members:
            continue
        top_members = sorted(connected_members, key=lambda n: G.degree(n), reverse=True)[:LABELS_PER_CLUSTER]
        nodes_to_label.extend(top_members)
        if len(nodes_to_label) >= MAX_TOTAL_LABELS:
            break

    for node in nodes_to_label[:MAX_TOTAL_LABELS]:
        text = stock_labels[idx[node]]
        if not text:
            continue
        x, y = pos[node]
        ax.text(
            x, y + 0.025, text,
            fontsize=6.5, fontweight="bold", color="#111111",
            ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75),
            zorder=5
        )

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    stats_text = (
        f"{subtitle}\n"
        f"Edges: {n_edges:,} ({density:.2f}% density) | "
        f"Components: {n_comps} | Giant Cluster: {gcc_size}/{n_nodes} stocks"
    )
    ax.text(
        0.5, -0.04, stats_text, transform=ax.transAxes,
        ha="center", va="top", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7f7f7", edgecolor="#cccccc")
    )
    ax.axis("off")


def main():
    t_idx = get_day_index(YEAR, TARGET_DATE)
    static_th = get_calm_static_threshold(CALIBRATION_YEAR, WINDOW, TARGET_Q)

    iqd_path = os.path.join(IQD_DIR, f"iqd_cube_sp500_daily_ciz_{YEAR}_w{WINDOW}.npy")
    q_adj_path = os.path.join(TDA_DIR, f"vr_adj_cube_sp500_daily_ciz_{YEAR}_w{WINDOW}_q{TARGET_Q}.npy")

    C = np.asarray(np.load(iqd_path, mmap_mode="r")[t_idx])
    adj_q = np.asarray(np.load(q_adj_path, mmap_mode="r")[t_idx])
    N = C.shape[0]

    finite = np.isfinite(C)
    np.fill_diagonal(finite, False)
    active_mask = finite.sum(axis=1) > 0

    adj_static = (finite & (C >= static_th)).astype(np.int8)

    active_corrs = C[adj_q > 0]
    effective_q_th = float(active_corrs.min()) if active_corrs.size > 0 else np.nan

    stock_labels, node_colors, color_map = load_stock_metadata(YEAR, N)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    plt.subplots_adjust(wspace=0.08, bottom=0.16)

    draw_graph_panel(
        axes[0], adj_static, active_mask, stock_labels, node_colors,
        title="Without q-Filtering (Static Threshold)",
        subtitle=f"Cutoff fixed at 2017 baseline (C ≥ {static_th:.3f}) → Hairball Collapse"
    )

    draw_graph_panel(
        axes[1], adj_q, active_mask, stock_labels, node_colors,
        title=f"With Adaptive q-Filtering (Top {TARGET_Q*100:.1f}%)",
        subtitle=f"Cutoff adapts to crisis regime (C ≥ {effective_q_th:.3f}) → Clusters Preserved"
    )

    if color_map is not None:
        handles = [
            plt.Line2D([0], [0], marker="o", color="w", label=sec,
                       markerfacecolor=col, markersize=7)
            for sec, col in color_map.items()
        ]
        fig.legend(
            handles=handles, loc="lower center", ncol=min(5, len(handles)),
            fontsize=8.5, frameon=True, title="Industry Sector (SIC Division)"
        )

    fig.suptitle(
        f"Market Network Topology on Crisis Day: {TARGET_DATE} (w={WINDOW})",
        fontsize=14, fontweight="bold", y=0.97
    )
    plt.savefig(OUT_FILE, dpi=300, bbox_inches="tight")
    print(f"Saved labeled network topology snapshot to: {OUT_FILE}")


if __name__ == "__main__":
    main()
