#!/usr/bin/env python3
"""
Export Community Data for R ggalluvial
======================================
Loops through all major market crashes, extracts ORC surgery communities, 
calculates Jaccard lineage colors, and exports flat CSV files for R.
"""

import numpy as np
import pandas as pd
import networkx as nx
import os
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from collections import Counter

# ── Configuration ──
W, Q = 35, 0.01
TDA_DIR = "Data/R03-0_TDA_filtered"
ORC_DIR = "Data/R04-0_ORC_raw"
OUTPUT_DIR = "Data/R05-b_alluvial"
JACCARD_THRESHOLD = 0.5

# ── Define All Historical Crashes ──
EVENTS = [
    {"name": "1987_Black_Monday", "start": "1987-08-01", "end": "1987-12-31", "block": "1987"},
    {"name": "2000_Dot_Com_Bubble", "start": "2000-02-01", "end": "2000-07-31", "block": "2000"},
    {"name": "2001_9-11_Attacks", "start": "2001-08-01", "end": "2001-12-31", "block": "2001"},
    {"name": "2008_Financial_Crisis", "start": "2008-08-01", "end": "2008-12-31", "block": "2008"},
    {"name": "2019_Trade_War", "start": "2019-08-26", "end": "2019-10-28", "block": "2019"},
    {"name": "2020_COVID_Crash", "start": "2020-02-01", "end": "2020-06-30", "block": "2020"},
    {"name": "2025_Liberation_Day", "start": "2025-03-01", "end": "2025-06-30", "block": "2025"},
]

def get_communities_for_day(day_idx, adj_cube, ricci_cube):
    adj = adj_cube[day_idx]
    orc = ricci_cube[day_idx]
    G_full = nx.from_numpy_array(adj)
    for u, v in G_full.edges():
        G_full[u][v]['orc'] = orc[u, v]
    G_full.remove_nodes_from(list(nx.isolates(G_full)))
    if G_full.number_of_nodes() == 0: return []
    neg_edges = [(u, v) for u, v, d in G_full.edges(data=True) if d.get('orc', 0) < 0]
    G_surgery = G_full.copy()
    G_surgery.remove_edges_from(neg_edges)
    components = list(nx.connected_components(G_surgery))
    return [c for c in components if len(c) >= 2]

def compute_jaccard(set1, set2):
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return intersection / union if union > 0 else 0.0

def process_event(event):
    event_name = event["name"]
    base = f"sp500_daily_ciz_{event['block']}"
    adj_file = os.path.join(TDA_DIR, f"vr_adj_cube_{base}_w{W}_q{Q:g}.npy")
    orc_file = os.path.join(ORC_DIR, f"ricci_cube_{base}_w{W}_q{Q:g}.npy")
    dates_file = f"metadata_dates_{base}.csv"
    meta_file = f"metadata_stocks_{base}.csv"
    
    if not os.path.exists(dates_file): dates_file = os.path.join("Data/R02-0_IQD_data", dates_file)
    if not os.path.exists(meta_file): meta_file = os.path.join("Data/R02-0_IQD_data", meta_file)
        
    if (not os.path.exists(adj_file) or not os.path.exists(orc_file)
            or not os.path.exists(meta_file) or not os.path.exists(dates_file)):
        print(f"  Missing data for {event_name}. Skipping.")
        return
        
    print(f"\n{'='*70}")
    print(f"  Processing: {event_name}")
    print(f"{'='*70}")

    # Memory-map the full cubes; only selected days are needed.
    adj_cube = np.load(adj_file, mmap_mode='r')
    ricci_cube = np.load(orc_file, mmap_mode='r')
    dates_df = pd.read_csv(dates_file)
    dates = pd.to_datetime(dates_df['dlycaldt'])
    stock_meta = pd.read_csv(meta_file)
    
    target_start = pd.Timestamp(event['start'])
    target_end = pd.Timestamp(event['end'])
    mask = (dates >= target_start) & (dates <= target_end)
    trading_days_in_range = dates[mask]
    TIME_POINTS = [str(d.date()) for d in trading_days_in_range]
    
    if not TIME_POINTS:
        print("  No trading days found in the specified range!")
        return

    # ── STEP 1: Extract & Sort Communities ──
    timeline_communities = []
    for date_str in TIME_POINTS:
        target_date = pd.Timestamp(date_str)
        day_idx = dates.searchsorted(target_date)
        if day_idx >= len(dates): day_idx = len(dates) - 1
        communities = get_communities_for_day(day_idx, adj_cube, ricci_cube)
        communities = sorted(communities, key=len, reverse=True)[:10]
        timeline_communities.append(communities)

    # ── STEP 2: Assign Colors based on Lineage ──
    cmap1 = plt.cm.tab20(np.arange(20))
    cmap2 = plt.cm.tab20b(np.arange(20))
    cmap3 = plt.cm.tab20c(np.arange(20))
    color_palette = [mcolors.to_hex(c) for c in np.vstack([cmap1, cmap2, cmap3])]
    
    next_color_idx = 0
    node_colors = {}
    
    for t, communities in enumerate(timeline_communities):
        for c_idx, comm in enumerate(communities):
            assigned_color = None
            if t > 0:
                best_jaccard, best_color = 0, None
                for prev_c_idx, prev_comm in enumerate(timeline_communities[t-1]):
                    j = compute_jaccard(comm, prev_comm)
                    if j > best_jaccard:
                        best_jaccard = j
                        best_color = node_colors.get((t-1, prev_c_idx))
                if best_jaccard >= JACCARD_THRESHOLD and best_color:
                    assigned_color = best_color
            if not assigned_color:
                assigned_color = color_palette[next_color_idx % len(color_palette)]
                next_color_idx += 1
            node_colors[(t, c_idx)] = assigned_color

    # ── STEP 3: Calculate Links & Identify Orphans ──
    node_ids = {}
    for t, communities in enumerate(timeline_communities):
        for c_idx, comm in enumerate(communities):
            node_ids[(t, c_idx)] = len(node_ids)

    links_source, links_target = [], []
    for t in range(len(timeline_communities) - 1):
        for i, comm_i in enumerate(timeline_communities[t]):
            for j, comm_j in enumerate(timeline_communities[t+1]):
                if len(comm_i.intersection(comm_j)) >= 2:
                    links_source.append(node_ids[(t, i)])
                    links_target.append(node_ids[(t+1, j)])

    link_participation = Counter(links_source) + Counter(links_target)

    # ── STEP 4: Export Data to CSV for R ──
    import csv
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_filename = os.path.join(OUTPUT_DIR, f"alluvial_data_{event_name}.csv")
    
    with open(csv_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Date', 'Cluster', 'Stock_Index', 'Lineage_ID', 'Lineage_Color', 'Stock_Name'])
        
        for t, communities in enumerate(timeline_communities):
            date_str = TIME_POINTS[t]
            
            for c_idx, comm in enumerate(communities):
                old_id = node_ids[(t, c_idx)]
                if link_participation.get(old_id, 0) == 0: continue # Skip orphans
                
                cluster_name = f"C{c_idx + 1}"
                color_hex = mcolors.to_hex(node_colors[(t, c_idx)])
                lineage_id = f"Lineage_{color_hex}"
                
                for stock_idx in comm:
                    row = stock_meta.iloc[stock_idx]
                    name = str(row.get('company_name', ''))
                    if not name or name == 'nan' or name == 'None': name = str(row.get('comnam', ''))
                    short_name = name.split('.')[0].split(',')[0].split(' - ')[0][:15].strip()
                    if not short_name or short_name == 'nan': short_name = f"Stock_{stock_idx}"
                    writer.writerow([date_str, cluster_name, stock_idx, lineage_id, color_hex, short_name])
                    
    print(f"  ✓ Saved {csv_filename}")

if __name__ == "__main__":
    for event in EVENTS:
        process_event(event)
    print("\n🎉 All CSV exports complete!")