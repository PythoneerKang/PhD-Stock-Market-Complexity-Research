#!/usr/bin/env python3
"""
Temporal Cascade Visualizer (Updated for Corrected Logic)
==========================================================
Generates visual and textual summaries of the temporal cascades.
 1. A Heatmap where multi-stock communities are grouped and colored, 
    and singletons are pushed to the edge in gray.
 2. A detailed printout/CSV of stock names belonging to meaningful 
    cascades (filters out isolated singletons).
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import argparse

def load_metadata(base_name, data_dir="Data/R02-0_IQD_data"):
    date_file = os.path.join(data_dir, f"metadata_dates_{base_name}.csv")
    stock_file = os.path.join(data_dir, f"metadata_stocks_{base_name}.csv")
    
    if not os.path.exists(date_file) or not os.path.exists(stock_file):
        print("  [WARNING] Metadata files not found. Using integer indices instead of names.")
        return None, None
        
    dates_df = pd.read_csv(date_file)
    dates_df['dlycaldt'] = pd.to_datetime(dates_df['dlycaldt'])
    dates = dates_df['dlycaldt'].values
    
    stocks_df = pd.read_csv(stock_file)
    stock_names = dict(zip(stocks_df['matrix_index'], stocks_df['company_name']))
    
    return dates, stock_names

def visualize_cascade_window(base_name, cascade_map, dates, stock_names, w, q, target_date_str, output_dir):
    target_date = np.datetime64(pd.to_datetime(target_date_str))
    if dates is None:
        t_target = cascade_map.shape[0] // 2
    else:
        t_target = np.argmin(np.abs(dates - target_date))
    
    T, N = cascade_map.shape
    t_start = max(0, t_target - 30)
    t_end = min(T, t_target + 30)
    
    window_map = cascade_map[t_start:t_end, :]
    
    # --- SMART SORTING (FIXED) ---
    # Sort by community size descending, then by ID ascending
    day0_ids = window_map[0]
    unique_ids, counts = np.unique(day0_ids, return_counts=True)
    id_to_size = dict(zip(unique_ids, counts))
    
    # Create arrays for sorting
    stock_sizes = np.array([id_to_size.get(cid, 0) for cid in day0_ids])
    
    # np.lexsort sorts by the last key first, then the second to last, etc.
    # We sort by -stock_sizes (descending) first, then day0_ids (ascending)
    sort_idx = np.lexsort((day0_ids, -stock_sizes))
    
    window_map_sorted = window_map[:, sort_idx]
    
    # Plotting
    fig, ax = plt.subplots(figsize=(20, 10))
    
    # For better visual clarity, map IDs to sequential integers based on sort order
    # and separate singletons
    id_map = {}
    current_color_idx = 0
    # Iterate unique IDs sorted by size descending
    for cid in unique_ids[np.argsort(-counts)]:
        if id_to_size[cid] > 1:
            id_map[cid] = current_color_idx
            current_color_idx += 1
        else:
            id_map[cid] = -1 # Mark singletons
            
    mapped_window = np.vectorize(lambda x: id_map.get(x, -1))(window_map_sorted)
    
    cmap = plt.get_cmap('tab20', max(1, current_color_idx + 1))
    
    # Plot singletons as gray background (0), communities as colors (1+)
    # We add 1 to the mapped values so -1 becomes 0 (gray), and colors start at 1
    im = ax.imshow(mapped_window + 1, aspect='auto', cmap=cmap, interpolation='nearest', vmin=0)
    
    # Y-axis (Dates)
    if dates is not None:
        y_labels = [pd.Timestamp(dates[t_start + i]).strftime('%Y-%m-%d') if i % 5 == 0 else '' for i in range(t_end - t_start)]
        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_ylabel('Trading Days')
    
    # X-axis (Stocks)
    num_labels = 10
    x_ticks = np.linspace(0, N-1, num_labels, dtype=int)
    if stock_names is not None:
        x_labels = []
        for i in x_ticks:
            raw_name = stock_names.get(int(sort_idx[i]), f"Stock {sort_idx[i]}")
            name = str(raw_name) if raw_name is not None else f"Stock {sort_idx[i]}"
            if name.lower() == 'nan' or not name:
                name = f"Stock {sort_idx[i]}"
            x_labels.append(name[:15] + '...' if len(name) > 15 else name)
    else:
        x_labels = [f"Stock {sort_idx[i]}" for i in x_ticks]
        
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
    ax.set_xlabel('Stocks (Sorted by Community Size)')
    
    date_str = pd.Timestamp(dates[t_target]).strftime('%Y-%m-%d') if dates is not None else f"Day {t_target}"
    ax.set_title(f'Temporal Cascade Membership (w={w}, q={q:g})\nWindow around {date_str}', fontsize=14)
    
    plt.colorbar(im, ax=ax, label='Community ID (Gray = Isolated Singletons)', shrink=0.5)
    plt.tight_layout()
    
    out_path = os.path.join(output_dir, f"cascade_heatmap_{base_name}_w{w}_q{q:g}.pdf")
    plt.savefig(out_path)
    plt.close()
    print(f"  ✅ Saved heatmap: {out_path}")

def export_cascade_day(base_name, cascade_map, dates, stock_names, w, q, target_date_str, output_dir):
    target_date = np.datetime64(pd.to_datetime(target_date_str))
    if dates is None:
        t_target = cascade_map.shape[0] // 2
    else:
        t_target = np.argmin(np.abs(dates - target_date))
        
    date_str = pd.Timestamp(dates[t_target]).strftime('%Y-%m-%d') if dates is not None else f"Day {t_target}"
    
    day_cascades = cascade_map[t_target]
    unique_cascades, counts = np.unique(day_cascades, return_counts=True)
    
    # Sort by size descending
    sort_order = np.argsort(-counts)
    unique_cascades = unique_cascades[sort_order]
    counts = counts[sort_order]
    
    print(f"\n{'='*70}")
    print(f"  Cascade Composition on {date_str} (w={w}, q={q:g})")
    print(f"{'='*70}")
    
    csv_rows = []
    singleton_count = 0
    
    for c_id, size in zip(unique_cascades, counts):
        stock_indices = np.where(day_cascades == c_id)[0]
        
        if stock_names is not None:
            names = [stock_names.get(idx, f"Stock_{idx}") for idx in stock_indices]
        else:
            names = [f"Stock_{idx}" for idx in stock_indices]
            
        # Only print communities of size >= 2 to console
        if size > 1:
            if len(names) > 5:
                print(f"  Community {c_id} ({size} stocks): {', '.join(names[:5])}, ...")
            else:
                print(f"  Community {c_id} ({size} stocks): {', '.join(names)}")
        else:
            singleton_count += 1
            
        # Save all to CSV (but mark singletons)
        for name in names:
            csv_rows.append({'Date': date_str, 'Cascade_ID': c_id, 'Size': size, 'Stock_Name': name, 'Is_Singleton': size == 1})
            
    print(f"  ... plus {singleton_count} isolated singletons.")
    
    csv_path = os.path.join(output_dir, f"cascade_composition_{base_name}_w{w}_q{q:g}.csv")
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    print(f"\n  ✅ Saved detailed composition to: {csv_path}")

def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    
    cascade_files = sorted(glob.glob(os.path.join(args.cascade_dir, f"cascade_map_*_w{args.src_w}_q{args.src_q:g}.npy")))
    if not cascade_files:
        print("No cascade maps found!"); return
        
    for cmap_file in cascade_files:
        base_name = os.path.basename(cmap_file).replace("cascade_map_", "").replace(f"_w{args.src_w}_q{args.src_q:g}.npy", "")
        
        print(f"\nProcessing Vintage: {base_name}")
        
        cascade_map = np.load(cmap_file)
        dates, stock_names = load_metadata(base_name, data_dir=args.data_dir)
        
        visualize_cascade_window(
            base_name, cascade_map, dates, stock_names, 
            args.src_w, args.src_q, args.date, args.output_dir
        )
        
        export_cascade_day(
            base_name, cascade_map, dates, stock_names, 
            args.src_w, args.src_q, args.date, args.output_dir
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Temporal Cascade Visualizer")
    parser.add_argument('--data_dir', type=str, default='Data/R02-0_IQD_data', help='Dir with metadata CSVs from Step 2')
    parser.add_argument('--cascade_dir', type=str, default='Data/R_optional_cascade_maps', help='Dir with cascade NPY maps')
    parser.add_argument('--output_dir', type=str, default='Data/R_optional_cascade_visuals')
    parser.add_argument('--src_w', type=int, default=35)
    parser.add_argument('--src_q', type=float, default=0.01, help='Pair fraction q used for the cascade map')
    parser.add_argument('--date', type=str, default='2020-03-15', help='Target date to visualize and list stocks (YYYY-MM-DD)')
    
    args = parser.parse_args()
    main(args)