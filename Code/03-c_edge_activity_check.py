#!/usr/bin/env python3
"""03-c: share of TDA edges touching a stock with no return that day."""
import argparse, glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_common import adj_filename, load_daily_active_stocks

ap = argparse.ArgumentParser()
ap.add_argument("--tda-dir", default="Data/R03-0_TDA_filtered")
ap.add_argument("--data-dir", default="Data/R02-0_IQD_data")
ap.add_argument("--raw-dir", default="Data/R01-0_raw_data")
ap.add_argument("--out", default="Data/diagnostics/03-c_edge_activity.csv")
ap.add_argument("--q", type=float, default=0.01)
ap.add_argument("--windows", default="35,70,120,180")
a = ap.parse_args()

rows = []
for p in sorted(glob.glob(os.path.join(a.data_dir, "metadata_dates_sp500_daily_ciz_*.csv"))):
    base = os.path.basename(p)[len("metadata_dates_"):-4]
    dates = pd.read_csv(p)["dlycaldt"].astype(str).tolist()
    for w in [int(x) for x in a.windows.split(",")]:
        f = os.path.join(a.tda_dir, adj_filename(base, w, a.q))
        if not os.path.exists(f):
            continue
        adj = np.load(f, mmap_mode="r")
        T, N, _ = adj.shape
        act = load_daily_active_stocks(a.raw_dir, a.data_dir, base, N, dates)
        for t in range(T):
            e = np.triu(np.asarray(adj[t]) > 0, 1)
            bad = e & (~act[t][:, None] | ~act[t][None, :])
            rows.append((base, w, dates[t], int(e.sum()), int(bad.sum())))
df = pd.DataFrame(rows, columns=["base", "w", "date", "edges", "bad_edges"])
os.makedirs(os.path.dirname(a.out), exist_ok=True)
df.to_csv(a.out, index=False)
s = df.groupby("w").agg(edges=("edges", "sum"), bad=("bad_edges", "sum"),
                        days=("date", "count"), bad_days=("bad_edges", lambda x: (x > 0).sum()))
s["edge_share"] = s["bad"] / s["edges"]; s["day_share"] = s["bad_days"] / s["days"]
print(s)
