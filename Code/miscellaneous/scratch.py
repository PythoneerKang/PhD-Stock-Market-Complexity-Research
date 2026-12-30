# Diagnostics for q-filtered TDA cubes (replaces old fixed-j checks).

import os

import numpy as np

block = "sp500_daily_ciz_1989"
w = 180
q = 0.01

f = f"Data/R03-0_TDA_filtered/vr_adj_cube_{block}_w{w}_q{q:g}.npy"
if os.path.exists(f):
    adj = np.load(f, mmap_mode="r")
    mean_edges = np.mean([np.sum(np.triu(adj[t]) > 0) for t in range(adj.shape[0])])
    print(f"{f}: shape={adj.shape}, mean edges/day={mean_edges:.1f}")
else:
    print(f"Missing {f}; run 03-0_TDA_filtration.py first.")

iqd_file = f"Data/R02-0_IQD_data/iqd_cube_{block}_w{w}.npy"
if os.path.exists(iqd_file):
    iqd = np.load(iqd_file, mmap_mode="r")
    iu = np.triu_indices(iqd.shape[1], k=1)
    mid = iqd.shape[0] // 2
    C = np.asarray(iqd[mid])
    vec = C[iu]
    values = vec[np.isfinite(vec)]
    if values.size:
        values = np.sort(values)
        idx = min(values.size - 1, int(np.floor((1.0 - q) * (values.size - 1))))
        th = values[idx]
        print(f"Day {mid}: valid pairs={values.size}, q={q:g} threshold C>={th:.6f}, "
              f"j<={np.sqrt(max(0.0, 2.0 * (1.0 - th))):.6f}")
        print(f"Day {mid}: edges kept={int((vec >= th).sum())} / {values.size}")
