#!/usr/bin/env python3
"""E6: does past-only IQD, or a multi-window blend, forecast correlation better?

Every forecast made at day t uses returns up to t only.

Targets
  rolling_h1, rolling_h7 : the w-day rolling correlation at t+1 and t+7
  future20               : correlation of returns over t+1..t+20 (no overlap)

Single-window methods (window w)
  last     : w-day rolling correlation at t
  sma7     : mean of the last 7 rolling correlations
  ema7     : exponential mean (span 7) of the rolling correlations
  iqd      : past-only IQD (returns t-2w+2..t), level anchored on the last 250 days
  iqd_raw  : the same without the anchor (= w-day mean of rolling correlations)
  pearson2w: one correlation over the same span as IQD
  ewma     : exponentially weighted correlation of returns (half-life w/2)

Multi-window test (target future20): walk-forward least squares on one window,
on all windows, on all windows plus the 250-day correlation, and on those
plus IQD; the single-window and all-window fits are repeated with EWMA.
Each blend is also used to build a
long-only minimum-variance portfolio (held 20 days).

Data: --prices (wide CSV of prices), --long (date,Name,close) or
--crsp-dir (the yearly sp500_daily_ciz_*.csv files).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ANCHOR = 250
H = 20
METHODS = ["last", "sma7", "ema7", "iqd", "iqd_raw", "pearson2w", "ewma"]
TARGETS = ["rolling_h1", "rolling_h7", "future20"]


def load_returns(args):
    if args.crsp_dir:
        files = sorted(glob.glob(os.path.join(args.crsp_dir, "sp500_daily_ciz_*.csv")))
        d = pd.concat(
            pd.read_csv(f, usecols=["permno", "dlycaldt", "dlyret"],
                        parse_dates=["dlycaldt"]) for f in files)
        d = d.drop_duplicates(["dlycaldt", "permno"])
        return d.pivot(index="dlycaldt", columns="permno", values="dlyret").sort_index()
    if args.long:
        d = pd.read_csv(args.long, parse_dates=["date"])
        px = d.pivot(index="date", columns="Name", values="close")
    else:
        px = pd.read_csv(args.prices, index_col=0, parse_dates=True)
    ret = px.sort_index().pct_change(fill_method=None).iloc[1:]
    # Very large daily moves in public price files are mostly unadjusted splits.
    return ret.where(ret.abs() < 0.5)


def window_sum(a, w):
    """Sum over rows t-w+1..t; NaN before a full window exists."""
    c = np.concatenate([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
    out = np.full(a.shape, np.nan)
    out[w - 1:] = c[w:] - c[:-w]
    return out


def rolling_corr(x, i, j, w):
    """(T, P) trailing correlation for pairs (i, j), 80% common data required."""
    xi, xj = x[:, i], x[:, j]
    ok = np.isfinite(xi) & np.isfinite(xj)
    xi, xj = np.where(ok, xi, 0.0), np.where(ok, xj, 0.0)
    n = window_sum(ok.astype(float), w)
    si, sj = window_sum(xi, w), window_sum(xj, w)
    num = n * window_sum(xi * xj, w) - si * sj
    den = (n * window_sum(xi * xi, w) - si ** 2) * (n * window_sum(xj * xj, w) - sj ** 2)
    good = (n >= 0.8 * w) & (den > 1e-20)
    r = np.full(num.shape, np.nan)
    r[good] = num[good] / np.sqrt(den[good])
    return np.clip(r, -1, 1)


def mean_last(a, w):
    return pd.DataFrame(a).rolling(w, min_periods=int(np.ceil(0.8 * w))).mean().to_numpy()


def ewma_corr(x, i, j, halflife):
    xi, xj = pd.DataFrame(x[:, i]), pd.DataFrame(x[:, j])
    ew = lambda d: d.ewm(halflife=halflife, min_periods=20).mean().to_numpy()
    mi, mj = ew(xi), ew(xj)
    cov = ew(xi * xj.to_numpy()) - mi * mj
    var = (ew(xi ** 2) - mi ** 2) * (ew(xj ** 2) - mj ** 2)
    return np.clip(cov / np.sqrt(np.maximum(var, 1e-20)), -1, 1)


def forecasts(x, i, j, windows):
    anchor = rolling_corr(x, i, j, ANCHOR)
    out, roll = {}, {}
    for w in windows:
        r = rolling_corr(x, i, j, w)
        sm = mean_last(r, w)
        roll[w] = r
        out[w] = {
            "last": r,
            "sma7": mean_last(r, 7),
            "ema7": pd.DataFrame(r).ewm(span=7, min_periods=7).mean().to_numpy(),
            "iqd": np.clip(sm - mean_last(sm, ANCHOR) + anchor, -1, 1),
            "iqd_raw": sm,
            "pearson2w": rolling_corr(x, i, j, 2 * w - 1),
            "ewma": ewma_corr(x, i, j, w / 2),
        }
    return out, roll, anchor


def top_precision(pred, true, frac=0.01):
    ok = np.isfinite(pred) & np.isfinite(true)
    k = max(1, int(frac * ok.sum()))
    p, y = pred[ok], true[ok]
    return np.mean(np.isin(np.argpartition(-p, k)[:k], np.argpartition(-y, k)[:k]))


def min_var_weights(cov):
    n = len(cov)
    res = minimize(lambda w: w @ cov @ w * 1e4, np.full(n, 1 / n),
                   jac=lambda w: 2e4 * cov @ w, method="SLSQP",
                   bounds=[(0, 0.10 if n >= 10 else 1.0)] * n,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                                "jac": lambda w: np.ones(n)})
    return res.x


def to_corr_matrix(vec, i, j, n):
    c = np.eye(n)
    c[i, j] = c[j, i] = np.where(np.isfinite(vec), vec, np.nanmean(vec))
    val, v = np.linalg.eigh(c)
    c = (v * np.maximum(val, 1e-4)) @ v.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d)


def ci(diff, block_days=252, step=5, reps=2000):
    """Moving-block bootstrap of a mean daily difference."""
    diff = np.asarray(diff)
    b = max(1, min(len(diff) // 4, block_days // step))
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(diff) - b + 1, (reps, int(np.ceil(len(diff) / b))))
    means = diff[(starts[..., None] + np.arange(b)).reshape(reps, -1)[:, :len(diff)]].mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prices")
    src.add_argument("--long")
    src.add_argument("--crsp-dir")
    ap.add_argument("--windows", default="35,70,120,180")
    ap.add_argument("--max-stocks", type=int, default=150)
    ap.add_argument("--step", type=int, default=5, help="Evaluate every n-th day.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default="Data/exploratory_studies/E6")
    args = ap.parse_args()
    windows = [int(v) for v in args.windows.split(",")]
    lookback = max(ANCHOR, max(windows)) + 2 * max(windows)

    ret = load_returns(args)
    dates, values = ret.index, ret.to_numpy(float)
    specs = {f"one_w{w}": [("last", w)] for w in windows}
    specs["multi_window"] = [("last", w) for w in windows]
    # The anchored IQD carries 250-day information, so it is compared with a
    # blend that has that information too.
    specs["multi_plus_250"] = specs["multi_window"] + [("anchor", 0)]
    specs["multi_plus_250_iqd"] = specs["multi_plus_250"] + [("iqd", w) for w in windows]
    # Same test with exponential weighting, a stronger standard benchmark.
    specs.update({f"one_ewma_w{w}": [("ewma", w)] for w in windows})
    specs["multi_ewma"] = [("ewma", w) for w in windows]
    history = {k: [] for k in specs}          # (X, y) from earlier years
    rows, fits, port = [], [], []

    for year in sorted(set(dates.year)):
        test = np.flatnonzero(dates.year == year)
        lo = test[0] - lookback
        if lo < 0:
            continue
        # Universe is chosen from past data only.
        past = values[lo:test[0]]
        eligible = np.flatnonzero(np.isfinite(past).mean(axis=0) >= 0.98)
        if len(eligible) < 5:
            continue
        pick = np.sort(np.random.default_rng([args.seed, year]).choice(eligible, min(args.max_stocks, len(eligible)), replace=False))
        hi = min(len(values), test[-1] + 1 + H)
        x = values[lo:hi][:, pick]
        n = len(pick)
        i, j = np.triu_indices(n, 1)
        fc, roll, anchor = forecasts(x, i, j, windows)
        fut = rolling_corr(x, i, j, H)
        eval_days = [t - lo for t in test[::args.step] if t + H < len(values)]
        if not eval_days:
            continue

        # Fit the blends on targets that were fully observed before this year.
        coefs = {}
        for name in specs:
            if history[name]:
                X = np.concatenate([h[0] for h in history[name]])
                y = np.concatenate([h[1] for h in history[name]])
                coefs[name] = np.linalg.lstsq(X, y, rcond=None)[0]

        store = {k: ([], []) for k in specs}
        last_rebalance = -10 ** 9
        for t in eval_days:
            day = dates[lo + t]
            truth = {w: {"rolling_h1": roll[w][t + 1], "rolling_h7": roll[w][t + 7],
                         "future20": fut[t + H]} for w in windows}
            for w in windows:
                for target in TARGETS:
                    y = truth[w][target]
                    ok = np.isfinite(y)
                    for m in METHODS:
                        ok &= np.isfinite(fc[w][m][t])
                    if not ok.any():
                        continue
                    for m in METHODS:
                        p = fc[w][m][t]
                        rows.append((day, w, target, m, np.mean(np.abs(p[ok] - y[ok])),
                                     top_precision(np.where(ok, p, np.nan), y)))
            preds = {}
            for k, (name, spec) in enumerate(specs.items()):
                X = np.column_stack(
                    [np.ones(len(i))] +
                    [anchor[t] if m == "anchor" else fc[w][m][t] for m, w in spec])
                y = fut[t + H]
                ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
                # A target that runs into the next year is not used for training.
                if lo + t + H <= test[-1]:
                    keep = np.random.default_rng([args.seed, lo + t, k]).choice(np.flatnonzero(ok), min(1500, ok.sum()), replace=False)
                    store[name][0].append(X[keep])
                    store[name][1].append(y[keep])
                if name in coefs:
                    preds[name] = np.clip(X @ coefs[name], -1, 1)
                    fits.append((day, name, np.mean(np.abs(preds[name][ok] - y[ok]))))
            if preds and t - last_rebalance >= H:
                last_rebalance = t
                hist, ahead = x[t - 59:t + 1], x[t + 1:t + H + 1]
                vol = np.nan_to_num(np.nanstd(hist, axis=0), nan=0.02)
                vol = np.maximum(vol, 1e-4)
                for name, p in preds.items():
                    wts = min_var_weights(to_corr_matrix(p, i, j, n) * np.outer(vol, vol))
                    r = np.nan_to_num(ahead) @ wts
                    port.append((day, name, r.std(ddof=1) * np.sqrt(252)))
        for name in specs:
            if store[name][0]:
                history[name].append((np.concatenate(store[name][0]),
                                      np.concatenate(store[name][1])))
        print(f"{year}: {n} stocks, {len(eval_days)} evaluation days", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    single = pd.DataFrame(rows, columns=["date", "w", "target", "method", "mae", "top1_hit"])
    table = single.groupby(["target", "w", "method"])[["mae", "top1_hit"]].mean()
    table.to_csv(os.path.join(args.output_dir, "single_window.csv"))
    print("\nMean absolute error (lower is better)")
    print(table["mae"].unstack("method")[METHODS].round(4).to_string())
    print("\nTop-1% pair hit rate (higher is better)")
    print(table["top1_hit"].unstack("method")[METHODS].round(3).to_string())

    for title, data, col in (("Blend MAE, future20", fits, "mae"),
                             ("Min-variance portfolio annualised volatility", port, "vol")):
        d = pd.DataFrame(data, columns=["date", "model", col]).pivot(
            index="date", columns="model", values=col).dropna()
        if d.empty:
            continue
        d.to_csv(os.path.join(args.output_dir, f"{col}_by_date.csv"))
        mean = d.mean()
        singles = [c for c in d.columns if c.startswith("one_")]
        best = mean[singles].idxmin()
        best_equal = mean[[c for c in singles if c.startswith("one_w")]].idxmin()
        print(f"\n{title} ({len(d)} dates, {d.index.min().date()} to {d.index.max().date()})")
        print(mean.round(5).to_string())
        step = args.step if col == "mae" else H
        for a, b in (("multi_window", best_equal), ("multi_window", best),
                     ("multi_plus_250", "multi_window"),
                     ("multi_plus_250_iqd", "multi_plus_250"),
                     ("multi_ewma", best), ("multi_window", "multi_ewma")):
            low, high = ci(d[a] - d[b], step=step)
            print(f"  {a} - {b}: {mean[a] - mean[b]:+.5f}  95% CI [{low:+.5f}, {high:+.5f}]")

    # IQD against the best simple method, with intervals.
    print("\nIQD minus 'last' MAE (negative favours IQD)")
    for (target, w), g in single.groupby(["target", "w"]):
        d = g.pivot(index="date", columns="method", values="mae")
        low, high = ci(d["iqd"] - d["last"], step=args.step)
        print(f"  {target:10s} w={w:<4d} {np.mean(d['iqd'] - d['last']):+.4f} "
              f"[{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
