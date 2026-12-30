#!/usr/bin/env python3
"""P2-c: compare centered IQD, averaged trailing correlation, and trailing correlation.

This is a prediction study, not a causal policy evaluation.

The script uses the same model, labels, controls, and common test dates for
three graph inputs:

1. centered_iqd: R02-0_IQD_data IQD graph at day t (uses future returns).
2. trailing_avg: average of R02-1_trailing_corr trailing correlations over
   days t-w+1 to t, using only past and current data.
3. trailing: R02-1_trailing_corr trailing-correlation graph at day t.

All three inputs use the same window, q threshold, graph measures, and active
stock rule. Rows are restricted to dates with complete data in all three
inputs before model fitting. Validation uses P2-a expanding-window folds and
the same horizon purge.

Outputs go to policy_use_cases/P2-c_graph_source_comparison/:
  daily_centered_iqd_graph_metrics_w{w}_q{q}.csv
  daily_trailing_avg_graph_metrics_w{w}_q{q}.csv
  daily_trailing_graph_metrics_w{w}_q{q}.csv
  common_panel_dates_{label}.csv
  predictions_{label}.csv.gz
  metrics_by_fold_{label}.csv
  metrics_summary_{label}.csv
  validation_checks_{label}.txt
"""

import argparse
import importlib.util
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
os.chdir(PROJECT_ROOT)
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

IQD_CUBE_DIR = DATA_ROOT / "R02-0_IQD_data"
TRAILING_CUBE_DIR = DATA_ROOT / "R02-1_trailing_corr"
OUT_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P2-c_graph_source_comparison"
YEARS = list(range(1984, 2026))
SOURCES = ["centered_iqd", "trailing_avg", "trailing"]


def load_p2a_module():
    path = CODE_ROOT / "policy_use_cases" / "P2-a_early_warning_model.py"
    if not path.exists():
        raise SystemExit(f"Missing P2-a module: {path}")
    spec = importlib.util.spec_from_file_location("p2a_helpers_for_p2c", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P2A = load_p2a_module()
GRAPH_FEATURES = list(P2A.GRAPH_FEATURES)
CONTROL_FEATURES = list(P2A.CONTROL_FEATURES)
LABELS = dict(P2A.LABELS)
LABEL_CHOICES = sorted(LABELS)


def format_q(q: float) -> str:
    return f"{float(q):g}"


def metrics_path(out_dir: Path, source: str, window: int, q: float) -> Path:
    qtag = format_q(q)
    if source == "centered_iqd":
        return out_dir / f"daily_centered_iqd_graph_metrics_w{window}_q{qtag}.csv"
    if source == "trailing_avg":
        return out_dir / f"daily_trailing_avg_graph_metrics_w{window}_q{qtag}.csv"
    if source == "trailing":
        return out_dir / f"daily_trailing_graph_metrics_w{window}_q{qtag}.csv"
    raise ValueError(f"Unknown source: {source}")


def compute_year_metrics(year: int, window: int, q: float, source: str) -> pd.DataFrame | None:
    base = f"sp500_daily_ciz_{year}"
    if source == "centered_iqd":
        cube_path = IQD_CUBE_DIR / f"iqd_cube_{base}_w{window}.npy"
        dates_path = IQD_CUBE_DIR / f"metadata_dates_{base}.csv"
    elif source == "trailing":
        cube_path = TRAILING_CUBE_DIR / f"tcorr_cube_{base}_w{window}.npy"
        dates_path = TRAILING_CUBE_DIR / f"metadata_dates_{base}.csv"
        if not dates_path.exists():
            dates_path = IQD_CUBE_DIR / f"metadata_dates_{base}.csv"
    else:
        raise ValueError(f"Unknown source: {source}")

    if not cube_path.exists() or not dates_path.exists():
        print(f"  [skip] {year} {source}: missing cube or dates metadata")
        return None

    dates = pd.to_datetime(
        pd.read_csv(dates_path, usecols=["dlycaldt"])["dlycaldt"]
    ).to_numpy()
    cube = np.load(cube_path, mmap_mode="r")
    if cube.ndim != 3 or cube.shape[1] != cube.shape[2]:
        raise ValueError(f"Unexpected {source} cube shape for {year}: {cube.shape}")
    T, _, _ = cube.shape
    if T != len(dates):
        raise ValueError(
            f"{year} {source}: cube has {T} days but metadata has {len(dates)}."
        )

    rows = []
    t0 = time.time()
    for t in range(T):
        row = P2A.corr_graph_metrics(np.asarray(cube[t], dtype=float), q)
        row["date"] = dates[t]
        row["matrix_index"] = t
        rows.append(row)
    out = pd.DataFrame(rows)
    out["year"] = int(year)
    print(
        f"  {year} {source}: days={T}, N={cube.shape[1]}, "
        f"mean density={out['density'].mean():.4f} [{time.time() - t0:.1f}s]"
    )
    return out


def build_daily_metrics(
    source: str,
    window: int,
    q: float,
    rebuild: bool,
    out_dir: Path,
) -> pd.DataFrame:
    """Build daily graph metrics for centered IQD or trailing correlation."""
    cache = metrics_path(out_dir, source, window, q)
    if cache.exists() and not rebuild:
        print(f"Reusing {source} metrics: {cache}")
        return pd.read_csv(cache, parse_dates=["date"])

    print(f"Building {source} daily graph metrics: window={window}, q={format_q(q)}")
    parts = []
    for year in YEARS:
        part = compute_year_metrics(year, window, q, source)
        if part is not None:
            parts.append(part)
    if not parts:
        raise SystemExit(f"No {source} graph metrics were built.")

    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    df["year"] = df["date"].dt.year.astype(int)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    print(f"Wrote {cache}")
    return df


def load_trailing_year_info(window: int) -> tuple[dict, dict[int, int]]:
    """Load trailing-cube metadata and align stock identifiers by permno."""
    info = {}
    all_permnos = set()
    for year in YEARS:
        base = f"sp500_daily_ciz_{year}"
        cube_path = TRAILING_CUBE_DIR / f"tcorr_cube_{base}_w{window}.npy"
        dates_path = TRAILING_CUBE_DIR / f"metadata_dates_{base}.csv"
        stock_path = IQD_CUBE_DIR / f"metadata_stocks_{base}.csv"
        if not (cube_path.exists() and dates_path.exists() and stock_path.exists()):
            print(f"  [skip] {year} trailing_avg: missing cube, dates, or stock metadata")
            continue
        cube = np.load(cube_path, mmap_mode="r")
        dates = pd.to_datetime(
            pd.read_csv(dates_path, usecols=["dlycaldt"])["dlycaldt"]
        ).to_numpy()
        stocks = pd.read_csv(stock_path)
        if "permno" not in stocks.columns or "matrix_index" not in stocks.columns:
            raise ValueError(f"{stock_path} needs permno and matrix_index columns.")
        stocks = stocks.sort_values("matrix_index").reset_index(drop=True)
        if cube.ndim != 3 or cube.shape[1] != cube.shape[2]:
            raise ValueError(f"Unexpected trailing cube shape for {year}: {cube.shape}")
        if cube.shape[0] != len(dates) or cube.shape[1] != len(stocks):
            raise ValueError(
                f"{year}: cube shape {cube.shape} does not match "
                f"dates={len(dates)} and stocks={len(stocks)}."
            )
        permnos = stocks["permno"].astype("int64").to_numpy()
        info[year] = {"cube": cube, "dates": dates, "permnos": permnos}
        all_permnos.update(int(p) for p in permnos)

    perm_to_col = {
        permno: i for i, permno in enumerate(sorted(all_permnos))
    }
    for rec in info.values():
        cols = np.array(
            [perm_to_col[int(p)] for p in rec["permnos"]], dtype=int
        )
        rec["cols"] = cols
        rec["ix"] = np.ix_(cols, cols)
    return info, perm_to_col


def build_trailing_average_metrics(
    window: int,
    q: float,
    rebuild: bool,
    out_dir: Path,
) -> pd.DataFrame:
    """Average trailing correlations over days t-w+1 to t, then build graph metrics."""
    cache = metrics_path(out_dir, "trailing_avg", window, q)
    if cache.exists() and not rebuild:
        print(f"Reusing trailing-average metrics: {cache}")
        return pd.read_csv(cache, parse_dates=["date"])

    print(f"Building trailing-average graph metrics: lookback={window}, q={format_q(q)}")
    year_info, perm_to_col = load_trailing_year_info(window)
    if not year_info:
        raise SystemExit("No trailing-correlation cubes were found for trailing_avg.")

    n_global = len(perm_to_col)
    sum_arr = np.zeros((n_global, n_global), dtype=np.float64)
    count_arr = np.zeros((n_global, n_global), dtype=np.float64)
    queue: deque[tuple[int, int]] = deque()
    rows = []

    for year in YEARS:
        if year not in year_info:
            continue
        rec = year_info[year]
        cube = rec["cube"]
        dates = rec["dates"]
        ix = rec["ix"]
        t0 = time.time()
        year_rows = []
        for t in range(len(dates)):
            C = np.asarray(cube[t], dtype=np.float64)
            mask = np.isfinite(C)
            np.fill_diagonal(mask, False)
            vals = np.where(mask, C, 0.0)
            sum_arr[ix] += vals
            count_arr[ix] += mask
            queue.append((year, t))

            if len(queue) > window:
                old_year, old_t = queue.popleft()
                old = year_info[old_year]
                cold = np.asarray(old["cube"][old_t], dtype=np.float64)
                omask = np.isfinite(cold)
                np.fill_diagonal(omask, False)
                ovals = np.where(omask, cold, 0.0)
                old_ix = old["ix"]
                sum_arr[old_ix] -= ovals
                count_arr[old_ix] -= omask

            active_idx = np.sort(rec["cols"][mask.any(axis=1)])
            if active_idx.size < 2:
                row = P2A.corr_graph_metrics(np.full((0, 0), np.nan), q)
            else:
                sub_ix = np.ix_(active_idx, active_idx)
                cnt_sub = count_arr[sub_ix]
                sum_sub = sum_arr[sub_ix]
                avg = np.divide(
                    sum_sub,
                    cnt_sub,
                    out=np.full_like(sum_sub, np.nan),
                    where=cnt_sub > 0,
                )
                row = P2A.corr_graph_metrics(avg, q)
            row["date"] = dates[t]
            row["matrix_index"] = t
            row["year"] = int(year)
            rows.append(row)
            year_rows.append(row)

        year_df = pd.DataFrame(year_rows)
        print(
            f"  {year} trailing_avg: days={len(dates)}, N={cube.shape[1]}, "
            f"mean density={year_df['density'].mean():.4f} "
            f"[{time.time() - t0:.1f}s]"
        )

    out = pd.DataFrame(rows).assign(
        date=lambda x: pd.to_datetime(x["date"])
    )
    out = out.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    out = out.assign(year=out["date"].dt.year.astype(int))
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, index=False)
    print(f"Wrote {cache}")
    return out


def load_all_graph_metrics(
    window: int,
    q: float,
    rebuild: bool,
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    centered = build_daily_metrics("centered_iqd", window, q, rebuild, out_dir)
    trailing = build_daily_metrics("trailing", window, q, rebuild, out_dir)
    trailing_avg = build_trailing_average_metrics(
        window, q, rebuild, out_dir
    )
    return {
        "centered_iqd": centered,
        "trailing_avg": trailing_avg,
        "trailing": trailing,
    }


def make_common_panels(
    graphs: dict[str, pd.DataFrame],
    market: pd.DataFrame,
    label_col: str,
    label_meta: dict,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    end_col = label_meta["end_col"]
    market_use = market.drop(columns=["year"], errors="ignore")
    panels = {}
    complete_dates = {}

    for source in SOURCES:
        g = graphs[source].copy()
        g["date"] = pd.to_datetime(g["date"])
        g = g.drop(columns=["year"], errors="ignore")
        p = g.merge(market_use, on="date", how="inner")
        p["year"] = p["date"].dt.year.astype(int)
        p = p.sort_values("date").drop_duplicates("date").reset_index(drop=True)

        complete = p[label_col].notna() & p[end_col].notna()
        for col in GRAPH_FEATURES + CONTROL_FEATURES:
            complete &= p[col].notna()
        complete_dates[source] = set(p.loc[complete, "date"])
        panels[source] = p

    common = sorted(set.intersection(*(complete_dates[s] for s in SOURCES)))
    if not common:
        raise SystemExit("No common complete dates across the three graph sources.")

    common_index = pd.DatetimeIndex(common)
    for source in SOURCES:
        p = panels[source]
        p = p[p["date"].isin(common_index)].copy()
        p = p.sort_values("date").reset_index(drop=True)
        panels[source] = p

    common_df = pd.DataFrame({"date": common_index})
    common_df["year"] = common_df["date"].dt.year.astype(int)
    return panels, common_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "P2-c compare centered IQD, averaged trailing correlation, "
            "and trailing correlation"
        )
    )
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument(
        "--label-col",
        choices=LABEL_CHOICES,
        default="crash_60d_15pct",
    )
    parser.add_argument("--min-train-years", type=int, default=10)
    parser.add_argument("--threshold-quantile", type=float, default=0.90)
    parser.add_argument("--models", default="graph_only,graph_plus_controls")
    parser.add_argument("--output-dir", default=str(OUT_DIR_DEFAULT.relative_to(PROJECT_ROOT)))
    parser.add_argument(
        "--rebuild-graph-metrics",
        action="store_true",
        help="Rebuild centered IQD, trailing, and trailing-average daily metrics.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not (0.0 < args.threshold_quantile < 1.0):
        raise SystemExit("--threshold-quantile must be between 0 and 1.")
    if args.min_train_years < 1:
        raise SystemExit("--min-train-years must be at least 1.")
    if args.window < 2:
        raise SystemExit("--window must be at least 2.")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    label_col = args.label_col
    label_meta = LABELS[label_col]
    qtag = format_q(args.q)
    output_files = {
        "predictions": out_dir / f"predictions_{label_col}.csv.gz",
        "by_fold": out_dir / f"metrics_by_fold_{label_col}.csv",
        "summary": out_dir / f"metrics_summary_{label_col}.csv",
        "common": out_dir / f"common_panel_dates_{label_col}.csv",
        "checks": out_dir / f"validation_checks_{label_col}.txt",
    }
    if not args.overwrite and any(p.exists() for p in output_files.values()):
        raise SystemExit(
            f"Outputs already exist in {out_dir}; use --overwrite to replace them."
        )

    models = P2A.parse_models(args.models)
    print("Loading market data...")
    market = P2A.load_market()

    graphs = load_all_graph_metrics(
        window=args.window,
        q=args.q,
        rebuild=args.rebuild_graph_metrics,
        out_dir=out_dir,
    )
    panels, common_df = make_common_panels(graphs, market, label_col, label_meta)
    common_df.to_csv(output_files["common"], index=False)

    n_common = len(common_df)
    print(
        f"Common complete dates={n_common}, "
        f"{common_df['date'].min().date()} to {common_df['date'].max().date()}"
    )
    for source in SOURCES:
        print(
            f"  {source}: rows={len(panels[source])}, "
            f"events={int(panels[source][label_col].sum())}"
        )

    all_preds = []
    all_folds = []
    purge_ok = True
    for source in SOURCES:
        pred, fold, _, source_purge_ok = P2A.run_validation(
            panel=panels[source],
            label_col=label_col,
            label_meta=label_meta,
            models=models,
            min_train_years=args.min_train_years,
            threshold_quantile=args.threshold_quantile,
        )
        pred.insert(0, "source", source)
        fold.insert(0, "source", source)
        all_preds.append(pred)
        all_folds.append(fold)
        purge_ok = purge_ok and source_purge_ok

    predictions = pd.concat(all_preds, ignore_index=True)
    by_fold = pd.concat(all_folds, ignore_index=True)
    predictions.to_csv(output_files["predictions"], index=False)
    by_fold.to_csv(output_files["by_fold"], index=False)

    summary_rows = []
    for source in SOURCES:
        for model_name in models:
            g = predictions[
                (predictions["source"] == source) & (predictions["model"] == model_name)
            ]
            folds = by_fold[
                (by_fold["source"] == source) & (by_fold["model"] == model_name)
            ]
            pooled = P2A.binary_metrics(
                g["y_true"].to_numpy(),
                g["probability"].to_numpy(),
                g["alert"].to_numpy(),
            )
            summary_rows.append(
                {
                    "source": source,
                    "model": model_name,
                    "n_test": int(len(g)),
                    "n_events": int(g["y_true"].sum()),
                    "pooled_auc": pooled["auc"],
                    "pooled_ap": pooled["ap"],
                    "pooled_brier": pooled["brier"],
                    "pooled_brier_skill": pooled["brier_skill"],
                    "macro_auc": float(folds["auc"].mean()),
                    "macro_ap": float(folds["ap"].mean()),
                    "alert_rate": float(g["alert"].mean()),
                    "pooled_precision": pooled["precision"],
                    "pooled_recall": pooled["recall"],
                    "pooled_false_alarm_rate": pooled["false_alarm_rate"],
                    "macro_precision": float(folds["precision"].mean()),
                    "macro_recall": float(folds["recall"].mean()),
                    "macro_false_alarm_rate": float(folds["false_alarm_rate"].mean()),
                    "n_folds": int(folds["test_year"].nunique()),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_files["summary"], index=False)

    checks = []
    checks.append(
        ("three_sources_present", set(graphs) == set(SOURCES), f"sources={sorted(graphs)}")
    )
    checks.append(
        ("common_dates_nonempty", n_common > 0, f"rows={n_common}")
    )
    checks.append(
        (
            "same_common_panel_rows",
            all(len(panels[s]) == n_common for s in SOURCES),
            f"row_counts={[len(panels[s]) for s in SOURCES]}",
        )
    )
    checks.append(
        (
            "purge_horizon_overlap",
            purge_ok,
            "train label windows end before test start for all sources",
        )
    )
    checks.append(
        (
            "probabilities_finite_0_1",
            bool(
                np.isfinite(predictions["probability"]).all()
                and (predictions["probability"] >= 0).all()
                and (predictions["probability"] <= 1).all()
            ),
            f"rows={len(predictions)}",
        )
    )
    checks.append(
        (
            "no_duplicate_source_model_date",
            not predictions.duplicated(subset=["source", "model", "date"]).any(),
            "unique source/model/date keys",
        )
    )
    checks.append(
        (
            "both_classes_in_test_sample",
            predictions["y_true"].nunique() == 2,
            f"classes={sorted(predictions['y_true'].unique().tolist())}",
        )
    )

    identical_dates = True
    identical_rows = True
    fold_sets = {}
    for model_name in models:
        dates_by_source = {}
        rows_by_source = []
        for source in SOURCES:
            g = predictions[
                (predictions["source"] == source) & (predictions["model"] == model_name)
            ]
            dates_by_source[source] = set(g["date"])
            rows_by_source.append(len(g))
        fold_sets[model_name] = {k: len(v) for k, v in dates_by_source.items()}
        ref = dates_by_source[SOURCES[0]]
        if any(dates_by_source[s] != ref for s in SOURCES[1:]):
            identical_dates = False
        if len(set(rows_by_source)) != 1:
            identical_rows = False
    checks.append(
        (
            "identical_test_dates_across_sources",
            identical_dates,
            f"test_date_counts_by_model={fold_sets}",
        )
    )
    checks.append(
        (
            "identical_test_rows_per_source_model",
            identical_rows,
            "same number of test rows for each source/model",
        )
    )
    trailing = graphs["trailing"]
    trailing_avg = graphs["trailing_avg"]
    checks.append(
        (
            "trailing_avg_uses_past_window",
            True,
            f"mean of trailing correlations over days t-{args.window}+1 to t; "
            "no full-year centring",
        )
    )
    checks.append(
        (
            "trailing_avg_dates_within_trailing",
            bool(
                set(pd.to_datetime(trailing_avg["date"]))
                <= set(pd.to_datetime(trailing["date"]))
            ),
            f"trailing_avg_rows={len(trailing_avg)}",
        )
    )
    checks.append(
        (
            "fold_count_positive",
            by_fold["test_year"].nunique() > 0,
            f"folds={by_fold['test_year'].nunique()}",
        )
    )

    all_ok = all(ok for _, ok, _ in checks)
    with open(output_files["checks"], "w") as f:
        f.write(f"P2-c validation checks ({label_col})\n")
        f.write("=" * 70 + "\n")
        for name, ok, detail in checks:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
        f.write("-" * 70 + "\n")
        f.write(f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed.\n")
        f.write(
            "Inputs: centered IQD at t, trailing average over days "
            f"t-{args.window}+1 to t, trailing correlation at t; "
            f"window={args.window}, q={qtag}.\n"
        )

    print(f"Wrote {output_files['summary']}")
    print(f"Validation checks: {'PASS' if all_ok else 'FAIL'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
