#!/usr/bin/env python3
"""P2-d: do graph features add value over VIX and simple average correlation?

This is a prediction study, not a causal policy evaluation.

The script uses trailing-correlation graphs (R02-1_trailing_corr) with the
same window, q threshold, labels, folds, and alert rule as P2-a.

Simple average correlation is the mean of all valid pairwise trailing
correlations on day t. For the trailing cube, this is the existing
`mean_iqd` graph summary column. It uses returns up to day t only.

Models compared on identical test dates:
  vix_only                    VIX only
  simple_corr_only            simple average correlation only
  simple_corr_plus_vix        simple average correlation + VIX
  graph_only                  graph summary features only
  graph_plus_vix              graph summary features + VIX
  graph_plus_simple_corr_vix  graph summary features + simple average corr + VIX

Outputs go to policy_use_cases/P2-d_graph_vs_vix_simple_corr/:
  daily_trailing_graph_metrics_w{w}_q{q}.csv
  daily_analysis_panel_{label}.csv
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
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
os.chdir(PROJECT_ROOT)
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

TRAILING_CUBE_DIR = DATA_ROOT / "R02-1_trailing_corr"
IQD_DIR = DATA_ROOT / "R02-0_IQD_data"
OUT_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P2-d_graph_vs_vix_simple_corr"
YEARS = list(range(1984, 2026))


def load_p2a_module():
    path = CODE_ROOT / "policy_use_cases" / "P2-a_early_warning_model.py"
    if not path.exists():
        raise SystemExit(f"Missing P2-a module: {path}")
    spec = importlib.util.spec_from_file_location("p2a_helpers_for_p2d", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P2A = load_p2a_module()
GRAPH_FEATURES = list(P2A.GRAPH_FEATURES)
CONTROL_FEATURES = list(P2A.CONTROL_FEATURES)
LABELS = dict(P2A.LABELS)
LABEL_CHOICES = sorted(LABELS)

MODEL_SPECS = {
    "vix_only": ["vix"],
    "simple_corr_only": ["avg_corr"],
    "simple_corr_plus_vix": ["avg_corr", "vix"],
    "graph_only": GRAPH_FEATURES,
    "graph_plus_vix": GRAPH_FEATURES + ["vix"],
    "graph_plus_simple_corr_vix": GRAPH_FEATURES + ["avg_corr", "vix"],
}
LOGISTIC_MODELS = set(MODEL_SPECS)
DEFAULT_MODELS = (
    "vix_only,simple_corr_only,simple_corr_plus_vix,"
    "graph_only,graph_plus_vix,graph_plus_simple_corr_vix"
)

# Register the new models so P2-a's validation helper can use them.
P2A.MODEL_SPECS.update(MODEL_SPECS)
P2A.LOGISTIC_MODELS.update(LOGISTIC_MODELS)


def format_q(q: float) -> str:
    return f"{float(q):g}"


def metrics_path(out_dir: Path, window: int, q: float) -> Path:
    return out_dir / f"daily_trailing_graph_metrics_w{window}_q{format_q(q)}.csv"


def compute_year_metrics(year: int, window: int, q: float) -> pd.DataFrame | None:
    base = f"sp500_daily_ciz_{year}"
    cube_path = TRAILING_CUBE_DIR / f"tcorr_cube_{base}_w{window}.npy"
    dates_path = TRAILING_CUBE_DIR / f"metadata_dates_{base}.csv"
    if not dates_path.exists():
        dates_path = IQD_DIR / f"metadata_dates_{base}.csv"
    if not cube_path.exists() or not dates_path.exists():
        print(f"  [skip] {year}: missing trailing cube or dates metadata")
        return None

    dates = pd.to_datetime(
        pd.read_csv(dates_path, usecols=["dlycaldt"])["dlycaldt"]
    ).to_numpy()
    cube = np.load(cube_path, mmap_mode="r")
    if cube.ndim != 3 or cube.shape[1] != cube.shape[2]:
        raise ValueError(f"Unexpected trailing cube shape for {year}: {cube.shape}")
    T, _, _ = cube.shape
    if T != len(dates):
        raise ValueError(
            f"{year}: cube has {T} days but metadata has {len(dates)}."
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
        f"  {year}: days={T}, N={cube.shape[1]}, "
        f"mean density={out['density'].mean():.4f} [{time.time() - t0:.1f}s]"
    )
    return out


def load_or_build_graph_metrics(
    window: int,
    q: float,
    rebuild: bool,
    out_dir: Path,
) -> pd.DataFrame:
    cache = metrics_path(out_dir, window, q)
    if cache.exists() and not rebuild:
        print(f"Reusing trailing graph metrics: {cache}")
        return pd.read_csv(cache, parse_dates=["date"])

    print(f"Building trailing daily graph metrics: window={window}, q={format_q(q)}")
    parts = []
    for year in YEARS:
        part = compute_year_metrics(year, window, q)
        if part is not None:
            parts.append(part)
    if not parts:
        raise SystemExit(
            "No trailing graph metrics were built. Run 02-b_trailing_correlation.py first."
        )

    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    df["year"] = df["date"].dt.year.astype(int)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    print(f"Wrote {cache}")
    return df


def fast_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    ok = np.isfinite(s)
    y = y[ok]
    s = s[ok]
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float(
        (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def paired_auc_bootstrap(
    predictions: pd.DataFrame,
    ref_model: str,
    model_name: str,
    n_boot: int,
    seed: int,
) -> list[dict]:
    """Paired whole-year block bootstrap for AUC differences against VIX."""
    ref = predictions[predictions["model"] == ref_model][
        ["date", "year", "y_true", "probability"]
    ].rename(columns={"probability": "ref_score"})
    mod = predictions[predictions["model"] == model_name][
        ["date", "y_true", "probability"]
    ].rename(columns={"probability": "model_score", "y_true": "y_true_model"})
    m = ref.merge(mod, on="date", how="inner")
    if m.empty:
        return []
    if not np.array_equal(m["y_true"].to_numpy(), m["y_true_model"].to_numpy()):
        raise SystemExit(
            f"Label mismatch between {model_name} and {ref_model}."
        )
    m = m.drop(columns=["y_true_model"]).sort_values("date").reset_index(drop=True)
    m["date"] = pd.to_datetime(m["date"])
    y_all = m["y_true"].to_numpy(dtype=int)
    ref_all = m["ref_score"].to_numpy(dtype=float)
    mod_all = m["model_score"].to_numpy(dtype=float)

    year_groups = []
    for _, gy in m.groupby("year", sort=True):
        pos = gy.index.to_numpy()
        if pos.size > 0:
            year_groups.append(pos)
    if not year_groups:
        return []

    def macro_auc(score_all: np.ndarray, idx_parts: list[np.ndarray]) -> float:
        aucs = []
        for idx in idx_parts:
            auc = fast_auc(y_all[idx], score_all[idx])
            if np.isfinite(auc):
                aucs.append(auc)
        return float(np.mean(aucs)) if aucs else float("nan")

    point_ref_pooled = fast_auc(y_all, ref_all)
    point_mod_pooled = fast_auc(y_all, mod_all)
    point_ref_macro = macro_auc(ref_all, year_groups)
    point_mod_macro = macro_auc(mod_all, year_groups)
    points = {
        "pooled_auc": point_mod_pooled - point_ref_pooled,
        "macro_auc": point_mod_macro - point_ref_macro,
    }

    pair_seed = seed + zlib.crc32(f"{model_name}|{ref_model}".encode("utf-8"))
    rng = np.random.default_rng(pair_seed)
    boot_values = {"pooled_auc": [], "macro_auc": []}
    n_years = len(year_groups)
    for _ in range(n_boot):
        chosen = rng.integers(0, n_years, size=n_years)
        sampled_years = [year_groups[c] for c in chosen]
        idx_all = np.concatenate(sampled_years)
        a = fast_auc(y_all[idx_all], ref_all[idx_all])
        b = fast_auc(y_all[idx_all], mod_all[idx_all])
        if np.isfinite(a) and np.isfinite(b):
            boot_values["pooled_auc"].append(b - a)
        a_m = macro_auc(ref_all, sampled_years)
        b_m = macro_auc(mod_all, sampled_years)
        if np.isfinite(a_m) and np.isfinite(b_m):
            boot_values["macro_auc"].append(b_m - a_m)

    rows = []
    for metric_name in ("pooled_auc", "macro_auc"):
        vals = np.asarray(boot_values[metric_name], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            lo, hi = np.percentile(vals, [2.5, 97.5])
        else:
            lo = hi = np.nan
        rows.append(
            {
                "model": model_name,
                "comparison": ref_model,
                "metric": metric_name,
                "estimate": float(points[metric_name]),
                "ci_low": float(lo),
                "ci_high": float(hi),
                "n_boot": int(n_boot),
                "n_dates": int(len(m)),
                "n_blocks": int(len(year_groups)),
            }
        )
    return rows


def parse_models(text: str) -> list[str]:
    models = [x.strip() for x in str(text).split(",") if x.strip()]
    bad = [m for m in models if m not in MODEL_SPECS]
    if bad:
        raise SystemExit(
            f"Unknown model(s): {bad}. Choose from {sorted(MODEL_SPECS)}"
        )
    if not models:
        raise SystemExit("No models selected.")
    return models


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P2-d graph features vs VIX and simple average correlation"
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
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument("--bootstrap-reps", type=int, default=1000,
                        help="Paired whole-year block bootstrap repetitions against vix_only.")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", default=str(OUT_DIR_DEFAULT.relative_to(PROJECT_ROOT)))
    parser.add_argument(
        "--rebuild-graph-metrics",
        action="store_true",
        help="Ignore cached daily trailing graph metrics and rebuild them.",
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
        "panel": out_dir / f"daily_analysis_panel_{label_col}.csv",
        "bootstrap": out_dir / f"paired_bootstrap_{label_col}.csv",
        "checks": out_dir / f"validation_checks_{label_col}.txt",
    }
    if not args.overwrite and any(p.exists() for p in output_files.values()):
        raise SystemExit(
            f"Outputs already exist in {out_dir}; use --overwrite to replace them."
        )

    models = parse_models(args.models)
    print("Loading market data...")
    market = P2A.load_market()
    graph = load_or_build_graph_metrics(
        args.window, args.q, args.rebuild_graph_metrics, out_dir
    )

    graph = graph.copy()
    graph["date"] = pd.to_datetime(graph["date"])
    if "mean_iqd" not in graph.columns:
        raise SystemExit("Trailing graph metrics are missing mean_iqd (simple average correlation).")
    # Simple average correlation = mean of all valid pairwise correlations.
    graph["avg_corr"] = graph["mean_iqd"]
    graph = graph.drop(columns=["year"], errors="ignore")
    market_use = market.drop(columns=["year"], errors="ignore")

    panel = graph.merge(market_use, on="date", how="inner")
    panel["year"] = panel["date"].dt.year.astype(int)
    panel = panel.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    needed = [label_col, "avg_corr"] + GRAPH_FEATURES + CONTROL_FEATURES
    panel = panel.dropna(subset=needed).reset_index(drop=True)
    if panel.empty:
        raise SystemExit(
            "Panel is empty after merging graph metrics, market data, and complete cases."
        )
    panel.to_csv(output_files["panel"], index=False)

    print(
        f"Model panel rows={len(panel)}, dates {panel['date'].min().date()} "
        f"to {panel['date'].max().date()}, events={int(panel[label_col].sum())}"
    )
    print(f"Models: {models}")

    predictions, by_fold, expected_test_rows, purge_ok = P2A.run_validation(
        panel=panel,
        label_col=label_col,
        label_meta=label_meta,
        models=models,
        min_train_years=args.min_train_years,
        threshold_quantile=args.threshold_quantile,
    )

    predictions.to_csv(output_files["predictions"], index=False)
    by_fold.to_csv(output_files["by_fold"], index=False)

    summary_rows = []
    for model_name in models:
        g = predictions[predictions["model"] == model_name]
        folds = by_fold[by_fold["model"] == model_name]
        pooled = P2A.binary_metrics(
            g["y_true"].to_numpy(),
            g["probability"].to_numpy(),
            g["alert"].to_numpy(),
        )
        summary_rows.append(
            {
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

    compare_models = [m for m in models if m != "vix_only"]
    boot_rows = []
    if args.bootstrap_reps > 0 and "vix_only" in models:
        for model_name in compare_models:
            boot_rows.extend(
                paired_auc_bootstrap(
                    predictions, "vix_only", model_name,
                    args.bootstrap_reps, args.random_state,
                )
            )
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(output_files["bootstrap"], index=False)

    checks = []
    checks.append(
        (
            "avg_corr_equals_mean_pair_correlation",
            bool(np.allclose(panel["avg_corr"], panel["mean_iqd"], equal_nan=False)),
            "avg_corr is the mean of valid pairwise trailing correlations",
        )
    )
    checks.append(
        (
            "avg_corr_in_unit_range",
            bool((panel["avg_corr"] >= -1).all() and (panel["avg_corr"] <= 1).all()),
            f"min={panel['avg_corr'].min():.3f}, max={panel['avg_corr'].max():.3f}",
        )
    )
    checks.append(("panel_nonempty", len(panel) > 0, f"rows={len(panel)}"))
    checks.append(
        ("purge_horizon_overlap", purge_ok, "train label windows end before test start")
    )
    checks.append(
        (
            "fold_count_positive",
            by_fold["test_year"].nunique() > 0,
            f"folds={by_fold['test_year'].nunique()}",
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
            "alerts_boolean",
            bool(predictions["alert"].dtype == bool),
            f"dtype={predictions['alert'].dtype}",
        )
    )
    checks.append(
        (
            "row_coverage_per_model",
            all(
                len(predictions[predictions["model"] == m]) == expected_test_rows
                for m in models
            ),
            f"expected_test_rows={expected_test_rows}",
        )
    )
    checks.append(
        (
            "no_duplicate_model_date",
            not predictions.duplicated(subset=["model", "date"]).any(),
            "unique model/date keys",
        )
    )
    checks.append(
        (
            "both_classes_in_test_sample",
            predictions["y_true"].nunique() == 2,
            f"classes={sorted(predictions['y_true'].unique().tolist())}",
        )
    )
    expected_boot = (
        2 * len(compare_models)
        if args.bootstrap_reps > 0 and "vix_only" in models else 0
    )
    checks.append(
        (
            "bootstrap_rows_complete",
            len(boot_df) == expected_boot,
            f"rows={len(boot_df)}, expected={expected_boot}",
        )
    )
    boot_ok = expected_boot == 0 or (
        len(boot_df) > 0
        and np.isfinite(boot_df[["estimate", "ci_low", "ci_high"]]).all().all()
        and (boot_df["ci_low"] <= boot_df["ci_high"]).all()
    )
    checks.append(
        (
            "bootstrap_intervals_ordered",
            bool(boot_ok),
            f"rows={len(boot_df)}, n_boot={args.bootstrap_reps}",
        )
    )

    identical_dates = True
    date_counts = {}
    for model_name in models:
        g = predictions[predictions["model"] == model_name]
        date_counts[model_name] = len(g)
        if set(g["date"]) != set(predictions[predictions["model"] == models[0]]["date"]):
            identical_dates = False
    checks.append(
        (
            "identical_test_dates_across_models",
            identical_dates,
            f"test_date_counts_by_model={date_counts}",
        )
    )

    all_ok = all(ok for _, ok, _ in checks)
    with open(output_files["checks"], "w") as f:
        f.write(f"P2-d validation checks ({label_col})\n")
        f.write("=" * 70 + "\n")
        for name, ok, detail in checks:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
        f.write("-" * 70 + "\n")
        f.write(f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed.\n")
        f.write(
            f"Inputs: trailing correlation at t; window={args.window}, q={qtag}; "
            "simple average correlation = mean of valid pairwise correlations.\n"
        )

    print(f"Wrote {output_files['summary']}")
    print(f"Validation checks: {'PASS' if all_ok else 'FAIL'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
