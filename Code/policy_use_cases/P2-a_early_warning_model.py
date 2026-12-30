#!/usr/bin/env python3
"""P2-a: long-history early-warning model using trailing-correlation graphs.

This is a prediction study, not a causal policy evaluation.

What it does:
  1. Builds daily graph measures from R02-1_trailing_corr trailing-correlation
     cubes for 1984-2025 and one window (default w=120). Trailing correlation
     uses only returns in [t-w+1, t], so there is no future data. It uses the
     same q-threshold graph rule (edges keep the top q fraction of valid
     correlation values; default q=0.01). Column names keep the historical
     `_iqd` suffix for compatibility.
  2. Builds forward market-crash labels from daily Fama-French market returns:
       crash_60d_15pct: forward 60-day maximum drawdown <= -15%
       crash_20d_10pct: forward 20-day maximum drawdown <= -10%
  3. Fits expanding-window models. For test year Y, training uses only years
     before Y. Training rows whose forward label window reaches into year Y
     are purged.
  4. Compares a VIX-only model, a standard-controls model, a graph-only model,
     a graph-plus-controls logistic model, and a graph-plus-controls boosted
     tree model.
  5. Saves predictions, per-fold metrics, summary metrics, validation checks,
     and a Markdown summary.

Outputs go to policy_use_cases/P2-a_early_warning/.

Example:
  python policy_use_cases/P2-a_early_warning_model.py
  python policy_use_cases/P2-a_early_warning_model.py --label-col crash_20d_10pct
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
os.chdir(PROJECT_ROOT)
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from pipeline_common import corr_graph_metrics

RAW_DIR = DATA_ROOT / "R01-0_raw_data"
GRAPH_CUBE_DIR = DATA_ROOT / "R02-1_trailing_corr"
IQD_DIR = DATA_ROOT / "R02-0_IQD_data"
OUT_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P2-a_early_warning"
YEARS = list(range(1984, 2026))
LIMIT_DATE = "2025-12-31"
START_DATE = "1984-01-01"

GRAPH_FEATURES = [
    "mean_iqd",
    "median_iqd",
    "std_iqd",
    "threshold_iqd",
    "mean_iqd_excess",
    "density",
    "giant_frac",
    "n_components_frac",
    "nonisolated_frac",
    "degree_cv",
    "degree_max_frac",
]
CONTROL_FEATURES = ["vix", "mkt_vol_20d", "mkt_ret_20d"]

LABELS = {
    "crash_20d_10pct": {
        "horizon": 20,
        "dd_col": "dd_20d",
        "threshold": -0.10,
        "end_col": "label_end_date_20d",
    },
    "crash_60d_15pct": {
        "horizon": 60,
        "dd_col": "dd_60d",
        "threshold": -0.15,
        "end_col": "label_end_date_60d",
    },
}

MODEL_SPECS = {
    "vix_only": ["vix"],
    "controls_only": CONTROL_FEATURES,
    "graph_only": GRAPH_FEATURES,
    "graph_plus_controls": GRAPH_FEATURES + CONTROL_FEATURES,
    "hist_gbdt": GRAPH_FEATURES + CONTROL_FEATURES,
}
LOGISTIC_MODELS = {
    "vix_only",
    "controls_only",
    "graph_only",
    "graph_plus_controls",
}
DEFAULT_MODELS = "vix_only,controls_only,graph_only,graph_plus_controls,hist_gbdt"


def format_q(q: float) -> str:
    return f"{float(q):g}"


def forward_drawdown(returns: pd.Series, horizon: int) -> np.ndarray:
    """Minimum wealth ratio over the next `horizon` days minus one."""
    wealth = (1.0 + returns).cumprod().to_numpy()
    out = np.full(len(wealth), np.nan, dtype=float)
    # Days without a full forward window stay NaN: their label is not known.
    for i in range(len(wealth) - horizon):
        out[i] = wealth[i + 1 : i + horizon + 1].min() / wealth[i] - 1.0
    return out


def load_market() -> pd.DataFrame:
    ff = pd.read_csv(RAW_DIR / "ff_daily.csv", parse_dates=["date"])
    ff = ff[(ff["date"] >= START_DATE) & (ff["date"] <= LIMIT_DATE)].copy()
    ff.loc[:, "mkt_ret"] = ff["mktrf"] + ff["rf"]
    ff = ff.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    ff.loc[:, "dd_20d"] = forward_drawdown(ff["mkt_ret"], 20)
    ff.loc[:, "dd_60d"] = forward_drawdown(ff["mkt_ret"], 60)
    ff.loc[:, "label_end_date_20d"] = ff["date"].shift(-20)
    ff.loc[:, "label_end_date_60d"] = ff["date"].shift(-60)

    for name, meta in LABELS.items():
        dd = ff[meta["dd_col"]]
        ff.loc[:, name] = np.where(
            dd.notna(),
            (dd <= meta["threshold"]).astype(float),
            np.nan,
        )

    ff.loc[:, "mkt_vol_20d"] = ff["mkt_ret"].rolling(20, min_periods=10).std()
    ff.loc[:, "mkt_ret_20d"] = (1.0 + ff["mkt_ret"]).rolling(
        20, min_periods=10
    ).apply(np.prod, raw=True) - 1.0

    vix = pd.read_csv(
        RAW_DIR / "cboe_daily.csv",
        parse_dates=["date"],
        usecols=["date", "vix"],
    )
    vix = vix.sort_values("date").dropna(subset=["vix"])
    vix.loc[:, "vix"] = pd.to_numeric(vix["vix"], errors="coerce")
    vix = vix.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    ff = ff.merge(vix[["date", "vix"]], on="date", how="left")
    ff.loc[:, "year"] = ff["date"].dt.year.astype(int)
    if ff["date"].duplicated().any():
        raise ValueError("Market panel has duplicate dates after VIX merge.")
    return ff


def compute_trailing_year_metrics(
    year: int,
    window: int,
    q: float,
) -> pd.DataFrame | None:
    base = f"sp500_daily_ciz_{year}"
    cube_path = GRAPH_CUBE_DIR / f"tcorr_cube_{base}_w{window}.npy"
    dates_path = GRAPH_CUBE_DIR / f"metadata_dates_{base}.csv"
    if not cube_path.exists() and (IQD_DIR / f"metadata_dates_{base}.csv").exists():
        dates_path = IQD_DIR / f"metadata_dates_{base}.csv"
    if not cube_path.exists() or not dates_path.exists():
        print(
            f"  [skip] {year}: missing trailing-correlation cube or dates metadata. "
            "Run 02-b_trailing_correlation.py first."
        )
        return None

    dates_df = pd.read_csv(dates_path, usecols=["dlycaldt"])
    dates = pd.to_datetime(dates_df["dlycaldt"]).to_numpy()
    cube = np.load(cube_path, mmap_mode="r")
    if cube.ndim != 3 or cube.shape[1] != cube.shape[2]:
        raise ValueError(
            f"Unexpected trailing-correlation cube shape for {year}: {cube.shape}"
        )
    T, N, _ = cube.shape
    if T != len(dates):
        raise ValueError(
            f"{year}: cube has {T} days but metadata has {len(dates)}."
        )

    rows = []
    t0 = time.time()

    for t in range(T):
        C = np.asarray(cube[t], dtype=float)
        row = corr_graph_metrics(C, q)
        row["date"] = dates[t]
        row["matrix_index"] = t
        rows.append(row)

    out = pd.DataFrame(rows)
    out["year"] = int(year)
    print(
        f"  {year}: {T} days, N={N}, mean density={out['density'].mean():.4f}, "
        f"mean giant={out['giant_frac'].mean():.3f} [{time.time() - t0:.1f}s]"
    )
    return out


def load_or_build_graph_metrics(
    window: int,
    q: float,
    out_dir: Path,
    rebuild: bool,
) -> pd.DataFrame:
    qtag = format_q(q)
    graph_path = out_dir / f"daily_trailing_graph_metrics_w{window}_q{qtag}.csv"
    if graph_path.exists() and not rebuild:
        print(f"Reusing graph metrics: {graph_path}")
        df = pd.read_csv(graph_path, parse_dates=["date"])
        return df

    print(f"Building daily trailing-correlation graph metrics: window={window}, q={qtag}")
    parts = []
    for year in YEARS:
        part = compute_trailing_year_metrics(year, window, q)
        if part is not None:
            parts.append(part)
    if not parts:
        raise SystemExit(
            "No trailing-correlation yearly metrics were built. "
            "Run 02-b_trailing_correlation.py first."
        )
    graph_df = pd.concat(parts, ignore_index=True)
    graph_df["date"] = pd.to_datetime(graph_df["date"])
    graph_df = graph_df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    graph_df.to_csv(graph_path, index=False)
    print(f"Wrote {graph_path}")
    return graph_df


def safe_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return float(roc_auc_score(y_true, prob))


def binary_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    alert: np.ndarray,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    a = np.asarray(alert, dtype=bool)
    tp = int(np.sum((a == 1) & (y == 1)))
    fp = int(np.sum((a == 1) & (y == 0)))
    fn = int(np.sum((a == 0) & (y == 1)))
    tn = int(np.sum((a == 0) & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    ap = float(average_precision_score(y, p)) if y.sum() > 0 else np.nan
    brier = float(brier_score_loss(y, p))
    ybar = float(np.mean(y)) if y.size else np.nan
    base_brier = float(np.mean((y - ybar) ** 2)) if y.size else np.nan
    brier_skill = (
        1.0 - brier / base_brier
        if np.isfinite(base_brier) and base_brier > 1e-15 else np.nan
    )
    return {
        "auc": safe_auc(y, p),
        "ap": ap,
        "brier": brier,
        "brier_skill": float(brier_skill),
        "alert_rate": float(a.mean()),
        "precision": float(precision),
        "recall": float(recall),
        "false_alarm_rate": float(false_alarm_rate),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def make_logistic_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def make_bdt_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        random_state=42,
    )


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


def run_validation(
    panel: pd.DataFrame,
    label_col: str,
    label_meta: dict,
    models: list[str],
    min_train_years: int,
    threshold_quantile: float,
) -> tuple[pd.DataFrame, pd.DataFrame, int, bool]:
    end_col = label_meta["end_col"]
    years = sorted(panel["year"].dropna().unique().astype(int).tolist())
    preds = []
    fold_rows = []
    expected_test_rows = 0
    purge_ok = True
    fold_count = 0

    for test_year in years:
        test_mask = panel["year"] == test_year
        test = panel[test_mask].copy()
        if test.empty:
            continue
        test_start = test["date"].min()

        train = panel[panel["year"] < test_year].copy()
        train = train[
            train[end_col].notna()
            & (train[end_col] < test_start)
        ].copy()
        train = train.dropna(subset=[label_col] + GRAPH_FEATURES + CONTROL_FEATURES)
        test = test.dropna(subset=[label_col] + GRAPH_FEATURES + CONTROL_FEATURES)

        if train.empty or test.empty:
            continue
        if train["year"].nunique() < min_train_years:
            continue
        if train["year"].max() >= test_year:
            raise AssertionError("Training data include test year or later.")
        if train[end_col].max() >= test_start:
            purge_ok = False
            raise AssertionError("Training label windows overlap the test period.")

        y_train = train[label_col].astype(int).to_numpy()
        y_test = test[label_col].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2:
            print(f"  [skip] test_year={test_year}: training has one class")
            continue

        fold_count += 1
        expected_test_rows += len(test)

        for model_name in models:
            features = MODEL_SPECS[model_name]
            X_train = train[features].to_numpy(dtype=float)
            X_test = test[features].to_numpy(dtype=float)
            if model_name in LOGISTIC_MODELS:
                model = make_logistic_pipeline()
            else:
                model = make_bdt_model()
            model.fit(X_train, y_train)
            prob = np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)
            prob = np.clip(prob, 0.0, 1.0)
            train_prob = np.asarray(model.predict_proba(X_train)[:, 1], dtype=float)
            train_prob = np.clip(train_prob, 0.0, 1.0)
            threshold = float(np.quantile(train_prob, threshold_quantile))
            alert = prob >= threshold

            fold_metrics = binary_metrics(y_test, prob, alert)
            fold_metrics.update(
                {
                    "model": model_name,
                    "label": label_col,
                    "test_year": int(test_year),
                    "train_years": int(train["year"].nunique()),
                    "n_train": int(len(train)),
                    "n_train_events": int(y_train.sum()),
                    "n_test": int(len(test)),
                    "n_test_events": int(y_test.sum()),
                    "alert_threshold": threshold,
                }
            )
            fold_rows.append(fold_metrics)

            preds.append(
                pd.DataFrame(
                    {
                        "date": test["date"].to_numpy(),
                        "year": int(test_year),
                        "label": label_col,
                        "model": model_name,
                        "y_true": y_test,
                        "probability": prob,
                        "alert": alert,
                        "alert_threshold": threshold,
                    }
                )
            )

    if not preds:
        raise SystemExit("No validation folds were produced.")
    return (
        pd.concat(preds, ignore_index=True),
        pd.DataFrame(fold_rows),
        expected_test_rows,
        purge_ok,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P2-a long-history IQD graph early-warning model"
    )
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--q", type=float, default=0.01)
    parser.add_argument(
        "--label-col",
        choices=sorted(LABELS),
        default="crash_60d_15pct",
    )
    parser.add_argument("--min-train-years", type=int, default=10)
    parser.add_argument("--threshold-quantile", type=float, default=0.90)
    parser.add_argument("--models", default=DEFAULT_MODELS)
    parser.add_argument(
        "--output-dir",
        default="Data/policy_use_cases/P2-a_early_warning",
    )
    parser.add_argument(
        "--rebuild-graph-metrics",
        action="store_true",
        help="Ignore cached daily IQD graph metrics and rebuild them.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not (0.0 < args.threshold_quantile < 1.0):
        raise SystemExit("--threshold-quantile must be between 0 and 1.")
    if args.min_train_years < 1:
        raise SystemExit("--min-train-years must be at least 1.")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    label_col = args.label_col
    label_meta = LABELS[label_col]
    qtag = format_q(args.q)
    outputs = [
        out_dir / f"predictions_{label_col}.csv.gz",
        out_dir / f"metrics_by_fold_{label_col}.csv",
        out_dir / f"metrics_summary_{label_col}.csv",
        out_dir / f"early_warning_summary_{label_col}.md",
        out_dir / f"validation_checks_{label_col}.txt",
    ]
    if not args.overwrite and any(p.exists() for p in outputs):
        raise SystemExit(
            f"Outputs already exist in {out_dir}; use --overwrite to replace them."
        )

    models = parse_models(args.models)
    print("Loading market data...")
    market = load_market()
    print(
        f"Market rows={len(market)}, dates {market['date'].min().date()} "
        f"to {market['date'].max().date()}"
    )

    graph = load_or_build_graph_metrics(
        args.window,
        args.q,
        out_dir,
        args.rebuild_graph_metrics,
    )
    graph["date"] = pd.to_datetime(graph["date"])
    if "year" not in graph.columns:
        graph["year"] = graph["date"].dt.year

    graph = graph.drop(columns=["year"], errors="ignore")
    market = market.drop(columns=["year"], errors="ignore")
    panel = graph.merge(market, on="date", how="inner")
    panel["year"] = panel["date"].dt.year.astype(int)
    panel = panel.sort_values("date").reset_index(drop=True)
    panel = panel.dropna(subset=[label_col] + GRAPH_FEATURES + CONTROL_FEATURES)
    if panel.empty:
        raise SystemExit(
            "Panel is empty after merging graph metrics, market data, and complete cases."
        )

    panel_path = out_dir / f"daily_analysis_panel_{label_col}.csv"
    panel.to_csv(panel_path, index=False)

    print(
        f"Model panel rows={len(panel)}, dates {panel['date'].min().date()} "
        f"to {panel['date'].max().date()}, events={int(panel[label_col].sum())}"
    )
    print(f"Models: {models}")

    predictions, by_fold, expected_test_rows, purge_ok = run_validation(
        panel=panel,
        label_col=label_col,
        label_meta=label_meta,
        models=models,
        min_train_years=args.min_train_years,
        threshold_quantile=args.threshold_quantile,
    )

    predictions.to_csv(outputs[0], index=False)
    by_fold.to_csv(outputs[1], index=False)

    summary_rows = []
    for model_name in models:
        g = predictions[predictions["model"] == model_name]
        folds = by_fold[by_fold["model"] == model_name]
        pooled = binary_metrics(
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
                "macro_auc": float(folds["auc"].mean()),
                "macro_ap": float(folds["ap"].mean()),
                "alert_rate": float(g["alert"].mean()),
                "pooled_precision": pooled["precision"],
                "pooled_recall": pooled["recall"],
                "pooled_false_alarm_rate": pooled["false_alarm_rate"],
                "macro_precision": float(folds["precision"].mean()),
                "macro_recall": float(folds["recall"].mean()),
                "macro_false_alarm_rate": float(folds["false_alarm_rate"].mean()),
            }
        )
    metrics_summary = pd.DataFrame(summary_rows)
    metrics_summary.to_csv(outputs[2], index=False)

    # Validation checks.
    checks = []
    checks.append(("panel_nonempty", len(panel) > 0, f"rows={len(panel)}"))
    checks.append(("purge_horizon_overlap", purge_ok, "train label windows end before test start"))
    checks.append(("fold_count_positive", by_fold["test_year"].nunique() > 0, f"folds={by_fold['test_year'].nunique()}"))
    checks.append(
        (
            "probabilities_finite_0_1",
            bool(np.isfinite(predictions["probability"]).all() and (predictions["probability"] >= 0).all() and (predictions["probability"] <= 1).all()),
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
    all_ok = all(ok for _, ok, _ in checks)
    with open(outputs[4], "w") as f:
        f.write(f"P2-a validation checks ({label_col})\n")
        f.write("=" * 70 + "\n")
        for name, ok, detail in checks:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
        f.write("-" * 70 + "\n")
        f.write(f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed.\n")

    # Markdown summary.
    lines = []
    lines.append(f"# P2-a early-warning pilot: {label_col}\n")
    lines.append("## Setup\n")
    lines.append(f"- IQD window: w={args.window}; q={qtag}.")
    lines.append(
        f"- Label: forward drawdown over next {label_meta['horizon']} trading days "
        f"<= {label_meta['threshold']:.0%}."
    )
    lines.append(
        f"- Panel: {len(panel)} complete-case days, {panel['date'].min().date()} "
        f"to {panel['date'].max().date()}; event days={int(panel[label_col].sum())}."
    )
    lines.append(
        f"- Validation: expanding window, test years after at least "
        f"{args.min_train_years} training years; training rows whose forward "
        "label window reaches the test year are purged."
    )
    lines.append(
        f"- Alert threshold: {args.threshold_quantile:.0%} quantile of each "
        "fold's training-score distribution."
    )
    lines.append(f"- Models: {', '.join(models)}.")
    lines.append("")
    lines.append("## Out-of-sample metrics\n")
    lines.append(
        "Pooled metrics use all out-of-sample test rows. Macro metrics average "
        "fold metrics across test years. AUC and AP measure ranking; lower Brier "
        "is better. Precision, recall, and false alarm rate use the training-set "
        "alert threshold.\n"
    )
    lines.append(
        "| model | pooled AUC | pooled AP | pooled Brier | macro AUC | alert rate | recall | precision | false alarm rate |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in metrics_summary.sort_values("pooled_auc", ascending=False).iterrows():
        def fmt(x):
            return "NA" if pd.isna(x) else f"{x:.3f}"
        lines.append(
            f"| {r['model']} | {fmt(r['pooled_auc'])} | {fmt(r['pooled_ap'])} | "
            f"{fmt(r['pooled_brier'])} | {fmt(r['macro_auc'])} | "
            f"{fmt(r['alert_rate'])} | {fmt(r['pooled_recall'])} | "
            f"{fmt(r['pooled_precision'])} | {fmt(r['pooled_false_alarm_rate'])} |"
        )
    lines.append("")
    lines.append("## Files\n")
    lines.append(f"- `{outputs[0].relative_to(PROJECT_ROOT)}`")
    lines.append(f"- `{outputs[1].relative_to(PROJECT_ROOT)}`")
    lines.append(f"- `{outputs[2].relative_to(PROJECT_ROOT)}`")
    lines.append(f"- `{outputs[4].relative_to(PROJECT_ROOT)}`")
    lines.append(f"- `{panel_path.relative_to(PROJECT_ROOT)}`")
    graph_file = out_dir / f"daily_trailing_graph_metrics_w{args.window}_q{qtag}.csv"
    if graph_file.exists():
        lines.append(f"- `{graph_file.relative_to(PROJECT_ROOT)}`")
    lines.append("")
    lines.append("## Interpretation limits\n")
    lines.append(
        "- This is an out-of-sample prediction exercise. It does not show that "
        "correlation or graph structure causes crashes."
    )
    lines.append(
        "- It does not test policy interventions and cannot establish that a "
        "policy would prevent a crash."
    )
    lines.append(
        "- Post-ORC graphs are not used here because they cover only 12 years. "
        "This script uses raw trailing-correlation threshold graphs for the long sample."
    )
    lines.append("")
    lines.append(f"Checks: {sum(ok for _, ok, _ in checks)}/{len(checks)} passed.")
    lines.append("")
    outputs[3].write_text("\n".join(lines))

    print(f"Wrote {outputs[3]}")
    print(f"Validation checks: {'PASS' if all_ok else 'FAIL'}")
    print(metrics_summary.to_string(index=False))


if __name__ == "__main__":
    main()
