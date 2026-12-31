#!/usr/bin/env python3
"""P2-f: test whether point-in-time macro & credit features beat VIX out of sample.

This is a prediction study, not a causal policy evaluation.

What it does:
  1. Loads market returns/VIX (via P2-a) and point-in-time aligned macro/credit
     indicators from Data/R01-0_raw_data/macro_pit_daily.csv (built by 01-b).
  2. Benchmarks VIX-only and raw VIX directly against:
       - macro_only           (L2 logistic regression)
       - macro_plus_graph     (macro features + multi-scale graph features)
       - vix_plus_macro       (L2 logistic regression)
       - vix_plus_macro_gbdt  (shallow regularized HistGradientBoosting)
     on identical purged expanding-window folds. The multi-scale graph features
     are the 7 trailing-correlation scales and cross-scale features from P2-b
     (cached daily CSVs in Data/policy_use_cases/P2-b_multiscale_early_warning).
     macro_plus_graph is also compared directly with macro_only in the paired
     bootstrap.
  3. Evaluates:
       - Pooled and within-year AUC with 1,000-rep whole-year block bootstrap
         confidence intervals against VIX-only (reusing P2-d / P3-e logic).
       - Crash-episode detection and false-alarm runs against the 1,000-shift
         chance baseline (reusing P2-e logic).
       - Risk-overlay Sharpe, max drawdown, and 1,000-shift placebo p-values
         (reusing P3-b logic).

Outputs go to Data/policy_use_cases/P2-f_macro_early_warning/.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
os.chdir(PROJECT_ROOT)
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))


def load_module(name: str, path: Path):
    if not path.exists():
        raise SystemExit(f"Missing helper module: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P2A = load_module(
    "p2a_helpers_for_p2f",
    CODE_ROOT / "policy_use_cases" / "P2-a_early_warning_model.py",
)
P2D = load_module(
    "p2d_helpers_for_p2f",
    CODE_ROOT / "policy_use_cases" / "P2-d_graph_vs_vix_simple_corr.py",
)
P2E = load_module(
    "p2e_helpers_for_p2f",
    CODE_ROOT / "policy_use_cases" / "P2-e_crash_episode_metrics.py",
)
P3B = load_module(
    "p3b_helpers_for_p2f",
    CODE_ROOT / "policy_use_cases" / "P3-b_risk_overlay_audit.py",
)
P3E = load_module(
    "p3e_helpers_for_p2f",
    CODE_ROOT / "policy_use_cases" / "P3-e_within_year_auc.py",
)

RAW_DIR = DATA_ROOT / "R01-0_raw_data"
DEFAULT_MACRO_CSV = RAW_DIR / "macro_pit_daily.csv"
DEFAULT_GRAPH_DIR = DATA_ROOT / "policy_use_cases" / "P2-b_multiscale_early_warning"
OUT_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P2-f_macro_early_warning"
# Same 7 scales as the P2-b default multi-scale model.
MULTISCALE_SCALES = [
    (120, 0.005),
    (120, 0.01),
    (120, 0.02),
    (120, 0.05),
    (35, 0.01),
    (70, 0.01),
    (180, 0.01),
]
CROSS_SCALE_METRICS = ["mean_iqd", "giant_frac", "degree_cv"]
LABELS = dict(P2A.LABELS)
LABEL_CHOICES = sorted(LABELS)

# Macro and credit features used by this study (all present in
# Data/R01-0_raw_data/macro_pit_daily.csv). Late-starting series (HY spreads,
# 1986+, represented by Baa−10y spread) are imputed with the training-fold median inside each fit.
CORE_MACRO_FEATURES = [
    "baa_t10y_spread",
    "baa_t10y_spread_chg_5d",
    "baa_t10y_spread_chg_20d",
    "baa_t10y_spread_z252",
    "baa_minus_vix_z252",
    "aaa_t10y_spread_chg_20d",
    "t10y3m",
    "t10y3m_chg_20d",
    "t10y2y",
]


def format_q(q: float) -> str:
    return f"{q:g}"


def load_multiscale_features(
    panel: pd.DataFrame,
    graph_dir: Path,
    scales: list[tuple[int, float]],
) -> tuple[pd.DataFrame, list[str]]:
    """Add P2-b multi-scale graph features to a daily panel."""
    out = panel.copy()
    graph_cols: list[str] = []
    for window, q in scales:
        tag = f"w{int(window)}_q{format_q(float(q))}"
        path = graph_dir / f"daily_trailing_graph_metrics_{tag}.csv"
        if not path.exists():
            raise SystemExit(
                f"Missing P2-b scale file: {path}. Run P2-b first."
            )
        g = pd.read_csv(path, parse_dates=["date"])
        g = g[["date"] + list(P2A.GRAPH_FEATURES)].drop_duplicates("date")
        rename = {c: f"{tag}__{c}" for c in P2A.GRAPH_FEATURES}
        g = g.rename(columns=rename)
        out = out.merge(g, on="date", how="left")
        graph_cols.extend(rename[c] for c in P2A.GRAPH_FEATURES)
    for metric in CROSS_SCALE_METRICS:
        cols = [f"w{int(w)}_q{format_q(float(q))}__{metric}" for w, q in scales]
        if len(cols) < 2:
            continue
        range_col = f"cross_scale__{metric}__range"
        mean_col = f"cross_scale__{metric}__mean"
        out[range_col] = out[cols].max(axis=1) - out[cols].min(axis=1)
        out[mean_col] = out[cols].mean(axis=1)
        graph_cols.extend([range_col, mean_col])
    return out.sort_values("date").reset_index(drop=True), graph_cols


def make_shallow_gbdt():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.03,
        max_depth=2,
        max_leaf_nodes=4,
        min_samples_leaf=100,
        l2_regularization=5.0,
        random_state=42,
    )


def run_macro_validation(
    panel: pd.DataFrame,
    label_col: str,
    label_meta: dict,
    macro_cols: list[str],
    min_train_years: int,
    threshold_quantile: float,
    graph_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    end_col = label_meta["end_col"]
    years = sorted(panel["year"].dropna().unique().astype(int).tolist())

    model_specs = {
        "vix_only": (["vix"], "logistic"),
        "macro_only": (macro_cols, "logistic"),
        "vix_plus_macro": (["vix"] + macro_cols, "logistic"),
        "vix_plus_macro_gbdt": (["vix"] + macro_cols, "gbdt"),
    }
    if graph_cols:
        model_specs["macro_plus_graph"] = (macro_cols + graph_cols, "logistic")

    preds = []
    fold_rows = []
    purge_ok = True

    for test_year in years:
        test = panel[panel["year"] == test_year].copy()
        if test.empty:
            continue
        test_start = test["date"].min()
        train = panel[panel["year"] < test_year].copy()
        train = train[train[end_col].notna() & (train[end_col] < test_start)].copy()
        train = train.dropna(subset=[label_col, "vix"]).copy()
        test = test.dropna(subset=[label_col, "vix"]).copy()

        if train.empty or test.empty:
            continue
        if train["year"].nunique() < min_train_years:
            continue
        if train[end_col].max() >= test_start:
            purge_ok = False
            raise AssertionError("Training label windows overlap the test period.")

        y_train = train[label_col].astype(int).to_numpy()
        y_test = test[label_col].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2:
            continue

        for model_name, (feat_cols, family) in model_specs.items():
            # Keep only macro columns that have at least some non-NaN training rows
            usable_cols = [
                c for c in feat_cols if train[c].notna().sum() >= 30
            ]
            if not usable_cols:
                continue

            X_train = train[usable_cols].to_numpy(dtype=float)
            X_test = test[usable_cols].to_numpy(dtype=float)

            if family == "logistic":
                clf = P2A.make_logistic_pipeline()
            else:
                clf = make_shallow_gbdt()

            clf.fit(X_train, y_train)
            prob = np.clip(np.asarray(clf.predict_proba(X_test)[:, 1], dtype=float), 0.0, 1.0)
            train_prob = np.clip(np.asarray(clf.predict_proba(X_train)[:, 1], dtype=float), 0.0, 1.0)
            threshold = float(np.quantile(train_prob, threshold_quantile))
            alert = prob >= threshold

            fm = P2A.binary_metrics(y_test, prob, alert)
            fm.update(
                {
                    "model": model_name,
                    "label": label_col,
                    "test_year": int(test_year),
                    "n_train": int(len(train)),
                    "n_test": int(len(test)),
                    "n_test_events": int(y_test.sum()),
                    "n_features_used": int(len(usable_cols)),
                    "alert_threshold": threshold,
                }
            )
            fold_rows.append(fm)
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
                        "train_threshold": threshold,
                    }
                )
            )

    if not preds:
        raise SystemExit("No validation folds produced.")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(fold_rows), purge_ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P2-f: point-in-time macro & credit features vs VIX benchmark"
    )
    parser.add_argument("--labels", default="crash_20d_10pct,crash_60d_15pct")
    parser.add_argument(
        "--macro-csv",
        default=str(DEFAULT_MACRO_CSV.relative_to(PROJECT_ROOT)),
    )
    parser.add_argument(
        "--graph-dir",
        default=str(DEFAULT_GRAPH_DIR.relative_to(PROJECT_ROOT)),
        help="Folder with P2-b daily_trailing_graph_metrics CSVs (empty to skip).",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=1984,
        help="Optional start year (e.g., 1997 when HY OAS begins, or 1984).",
    )
    parser.add_argument("--min-train-years", type=int, default=10)
    parser.add_argument("--threshold-quantile", type=float, default=0.90)
    parser.add_argument("--bootstrap-reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default=str(OUT_DIR_DEFAULT.relative_to(PROJECT_ROOT)),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    macro_path = Path(args.macro_csv)
    if not macro_path.is_absolute():
        macro_path = PROJECT_ROOT / macro_path
    if not macro_path.exists():
        raise SystemExit(
            f"Missing macro file: {macro_path}. Run Code/01-b_fetch_macro_wrds.py first."
        )

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    market = P2A.load_market().reset_index(drop=True)
    macro = pd.read_csv(macro_path, parse_dates=["date"])
    macro_cols = [c for c in CORE_MACRO_FEATURES if c in macro.columns]
    if not macro_cols:
        raise SystemExit("No recognized macro feature columns found in macro CSV.")

    # H.15 rates for day t are published on the next business day.
    macro = macro.sort_values("date").reset_index(drop=True)
    macro[macro_cols] = macro[macro_cols].shift(1)

    panel_base = market.merge(
        macro[["date"] + macro_cols], on="date", how="inner"
    )
    panel_base = panel_base[panel_base["year"] >= int(args.start_year)].copy()
    panel_base = panel_base.sort_values("date").reset_index(drop=True)

    graph_cols: list[str] = []
    if args.graph_dir:
        graph_dir = Path(args.graph_dir)
        if not graph_dir.is_absolute():
            graph_dir = PROJECT_ROOT / graph_dir
        panel_base, graph_cols = load_multiscale_features(
            panel_base, graph_dir, MULTISCALE_SCALES
        )

    print(f"Loaded {len(macro_cols)} macro features: {macro_cols}")
    if graph_cols:
        print(f"Loaded {len(graph_cols)} multi-scale graph features from {args.graph_dir}")
    print(
        f"Aligned panel: {len(panel_base)} days "
        f"({panel_base['date'].min().date()} to {panel_base['date'].max().date()})"
    )

    for label_col in labels:
        label_meta = LABELS[label_col]
        panel = panel_base.dropna(subset=[label_col, "vix"]).copy()

        preds, by_fold, purge_ok = run_macro_validation(
            panel=panel,
            label_col=label_col,
            label_meta=label_meta,
            macro_cols=macro_cols,
            min_train_years=args.min_train_years,
            threshold_quantile=args.threshold_quantile,
            graph_cols=graph_cols,
        )

        # 1. Daily summary metrics
        summary_rows = []
        for model_name, g in preds.groupby("model", sort=True):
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
                    "within_year_auc": float(folds["auc"].mean()),
                    "alert_rate": float(g["alert"].mean()),
                    "pooled_recall": pooled["recall"],
                    "pooled_false_alarm_rate": pooled["false_alarm_rate"],
                }
            )
        summary_df = pd.DataFrame(summary_rows)

        # Raw VIX benchmark on exact same test dates
        vix_ref = preds[preds["model"] == "vix_only"][["date", "year", "y_true"]].merge(
            panel[["date", "vix"]], on="date", how="left"
        )
        raw_vix_pooled = P2D.fast_auc(
            vix_ref["y_true"].to_numpy(), vix_ref["vix"].to_numpy()
        )
        raw_vix_wy = float(
            vix_ref.groupby("year")
            .apply(lambda gy: P2D.fast_auc(gy["y_true"].to_numpy(), gy["vix"].to_numpy()))
            .dropna()
            .mean()
        )

        # 2. Paired whole-year block bootstrap vs vix_only
        boot_rows = []
        for m in [x for x in preds["model"].unique() if x != "vix_only"]:
            ref = "macro_only" if m == "macro_plus_graph" else "vix_only"
            boot_rows.extend(
                P2D.paired_auc_bootstrap(
                    preds, ref, m, args.bootstrap_reps, args.seed
                )
            )
            boot_rows.extend(
                P3E.paired_within_year_bootstrap(
                    preds, ref, m, "P2-f", label_col, args.bootstrap_reps
                )
            )
        boot_df = pd.DataFrame(boot_rows)

        # 3. Crash-episode detection & false-alarm runs (P2-e)
        test_dates = (
            preds[preds["model"] == "vix_only"]["date"]
            .drop_duplicates()
            .sort_values()
            .reset_index(drop=True)
        )
        episodes = P2E.build_market_episodes(market, label_col, test_dates)
        ep_rows = []
        rng = np.random.default_rng(args.seed)
        for model_name, g in preds.groupby("model", sort=True):
            _, ep_m = P2E.evaluate_model(g, episodes, market, label_col)
            chance = P2E.run_chance_baseline(
                g, episodes, market, label_col, args.bootstrap_reps, 20, rng
            )
            c_det = chance["detection_rate"].to_numpy(dtype=float)
            ep_rows.append(
                {
                    "model": model_name,
                    "n_episodes": ep_m["n_episodes"],
                    "detected_episodes": ep_m["detected_episodes"],
                    "detection_p_value": float(
                        (1 + np.sum(c_det >= ep_m["detection_rate"])) / (len(c_det) + 1)
                    ),
                    "false_alarm_episode_rate": ep_m["false_alarm_episode_rate"],
                    "mean_lead_time_days": ep_m["mean_lead_time_days"],
                }
            )
        ep_df = pd.DataFrame(ep_rows)

        # 4. Risk overlay & 1,000-shift placebo (P3-b)
        # Delay is applied once, in summarize() and placebo_test() below.
        daily_ov = P3B.overlay_table(
            predictions=preds,
            market=market,
            label=label_col,
            threshold_quantile=args.threshold_quantile,
            window_days=756,
            risk_off_exposure=0.0,
            delay_days=0,
        )
        ov_sum = P3B.summarize(daily_ov, delays=[1], costs=[10.0])
        ov_plac = P3B.placebo_test(
            daily=daily_ov,
            repeats=args.bootstrap_reps,
            cost_bps=10.0,
            delay=1,
            seed=args.seed,
            n_tests_total=preds["model"].nunique() * len(labels),
        )

        # Save artifacts
        preds.to_csv(out_dir / f"predictions_{label_col}.csv.gz", index=False)
        by_fold.to_csv(out_dir / f"metrics_by_fold_{label_col}.csv", index=False)
        summary_df.to_csv(out_dir / f"metrics_summary_{label_col}.csv", index=False)
        boot_df.to_csv(out_dir / f"paired_bootstrap_{label_col}.csv", index=False)
        ep_df.to_csv(out_dir / f"episode_summary_{label_col}.csv", index=False)
        ov_sum.to_csv(out_dir / f"overlay_summary_{label_col}.csv", index=False)
        ov_plac.to_csv(out_dir / f"overlay_placebo_{label_col}.csv", index=False)

        print(f"\n==================== {label_col} ====================")
        print(f"Raw VIX reference: pooled_auc={raw_vix_pooled:.3f}, within_year_auc={raw_vix_wy:.3f}")
        print("\n--- Daily Metrics ---")
        print(summary_df.to_string(index=False))
        print("\n--- Paired Bootstrap vs VIX-only (95% CI) ---")
        print(
            boot_df[
                ["model", "comparison", "metric", "estimate", "ci_low", "ci_high", "n_blocks"]
            ].to_string(index=False)
        )
        print("\n--- Crash Episode Detection & False Alarms (P2-e) ---")
        print(ep_df.to_string(index=False))
        print("\n--- Risk Overlay (1-day delay, 10 bps) & Placebo ---")
        print(
            ov_sum[
                ["model", "annualized_return", "sharpe", "max_drawdown", "avg_exposure"]
            ].to_string(index=False)
        )
        print(
            ov_plac[
                ["model", "real_sharpe", "placebo_sharpe_mean", "sharpe_p_value", "annualized_return_p_value"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
