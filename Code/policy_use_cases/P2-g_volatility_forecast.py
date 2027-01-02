#!/usr/bin/env python3
"""P2-g: does multi-scale correlation structure improve volatility forecasts beyond HAR + VIX?

This is a prediction study. The design is FROZEN by the pre-specification
committed in caf8466 (tag prespec-items-1-2), to-do item 1. Every choice below
is a constant, not a command-line option, so a run cannot be tuned after the
fact.

Design (see Documentation/THESIS_REPORT.md, "To do", item 1):
  Target     log( mean squared market return over days t+1..t+20 ) + 1e-8
  HAR        log(r_t^2), log(5-day mean r^2), log(22-day mean r^2)   (+1e-8)
  Benchmark  HAR + log VIX
  Graph      benchmark + the multi-scale graph features P2-f uses for
             macro_plus_graph (7 scales x 11 metrics + 6 cross-scale = 83)
  Model      ridge regression, standardised features, median imputation,
             penalty 1.0, no tuning
  Forecast   variance = exp(prediction)
  Loss       QLIKE = y/yhat - log(y/yhat) - 1, y = realized variance
  Folds      expanding window, refit once per test year, test years 2000-2025,
             training rows only if their 20-day label window ends before the
             first day of the test year
  Inference  whole-year block bootstrap, 1,000 reps, seed 42; the 97.5% CI is
             the 1.25th-98.75th percentile of the pooled mean QLIKE difference
             (benchmark minus graph model)
  Pass rule  ALL of: mean difference > 0; CI lower bound > 0; the graph model
             has the lower loss in at least 60% of test years.

Implementation notes (clarifications, not changes to the design):
  * VIX starts in 1990, and the benchmark needs it. All models are therefore
    trained and scored on the same rows, and training starts in 1990. That
    still gives exactly 10 training years before the first test year (2000).
  * "Pooled mean" weights each test day equally; resampling is by whole
    calendar years.
  * har_only and vix_only are descriptive reference rows. They carry no
    inference and are not part of the pass rule.

Run:   python Code/policy_use_cases/P2-g_volatility_forecast.py
Check: python Code/policy_use_cases/P2-g_volatility_forecast.py --self-test
Outputs go to Data/policy_use_cases/P2-g_volatility_forecast/.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
os.chdir(PROJECT_ROOT)
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

OUT_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P2-g_volatility_forecast"
GRAPH_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P2-b_multiscale_early_warning"

# ---- PRE-SPECIFIED CONSTANTS (caf8466). Do not change after seeing results. ----
EPS = 1e-8
HORIZON = 20
RIDGE_ALPHA = 1.0
FIRST_TEST_YEAR = 2000
LAST_TEST_YEAR = 2025
MIN_TRAIN_YEARS = 10
MIN_NONNAN_TRAIN = 30
BOOTSTRAP_REPS = 1000
SEED = 42
CI_LOW_PCT, CI_HIGH_PCT = 1.25, 98.75
MIN_YEAR_SHARE = 0.60
# --------------------------------------------------------------------------------

HAR_COLS = ["log_rv1", "log_rv5", "log_rv22"]
BENCH_COL = "har_vix"
GRAPH_COL = "har_vix_graph"


# ----------------------------------------------------------------------------
# Features and target
# ----------------------------------------------------------------------------
def build_har_frame(market: pd.DataFrame) -> pd.DataFrame:
    """HAR regressors (information up to and including day t) and the 20-day target."""
    m = market[["date", "year", "mkt_ret", "vix", "label_end_date_20d"]].copy()
    m = m.sort_values("date").reset_index(drop=True)
    r2 = m["mkt_ret"] ** 2
    m["log_rv1"] = np.log(r2 + EPS)
    m["log_rv5"] = np.log(r2.rolling(5, min_periods=5).mean() + EPS)
    m["log_rv22"] = np.log(r2.rolling(22, min_periods=22).mean() + EPS)
    m["log_vix"] = np.log(m["vix"].where(m["vix"] > 0))
    # rolling(20) at row t+20 covers rows t+1..t+20; shifting by -20 puts it on row t.
    m["y_var"] = r2.rolling(HORIZON, min_periods=HORIZON).mean().shift(-HORIZON)
    m["y_log"] = np.log(m["y_var"] + EPS)
    return m


def make_ridge() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=RIDGE_ALPHA)),
        ]
    )


def qlike(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    ratio = y / yhat
    return ratio - np.log(ratio) - 1.0


# ----------------------------------------------------------------------------
# Walk-forward validation
# ----------------------------------------------------------------------------
def run_validation(panel: pd.DataFrame, graph_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    specs = {
        "har_only": list(HAR_COLS),
        "vix_only": ["log_vix"],
        BENCH_COL: list(HAR_COLS) + ["log_vix"],
        GRAPH_COL: list(HAR_COLS) + ["log_vix"] + list(graph_cols),
    }
    need = HAR_COLS + ["log_vix", "y_log", "y_var", "label_end_date_20d"]
    base = panel.dropna(subset=need).copy()
    base = base[base["y_var"] > 0].copy()

    out = []
    checks = {"purge_ok": True, "min_train_years_ok": True}
    for test_year in range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1):
        test = base[base["year"] == test_year]
        if test.empty:
            continue
        in_year = panel.loc[panel["year"] == test_year, "date"]
        test_start = in_year.min()
        train = base[(base["year"] < test_year) & (base["label_end_date_20d"] < test_start)]
        if train["label_end_date_20d"].max() >= test_start:
            checks["purge_ok"] = False
            raise AssertionError("Training label windows overlap the test period.")
        if train["year"].nunique() < MIN_TRAIN_YEARS:
            checks["min_train_years_ok"] = False
            raise SystemExit(
                f"Test year {test_year}: only {train['year'].nunique()} training years "
                f"(need {MIN_TRAIN_YEARS})."
            )
        y_train = train["y_log"].to_numpy(dtype=float)
        frame = pd.DataFrame(
            {
                "date": test["date"].to_numpy(),
                "year": int(test_year),
                "y_var": test["y_var"].to_numpy(dtype=float),
                "y_log": test["y_log"].to_numpy(dtype=float),
                "n_train": int(len(train)),
            }
        )
        for name, cols in specs.items():
            usable = [c for c in cols if train[c].notna().sum() >= MIN_NONNAN_TRAIN]
            model = make_ridge().fit(train[usable].to_numpy(dtype=float), y_train)
            pred = model.predict(test[usable].to_numpy(dtype=float))
            frame[f"pred_{name}"] = pred
            frame[f"n_feat_{name}"] = len(usable)
        out.append(frame)
    if not out:
        raise SystemExit("No validation folds produced.")
    preds = pd.concat(out, ignore_index=True)
    for name in specs:
        preds[f"qlike_{name}"] = qlike(preds["y_var"].to_numpy(), np.exp(preds[f"pred_{name}"].to_numpy()))
    return preds, checks


# ----------------------------------------------------------------------------
# Inference and the pre-specified pass rule
# ----------------------------------------------------------------------------
def evaluate(preds: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    d = preds[f"qlike_{BENCH_COL}"] - preds[f"qlike_{GRAPH_COL}"]  # >0: graph model is better
    by_year = (
        pd.DataFrame({"year": preds["year"], "diff": d})
        .groupby("year")["diff"].agg(["sum", "count", "mean"]).reset_index()
    )
    S = by_year["sum"].to_numpy(float)
    N = by_year["count"].to_numpy(float)
    point = float(S.sum() / N.sum())

    rng = np.random.default_rng(SEED)
    k = len(by_year)
    idx = rng.integers(0, k, size=(BOOTSTRAP_REPS, k))
    stats = S[idx].sum(axis=1) / N[idx].sum(axis=1)
    lo, hi = np.percentile(stats, [CI_LOW_PCT, CI_HIGH_PCT])

    share = float((by_year["mean"] > 0).mean())
    criteria = {
        "mean_difference_positive": bool(point > 0),
        "ci_lower_bound_above_zero": bool(lo > 0),
        "graph_better_in_share_of_years": bool(share >= MIN_YEAR_SHARE),
    }
    result = {
        "n_test_days": int(N.sum()),
        "n_test_years": int(k),
        "mean_qlike_difference": point,
        "ci_low_97_5": float(lo),
        "ci_high_97_5": float(hi),
        "share_of_years_graph_better": share,
        "criteria": criteria,
        "PASS": bool(all(criteria.values())),
    }
    summary_rows = []
    for name in ("har_only", "vix_only", BENCH_COL, GRAPH_COL):
        summary_rows.append(
            {
                "model": name,
                "mean_qlike": float(preds[f"qlike_{name}"].mean()),
                "mse_log_variance": float(((preds[f"pred_{name}"] - preds["y_log"]) ** 2).mean()),
                "features_used": int(preds[f"n_feat_{name}"].iloc[-1]),
            }
        )
    yearly = pd.DataFrame({"year": preds["year"]})
    for name in ("har_only", "vix_only", BENCH_COL, GRAPH_COL):
        yearly[f"qlike_{name}"] = preds[f"qlike_{name}"]
    yearly = yearly.groupby("year").mean().reset_index()
    yearly["diff_bench_minus_graph"] = yearly[f"qlike_{BENCH_COL}"] - yearly[f"qlike_{GRAPH_COL}"]
    return result, pd.DataFrame(summary_rows), yearly


# ----------------------------------------------------------------------------
# Self-test on synthetic data (needs no project data)
# ----------------------------------------------------------------------------
def _synthetic_market(seed: int = 0, start_year: int = 1990, end_year: int = 2025) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(f"{start_year}-01-02", f"{end_year}-12-31")
    n = len(dates)
    h = np.zeros(n)
    for i in range(1, n):
        h[i] = 0.985 * h[i - 1] + 0.12 * rng.standard_normal()
    sigma = 0.008 * np.exp(h)
    ret = sigma * rng.standard_normal(n)
    df = pd.DataFrame({"date": dates, "mkt_ret": ret})
    df["year"] = df["date"].dt.year
    df["vix"] = 100.0 * sigma * np.sqrt(252) * np.exp(0.1 * rng.standard_normal(n))
    df["label_end_date_20d"] = df["date"].shift(-HORIZON)
    return df


def selftest() -> None:
    mk = _synthetic_market()
    har = build_har_frame(mk)
    r = mk["mkt_ret"].to_numpy()
    i = 500
    # alignment: target uses days t+1..t+20 only; HAR uses days <= t only
    assert np.isclose(har["y_var"].iloc[i], np.mean(r[i + 1 : i + 21] ** 2)), "target misaligned"
    assert np.isclose(har["log_rv5"].iloc[i], np.log(np.mean(r[i - 4 : i + 1] ** 2) + EPS)), "rv5 misaligned"
    assert np.isclose(har["log_rv22"].iloc[i], np.log(np.mean(r[i - 21 : i + 1] ** 2) + EPS)), "rv22 misaligned"
    assert har["y_var"].iloc[-HORIZON:].isna().all(), "last rows must have no target"
    assert har["log_rv22"].iloc[:21].isna().all(), "first 21 rows must have no rv22"
    # changing FUTURE returns must not change features at t, but must change the target at t
    mk2 = mk.copy()
    mk2.loc[i + 1 :, "mkt_ret"] *= 2.0
    har2 = build_har_frame(mk2)
    assert np.allclose(har.loc[:i, HAR_COLS], har2.loc[:i, HAR_COLS], equal_nan=True), "features use future data"
    assert not np.isclose(har["y_var"].iloc[i], har2["y_var"].iloc[i]), "target should depend on the future"
    print("[PASS] alignment and no-look-ahead checks")

    rng = np.random.default_rng(1)
    noise_cols = [f"g{j}" for j in range(20)]
    base = har.copy()
    for c in noise_cols:
        base[c] = rng.standard_normal(len(base))
    preds, checks = run_validation(base, noise_cols)
    res, _, _ = evaluate(preds)
    assert checks["purge_ok"] and res["n_test_years"] == 26, "fold design wrong"
    assert not res["PASS"], "pure-noise features must not pass the rule"
    print(f"[PASS] noise features do not pass (mean diff {res['mean_qlike_difference']:+.4f}, "
          f"CI {res['ci_low_97_5']:+.4f} to {res['ci_high_97_5']:+.4f}, years better {res['share_of_years_graph_better']:.2f})")

    # planted signal: a feature that contains part of the true future variance must pass
    sig = base.copy()
    sig["g0"] = sig["y_log"] + 0.5 * rng.standard_normal(len(sig))
    preds2, _ = run_validation(sig, noise_cols)
    res2, _, _ = evaluate(preds2)
    assert res2["PASS"], "a planted signal should be detected"
    print(f"[PASS] planted signal is detected (mean diff {res2['mean_qlike_difference']:+.4f}, "
          f"CI {res2['ci_low_97_5']:+.4f} to {res2['ci_high_97_5']:+.4f})")
    print("SELF-TEST OK")


# ----------------------------------------------------------------------------
# Real-data run
# ----------------------------------------------------------------------------
def load_module(name: str, path: Path):
    if not path.exists():
        raise SystemExit(f"Missing helper module: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "unknown"
    return {"commit": run("rev-parse", "HEAD"), "describe": run("describe", "--tags", "--always", "--dirty")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph-dir", default=str(GRAPH_DIR_DEFAULT.relative_to(PROJECT_ROOT)))
    ap.add_argument("--output-dir", default=str(OUT_DIR_DEFAULT.relative_to(PROJECT_ROOT)))
    ap.add_argument("--overwrite", action="store_true", help="Replace an existing result (every run is still logged).")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic-data checks and exit.")
    args = ap.parse_args()

    if args.self_test:
        selftest()
        return

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    summary_path = out_dir / "prespec_result.json"
    if summary_path.exists() and not args.overwrite:
        raise SystemExit(
            f"{summary_path} already exists. This is a pre-specified test; rerun only if the "
            "code or data changed, with --overwrite. Earlier runs are in run_log.jsonl."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    P2A = load_module("p2a_for_p2g", CODE_ROOT / "policy_use_cases" / "P2-a_early_warning_model.py")
    P2F = load_module("p2f_for_p2g", CODE_ROOT / "policy_use_cases" / "P2-f_macro_early_warning.py")

    market = P2A.load_market().reset_index(drop=True)
    panel = build_har_frame(market)
    graph_dir = Path(args.graph_dir)
    if not graph_dir.is_absolute():
        graph_dir = PROJECT_ROOT / graph_dir
    panel, graph_cols = P2F.load_multiscale_features(panel, graph_dir, P2F.MULTISCALE_SCALES)
    expected = len(P2A.GRAPH_FEATURES) * len(P2F.MULTISCALE_SCALES) + 2 * len(P2F.CROSS_SCALE_METRICS)
    print(f"Panel: {len(panel)} days ({panel['date'].min().date()} to {panel['date'].max().date()}), "
          f"{len(graph_cols)} graph features")

    preds, checks = run_validation(panel, graph_cols)
    result, summary, yearly = evaluate(preds)

    models = ["har_only", "vix_only", BENCH_COL, GRAPH_COL]
    same_rows = preds[[f"pred_{m}" for m in models]].notna().all().all()
    test_years = sorted(preds["year"].unique().tolist())
    check_list = [
        ("graph_feature_count_is_83", len(graph_cols) == expected == 83),
        ("test_years_2000_to_2025", test_years == list(range(FIRST_TEST_YEAR, LAST_TEST_YEAR + 1))),
        ("training_labels_end_before_test", checks["purge_ok"]),
        (f"at_least_{MIN_TRAIN_YEARS}_training_years", checks["min_train_years_ok"]),
        ("all_models_scored_on_same_rows_no_nan", bool(same_rows)),
        ("realized_variance_positive", bool((preds["y_var"] > 0).all())),
        ("graph_model_uses_more_features", bool(preds[f"n_feat_{GRAPH_COL}"].min() > preds[f"n_feat_{BENCH_COL}"].max())),
    ]
    for name, ok in check_list:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    result["checks"] = {n: bool(ok) for n, ok in check_list}
    result["all_checks_passed"] = all(ok for _, ok in check_list)

    preds.to_csv(out_dir / "predictions.csv.gz", index=False)
    summary.to_csv(out_dir / "summary_by_model.csv", index=False)
    yearly.to_csv(out_dir / "qlike_by_year.csv", index=False)
    result["git"] = git_state()
    result["run_time_utc"] = datetime.now(timezone.utc).isoformat()
    result["constants"] = {
        "ridge_alpha": RIDGE_ALPHA, "horizon": HORIZON, "bootstrap_reps": BOOTSTRAP_REPS, "seed": SEED,
        "test_years": [FIRST_TEST_YEAR, LAST_TEST_YEAR], "ci_percentiles": [CI_LOW_PCT, CI_HIGH_PCT],
        "min_year_share": MIN_YEAR_SHARE,
    }
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out_dir / "run_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({k: result[k] for k in ("run_time_utc", "git", "mean_qlike_difference", "ci_low_97_5", "PASS")}) + "\n")

    print("\nMean QLIKE by model (lower is better):")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nBenchmark ({BENCH_COL}) minus graph model, mean QLIKE over {result['n_test_days']} test days: "
          f"{result['mean_qlike_difference']:+.5f}")
    print(f"97.5% whole-year bootstrap CI: {result['ci_low_97_5']:+.5f} to {result['ci_high_97_5']:+.5f}")
    print(f"Graph model better in {result['share_of_years_graph_better']:.0%} of {result['n_test_years']} test years")
    for name, ok in result["criteria"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\nPRE-SPECIFIED RESULT: {'PASS' if result['PASS'] else 'DO NOT PASS'}"
          f"   (all checks passed: {result['all_checks_passed']})")
    print(f"Saved outputs to {out_dir}")


if __name__ == "__main__":
    main()
