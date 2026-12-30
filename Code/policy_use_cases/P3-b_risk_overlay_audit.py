#!/usr/bin/env python3
"""P3-b: audit P3-a risk overlay without retraining models.

Uses saved P3-a out-of-sample predictions. Recomputes a rolling target-rate
threshold from prior out-of-sample probabilities, then checks:
  - yearly alert rates against the target;
  - execution delay (0 or 1 extra trading day);
  - transaction costs (5, 10, 20 basis points);
  - yearly returns and 2008 behavior.

This script does not fit any model. It reads saved predictions and market data.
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
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P3A = load_module(
    "p3a_helpers_for_audit",
    CODE_ROOT / "policy_use_cases" / "P3-a_business_risk_overlay.py",
)
P2A = P3A.P2A


def compute_rolling_alerts(
    predictions: pd.DataFrame,
    threshold_quantile: float,
    window_days: int,
) -> pd.DataFrame:
    parts = []
    for _, g in predictions.groupby("model", sort=False):
        g = g.sort_values(["year", "date"]).copy()
        probs = g["probability"].to_numpy(dtype=float)
        train_thr = g["train_threshold"].to_numpy(dtype=float)
        thresholds = np.empty(len(g), dtype=float)
        seen = []
        for i, p in enumerate(probs):
            if len(seen) >= 20:
                recent = seen[-int(window_days):]
                thresholds[i] = float(
                    np.quantile(recent, threshold_quantile)
                )
            else:
                thresholds[i] = train_thr[i]
            seen.append(float(p))
        g.loc[:, "threshold_rolling_oos"] = thresholds
        g.loc[:, "alert_rolling_oos"] = (
            g["probability"] >= g["threshold_rolling_oos"]
        )
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def overlay_table(
    predictions: pd.DataFrame,
    market: pd.DataFrame,
    label: str,
    threshold_quantile: float,
    window_days: int,
    risk_off_exposure: float,
    delay_days: int = 0,
) -> pd.DataFrame:
    preds = compute_rolling_alerts(
        predictions, threshold_quantile, window_days
    )
    mkt = market.sort_values("date").reset_index(drop=True).copy()
    mkt.loc[:, "next_date"] = mkt["date"].shift(-1)
    mkt.loc[:, "next_mkt_ret"] = mkt["mkt_ret"].shift(-1)
    mkt.loc[:, "next_rf"] = mkt["rf"].shift(-1)

    dates = sorted(preds["date"].unique())
    start_date = pd.Timestamp(dates[0])
    end_date = pd.Timestamp(dates[-1])
    cal = mkt[
        (mkt["date"] >= start_date) & (mkt["date"] <= end_date)
    ].copy()
    cal = cal[cal["next_mkt_ret"].notna()].copy()

    parts = []
    for model, g in preds.groupby("model", sort=True):
        signal = g.sort_values("date").set_index("date")
        c = cal.copy()
        c.loc[:, "alert"] = (
            c["date"]
            .map(signal["alert_rolling_oos"].astype(bool))
            .ffill()
            .fillna(False)
            .astype(bool)
        )
        exposure = np.where(
            c["alert"].to_numpy(), risk_off_exposure, 1.0
        )
        delay = int(delay_days)
        if delay > 0 and len(exposure) > 0:
            exposure = np.concatenate(
                [np.full(delay, exposure[0]), exposure[:-delay]]
            )
        c.loc[:, "label"] = label
        c.loc[:, "model"] = model
        c.loc[:, "exposure"] = exposure
        parts.append(c)

    benchmark = cal.copy()
    benchmark.loc[:, "label"] = label
    benchmark.loc[:, "model"] = "buy_and_hold"
    benchmark.loc[:, "alert"] = False
    benchmark.loc[:, "exposure"] = 1.0
    parts.append(benchmark)
    return pd.concat(parts, ignore_index=True)


def summarize(
    daily: pd.DataFrame,
    delays: list[int],
    costs: list[float],
) -> pd.DataFrame:
    rows = []
    for (label, model), g in daily.groupby(["label", "model"], sort=True):
        g = g.sort_values("date")
        exp0 = g["exposure"].to_numpy(dtype=float)
        next_ret = g["next_mkt_ret"].to_numpy(dtype=float)
        next_rf = g["next_rf"].to_numpy(dtype=float)
        for delay in delays:
            if int(delay) == 0:
                exp = exp0
            else:
                exp = np.concatenate(
                    [np.full(int(delay), exp0[0]), exp0[:-int(delay)]]
                )
            turnover = np.abs(np.diff(exp, prepend=exp[0]))
            gross = (
                exp * next_ret + (1.0 - exp) * next_rf
            )
            for cost_bps in costs:
                net = gross - turnover * cost_bps / 10000.0
                wealth = np.cumprod(1.0 + net)
                total = float(wealth[-1] - 1.0)
                ann = (
                    float((1.0 + total) ** (252.0 / len(net)) - 1.0)
                    if total > -1.0
                    else np.nan
                )
                vol = float(np.std(net, ddof=1) * np.sqrt(252.0))
                excess = net - next_rf
                sharpe = (
                    float(
                        np.mean(excess)
                        / np.std(excess, ddof=1)
                        * np.sqrt(252.0)
                    )
                    if np.std(excess, ddof=1) > 0
                    else np.nan
                )
                peak = np.maximum.accumulate(wealth)
                rows.append(
                    {
                        "label": label,
                        "model": model,
                        "delay_days": int(delay),
                        "cost_bps": float(cost_bps),
                        "n_days": int(len(net)),
                        "total_return": total,
                        "annualized_return": ann,
                        "annualized_vol": vol,
                        "sharpe": sharpe,
                        "max_drawdown": float(
                            np.min(wealth / peak - 1.0)
                        ),
                        "avg_exposure": float(exp.mean()),
                        "alert_rate": float(g["alert"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def yearly_table(
    daily: pd.DataFrame,
    delay: int,
    cost_bps: float,
) -> pd.DataFrame:
    g = daily.copy()
    # Group by the year of the return date (next_date), not the signal date.
    g.loc[:, "year"] = pd.to_datetime(g["next_date"]).dt.year
    rows = []
    for (label, model, year), s in g.groupby(
        ["label", "model", "year"], sort=True
    ):
        s = s.sort_values("date")
        exp0 = s["exposure"].to_numpy(dtype=float)
        if delay == 0:
            exp = exp0
        else:
            exp = np.concatenate(
                [np.full(delay, exp0[0]), exp0[:-delay]]
            )
        turnover = np.abs(np.diff(exp, prepend=exp[0]))
        net = (
            exp * s["next_mkt_ret"].to_numpy(dtype=float)
            + (1.0 - exp) * s["next_rf"].to_numpy(dtype=float)
            - turnover * cost_bps / 10000.0
        )
        buyhold = s["next_mkt_ret"].to_numpy(dtype=float)
        rows.append(
            {
                "label": label,
                "model": model,
                "year": int(year),
                "delay_days": int(delay),
                "cost_bps": float(cost_bps),
                "strategy_return": float(np.prod(1.0 + net) - 1.0),
                "buyhold_return": float(
                    np.prod(1.0 + buyhold) - 1.0
                ),
                "avg_exposure": float(exp.mean()),
                "alert_rate": float(s["alert"].mean()),
            }
        )
    out = pd.DataFrame(rows)
    out.loc[:, "excess_return"] = (
        out["strategy_return"] - out["buyhold_return"]
    )
    return out


def placebo_test(
    daily: pd.DataFrame,
    repeats: int,
    cost_bps: float,
    delay: int,
    seed: int,
    n_tests_total: int = 0,
) -> pd.DataFrame:
    """Compare the real exposure with randomly time-shifted exposure."""
    rng = np.random.default_rng(seed)
    rows = []
    min_shift = 20
    for (label, model), g in daily.groupby(["label", "model"], sort=True):
        if model == "buy_and_hold":
            continue
        g = g.sort_values("date")
        exp0 = g["exposure"].to_numpy(dtype=float)
        if int(delay) > 0:
            exp = np.concatenate(
                [np.full(int(delay), exp0[0]), exp0[:-int(delay)]]
            )
        else:
            exp = exp0
        next_ret = g["next_mkt_ret"].to_numpy(dtype=float)
        next_rf = g["next_rf"].to_numpy(dtype=float)
        n = len(exp)
        if n <= 2 * min_shift:
            continue

        def metrics(exposure: np.ndarray) -> tuple[float, float, float]:
            turnover = np.abs(
                np.diff(exposure, prepend=exposure[0])
            )
            net = (
                exposure * next_ret
                + (1.0 - exposure) * next_rf
                - turnover * cost_bps / 10000.0
            )
            wealth = np.cumprod(1.0 + net)
            total = float(wealth[-1] - 1.0)
            ann = (
                float((1.0 + total) ** (252.0 / n) - 1.0)
                if total > -1.0
                else np.nan
            )
            excess = net - next_rf
            sd = float(np.std(excess, ddof=1))
            sharpe = (
                float(np.mean(excess) / sd * np.sqrt(252.0))
                if sd > 0
                else np.nan
            )
            peak = np.maximum.accumulate(wealth)
            mdd = float(np.min(wealth / peak - 1.0))
            return ann, sharpe, mdd

        real_ann, real_sharpe, real_mdd = metrics(exp)
        placebo_ann, placebo_sharpe, placebo_mdd = [], [], []
        for _ in range(max(1, int(repeats))):
            shift = int(rng.integers(min_shift, n - min_shift))
            a, s, m = metrics(np.roll(exp, shift))
            placebo_ann.append(a)
            placebo_sharpe.append(s)
            placebo_mdd.append(m)
        p_ann = np.asarray(placebo_ann, dtype=float)
        p_sharpe = np.asarray(placebo_sharpe, dtype=float)
        n_ann = int(np.isfinite(p_ann).sum())
        n_sharpe = int(np.isfinite(p_sharpe).sum())
        k_ann = int(np.sum(p_ann[np.isfinite(p_ann)] >= real_ann))
        k_sharpe = int(np.sum(p_sharpe[np.isfinite(p_sharpe)] >= real_sharpe))
        rows.append(
            {
                "label": label,
                "model": model,
                "delay_days": int(delay),
                "cost_bps": float(cost_bps),
                "n_repeats": int(len(p_ann)),
                "n_tests_total": int(n_tests_total),
                "real_annualized_return": real_ann,
                "real_sharpe": real_sharpe,
                "real_max_drawdown": real_mdd,
                "placebo_annualized_return_mean": float(
                    np.nanmean(p_ann)
                ),
                "placebo_annualized_return_std": float(
                    np.nanstd(p_ann, ddof=1)
                ),
                "placebo_sharpe_mean": float(np.nanmean(p_sharpe)),
                "placebo_sharpe_std": float(
                    np.nanstd(p_sharpe, ddof=1)
                ),
                "placebo_max_drawdown_mean": float(
                    np.nanmean(placebo_mdd)
                ),
                "annualized_return_p_value": float(
                    (k_ann + 1.0) / (n_ann + 1.0)
                ),
                "sharpe_p_value": float(
                    (k_sharpe + 1.0) / (n_sharpe + 1.0)
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit P3-a risk overlay from saved predictions"
    )
    parser.add_argument(
        "--labels", default="crash_20d_10pct,crash_60d_15pct"
    )
    parser.add_argument(
        "--input-dir", default="Data/policy_use_cases/P3-a_risk_overlay"
    )
    parser.add_argument(
        "--output-dir", default="Data/policy_use_cases/P3-b_risk_overlay_audit"
    )
    parser.add_argument("--threshold-quantile", type=float, default=0.90)
    parser.add_argument("--threshold-window-days", type=int, default=756)
    parser.add_argument("--risk-off-exposure", type=float, default=0.0)
    parser.add_argument("--delays", default="0,1")
    parser.add_argument("--cost-bps", default="5,10,20")
    parser.add_argument("--base-cost-bps", type=float, default=10.0)
    parser.add_argument("--placebo-repeats", type=int, default=1000)
    parser.add_argument("--placebo-delay", type=int, default=1)
    parser.add_argument("--placebo-seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    delays = [int(x) for x in args.delays.split(",") if x.strip()]
    costs = [float(x) for x in args.cost_bps.split(",") if x.strip()]
    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = PROJECT_ROOT / input_dir
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    output_files = []
    for label in labels:
        output_files.extend(
            [
                out_dir / f"audit_summary_{label}.csv",
                out_dir / f"audit_yearly_{label}.csv",
                out_dir / f"audit_alert_rates_{label}.csv",
                out_dir / f"audit_placebo_{label}.csv",
            ]
        )
    if not args.overwrite and any(p.exists() for p in output_files):
        raise SystemExit(
            f"Audit outputs already exist in {out_dir}; use --overwrite."
        )
    if args.placebo_repeats < 1000:
        raise SystemExit("--placebo-repeats must be at least 1000.")

    n_tests_total = 0
    for label in labels:
        pred_models = pd.read_csv(
            input_dir / f"predictions_{label}.csv.gz",
            usecols=["model"],
        )
        n_tests_total += int(
            pred_models.loc[pred_models["model"] != "buy_and_hold", "model"].nunique()
        )

    market = P2A.load_market()
    market.loc[:, "date"] = pd.to_datetime(market["date"])
    for label in labels:
        preds = pd.read_csv(
            input_dir / f"predictions_{label}.csv.gz",
            parse_dates=["date"],
        )
        daily = overlay_table(
            preds,
            market,
            label,
            args.threshold_quantile,
            args.threshold_window_days,
            args.risk_off_exposure,
        )
        summary = summarize(daily, delays, costs)
        yearly = yearly_table(daily, 0, args.base_cost_bps)
        yearly_delay1 = yearly_table(daily, 1, args.base_cost_bps)
        yearly = pd.concat([yearly, yearly_delay1], ignore_index=True)
        yearly.to_csv(
            out_dir / f"audit_yearly_{label}.csv", index=False
        )
        summary.to_csv(
            out_dir / f"audit_summary_{label}.csv", index=False
        )
        placebo = placebo_test(
            daily,
            args.placebo_repeats,
            args.base_cost_bps,
            args.placebo_delay,
            args.placebo_seed,
            n_tests_total=n_tests_total,
        )
        if not placebo.empty:
            placebo.to_csv(
                out_dir / f"audit_placebo_{label}.csv", index=False
            )

        rolls = compute_rolling_alerts(
            preds,
            args.threshold_quantile,
            args.threshold_window_days,
        )
        alert_rows = []
        target = 1.0 - args.threshold_quantile
        for (model, year), g in rolls.groupby(
            ["model", "year"], sort=True
        ):
            row = {
                "label": label,
                "model": model,
                "year": int(year),
                "target_alert_rate": target,
                "rolling_alert_rate": float(
                    g["alert_rolling_oos"].mean()
                ),
            }
            for mode, col in P3A.THRESHOLD_MODE_COLUMNS.items():
                if col in g.columns:
                    row[f"{mode}_alert_rate"] = float(g[col].mean())
            alert_rows.append(row)
        alert_df = pd.DataFrame(alert_rows)
        alert_df.to_csv(
            out_dir / f"audit_alert_rates_{label}.csv", index=False
        )
        print(
            f"{label}: audit rows={len(summary)}, "
            f"alert years={alert_df['year'].nunique()}"
        )


if __name__ == "__main__":
    main()
