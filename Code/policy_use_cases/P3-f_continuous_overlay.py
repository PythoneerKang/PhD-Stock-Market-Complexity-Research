#!/usr/bin/env python3
"""P3-f: continuous risk-overlay sizing and placebo audit from saved predictions.

Replaces the binary 0%/100% cash switch in P3-a/P3-b with smooth, rolling
quantile-band exposure scaling and an optional minimum trade deadband.

No models are retrained. Reads saved out-of-sample predictions from P3-a,
P3-d or P2-f, evaluates net return, Sharpe, max drawdown, turnover, and runs
the 1,000-shift time-shift placebo test from P3-b.

Outputs go to Data/policy_use_cases/P3-f_continuous_overlay/:
  continuous_overlay_summary_{label}.csv
  continuous_overlay_daily_{label}.csv.gz
  continuous_placebo_{label}.csv
  validation_checks_{label}.txt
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


P3A = load_module(
    "p3a_helpers_for_p3f",
    CODE_ROOT / "policy_use_cases" / "P3-a_business_risk_overlay.py",
)
P3B = load_module(
    "p3b_helpers_for_p3f",
    CODE_ROOT / "policy_use_cases" / "P3-b_risk_overlay_audit.py",
)
P2A = P3A.P2A


def compute_continuous_exposure(
    predictions: pd.DataFrame,
    q_low: float,
    q_high: float,
    window_days: int,
    min_exposure: float,
    min_trade_step: float,
) -> pd.DataFrame:
    """Map OOS probabilities to continuous [min_exposure, 1.0] weights."""
    parts = []
    for _, g in predictions.groupby("model", sort=False):
        g = g.sort_values(["year", "date"]).copy()
        probs = g["probability"].to_numpy(dtype=float)
        train_thr = g["train_threshold"].to_numpy(dtype=float)

        low_thr = np.empty(len(g), dtype=float)
        high_thr = np.empty(len(g), dtype=float)
        seen: list[float] = []

        for i, p in enumerate(probs):
            if len(seen) >= 20:
                recent = seen[-int(window_days):]
                low_thr[i] = float(np.quantile(recent, q_low))
                high_thr[i] = float(np.quantile(recent, q_high))
            else:
                high_thr[i] = train_thr[i]
                low_thr[i] = train_thr[i] * (q_low / max(q_high, 1e-6))
            seen.append(float(p))

        denom = np.maximum(high_thr - low_thr, 1e-12)
        risk_frac = np.clip((probs - low_thr) / denom, 0.0, 1.0)
        target_exp = 1.0 - (1.0 - float(min_exposure)) * risk_frac

        if min_trade_step > 0.0 and len(target_exp) > 0:
            filtered = np.empty_like(target_exp)
            curr = float(target_exp[0])
            filtered[0] = curr
            for i in range(1, len(target_exp)):
                nxt = float(target_exp[i])
                if (
                    abs(nxt - curr) >= float(min_trade_step)
                    or nxt == 1.0
                    or nxt == float(min_exposure)
                ):
                    curr = nxt
                filtered[i] = curr
            target_exp = filtered

        g.loc[:, "thr_low_oos"] = low_thr
        g.loc[:, "thr_high_oos"] = high_thr
        g.loc[:, "target_exposure"] = target_exp
        g.loc[:, "alert"] = target_exp < 1.0 - 1e-12
        parts.append(g)

    return pd.concat(parts, ignore_index=True)


def build_continuous_overlay_daily(
    preds_with_exp: pd.DataFrame,
    market: pd.DataFrame,
    label: str,
    mode_tag: str,
    cost_bps: float,
    delay_days: int,
) -> pd.DataFrame:
    mkt = market.sort_values("date").reset_index(drop=True).copy()
    mkt.loc[:, "next_date"] = mkt["date"].shift(-1)
    mkt.loc[:, "next_mkt_ret"] = mkt["mkt_ret"].shift(-1)
    mkt.loc[:, "next_rf"] = mkt["rf"].shift(-1)

    dates = sorted(preds_with_exp["date"].unique())
    start_date = pd.Timestamp(dates[0])
    end_date = pd.Timestamp(dates[-1])
    cal = mkt[(mkt["date"] >= start_date) & (mkt["date"] <= end_date)].copy()
    cal = cal[cal["next_mkt_ret"].notna()].copy()
    if cal.empty:
        raise SystemExit("Risk-overlay calendar is empty.")

    parts = []

    bench = cal[["date", "next_date", "next_mkt_ret", "next_rf"]].copy()
    bench.loc[:, "label"] = label
    bench.loc[:, "threshold_mode"] = "benchmark"
    bench.loc[:, "model"] = "buy_and_hold"
    bench.loc[:, "probability"] = np.nan
    bench.loc[:, "alert"] = False
    bench.loc[:, "exposure"] = 1.0
    bench.loc[:, "turnover"] = 0.0
    bench.loc[:, "cost"] = 0.0
    bench.loc[:, "net_return"] = bench["next_mkt_ret"]
    parts.append(bench)

    for model_name, g in preds_with_exp.groupby("model", sort=True):
        sig = g.sort_values("date").set_index("date")
        c = cal.copy()
        exp = (
            c["date"]
            .map(sig["target_exposure"])
            .ffill()
            .fillna(1.0)
            .to_numpy(dtype=float)
        )
        prob = c["date"].map(sig["probability"]).ffill().to_numpy(dtype=float)
        alert = (
            c["date"]
            .map(sig["alert"].astype(bool))
            .ffill()
            .fillna(False)
            .to_numpy(dtype=bool)
        )

        delay = int(delay_days)
        if delay > 0 and len(exp) > 0:
            exp = np.concatenate([np.full(delay, exp[0]), exp[:-delay]])

        turnover = np.abs(np.diff(exp, prepend=exp[0]))
        cost = turnover * float(cost_bps) / 10000.0
        next_ret = c["next_mkt_ret"].to_numpy(dtype=float)
        next_rf = c["next_rf"].to_numpy(dtype=float)
        net_ret = exp * next_ret + (1.0 - exp) * next_rf - cost

        out = c[["date", "next_date", "next_mkt_ret", "next_rf"]].copy()
        out.loc[:, "label"] = label
        out.loc[:, "threshold_mode"] = mode_tag
        out.loc[:, "model"] = model_name
        out.loc[:, "probability"] = prob
        out.loc[:, "alert"] = alert
        out.loc[:, "exposure"] = exp
        out.loc[:, "turnover"] = turnover
        out.loc[:, "cost"] = cost
        out.loc[:, "net_return"] = net_ret
        parts.append(out)

    return (
        pd.concat(parts, ignore_index=True)
        .sort_values(["label", "threshold_mode", "model", "date"])
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P3-f continuous risk-overlay sizing and placebo test"
    )
    parser.add_argument("--labels", default="crash_20d_10pct,crash_60d_15pct")
    parser.add_argument(
        "--input-dir",
        default="Data/policy_use_cases/P3-a_risk_overlay",
        help="Directory with saved predictions_{label}.csv.gz (P3-a, P3-d or P2-f).",
    )
    parser.add_argument(
        "--output-dir",
        default="Data/policy_use_cases/P3-f_continuous_overlay",
    )
    parser.add_argument("--q-low", type=float, default=0.75)
    parser.add_argument("--q-high", type=float, default=0.95)
    parser.add_argument("--threshold-window-days", type=int, default=756)
    parser.add_argument(
        "--min-exposure",
        type=float,
        default=0.0,
        help="Minimum equity exposure at or above q-high (e.g., 0.0 or 0.25).",
    )
    parser.add_argument(
        "--min-trade-step",
        type=float,
        default=0.05,
        help="Deadband threshold to ignore exposure changes smaller than this step.",
    )
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--execution-delay-days", type=int, default=1)
    parser.add_argument("--placebo-repeats", type=int, default=1000)
    parser.add_argument("--placebo-seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not (0.0 < args.q_low < args.q_high < 1.0):
        raise SystemExit("Require 0 < --q-low < --q-high < 1.")
    if not (0.0 <= args.min_exposure < 1.0):
        raise SystemExit("--min-exposure must be in [0, 1).")

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = PROJECT_ROOT / input_dir
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    market = P2A.load_market()
    market.loc[:, "date"] = pd.to_datetime(market["date"])

    mode_tag = (
        f"cont_q{int(round(args.q_low * 100))}_{int(round(args.q_high * 100))}"
        f"_min{int(round(args.min_exposure * 100))}"
    )

    for label in labels:
        pred_path = input_dir / f"predictions_{label}.csv.gz"
        if not pred_path.exists():
            raise SystemExit(f"Missing predictions file: {pred_path}")

        sum_path = out_dir / f"continuous_overlay_summary_{label}.csv"
        daily_path = out_dir / f"continuous_overlay_daily_{label}.csv.gz"
        plac_path = out_dir / f"continuous_placebo_{label}.csv"
        chk_path = out_dir / f"validation_checks_{label}.txt"

        if not args.overwrite and any(
            p.exists() for p in (sum_path, daily_path, plac_path, chk_path)
        ):
            raise SystemExit(
                f"Outputs already exist in {out_dir}; use --overwrite."
            )

        preds = pd.read_csv(pred_path, parse_dates=["date"])
        preds_exp = compute_continuous_exposure(
            predictions=preds,
            q_low=args.q_low,
            q_high=args.q_high,
            window_days=args.threshold_window_days,
            min_exposure=args.min_exposure,
            min_trade_step=args.min_trade_step,
        )
        daily = build_continuous_overlay_daily(
            preds_with_exp=preds_exp,
            market=market,
            label=label,
            mode_tag=mode_tag,
            cost_bps=args.cost_bps,
            delay_days=args.execution_delay_days,
        )
        summary = P3A.summarize_overlay(daily)

        n_models = int(
            daily.loc[daily["model"] != "buy_and_hold", "model"].nunique()
        )
        placebo = P3B.placebo_test(
            daily=daily,
            repeats=args.placebo_repeats,
            cost_bps=args.cost_bps,
            delay=0,
            seed=args.placebo_seed,
            n_tests_total=n_models * len(labels),
        )

        summary.to_csv(sum_path, index=False)
        daily.to_csv(daily_path, index=False)
        placebo.to_csv(plac_path, index=False)

        checks = [
            (
                "exposure_in_bounds",
                bool(
                    (daily["exposure"] >= args.min_exposure - 1e-12).all()
                    and (daily["exposure"] <= 1.0 + 1e-12).all()
                ),
                f"range=[{daily['exposure'].min():.3f}, {daily['exposure'].max():.3f}]",
            ),
            (
                "net_returns_finite",
                bool(np.isfinite(daily["net_return"]).all()),
                f"rows={len(daily)}",
            ),
            (
                "placebo_repeats_complete",
                len(placebo) == n_models,
                f"models_tested={len(placebo)}, repeats={args.placebo_repeats}",
            ),
        ]
        with open(chk_path, "w") as f:
            f.write(f"P3-f validation checks ({label})\n")
            f.write("=" * 70 + "\n")
            for name, ok, detail in checks:
                f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")

        print(f"\n=== {label}: Continuous Overlay ({mode_tag}) ===")
        print(
            summary[
                [
                    "model",
                    "annualized_return",
                    "sharpe",
                    "max_drawdown",
                    "avg_exposure",
                    "total_turnover",
                    "n_switches",
                ]
            ].to_string(index=False)
        )
        if not placebo.empty:
            print(f"\n=== {label}: 1,000-Shift Placebo p-values ===")
            print(
                placebo[
                    [
                        "model",
                        "real_annualized_return",
                        "placebo_annualized_return_mean",
                        "annualized_return_p_value",
                        "real_sharpe",
                        "placebo_sharpe_mean",
                        "sharpe_p_value",
                    ]
                ].to_string(index=False)
            )


if __name__ == "__main__":
    main()
