#!/usr/bin/env python3
"""P3-c: plot P3-a/P3-b risk-overlay results from saved predictions.

No model is trained here. The script rebuilds the rolling-threshold daily
exposure from saved P3-a predictions, then writes:
  - P3_backtest_equity_20d.png
  - P3_backtest_equity_60d.png
  - P3_model_comparison.png
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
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


P3B = load_module(
    "p3b_helpers_for_plots",
    CODE_ROOT / "policy_use_cases" / "P3-b_risk_overlay_audit.py",
)

MODEL_ORDER = ["buy_and_hold", "vix_only", "lightgbm", "xgboost"]
MODEL_LABELS = {
    "buy_and_hold": "Buy and hold",
    "vix_only": "VIX-only overlay",
    "lightgbm": "LightGBM overlay",
    "xgboost": "XGBoost overlay",
}
MODEL_COLORS = {
    "buy_and_hold": "#6b7280",
    "vix_only": "#d97706",
    "lightgbm": "#2563eb",
    "xgboost": "#059669",
}
MODEL_LINES = {
    "buy_and_hold": (0, (4, 3)),
    "vix_only": "-",
    "lightgbm": "-",
    "xgboost": "-",
}
LABEL_TITLES = {
    "crash_20d_10pct": "20-day crash label (10% fall)",
    "crash_60d_15pct": "60-day crash label (15% fall)",
}


def daily_from_predictions(
    label: str,
    input_dir: Path,
    market: pd.DataFrame,
    threshold_quantile: float,
    window_days: int,
    risk_off_exposure: float,
    cost_bps: float,
    delay_days: int = 0,
) -> pd.DataFrame:
    preds = pd.read_csv(
        input_dir / f"predictions_{label}.csv.gz",
        parse_dates=["date"],
    )
    daily = P3B.overlay_table(
        preds,
        market,
        label,
        threshold_quantile,
        window_days,
        risk_off_exposure,
        delay_days=delay_days,
    )
    daily = daily[daily["model"].isin(MODEL_ORDER)].copy()
    daily = daily.sort_values(["model", "date"])
    rows = []
    for model, g in daily.groupby("model", sort=False):
        g = g.sort_values("date").copy()
        exp = g["exposure"].to_numpy(dtype=float)
        turnover = np.abs(np.diff(exp, prepend=exp[0]))
        net = (
            exp * g["next_mkt_ret"].to_numpy(dtype=float)
            + (1.0 - exp) * g["next_rf"].to_numpy(dtype=float)
            - turnover * cost_bps / 10000.0
        )
        g.loc[:, "strategy_net_return"] = net
        g.loc[:, "wealth"] = np.cumprod(1.0 + net)
        g.loc[:, "drawdown"] = (
            g["wealth"] / g["wealth"].cummax() - 1.0
        )
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def plot_equity(
    daily: pd.DataFrame,
    label: str,
    out_path: Path,
    delay_days: int = 0,
) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11.5, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08},
    )
    ax, ax_dd = axes
    fig.patch.set_facecolor("white")
    for a in axes:
        a.set_facecolor("#fbfcfd")
        a.grid(True, color="#dce2ea", linewidth=0.7, alpha=0.9)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.spines["left"].set_color("#9aa4b2")
        a.spines["bottom"].set_color("#9aa4b2")

    stress = [
        ("2008-01-01", "2009-06-30", "2008 crisis"),
        ("2020-02-01", "2020-04-30", "2020 crash"),
    ]
    for a in axes:
        for start, end, _ in stress:
            a.axvspan(
                pd.Timestamp(start),
                pd.Timestamp(end),
                color="#ef4444",
                alpha=0.07,
                linewidth=0,
            )

    for model in MODEL_ORDER:
        g = daily[daily["model"] == model].sort_values("date")
        ax.plot(
            g["date"],
            g["wealth"],
            label=MODEL_LABELS[model],
            color=MODEL_COLORS[model],
            linewidth=2.1 if model != "buy_and_hold" else 1.7,
            linestyle=MODEL_LINES[model],
        )
        ax_dd.plot(
            g["date"],
            g["drawdown"] * 100.0,
            color=MODEL_COLORS[model],
            linewidth=1.3,
            linestyle=MODEL_LINES[model],
        )
        ax_dd.fill_between(
            g["date"],
            g["drawdown"] * 100.0,
            0,
            color=MODEL_COLORS[model],
            alpha=0.05,
            linewidth=0,
        )
        last = g.iloc[-1]
        ax.annotate(
            f"  {last['wealth']:.1f}x",
            xy=(last["date"], last["wealth"]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=MODEL_COLORS[model],
            fontweight="bold",
        )

    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log scale)", fontsize=10)
    ax.set_title(
        f"Risk-overlay backtest: {LABEL_TITLES.get(label, label)}",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=10,
    )
    ax.text(
        0.0,
        1.015,
        f"Rolling 3-year score threshold, 10 bps cost, "
        f"{delay_days}-day execution delay. "
        "Risk-off moves to cash; cash earns the risk-free rate.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#4b5563",
    )
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        fontsize=8.5,
        ncol=2,
    )
    for start, end, text in stress:
        ax.text(
            pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2,
            ax.get_ylim()[1] * 0.96,
            text,
            ha="center",
            va="top",
            fontsize=7.5,
            color="#991b1b",
            alpha=0.9,
        )
    ax_dd.axhline(0, color="#9aa4b2", linewidth=0.8)
    ax_dd.set_ylabel("Drawdown (%)", fontsize=9)
    ax_dd.set_ylim(-65, 0)
    ax_dd.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_dd.set_xlabel("Test period (out of sample)", fontsize=10)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(
    summary: pd.DataFrame,
    out_dir: Path,
    delay_days: int = 0,
) -> None:
    metrics = [
        ("annualized_return", "Annualized return (%)", 100.0, "{:.1f}%"),
        ("sharpe", "Sharpe ratio", 1.0, "{:.2f}"),
        ("max_drawdown", "Max drawdown (%)", 100.0, "{:.1f}%"),
    ]
    labels = ["crash_20d_10pct", "crash_60d_15pct"]
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13.4, 8.0),
        gridspec_kw={"wspace": 0.25, "hspace": 0.50},
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(top=0.82, bottom=0.13, left=0.08, right=0.98)
    for row, label in enumerate(labels):
        base = summary[
            (summary["label"] == label)
            & (summary["delay_days"] == delay_days)
            & (summary["cost_bps"] == 10.0)
            & (summary["model"].isin(MODEL_ORDER))
        ].set_index("model")
        for col, (key, title, scale, fmt) in enumerate(metrics):
            ax = axes[row, col]
            ax.set_facecolor("#fbfcfd")
            ax.grid(True, axis="y", color="#dce2ea", linewidth=0.7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#9aa4b2")
            ax.spines["bottom"].set_color("#9aa4b2")
            vals = [
                float(base.loc[m, key]) * scale
                if m in base.index
                else np.nan
                for m in MODEL_ORDER
            ]
            x = np.arange(len(MODEL_ORDER))
            bars = ax.bar(
                x,
                vals,
                color=[MODEL_COLORS[m] for m in MODEL_ORDER],
                width=0.68,
                edgecolor="white",
                linewidth=0.6,
            )
            ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
            if col == 0:
                ax.set_ylabel(
                    LABEL_TITLES[label],
                    fontsize=9.5,
                    fontweight="bold",
                    labelpad=8,
                )
            if key == "max_drawdown":
                low = min(-60.0, min(vals) * 1.24)
                ax.set_ylim(low, 0)
                span = abs(low)
                offset = -0.035 * span
                va = "top"
            else:
                high = max(vals) * 1.22
                ax.set_ylim(0, high)
                span = high
                offset = 0.035 * span
                va = "bottom"
            for b, v in zip(bars, vals):
                if np.isnan(v):
                    continue
                y = v + offset
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    y,
                    fmt.format(v),
                    ha="center",
                    va=va,
                    fontsize=8.0,
                    fontweight="bold",
                    color="#111827",
                )
            ax.set_xticks(x)
            ax.set_xticklabels(
                ["Buy & hold", "VIX-only", "LightGBM", "XGBoost"],
                rotation=20,
                ha="right",
                fontsize=8,
            )
    fig.suptitle(
        "How the graph-based overlays compare with VIX-only",
        x=0.08,
        ha="left",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.08,
        0.935,
        f"Rolling 3-year score threshold, 10 bps cost, "
        f"{delay_days}-day execution delay. "
        "Higher return and Sharpe are better; drawdown closer to zero is better.",
        ha="left",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.savefig(
        out_dir / "P3_model_comparison.png",
        dpi=190,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot P3-a/P3-b risk overlay results"
    )
    parser.add_argument(
        "--labels", default="crash_20d_10pct,crash_60d_15pct"
    )
    parser.add_argument(
        "--input-dir", default="Data/policy_use_cases/P3-a_risk_overlay"
    )
    parser.add_argument(
        "--audit-dir", default="Data/policy_use_cases/P3-b_risk_overlay_audit"
    )
    parser.add_argument(
        "--output-dir", default="Data/policy_use_cases/P3-c_risk_overlay_plots"
    )
    parser.add_argument("--threshold-quantile", type=float, default=0.90)
    parser.add_argument("--threshold-window-days", type=int, default=756)
    parser.add_argument("--risk-off-exposure", type=float, default=0.0)
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--execution-delay-days", type=int, default=1)
    args = parser.parse_args()

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    input_dir = PROJECT_ROOT / args.input_dir
    audit_dir = PROJECT_ROOT / args.audit_dir
    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    market = P3B.P2A.load_market()
    market.loc[:, "date"] = pd.to_datetime(market["date"])
    summaries = []
    for label in labels:
        daily = daily_from_predictions(
            label,
            input_dir,
            market,
            args.threshold_quantile,
            args.threshold_window_days,
            args.risk_off_exposure,
            args.cost_bps,
            args.execution_delay_days,
        )
        plot_equity(
            daily,
            label,
            out_dir / f"P3_backtest_equity_{label.split('_')[1]}.png",
            args.execution_delay_days,
        )
        summaries.append(
            pd.read_csv(audit_dir / f"audit_summary_{label}.csv")
        )
    plot_comparison(
        pd.concat(summaries, ignore_index=True),
        out_dir,
        args.execution_delay_days,
    )
    print(f"Wrote plots to {out_dir}")


if __name__ == "__main__":
    main()
