#!/usr/bin/env python3
"""P3-g: plot $100 net-worth evolution, exposure switches, and cost sensitivity (10, 20, 50 bps).

Reads saved out-of-sample predictions from P2-f_macro_early_warning (no model
retraining), simulates $100 invested from 2000 to 2025 with a 1-day execution
delay across 10, 20, and 50 bps transaction costs, and generates:
  - P3g_macro_wealth_100usd_60d.png
  - P3g_macro_wealth_100usd_20d.png
  - P3g_cost_sensitivity_summary.csv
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
    if not path.exists():
        raise SystemExit(f"Missing helper module: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P3B = load_module(
    "p3b_helpers_for_p3g",
    CODE_ROOT / "policy_use_cases" / "P3-b_risk_overlay_audit.py",
)
P2A = P3B.P2A

LABEL_TITLES = {
    "crash_20d_10pct": "20-day crash horizon (-10% threshold)",
    "crash_60d_15pct": "60-day crash horizon (-15% threshold)",
}
STRESS_WINDOWS = [
    ("2000-03-01", "2002-10-31", "Dot-com bust"),
    ("2007-10-01", "2009-03-31", "2008 GFC"),
    ("2020-02-01", "2020-04-30", "COVID crash"),
]


def simulate_paths(
    preds: pd.DataFrame,
    market: pd.DataFrame,
    label: str,
    threshold_quantile: float = 0.90,
    window_days: int = 756,
    risk_off_exposure: float = 0.0,
    delay_days: int = 1,
    cost_list: tuple[float, ...] = (10.0, 20.0, 50.0),
    initial_capital: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_daily = P3B.overlay_table(
        predictions=preds,
        market=market,
        label=label,
        threshold_quantile=threshold_quantile,
        window_days=window_days,
        risk_off_exposure=risk_off_exposure,
        delay_days=0,
    )
    rows = []
    summary_rows = []

    configs = [("buy_and_hold", 0.0, "Buy & hold")]
    configs.append(("vix_only", 10.0, "VIX-only (10 bps)"))
    for bps in cost_list:
        configs.append(("macro_only", float(bps), f"Macro only ({int(bps)} bps)"))

    for model_name, bps, display_name in configs:
        g = base_daily[base_daily["model"] == model_name].sort_values("date").copy()
        if g.empty:
            continue
        exp0 = g["exposure"].to_numpy(dtype=float)
        if delay_days > 0 and model_name != "buy_and_hold":
            exp = np.concatenate([np.full(delay_days, exp0[0]), exp0[:-delay_days]])
        else:
            exp = exp0

        turnover = np.abs(np.diff(exp, prepend=exp[0]))
        next_ret = g["next_mkt_ret"].to_numpy(dtype=float)
        next_rf = g["next_rf"].to_numpy(dtype=float)
        net_ret = exp * next_ret + (1.0 - exp) * next_rf - turnover * bps / 10000.0

        wealth = initial_capital * np.cumprod(1.0 + net_ret)
        peak = np.maximum.accumulate(wealth)
        dd = wealth / peak - 1.0

        n_days = len(net_ret)
        total_ret = float(wealth[-1] / initial_capital - 1.0)
        ann_ret = float((1.0 + total_ret) ** (252.0 / n_days) - 1.0)
        ann_vol = float(np.std(net_ret, ddof=1) * np.sqrt(252.0))
        excess = net_ret - next_rf
        sharpe = float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252.0))

        summary_rows.append(
            {
                "label": label,
                "strategy": display_name,
                "model": model_name,
                "cost_bps": bps,
                "start_usd": initial_capital,
                "end_usd": float(wealth[-1]),
                "annualized_return": ann_ret,
                "annualized_vol": ann_vol,
                "sharpe": sharpe,
                "max_drawdown": float(np.min(dd)),
                "avg_exposure": float(np.mean(exp)),
                "n_switches": int(np.sum(turnover > 1e-12)),
            }
        )

        out = pd.DataFrame(
            {
                "date": g["date"].to_numpy(),
                "strategy": display_name,
                "model": model_name,
                "cost_bps": bps,
                "exposure": exp,
                "wealth_usd": wealth,
                "drawdown_pct": dd * 100.0,
            }
        )
        rows.append(out)

    return pd.concat(rows, ignore_index=True), pd.DataFrame(summary_rows)


def plot_wealth_evolution(
    paths: pd.DataFrame,
    summary: pd.DataFrame,
    label: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12.5, 9.2),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.2, 0.9], "hspace": 0.10},
    )
    ax_w, ax_dd, ax_exp = axes
    fig.patch.set_facecolor("white")

    for a in axes:
        a.set_facecolor("#fbfcfd")
        a.grid(True, color="#dce2ea", linewidth=0.7, alpha=0.9)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.spines["left"].set_color("#9aa4b2")
        a.spines["bottom"].set_color("#9aa4b2")
        for start, end, _ in STRESS_WINDOWS:
            a.axvspan(
                pd.Timestamp(start),
                pd.Timestamp(end),
                color="#ef4444",
                alpha=0.07,
                linewidth=0,
            )

    styles = {
        "Buy & hold": ("#6b7280", (0, (4, 3)), 1.8),
        "VIX-only (10 bps)": ("#d97706", "-", 1.6),
        "Macro only (10 bps)": ("#059669", "-", 2.3),
        "Macro only (20 bps)": ("#2563eb", "-", 1.8),
        "Macro only (50 bps)": ("#7c3aed", "-.", 1.6),
    }

    for strat, (color, ls, lw) in styles.items():
        g = paths[paths["strategy"] == strat].sort_values("date")
        if g.empty:
            continue
        end_val = float(g["wealth_usd"].iloc[-1])
        ax_w.plot(
            g["date"],
            g["wealth_usd"],
            label=f"{strat} -> ${end_val:,.0f}",
            color=color,
            linestyle=ls,
            linewidth=lw,
        )
        if strat in ("Buy & hold", "VIX-only (10 bps)", "Macro only (10 bps)"):
            ax_dd.plot(
                g["date"],
                g["drawdown_pct"],
                color=color,
                linestyle=ls,
                linewidth=1.3,
            )
            if strat == "Macro only (10 bps)":
                ax_dd.fill_between(
                    g["date"],
                    g["drawdown_pct"],
                    0,
                    color=color,
                    alpha=0.08,
                    linewidth=0,
                )

    # Bottom panel: Macro-only equity exposure (100% invested vs 0% cash)
    macro_g = paths[paths["strategy"] == "Macro only (10 bps)"].sort_values("date")
    if not macro_g.empty:
        ax_exp.fill_between(
            macro_g["date"],
            macro_g["exposure"] * 100.0,
            0,
            step="post",
            color="#059669",
            alpha=0.25,
            linewidth=0,
        )
        ax_exp.step(
            macro_g["date"],
            macro_g["exposure"] * 100.0,
            where="post",
            color="#059669",
            linewidth=1.0,
        )

    ax_w.set_yscale("log")
    ax_w.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"${y:,.0f}"))
    ax_w.set_ylabel("Net Worth ($100 start, log scale)", fontsize=10)
    ax_w.set_title(
        f"Evolution of $100 invested (2000–2025 OOS): {LABEL_TITLES.get(label, label)}",
        loc="left",
        fontsize=13.5,
        fontweight="bold",
        pad=12,
    )
    ax_w.text(
        0.0,
        1.015,
        "Rolling 756-day top-decile risk-off trigger, 1-day execution delay, "
        "transaction costs at 10, 20, and 50 bps. Risk-off earns risk-free rate.",
        transform=ax_w.transAxes,
        fontsize=8.5,
        color="#4b5563",
    )
    ax_w.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        fontsize=8.5,
        ncol=2,
    )

    y_top = ax_w.get_ylim()[1]
    for start, end, text in STRESS_WINDOWS:
        mid = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
        ax_w.text(
            mid,
            y_top * 0.93,
            text,
            ha="center",
            va="top",
            fontsize=7.5,
            color="#991b1b",
        )

    ax_dd.axhline(0, color="#9aa4b2", linewidth=0.8)
    ax_dd.set_ylabel("Drawdown (%)", fontsize=9)
    ax_dd.set_ylim(-60, 0)

    ax_exp.set_ylabel("Macro Equity\nExposure (%)", fontsize=8.5)
    ax_exp.set_ylim(-5, 110)
    ax_exp.set_yticks([0, 50, 100])
    ax_exp.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_exp.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_exp.set_xlabel("Out-of-sample test period (2000–2025)", fontsize=10)

    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P3-g plot $100 wealth evolution and cost sensitivity (10, 20, 50 bps)"
    )
    parser.add_argument("--labels", default="crash_20d_10pct,crash_60d_15pct")
    parser.add_argument(
        "--input-dir",
        default="Data/policy_use_cases/P2-f_macro_early_warning",
    )
    parser.add_argument(
        "--output-dir",
        default="Data/policy_use_cases/P3-g_macro_plots",
    )
    parser.add_argument("--initial-capital", type=float, default=100.0)
    args = parser.parse_args()

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    input_dir = PROJECT_ROOT / args.input_dir
    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    market = P2A.load_market()
    market["date"] = pd.to_datetime(market["date"])

    all_summaries = []
    for label in labels:
        pred_path = input_dir / f"predictions_{label}.csv.gz"
        if not pred_path.exists():
            raise SystemExit(f"Missing predictions: {pred_path}")
        preds = pd.read_csv(pred_path, parse_dates=["date"])
        paths, summary = simulate_paths(
            preds=preds,
            market=market,
            label=label,
            initial_capital=args.initial_capital,
        )
        all_summaries.append(summary)
        tag = label.split("_")[1]
        plot_path = out_dir / f"P3g_macro_wealth_100usd_{tag}.png"
        plot_wealth_evolution(paths, summary, label, plot_path)
        print(f"Wrote {plot_path}")

    full_summary = pd.concat(all_summaries, ignore_index=True)
    csv_path = out_dir / "P3g_cost_sensitivity_summary.csv"
    full_summary.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}\n")
    print(
        full_summary[
            [
                "label",
                "strategy",
                "end_usd",
                "annualized_return",
                "sharpe",
                "max_drawdown",
                "n_switches",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
