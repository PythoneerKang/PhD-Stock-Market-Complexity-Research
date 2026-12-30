#!/usr/bin/env python3
"""P1-a: check whether the project data can support policy use cases.

This is a feasibility audit, not a full early-warning model.

It checks:
  1. Coverage of market data, stock returns, IQD cubes, and post-ORC graphs.
  2. Whether a simple daily graph indicator can separate forward market
     drawdowns from normal days in the existing 12-year feature sample.
  3. Which intervention studies are supported by the available data.

Outputs go to policy_use_cases/P1-a_feasibility/.
"""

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

RAW_DIR = DATA_ROOT / "R01-0_raw_data"
IQD_DIR = DATA_ROOT / "R02-0_IQD_data"
ADJ_DIR = DATA_ROOT / "R05-0_post_ORC_surgery"
FEATURE_TABLE = (
    DATA_ROOT
    / "exploratory_studies"
    / "E1-a_features"
    / "edge_features_persistence_q0.01_ws120_wt180_h0.csv"
)
OUT_DIR = DATA_ROOT / "policy_use_cases" / "P1-a_feasibility"

YEARS = list(range(1984, 2026))
LIMIT_DATE = "2025-12-31"
WINDOWS = (35, 70, 120, 180)


def forward_drawdown(returns: pd.Series, horizon: int) -> np.ndarray:
    """Minimum wealth ratio over the next `horizon` days minus one."""
    wealth = (1.0 + returns).cumprod().to_numpy()
    out = np.full(len(wealth), np.nan, dtype=float)
    for i in range(max(0, len(wealth) - horizon)):
        out[i] = wealth[i + 1 : i + horizon + 1].min() / wealth[i] - 1.0
    return out


def rank_auc(y_true: np.ndarray, score: np.ndarray) -> tuple[float, int, int]:
    """AUC from average ranks, with pairwise complete observations."""
    mask = np.isfinite(y_true) & np.isfinite(score)
    y = y_true[mask].astype(int)
    s = score[mask].astype(float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan, n_pos, n_neg
    ranks = pd.Series(s).rank(method="average").to_numpy()
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc), n_pos, n_neg


def count_episodes(label: np.ndarray) -> int:
    s = pd.Series(label.astype(int))
    starts = (s.diff().fillna(1) == 1).sum()
    return int(starts)


def load_market() -> pd.DataFrame:
    ff = pd.read_csv(RAW_DIR / "ff_daily.csv", parse_dates=["date"])
    ff = ff[(ff["date"] >= "1984-01-01") & (ff["date"] <= LIMIT_DATE)].copy()
    ff["mkt_ret"] = ff["mktrf"] + ff["rf"]
    ff = ff.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    ff["dd_20d"] = forward_drawdown(ff["mkt_ret"], 20)
    ff["dd_60d"] = forward_drawdown(ff["mkt_ret"], 60)
    ff["crash_20d_10pct"] = np.where(
        ff["dd_20d"].notna(), (ff["dd_20d"] <= -0.10).astype(float), np.nan
    )
    ff["crash_60d_15pct"] = np.where(
        ff["dd_60d"].notna(), (ff["dd_60d"] <= -0.15).astype(float), np.nan
    )
    ff["mkt_vol_20d"] = ff["mkt_ret"].rolling(20, min_periods=10).std()
    ff["mkt_ret_20d"] = (1.0 + ff["mkt_ret"]).rolling(20, min_periods=10).apply(
        np.prod, raw=True
    ) - 1.0

    vix = pd.read_csv(RAW_DIR / "cboe_daily.csv", parse_dates=["date"], usecols=["date", "vix"])
    vix = vix.sort_values("date").dropna(subset=["vix"])
    vix["vix"] = pd.to_numeric(vix["vix"], errors="coerce")
    vix = vix.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    ff = ff.merge(vix[["date", "vix"]], on="date", how="left")
    return ff


def audit_coverage(market: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year in YEARS:
        base = f"sp500_daily_ciz_{year}"
        dates_path = IQD_DIR / f"metadata_dates_{base}.csv"
        stocks_path = IQD_DIR / f"metadata_stocks_{base}.csv"
        stock_csv = RAW_DIR / f"{base}.csv"
        adj_files = {
            w: ADJ_DIR / f"vr_adj_cube_{base}_w{w}_q0.01.npy" for w in WINDOWS
        }
        iqd_files = {
            w: IQD_DIR / f"iqd_cube_{base}_w{w}.npy" for w in WINDOWS
        }
        n_days = 0
        first_date = ""
        last_date = ""
        if dates_path.exists():
            d = pd.read_csv(dates_path, usecols=["dlycaldt"])
            n_days = len(d)
            if n_days:
                first_date = str(d["dlycaldt"].iloc[0])
                last_date = str(d["dlycaldt"].iloc[-1])
        stock_columns = []
        if stock_csv.exists():
            stock_columns = list(pd.read_csv(stock_csv, nrows=0).columns)
        rows.append(
            {
                "year": year,
                "has_dates": dates_path.exists(),
                "has_stocks": stocks_path.exists(),
                "has_stock_daily": stock_csv.exists(),
                "has_dlyret": "dlyret" in stock_columns,
                "n_days": n_days,
                "first_date": first_date,
                "last_date": last_date,
                "has_iqd_w120": iqd_files[120].exists(),
                "has_iqd_all_windows": all(p.exists() for p in iqd_files.values()),
                "has_post_orc_w120_q0.01": adj_files[120].exists(),
                "has_post_orc_all_windows_q0.01": all(p.exists() for p in adj_files.values()),
            }
        )
    coverage = pd.DataFrame(rows)
    coverage["days_in_ff"] = coverage["year"].map(
        market.assign(year=market["date"].dt.year).groupby("year").size()
    ).fillna(0).astype(int)
    return coverage


def build_pilot_panel(market: pd.DataFrame) -> pd.DataFrame:
    if not FEATURE_TABLE.exists():
        raise SystemExit(f"Missing feature table: {FEATURE_TABLE}")

    graph_cols = [
        "f_graph_w35_density",
        "f_graph_w70_density",
        "f_graph_w120_density",
        "f_graph_w35_giant_frac",
        "f_graph_w70_giant_frac",
        "f_graph_w120_giant_frac",
        "f_graph_w120_n_components",
        "f_graph_w120_nonisolated_frac",
    ]
    usecols = ["date"] + graph_cols + ["f_cross_edge_w35", "f_cross_edge_w70"]
    df = pd.read_csv(
        FEATURE_TABLE,
        usecols=usecols,
        dtype={c: "float32" for c in graph_cols + ["f_cross_edge_w35", "f_cross_edge_w70"]},
    )
    df["date"] = pd.to_datetime(df["date"])
    daily_graph = df.groupby("date", as_index=False)[graph_cols].first()
    daily_cross = (
        df.groupby("date", as_index=False)[["f_cross_edge_w35", "f_cross_edge_w70"]]
        .mean()
        .rename(
            columns={
                "f_cross_edge_w35": "cross_edge_share_w35",
                "f_cross_edge_w70": "cross_edge_share_w70",
            }
        )
    )
    del df
    panel = daily_graph.merge(daily_cross, on="date", how="left")
    panel = panel.merge(
        market[
            [
                "date",
                "mkt_ret",
                "mktrf",
                "rf",
                "vix",
                "mkt_vol_20d",
                "mkt_ret_20d",
                "dd_20d",
                "dd_60d",
                "crash_20d_10pct",
                "crash_60d_15pct",
            ]
        ],
        on="date",
        how="left",
    )
    return panel.sort_values("date").reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    market = load_market()
    coverage = audit_coverage(market)
    coverage.to_csv(OUT_DIR / "data_coverage.csv", index=False)

    panel = build_pilot_panel(market)
    panel.to_csv(OUT_DIR / "daily_market_graph_panel_pilot.csv", index=False)

    indicator_cols = [
        "vix",
        "mkt_vol_20d",
        "mkt_ret_20d",
        "f_graph_w35_density",
        "f_graph_w70_density",
        "f_graph_w120_density",
        "f_graph_w35_giant_frac",
        "f_graph_w70_giant_frac",
        "f_graph_w120_giant_frac",
        "f_graph_w120_n_components",
        "f_graph_w120_nonisolated_frac",
        "cross_edge_share_w35",
        "cross_edge_share_w70",
    ]
    auc_rows = []
    for col in indicator_cols:
        if col not in panel:
            continue
        y20 = panel["crash_20d_10pct"].to_numpy(float)
        y60 = panel["crash_60d_15pct"].to_numpy(float)
        s = panel[col].to_numpy(float)
        auc20, npos20, nneg20 = rank_auc(y20, s)
        auc60, npos60, nneg60 = rank_auc(y60, s)
        best_auc = np.nanmax([auc20, 1.0 - auc20, auc60, 1.0 - auc60])
        best_col = "crash_20d_10pct" if max(auc20, 1 - auc20) >= max(auc60, 1 - auc60) else "crash_60d_15pct"
        if not np.isfinite(best_auc):
            direction = ""
        elif best_col == "crash_20d_10pct":
            direction = "higher=risk" if auc20 >= 0.5 else "lower=risk"
        else:
            direction = "higher=risk" if auc60 >= 0.5 else "lower=risk"
        auc_rows.append(
            {
                "indicator": col,
                "n_obs_20d": npos20 + nneg20,
                "n_crash_20d": npos20,
                "auc_20d_10pct": auc20,
                "n_obs_60d": npos60 + nneg60,
                "n_crash_60d": npos60,
                "auc_60d_15pct": auc60,
                "best_auc": best_auc,
                "best_label": best_col,
                "risk_direction": direction,
            }
        )
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(OUT_DIR / "pilot_indicator_auc.csv", index=False)

    pilot_start = panel["date"].min().date() if len(panel) else "NA"
    pilot_end = panel["date"].max().date() if len(panel) else "NA"
    full_n_days = len(market)
    coverage_years_iqd = sorted(coverage.loc[coverage["has_iqd_all_windows"], "year"].tolist())
    coverage_years_orc = sorted(
        coverage.loc[coverage["has_post_orc_all_windows_q0.01"], "year"].tolist()
    )

    lines = []
    lines.append("# P1-a data feasibility audit\n")
    lines.append("## Coverage\n")
    lines.append(f"- Market return sample (1984-2025): {full_n_days} trading days.")
    lines.append(
        f"- Crash labels in full sample: `crash_20d_10pct` "
        f"{int(market['crash_20d_10pct'].sum())} days; `crash_60d_15pct` "
        f"{int(market['crash_60d_15pct'].sum())} days."
    )
    lines.append(
        f"- IQD cubes with all windows: {len(coverage_years_iqd)}/42 years "
        f"({coverage_years_iqd[0]}-{coverage_years_iqd[-1]})."
    )
    lines.append(
        f"- Post-ORC cubes with all windows at q=0.01: {len(coverage_years_orc)}/42 years "
        f"({', '.join(str(y) for y in coverage_years_orc)})."
    )
    lines.append(
        f"- Stock daily files with `dlyret`: "
        f"{int(coverage['has_dlyret'].sum())}/42 years."
    )
    lines.append(
        "- Stock daily files have price, return, volume, and market-cap fields. "
        "They do not have holdings, leverage, margin-loan, order-book, or liquidity fields."
    )
    lines.append("")
    lines.append("## Pilot sample\n")
    lines.append(
        f"- Existing baseline feature table: {FEATURE_TABLE.relative_to(PROJECT_ROOT)}"
    )
    lines.append(
        f"- Daily panel dates: {pilot_start} to {pilot_end} "
        f"({panel['date'].nunique()} unique days)."
    )
    if len(panel):
        lines.append(
            f"- Pilot crash days: `crash_20d_10pct` "
            f"{int(panel['crash_20d_10pct'].fillna(False).sum())}; "
            f"`crash_60d_15pct` {int(panel['crash_60d_15pct'].fillna(False).sum())}."
        )
    lines.append("")
    lines.append("## Univariate signal check (feasibility only)\n")
    lines.append(
        "AUC uses average ranks. It is not a trained model and has no "
        "out-of-sample split. `best_auc` takes the better direction and label horizon.\n"
    )
    lines.append("| indicator | AUC 20d -10% | AUC 60d -15% | best AUC | risk direction |")
    lines.append("|---|---:|---:|---:|---|")
    for _, r in auc_df.sort_values("best_auc", ascending=False).iterrows():
        def fmt(x):
            return "NA" if not np.isfinite(x) else f"{x:.3f}"
        lines.append(
            f"| {r['indicator']} | {fmt(r['auc_20d_10pct'])} | "
            f"{fmt(r['auc_60d_15pct'])} | {fmt(r['best_auc'])} | {r['risk_direction']} |"
        )
    lines.append("")
    lines.append("## Feasibility verdict\n")
    lines.append("- Early-warning indicator: pilot supported by existing graph features and market returns.")
    lines.append(
        "- Longer history: IQD correlation graphs and stock returns cover 42 years; "
        "post-ORC graphs cover only 12 non-contiguous years."
    )
    lines.append(
        "- Intervention studies: portfolio and graph shock simulations are supported "
        "with stock returns, market caps, and graph edges."
    )
    lines.append(
        "- Direct policy intervention: not supported causally. The data have no "
        "holdings, leverage, margin loans, order book, or funding/liquidity data."
    )
    lines.append("")
    (OUT_DIR / "feasibility_summary.md").write_text("\n".join(lines))
    print(f"Wrote {OUT_DIR / 'feasibility_summary.md'}")
    print(f"Pilot dates: {len(panel)} days, crash60 count: {int(panel['crash_60d_15pct'].fillna(False).sum()) if len(panel) else 0}")
    print(auc_df[["indicator", "auc_20d_10pct", "auc_60d_15pct", "best_auc", "risk_direction"]].to_string(index=False))


if __name__ == "__main__":
    main()
