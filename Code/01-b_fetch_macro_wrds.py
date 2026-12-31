#!/usr/bin/env python3
"""01-b (WRDS): fetch daily credit, yield curve, and VIX term-structure from WRDS.

Queries WRDS schemas directly using SELECT * so exact column prefixes
(e.g., dbaa vs baa, daaa vs aaa, vxv vs vix3m) are auto-detected cleanly:
  1. frb_all.rates_daily (or frb.rates_daily):
       - dgs10, dgs2, dtb3 (10Y, 2Y, and 3M Treasury yields)
       - dbaa / baa, daaa / aaa (Moody's Baa and Aaa corporate bond yields)
       - dff (Effective Federal Funds Rate)
  2. cboe_all.cboe (or cboe.cboe):
       - vix, vxo, vix3m / vxv (Cboe volatility term structure)

Outputs go to Data/R01-0_raw_data/macro_pit_daily.csv.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = (
    SCRIPT_DIR.parent
    if SCRIPT_DIR.name == "Code"
    else Path.cwd().resolve()
)
DATA_ROOT = PROJECT_ROOT / "Data"
os.chdir(PROJECT_ROOT)

RAW_DIR = DATA_ROOT / "R01-0_raw_data"
OUT_PATH = RAW_DIR / "macro_pit_daily.csv"
START_DATE = "1984-01-01"
END_DATE = "2025-12-31"


def query_first_available(db, queries: list[tuple[str, str]]) -> tuple[str | None, pd.DataFrame]:
    for label, sql in queries:
        try:
            df = db.raw_sql(sql)
            if df is not None and not df.empty:
                print(f"  [ok] {label}: {len(df)} rows, cols={list(df.columns)[:15]}...")
                return label, df
        except Exception as exc:
            print(f"  [skip] {label}: {exc}")
    return None, pd.DataFrame()


def first_matching_col(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    for cand in candidates:
        if cand in cols:
            return cand
    return None


def fetch_wrds_macro(username: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        import wrds
    except ImportError as exc:
        raise SystemExit(
            "Missing `wrds` package. Install via `pip install wrds`."
        ) from exc

    print("Connecting to WRDS...")
    db = wrds.Connection(wrds_username=username) if username else wrds.Connection()

    try:
        frb_queries = [
            (
                "frb_all.rates_daily",
                f"""
                SELECT *
                FROM frb_all.rates_daily
                WHERE date >= '{START_DATE}' AND date <= '{END_DATE}'
                ORDER BY date
                """,
            ),
            (
                "frb.rates_daily",
                f"""
                SELECT *
                FROM frb.rates_daily
                WHERE date >= '{START_DATE}' AND date <= '{END_DATE}'
                ORDER BY date
                """,
            ),
        ]
        _, frb_df = query_first_available(db, frb_queries)

        cboe_queries = [
            (
                "cboe_all.cboe",
                f"""
                SELECT *
                FROM cboe_all.cboe
                WHERE date >= '{START_DATE}' AND date <= '{END_DATE}'
                ORDER BY date
                """,
            ),
            (
                "cboe.cboe",
                f"""
                SELECT *
                FROM cboe.cboe
                WHERE date >= '{START_DATE}' AND date <= '{END_DATE}'
                ORDER BY date
                """,
            ),
        ]
        _, cboe_df = query_first_available(db, cboe_queries)
    finally:
        db.close()

    return frb_df, cboe_df


def build_aligned_panel(
    cal: pd.DataFrame,
    frb_df: pd.DataFrame,
    cboe_df: pd.DataFrame,
) -> pd.DataFrame:
    panel = cal.copy()

    if not frb_df.empty:
        frb = frb_df.copy()
        frb.columns = [c.lower() for c in frb.columns]
        frb["date"] = pd.to_datetime(frb["date"], errors="coerce")
        frb = frb.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")

        cols = list(frb.columns)
        c_10y = first_matching_col(cols, ("dgs10", "gs10"))
        c_2y = first_matching_col(cols, ("dgs2", "gs2"))
        c_3m = first_matching_col(cols, ("dtb3", "tb3ms", "dgs3mo"))
        c_baa = first_matching_col(cols, ("dbaa", "baa"))
        c_aaa = first_matching_col(cols, ("daaa", "aaa"))
        c_dff = first_matching_col(cols, ("dff", "fedfunds"))

        for col in [c_10y, c_2y, c_3m, c_baa, c_aaa, c_dff]:
            if col is not None:
                frb[col] = pd.to_numeric(frb[col], errors="coerce")

        keep_frb = ["date"]
        if c_10y and c_3m:
            frb["t10y3m"] = frb[c_10y] - frb[c_3m]
            keep_frb.append("t10y3m")
        if c_10y and c_2y:
            frb["t10y2y"] = frb[c_10y] - frb[c_2y]
            keep_frb.append("t10y2y")
        if c_dff and c_3m:
            frb["funding_spread"] = frb[c_dff] - frb[c_3m]
            keep_frb.append("funding_spread")
        if c_baa and c_10y:
            frb["baa_t10y_spread"] = frb[c_baa] - frb[c_10y]
            keep_frb.append("baa_t10y_spread")
        if c_aaa and c_10y:
            frb["aaa_t10y_spread"] = frb[c_aaa] - frb[c_10y]
            keep_frb.append("aaa_t10y_spread")
        if c_baa and c_aaa:
            frb["baa_aaa_spread"] = frb[c_baa] - frb[c_aaa]
            keep_frb.append("baa_aaa_spread")

        if len(keep_frb) > 1:
            panel = pd.merge_asof(
                panel,
                frb[keep_frb],
                on="date",
                direction="backward",
                tolerance=pd.Timedelta(days=5),
            )

    if not cboe_df.empty:
        cb = cboe_df.copy()
        cb.columns = [c.lower() for c in cb.columns]
        cb["date"] = pd.to_datetime(cb["date"], errors="coerce")
        cb = cb.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")

        vix3m_col = first_matching_col(
            list(cb.columns),
            ("vix3m", "vxv", "vix3m_close", "vxv_close", "vxmt"),
        )
        if vix3m_col is not None:
            print(f"  [ok] Found Cboe 3M volatility column: {vix3m_col}")
            cb["vix3m"] = pd.to_numeric(cb[vix3m_col], errors="coerce")
            panel = pd.merge_asof(
                panel,
                cb[["date", "vix3m"]].dropna(subset=["vix3m"]),
                on="date",
                direction="backward",
                tolerance=pd.Timedelta(days=5),
            )
        else:
            print(f"  [warn] No VIX3M/VXV column in Cboe table. Columns: {list(cb.columns)}")

    for col in ("baa_t10y_spread", "aaa_t10y_spread", "baa_aaa_spread"):
        if col in panel.columns:
            s = panel[col]
            panel[f"{col}_chg_5d"] = s.diff(5)
            panel[f"{col}_chg_20d"] = s.diff(20)
            roll = s.rolling(252, min_periods=60)
            panel[f"{col}_z252"] = (s - roll.mean()) / roll.std().replace(0.0, np.nan)

    if "baa_t10y_spread_z252" in panel.columns and "vix" in panel.columns:
        vroll = panel["vix"].rolling(252, min_periods=60)
        vix_z = (panel["vix"] - vroll.mean()) / vroll.std().replace(0.0, np.nan)
        panel["baa_minus_vix_z252"] = panel["baa_t10y_spread_z252"] - vix_z

    if "vix" in panel.columns and "vix3m" in panel.columns:
        panel["vix_term_ratio"] = panel["vix"] / panel["vix3m"].replace(0.0, np.nan)
        panel["vix_term_diff"] = panel["vix"] - panel["vix3m"]

    for col in ("t10y3m", "t10y2y", "funding_spread"):
        if col in panel.columns:
            panel[f"{col}_chg_20d"] = panel[col].diff(20)

    return panel


def main() -> None:
    parser = argparse.ArgumentParser(
        description="01-b (WRDS): fetch daily credit, yield curve, and VIX term structure"
    )
    parser.add_argument("--wrds-username", default=None)
    parser.add_argument("--output", default=str(OUT_PATH.relative_to(PROJECT_ROOT)))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists; pass --overwrite to replace.")

    ff_path = RAW_DIR / "ff_daily.csv"
    vix_path = RAW_DIR / "cboe_daily.csv"
    if not ff_path.exists():
        raise SystemExit(f"Missing base calendar file: {ff_path}")

    cal = pd.read_csv(ff_path, parse_dates=["date"], usecols=["date"])
    cal = cal[(cal["date"] >= START_DATE) & (cal["date"] <= END_DATE)].copy()
    cal = cal.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    if vix_path.exists():
        vix = pd.read_csv(vix_path, parse_dates=["date"], usecols=["date", "vix"])
        vix["vix"] = pd.to_numeric(vix["vix"], errors="coerce")
        vix = vix.dropna(subset=["vix"]).drop_duplicates("date", keep="last")
        cal = cal.merge(vix, on="date", how="left")

    frb_df, cboe_df = fetch_wrds_macro(username=args.wrds_username)
    if frb_df.empty and cboe_df.empty:
        raise SystemExit("No WRDS data returned from frb_all/frb or cboe_all/cboe.")

    panel = build_aligned_panel(cal, frb_df, cboe_df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_path, index=False)

    print(f"\nWrote {out_path} ({len(panel)} rows, {len(panel.columns)} columns)")
    for col in panel.columns:
        if col in ("date", "vix"):
            continue
        non_na = panel[col].notna()
        if non_na.any():
            first_d = panel.loc[non_na, "date"].min().date()
            last_d = panel.loc[non_na, "date"].max().date()
            print(f"  {col:22s}: {int(non_na.sum()):5d} rows ({first_d} to {last_d})")


if __name__ == "__main__":
    main()
