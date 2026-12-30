import os

import pandas as pd
import wrds

db = wrds.Connection(wrds_username=os.environ.get('WRDS_USERNAME'))

# ──────────────────────────────────────────────────────────────
# Pull CIZ daily data in one-year blocks.
#   - Join S&P 500 membership in SQL so each file contains only
#     the days when the stock was in the index.
#   - Join point-in-time identifiers and sector codes from
#     stksecurityinfohist so historical values match the date.
#   - Include OHLC, closing quotes, previous price, and trading
#     volume as raw inputs for later feature engineering.
#   - Join cumulative adjustment factors for split-safe prices,
#     volume, and shares outstanding.
#   - Do NOT fill missing values. NaN means the value is not
#     available, not that it was 0.
# ──────────────────────────────────────────────────────────────
output_dir = "Data/R01-0_raw_data"
os.makedirs(output_dir, exist_ok=True)

# One calendar-year block per file, from 1984 through 2025.
END_YEAR = 2025
date_blocks = []
for year in range(1984, END_YEAR + 1):
    block_start = f"{year}-01-01"
    block_end = f"{year}-12-31"
    date_blocks.append((block_start, block_end))

for block_start, block_end in date_blocks:
    print(f"\nProcessing: {block_start} to {block_end}...")

    daily_df = db.raw_sql(f"""
        SELECT
            a.permno,
            h.permco,
            a.dlycaldt,
            h.ticker,
            h.issuernm AS comnam,
            h.naics,
            h.siccd,
            h.primaryexch,
            a.dlyprc,
            a.dlyopen,
            a.dlyhigh,
            a.dlylow,
            a.dlybid,
            a.dlyask,
            a.dlyprevprc,
            a.dlyprevdt,
            a.dlyfacprc,
            a.dlycap,
            c.dlyshrout,
            c.dlycumfacpr,
            c.dlycumfacshr,
            a.dlyvol,
            a.dlynumtrd,
            a.dlyret,
            a.dlyretx,
            a.dlydelflg,
            a.dlyretmissflg,
            a.dlyprcflg,
            a.dlydistretflg
        FROM crsp.stkdlysecuritydata AS a
        INNER JOIN crsp.dsp500list_v2 AS b
            ON a.permno = b.permno
           AND (
                a.dlycaldt BETWEEN b.mbrstartdt
                               AND COALESCE(b.mbrenddt, DATE '2099-12-31')
                OR (
                    a.dlydelflg = 'Y'
                    AND a.dlycaldt > b.mbrenddt
                    AND a.dlycaldt <= b.mbrenddt + INTERVAL '4 days'
                )
           )
        LEFT JOIN crsp.stksecurityinfohist AS h
            ON a.permno = h.permno
           AND a.dlycaldt BETWEEN h.secinfostartdt
                              AND COALESCE(h.secinfoenddt, DATE '2099-12-31')
        LEFT JOIN crsp.stkdlycumulativeadjfactor AS c
            ON a.permno = c.permno
           AND a.dlycaldt = c.dlycaldt
        WHERE a.dlycaldt BETWEEN '{block_start}' AND '{block_end}'
        ORDER BY a.permno, a.dlycaldt, h.secinfostartdt
    """)

    if daily_df.empty:
        print("  No data for this period.")
        continue

    # ── Clean Daily Data ──
    # Keep missing values as NaN. CRSP CIZ prices are already positive.
    numeric_columns = [
        'dlyprc', 'dlyopen', 'dlyhigh', 'dlylow', 'dlybid', 'dlyask',
        'dlyprevprc', 'dlyfacprc', 'dlycap', 'dlyshrout',
        'dlycumfacpr', 'dlycumfacshr', 'dlyvol', 'dlynumtrd',
        'dlyret', 'dlyretx',
    ]
    for column in numeric_columns:
        daily_df[column] = pd.to_numeric(daily_df[column], errors='coerce')
    daily_df['dlycaldt'] = pd.to_datetime(daily_df['dlycaldt'])
    daily_df['dlyprevdt'] = pd.to_datetime(daily_df['dlyprevdt'])

    # Keep one row per stock and trading day in case a name record overlaps.
    daily_df = daily_df.drop_duplicates(
        subset=['permno', 'dlycaldt'], keep='last'
    )

    final_columns = [
        'permno', 'permco', 'dlycaldt', 'ticker', 'comnam',
        'naics', 'siccd', 'primaryexch',
        'dlyprc', 'dlyopen', 'dlyhigh', 'dlylow', 'dlybid', 'dlyask',
        'dlyprevprc', 'dlyprevdt', 'dlyfacprc',
        'dlycap', 'dlyshrout', 'dlycumfacpr', 'dlycumfacshr',
        'dlyvol', 'dlynumtrd',
        'dlyret', 'dlyretx', 'dlydelflg', 'dlyretmissflg',
        'dlyprcflg', 'dlydistretflg',
    ]
    daily_df = daily_df[final_columns]
    daily_df = daily_df.sort_values(['permno', 'dlycaldt']).reset_index(drop=True)

    # One-year blocks use one year in the file name: sp500_daily_ciz_1984.csv
    year = block_start[:4]
    filename = f"sp500_daily_ciz_{year}.csv"
    output_path = os.path.join(output_dir, filename)
    daily_df.to_csv(output_path, index=False)

    missing_returns = daily_df['dlyret'].isna().sum()
    delisting_rows = (daily_df['dlydelflg'] == 'Y').sum()
    print(f"  Saved {output_path} — {len(daily_df):,} rows, "
          f"{daily_df['permno'].nunique()} unique primary stocks, "
          f"{missing_returns:,} missing returns, "
          f"{delisting_rows:,} delisting rows")

# ──────────────────────────────────────────────────────────────
# Point-in-time security lookup for all S&P 500 permnos
# ──────────────────────────────────────────────────────────────
print("\nDownloading S&P 500 security information history...")
security_info = db.raw_sql("""
    SELECT
        h.permno,
        h.permco,
        h.secinfostartdt,
        h.secinfoenddt,
        h.ticker,
        h.issuernm AS comnam,
        h.naics,
        h.siccd,
        h.primaryexch
    FROM crsp.stksecurityinfohist AS h
    WHERE EXISTS (
        SELECT 1
        FROM crsp.dsp500list_v2 AS b
        WHERE b.permno = h.permno
    )
    ORDER BY h.permno, h.secinfostartdt
""")
security_info['secinfostartdt'] = pd.to_datetime(security_info['secinfostartdt'])
security_info['secinfoenddt'] = pd.to_datetime(security_info['secinfoenddt'])
security_info_path = os.path.join(output_dir, "sp500_security_info.csv")
security_info.to_csv(security_info_path, index=False)
print(f"  Saved {security_info_path} — {len(security_info):,} rows, "
      f"{security_info['permno'].nunique():,} unique permnos")

# ──────────────────────────────────────────────────────────────
# Auxiliary daily market data
# ──────────────────────────────────────────────────────────────
print("\nDownloading Fama-French daily factors...")
ff_daily = db.raw_sql("""
    SELECT date, mktrf, smb, hml, umd, rf
    FROM ff.factors_daily
    ORDER BY date
""")
ff_daily['date'] = pd.to_datetime(ff_daily['date'])
ff_path = os.path.join(output_dir, "ff_daily.csv")
ff_daily.to_csv(ff_path, index=False)
print(f"  Saved {ff_path} — {len(ff_daily):,} rows")

print("\nDownloading CBOE daily volatility indexes...")
cboe_daily = None
try:
    cboe_daily = db.raw_sql("SELECT * FROM cboe.cboe")
except Exception as exc:
    print(f"  cboe.cboe failed: {exc}")
    try:
        cboe_daily = db.raw_sql("SELECT * FROM cboe_all.cboe")
    except Exception as exc2:
        print(f"  cboe_all.cboe failed: {exc2}")

if cboe_daily is not None and not cboe_daily.empty:
    cboe_path = os.path.join(output_dir, "cboe_daily.csv")
    cboe_daily.to_csv(cboe_path, index=False)
    print(f"  Saved {cboe_path} — {len(cboe_daily):,} rows, "
          f"columns: {list(cboe_daily.columns)}")
else:
    print("  No CBOE data downloaded.")

db.close()
print("\nAll CIZ-based yearly downloads complete!")
