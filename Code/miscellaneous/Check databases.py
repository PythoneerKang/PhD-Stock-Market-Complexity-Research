import wrds

db = wrds.Connection()

# 1. List all libraries in your WRDS account
all_libs = set(db.list_libraries())

# 2. Check availability of key daily databases
daily_targets = {
    "crsp": "CRSP Daily Stocks (Prices, Returns, Volume, Cap, Bid/Ask)",
    "ff": "Fama-French Daily Factors & Risk-Free Rate",
    "optionm": "OptionMetrics (Daily Implied Volatility & Options)",
    "ravenpack": "RavenPack (Daily News Sentiment)",
    "markit": "Markit (Daily Short Selling & Lending Fees)",
    "cboe": "CBOE (Daily VIX & Volatility Indexes)",
    "fred": "FRED (Daily Macro & Treasury Yields)",
    "taqmsec": "NYSE TAQ (Intraday / Daily Microstructure)"
}

print("=== YOUR WRDS DAILY DATABASE ACCESS ===")
for lib, desc in daily_targets.items():
    status = "AVAILABLE" if lib in all_libs else "Not subscribed"
    print(f"[{status:14}] {lib:10} -> {desc}")

# 3. Verify exact column names in your current CRSP table
crsp_cols = db.describe_table(library="crsp", table="stkdlysecurityprimarydata")
print("\n=== AVAILABLE COLUMNS IN stkdlysecurityprimarydata ===")
print(crsp_cols['name'].tolist())

db.close()
