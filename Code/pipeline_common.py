"""Shared defaults, naming helpers and discovery for the q-filtered TDA pipeline.

Length-scale thresholding uses a fixed fraction q of valid stock pairs per day.
The correlation threshold (and j = sqrt(2*(1-C))) is computed per day from the
IQD cube and stored in a metadata CSV beside each adjacency cube.
"""

import os
import re

DEFAULT_WINDOWS = (35, 70, 120, 180)
# Share of valid off-diagonal pairs kept per day. Add/remove values here or
# override with --qs on the command line.
DEFAULT_Q_VALUES = (0.005, 0.01, 0.02, 0.05)


def format_q(q):
    """Stable filename token for q, e.g. 0.01 -> '0.01', 0.005 -> '0.005'."""
    return f"{float(q):g}"


def adj_filename(base_name, w, q):
    return f"vr_adj_cube_{base_name}_w{int(w)}_q{format_q(q)}.npy"


def thresholds_filename(base_name, w, q):
    return f"q_thresholds_{base_name}_w{int(w)}_q{format_q(q)}.csv"


def ricci_filename(base_name, w, q):
    return f"ricci_cube_{base_name}_w{int(w)}_q{format_q(q)}.npy"


def cascade_filename(base_name, w, q):
    return f"cascade_map_{base_name}_w{int(w)}_q{format_q(q)}.npy"


def parse_w_q_files(directory, prefix="vr_adj_cube", suffix=".npy"):
    """Return [{'base','w','q','path'}] for files named prefix_{base}_w{w}_q{q}.npy."""
    pattern = re.compile(
        rf"^{re.escape(prefix)}_(?P<base>.+)_w(?P<w>\d+)_q(?P<q>[0-9]*\.?[0-9]+){re.escape(suffix)}$"
    )
    found = []
    if not os.path.isdir(directory):
        return found
    for name in sorted(os.listdir(directory)):
        match = pattern.match(name)
        if not match:
            continue
        found.append({
            "base": match.group("base"),
            "w": int(match.group("w")),
            "q": float(match.group("q")),
            "path": os.path.join(directory, name),
        })
    return found


def has_q(q_values, q):
    return any(abs(float(q) - float(v)) < 1e-9 for v in q_values)


def filter_years(base_names, years):
    if not years:
        return sorted(base_names)
    year_set = {str(y) for y in years}
    return sorted(b for b in base_names if b.split("_")[-1] in year_set)


def parse_int_list(text):
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_float_list(text):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _trading_calendar(present, raw_dir=None):
    """Return the sorted market trading-day calendar that covers present."""
    import glob
    import numpy as np
    import pandas as pd

    if raw_dir is None:
        raw_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "Data", "R01-0_raw_data"
        )
    ff_path = os.path.join(raw_dir, "ff_daily.csv")
    if os.path.exists(ff_path):
        ff = pd.read_csv(ff_path, parse_dates=["date"], usecols=["date"])
        cal = pd.to_datetime(ff["date"], errors="coerce").dt.normalize()
        cal = cal.dropna().drop_duplicates().sort_values()
        if not cal.empty:
            return pd.DatetimeIndex(cal.to_numpy())

    meta_pattern = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "Data", "R02-0_IQD_data",
        "metadata_dates_sp500_daily_ciz_*.csv",
    )
    parts = []
    for path in sorted(glob.glob(meta_pattern)):
        meta = pd.read_csv(path, usecols=["dlycaldt"])
        parts.append(pd.to_datetime(meta["dlycaldt"], errors="coerce"))
    if parts:
        cal = pd.concat(parts).dropna().dt.normalize().drop_duplicates().sort_values()
        if not cal.empty:
            return pd.DatetimeIndex(cal.to_numpy())

    return pd.DatetimeIndex(
        np.sort(pd.DatetimeIndex(present).unique())
    )


def buffered_train_mask(train_dates, test_dates, buffer_days):
    """Mask of training rows outside +/- buffer_days trading days of a test year.

    Used for leave-one-year-out folds when centred windows (for example IQD)
    reach into nearby years. buffer_days counts trading days on the market
    trading calendar (Fama-French daily dates), so gaps in the post-ORC sample
    (missing years) do not shrink the buffer.
    """
    import numpy as np
    import pandas as pd

    tr = pd.to_datetime(pd.Series(train_dates), errors="coerce").dt.normalize()
    te = pd.to_datetime(pd.Series(test_dates), errors="coerce").dt.normalize()
    if buffer_days is None or int(buffer_days) <= 0:
        return np.ones(len(tr), dtype=bool)
    present = pd.concat([tr, te]).dropna()
    if present.empty:
        return np.ones(len(tr), dtype=bool)
    all_dates = _trading_calendar(present)
    pos_map = pd.Series(np.arange(all_dates.size), index=all_dates)
    tr_pos = tr.map(pos_map).to_numpy(dtype=float)
    te_pos = te.map(pos_map).to_numpy(dtype=float)
    if not np.isfinite(te_pos).any():
        return np.ones(len(tr), dtype=bool)
    lo = float(np.nanmin(te_pos)) - float(buffer_days)
    hi = float(np.nanmax(te_pos)) + float(buffer_days)
    keep = ~((tr_pos >= lo) & (tr_pos <= hi))
    keep[~np.isfinite(tr_pos)] = False
    return keep


def corr_graph_metrics(C, q):
    """Daily graph measures over active stocks (stocks with >=1 finite pair)."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    C = np.asarray(C, dtype=float)
    N = C.shape[0]
    finite_off = np.isfinite(C).copy()
    np.fill_diagonal(finite_off, False)
    active = finite_off.any(axis=1)
    n_active = int(active.sum())
    iu = np.triu_indices(N, 1)
    vec = C[iu]
    values = vec[np.isfinite(vec)]
    n_valid = int(values.size)
    base = {
        "n_stocks": int(N),
        "n_active_stocks": n_active,
        "n_valid_pairs": n_valid,
        "threshold_iqd": np.nan,
        "mean_iqd": np.nan,
        "median_iqd": np.nan,
        "std_iqd": np.nan,
        "mean_iqd_excess": np.nan,
        "edge_count": 0,
        "density": np.nan,
        "giant_frac": np.nan,
        "n_components": np.nan,
        "n_components_frac": np.nan,
        "nonisolated_frac": np.nan,
        "degree_cv": np.nan,
        "degree_max_frac": np.nan,
    }
    if n_valid == 0 or n_active < 2:
        return base

    sorted_vals = np.sort(values)
    idx = min(n_valid - 1, int(np.floor((1.0 - float(q)) * (n_valid - 1))))
    threshold = float(sorted_vals[idx])
    C_act = C[np.ix_(active, active)]
    finite = np.isfinite(C_act) & (C_act >= threshold)
    np.fill_diagonal(finite, False)
    adj = np.triu(finite, 1)
    adj = adj | adj.T
    n_edges = int(np.count_nonzero(np.triu(adj, 1)))
    deg = adj.sum(axis=1).astype(float)
    n_comp, comp_labels = connected_components(
        csr_matrix(adj), directed=False, return_labels=True
    )
    comp_sizes = np.bincount(comp_labels)
    max_edges = n_active * (n_active - 1) / 2.0
    mean_deg = float(deg.mean()) if n_active > 0 else np.nan
    if np.isfinite(mean_deg) and mean_deg > 0:
        degree_cv = float(deg.std() / mean_deg)
        degree_max_frac = float(deg.max() / mean_deg)
    else:
        degree_cv = np.nan
        degree_max_frac = np.nan
    mean_iqd = float(values.mean())
    base.update(
        {
            "threshold_iqd": threshold,
            "mean_iqd": mean_iqd,
            "median_iqd": float(np.median(values)),
            "std_iqd": float(values.std()),
            "mean_iqd_excess": float(mean_iqd - threshold),
            "edge_count": n_edges,
            "density": float(n_edges / max_edges) if max_edges > 0 else np.nan,
            "giant_frac": float(comp_sizes.max() / n_active),
            "n_components": int(n_comp),
            "n_components_frac": float(n_comp / n_active),
            "nonisolated_frac": float(np.mean(deg > 0)),
            "degree_cv": degree_cv,
            "degree_max_frac": degree_max_frac,
        }
    )
    return base


def load_daily_active_stocks(raw_dir, data_dir, base, n_stocks, dates):
    """Boolean (T, N) mask: True when a stock has a valid return on that date.

    Rows follow the matrix_index order in metadata_stocks_{base}.csv.
    """
    import numpy as np
    import pandas as pd

    meta_path = os.path.join(data_dir, f"metadata_stocks_{base}.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing stock metadata: {meta_path}")
    meta = pd.read_csv(meta_path)
    if "matrix_index" in meta.columns:
        meta = meta.set_index("matrix_index").reindex(range(n_stocks)).reset_index()
    if len(meta) != n_stocks:
        raise ValueError(
            f"{base}: metadata has {len(meta)} stocks, cube has {n_stocks}."
        )
    year = int(str(base).split("_")[-1])
    raw_path = os.path.join(raw_dir, f"sp500_daily_ciz_{year}.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Missing raw stock file: {raw_path}")
    raw = pd.read_csv(raw_path)
    if "permno" in raw.columns and "dlyret" in raw.columns:
        id_col, date_col, ret_col, meta_id = (
            "permno", "dlycaldt", "dlyret", "permno"
        )
    elif "gvkey" in raw.columns and "daily_return" in raw.columns:
        id_col, date_col, ret_col, meta_id = (
            "gvkey", "datadate", "daily_return", "gvkey"
        )
    else:
        raise KeyError(f"{raw_path}: missing stock id or return columns")
    if meta_id not in meta.columns:
        raise KeyError(f"{meta_path}: missing {meta_id} column")
    ids = meta[meta_id].to_numpy()
    raw = raw.dropna(subset=[date_col, id_col, ret_col])
    raw = raw.copy()
    raw.loc[:, date_col] = pd.to_datetime(raw[date_col], errors="coerce").dt.normalize()
    raw.loc[:, ret_col] = pd.to_numeric(raw[ret_col], errors="coerce")
    raw = raw.drop_duplicates([date_col, id_col], keep="last")
    raw["_present"] = True
    table = raw.pivot(index=date_col, columns=id_col, values="_present")
    dates_norm = pd.to_datetime(pd.Series(dates), errors="coerce").dt.normalize()
    table = table.reindex(index=dates_norm, columns=ids)
    return table.notna().to_numpy(dtype=bool)


def market_stress_calm_years(years, n=3, raw_dir=None):
    """Stress/calm years from market data, not model performance.

    Stress years have the highest mean VIX; calm years have the lowest mean
    VIX. VIX is read from R01-0_raw_data/cboe_daily.csv. If VIX is missing,
    fall back to the mean 20-day realized volatility from Fama-French returns.
    """
    import numpy as np
    import pandas as pd

    if raw_dir is None:
        raw_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "Data", "R01-0_raw_data"
        )
    year_list = sorted({int(y) for y in years})
    if not year_list:
        return [], []
    n_use = min(int(n), max(1, len(year_list) // 2))
    values = pd.Series(dtype=float)
    vix_path = os.path.join(raw_dir, "cboe_daily.csv")
    if os.path.exists(vix_path):
        vix = pd.read_csv(
            vix_path, parse_dates=["date"], usecols=["date", "vix"]
        )
        vix.loc[:, "vix"] = pd.to_numeric(vix["vix"], errors="coerce")
        vix = vix.dropna(subset=["vix"])
        if not vix.empty:
            values = vix.groupby(vix["date"].dt.year)["vix"].mean()
    avail = [y for y in year_list if y in values.index and np.isfinite(values.loc[y])]
    if len(avail) < 2:
        ff_path = os.path.join(raw_dir, "ff_daily.csv")
        if os.path.exists(ff_path):
            ff = pd.read_csv(ff_path, parse_dates=["date"])
            ret = pd.to_numeric(ff["mktrf"], errors="coerce") + pd.to_numeric(
                ff["rf"], errors="coerce"
            )
            vol = ret.rolling(20, min_periods=10).std()
            ff["vol20"] = vol
            values = ff.dropna(subset=["vol20"]).groupby(
                ff["date"].dt.year
            )["vol20"].mean()
            avail = [
                y for y in year_list
                if y in values.index and np.isfinite(values.loc[y])
            ]
    if not avail:
        return sorted(year_list)[:n_use], sorted(year_list)[-n_use:]
    n_use = min(int(n), max(1, len(avail) // 2))
    ordered = sorted(avail, key=lambda y: float(values.loc[y]))
    calm = sorted(ordered[:n_use])
    stress = sorted(ordered[-n_use:])
    return stress, calm
