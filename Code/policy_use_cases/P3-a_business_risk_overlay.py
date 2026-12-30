#!/usr/bin/env python3
"""P3-a: business risk-overlay study with engineered features.

This script turns the P2-b crash-risk predictions into a simple, cost-aware
risk overlay and compares three model families with a VIX-only benchmark:
  - logistic regression
  - LightGBM
  - XGBoost
  - VIX-only logistic benchmark

It adds three groups of features:
  1. Time dynamics of selected graph measures: 1-day change, 5-day change,
     20-day rolling z-score.
  2. Signed short-window minus long-window graph differences.
  3. Extra market controls: rolling returns/volatility, VIX changes and
     percentile, market drawdown, and factor momentum.
  Optional stock cross-section features are available with
  --include-stock-features. They are cached in the output folder.

Feature screening is done inside each training fold only. It removes
near-constant features and highly correlated features, then keeps the top
--max-features by training-fold univariate score. This avoids test leakage
and removes features that are not helpful in that fold.

The risk overlay is evaluated only on out-of-sample test years. A signal at
day t close sets exposure for the next trading day. The overlay compares:
  - training-wise threshold: quantile of training probabilities;
  - validation-wise threshold: quantile of prior out-of-sample probabilities.
It includes transaction costs, uses the risk-free rate for cash, and reports
net return, volatility, Sharpe ratio, maximum drawdown, exposure, turnover,
and switches against a buy-and-hold benchmark.

This is a prediction and backtest study, not a causal policy evaluation.
It does not write a Markdown summary. The project report is THESIS_REPORT.md.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


P2B = load_module(
    "p2b_helpers_for_p3",
    CODE_ROOT
    / "policy_use_cases"
    / "P2-b_multiscale_early_warning_model.py",
)
P2A = P2B.P2A
GRAPH_FEATURES = list(P2B.GRAPH_FEATURES)
CONTROL_FEATURES = list(P2B.CONTROL_FEATURES)
LABELS = dict(P2B.LABELS)
LABEL_CHOICES = sorted(LABELS)

DEFAULT_Q_VALUES = [0.005, 0.01, 0.02, 0.05]
DEFAULT_WINDOWS = [35, 70, 120, 180]
DEFAULT_Q_SWEEP_WINDOW = 120
DEFAULT_W_SWEEP_Q = 0.01
DEFAULT_LABELS = "crash_20d_10pct,crash_60d_15pct"
DEFAULT_MODEL_LIST = "logistic,lightgbm,xgboost,vix_only"
MODEL_CHOICES = ["logistic", "lightgbm", "xgboost", "vix_only"]
DEFAULT_THRESHOLD_MODES = "rolling_oos_quantile"
THRESHOLD_MODE_COLUMNS = {
    "train_quantile": "alert_train",
    "prior_oos_quantile": "alert_prior_oos",
    "rolling_oos_quantile": "alert_rolling_oos",
}
DYNAMIC_METRICS = [
    "mean_iqd",
    "threshold_iqd",
    "giant_frac",
    "density",
    "degree_cv",
]
SIGNED_METRICS = [
    "mean_iqd",
    "threshold_iqd",
    "giant_frac",
    "density",
    "degree_cv",
    "degree_max_frac",
]
STOCK_FEATURE_COLUMNS = [
    "xs_ret_mean",
    "xs_ret_std",
    "xs_ret_q10",
    "xs_ret_q90",
    "xs_ret_skew",
    "xs_vol_total",
    "xs_cap_weighted_ret",
    "xs_small_minus_large",
    "xs_cap_top10_share",
    "xs_sector_disp",
]


def format_q(q: float) -> str:
    return f"{float(q):g}"


def parse_float_list(text: str) -> list[float]:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise SystemExit("Expected at least one numeric value.")
    return vals


def parse_int_list(text: str) -> list[int]:
    vals = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise SystemExit("Expected at least one integer value.")
    return vals


def parse_labels(text: str) -> list[str]:
    labels = [x.strip() for x in str(text).split(",") if x.strip()]
    bad = [x for x in labels if x not in LABELS]
    if bad:
        raise SystemExit(f"Unknown label(s): {bad}. Choose from {LABEL_CHOICES}")
    if not labels:
        raise SystemExit("No labels selected.")
    return labels


def parse_models(text: str) -> list[str]:
    models = [x.strip() for x in str(text).split(",") if x.strip()]
    bad = [x for x in models if x not in MODEL_CHOICES]
    if bad:
        raise SystemExit(f"Unknown model(s): {bad}. Choose from {MODEL_CHOICES}")
    if not models:
        raise SystemExit("No models selected.")
    return models


def parse_threshold_modes(text: str) -> list[str]:
    modes = [x.strip() for x in str(text).split(",") if x.strip()]
    bad = [x for x in modes if x not in THRESHOLD_MODE_COLUMNS]
    if bad:
        raise SystemExit(
            f"Unknown threshold mode(s): {bad}. "
            f"Choose from {sorted(THRESHOLD_MODE_COLUMNS)}"
        )
    if not modes:
        raise SystemExit("No threshold modes selected.")
    return modes


def build_scales(
    windows: list[int],
    q_values: list[float],
    q_sweep_window: int,
    w_sweep_q: float,
    full_grid: bool,
) -> list[tuple[int, float]]:
    q_scales = [(int(q_sweep_window), float(q)) for q in q_values]
    w_scales = [(int(w), float(w_sweep_q)) for w in windows]
    if full_grid:
        scales = [(int(w), float(q)) for w in windows for q in q_values]
    else:
        scales = []
        for pair in q_scales + w_scales:
            keys = [P2B.scale_key(*p) for p in scales]
            if P2B.scale_key(*pair) not in keys:
                scales.append(pair)
    return scales


def load_scale_dfs(
    p2b_dir: Path,
    scales: list[tuple[int, float]],
) -> dict[tuple[int, float], pd.DataFrame]:
    scale_dfs = {}
    for window, q in scales:
        path = p2b_dir / (
            f"daily_trailing_graph_metrics_w{int(window)}_q{format_q(q)}.csv"
        )
        if not path.exists():
            raise SystemExit(
                f"Missing cached scale file: {path}\n"
                "Run P2-b first with the same scales, or pass --p2b-dir."
            )
        df = pd.read_csv(path, parse_dates=["date"])
        df = df.drop_duplicates("date").reset_index(drop=True)
        if "year" not in df.columns:
            df.loc[:, "year"] = df["date"].dt.year.astype(int)
        scale_dfs[P2B.scale_key(window, q)] = df
    return scale_dfs


def add_time_dynamics(
    panel: pd.DataFrame,
    scales: list[tuple[int, float]],
) -> tuple[pd.DataFrame, list[str]]:
    new_cols = []
    new_data = {}
    for window, q in scales:
        tag = P2B.scale_tag(window, q)
        for metric in DYNAMIC_METRICS:
            col = f"{tag}__{metric}"
            s = pd.to_numeric(panel[col], errors="coerce").astype(float)
            d1 = s.diff()
            d5 = s.diff(5)
            roll = s.rolling(20, min_periods=10)
            std20 = roll.std()
            z20 = (s - roll.mean()) / std20.replace(0.0, np.nan)
            zero_std = (std20 <= 1e-12) & s.notna()
            z20 = z20.mask(zero_std, 0.0)
            for suffix, series in (("d1", d1), ("d5", d5), ("z20", z20)):
                name = f"dyn__{tag}__{metric}__{suffix}"
                arr = np.asarray(series, dtype=float)
                arr = np.where(np.isfinite(arr), arr, np.nan)
                new_data[name] = arr
                new_cols.append(name)
    if new_data:
        new_frame = pd.DataFrame(new_data, index=panel.index)
        panel = pd.concat([panel, new_frame], axis=1)
    return panel, new_cols


def add_signed_cross_scale_features(
    panel: pd.DataFrame,
    scales: list[tuple[int, float]],
) -> tuple[pd.DataFrame, list[str]]:
    new_cols = []
    new_data = {}
    if len(scales) < 2:
        return panel, new_cols
    short_scale = min(scales, key=lambda pair: (int(pair[0]), float(pair[1])))
    long_scale = max(scales, key=lambda pair: (int(pair[0]), float(pair[1])))
    if P2B.scale_key(*short_scale) == P2B.scale_key(*long_scale):
        return panel, new_cols
    short_tag = P2B.scale_tag(*short_scale)
    long_tag = P2B.scale_tag(*long_scale)
    for metric in SIGNED_METRICS:
        name = f"cross_signed__{metric}__short_minus_long"
        arr = (
            pd.to_numeric(panel[f"{short_tag}__{metric}"], errors="coerce")
            - pd.to_numeric(panel[f"{long_tag}__{metric}"], errors="coerce")
        ).to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        new_data[name] = arr
        new_cols.append(name)
    if new_data:
        new_frame = pd.DataFrame(new_data, index=panel.index)
        panel = pd.concat([panel, new_frame], axis=1)
    return panel, new_cols


def add_market_features(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    ret = pd.to_numeric(panel["mkt_ret"], errors="coerce").astype(float)
    vix = pd.to_numeric(panel["vix"], errors="coerce").astype(float)

    def comp_ret(s: pd.Series, window: int) -> pd.Series:
        return (
            (1.0 + s)
            .rolling(window, min_periods=max(2, window // 2))
            .apply(np.prod, raw=True)
            - 1.0
        )

    def rolling_rank(s: pd.Series, window: int, min_periods: int) -> pd.Series:
        return s.rolling(window, min_periods=min_periods).apply(
            lambda x: float(np.mean(x <= x[-1]))
            if np.isfinite(x[-1])
            else np.nan,
            raw=True,
        )

    wealth = (1.0 + ret.fillna(0.0)).cumprod()
    roll_max = wealth.rolling(252, min_periods=60).max()
    drawdown_252 = wealth / roll_max - 1.0
    ann_vol20 = (
        pd.to_numeric(panel["mkt_vol_20d"], errors="coerce")
        * np.sqrt(252.0)
        * 100.0
    ).replace(0.0, np.nan)
    vix_rel_vol = vix / ann_vol20
    if "vix_is_proxy" in panel.columns:
        # Before real VIX starts, the VIX proxy is 20-day realized volatility,
        # which is the same series as the denominator. Use 60-day realized
        # volatility as the numerator proxy so the ratio is not constant 1.
        is_proxy = panel["vix_is_proxy"].fillna(False).astype(bool)
        ann_vol60 = (
            ret.rolling(60, min_periods=30).std() * np.sqrt(252.0) * 100.0
        )
        vix_rel_vol = vix_rel_vol.where(~is_proxy, ann_vol60 / ann_vol20)
    features = {
        "new_mkt_ret_1d": ret,
        "new_mkt_ret_5d": comp_ret(ret, 5),
        "new_mkt_ret_60d": comp_ret(ret, 60),
        "new_mkt_vol_5d": ret.rolling(5, min_periods=3).std(),
        "new_mkt_vol_60d": ret.rolling(60, min_periods=30).std(),
        "new_vix_chg_1d": vix.diff(),
        "new_vix_chg_5d": vix.diff(5),
        "new_vix_pct_252d": rolling_rank(vix, 252, 60),
        "new_vix_rel_vol": vix_rel_vol,
        "new_mkt_dd_252d": drawdown_252,
    }
    for factor in ("smb", "hml", "umd"):
        if factor in panel.columns:
            # Lag by one day: these factors are published after the close.
            features[f"new_{factor}_20d"] = (
                pd.to_numeric(panel[factor], errors="coerce")
                .astype(float)
                .rolling(20, min_periods=10)
                .mean()
                .shift(1)
            )
    new_cols = []
    new_data = {}
    for name, series in features.items():
        arr = np.asarray(series, dtype=float)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        new_data[name] = arr
        new_cols.append(name)
    if new_data:
        new_frame = pd.DataFrame(new_data, index=panel.index)
        panel = pd.concat([panel, new_frame], axis=1)
    return panel, new_cols


def build_or_load_stock_features(
    out_dir: Path,
    rebuild: bool = False,
) -> pd.DataFrame:
    path = out_dir / "stock_cross_section_features.csv"
    if path.exists() and not rebuild:
        return pd.read_csv(path, parse_dates=["date"])

    print("Building daily stock cross-section features from yearly files...")
    frames = []
    for year in range(1984, 2026):
        p = (
            DATA_ROOT
            / "R01-0_raw_data"
            / f"sp500_daily_ciz_{year}.csv"
        )
        if not p.exists():
            continue
        header = pd.read_csv(p, nrows=0).columns
        usecols = [
            c
            for c in ["dlycaldt", "dlyret", "dlycap", "dlyvol", "siccd"]
            if c in header
        ]
        if "dlycaldt" not in usecols or "dlyret" not in usecols:
            continue
        d = pd.read_csv(p, usecols=usecols)
        d.loc[:, "date"] = pd.to_datetime(d["dlycaldt"], errors="coerce")
        for col in ["dlyret", "dlycap", "dlyvol", "siccd"]:
            if col in d.columns:
                d.loc[:, col] = pd.to_numeric(d[col], errors="coerce")
        d = d.dropna(subset=["date", "dlyret"]).copy()
        d = d[np.isfinite(d["dlyret"])].copy()
        if d.empty:
            continue
        if "dlycap" not in d.columns:
            d.loc[:, "dlycap"] = 0.0
        if "dlyvol" not in d.columns:
            d.loc[:, "dlyvol"] = 0.0
        d.loc[:, "dlycap"] = d["dlycap"].fillna(0.0).clip(lower=0.0)
        d.loc[:, "dlyvol"] = d["dlyvol"].fillna(0.0)
        if "siccd" in d.columns:
            d.loc[:, "sic2"] = (
                d["siccd"].fillna(-1).astype(int).floordiv(100)
            )
        else:
            d.loc[:, "sic2"] = -1

        g = d.groupby("date", sort=True)
        base = pd.DataFrame(
            {
                "xs_ret_mean": g["dlyret"].mean(),
                "xs_ret_std": g["dlyret"].std(),
                "xs_ret_q10": g["dlyret"].quantile(0.10),
                "xs_ret_q90": g["dlyret"].quantile(0.90),
                "xs_ret_skew": g["dlyret"].skew(),
                "xs_vol_total": g["dlyvol"].sum(),
            }
        )
        cap_sum = g["dlycap"].sum().replace(0.0, np.nan)
        cap_weighted = (
            (d["dlycap"] * d["dlyret"]).groupby(d["date"]).sum() / cap_sum
        )
        top10 = d.groupby("date")["dlycap"].apply(
            lambda s: float(s.nlargest(10).sum() / s.sum())
            if s.sum() > 0
            else np.nan
        )
        base.loc[:, "xs_cap_weighted_ret"] = cap_weighted
        base.loc[:, "xs_small_minus_large"] = (
            base["xs_ret_mean"] - base["xs_cap_weighted_ret"]
        )
        base.loc[:, "xs_cap_top10_share"] = top10
        sector_mean = d.groupby(["date", "sic2"])["dlyret"].mean()
        base.loc[:, "xs_sector_disp"] = sector_mean.groupby(level=0).std()
        frames.append(base.reset_index())

    if not frames:
        raise SystemExit(
            "No stock files could be processed for cross-section features."
        )
    out = (
        pd.concat(frames, ignore_index=True)
        .sort_values("date")
        .drop_duplicates("date")
        .reset_index(drop=True)
    )
    out = out.replace([np.inf, -np.inf], np.nan)
    out.to_csv(path, index=False)
    print(f"Wrote {path}")
    return out


def build_feature_panel(
    market: pd.DataFrame,
    scale_dfs: dict[tuple[int, float], pd.DataFrame],
    scales: list[tuple[int, float]],
    args,
    out_dir: Path,
) -> tuple[pd.DataFrame, list[str]]:
    wide = P2B.build_wide_scale_panel(market, scale_dfs, scales)
    wide, base_graph_cols, base_cross_cols = P2B.add_cross_scale_features(
        wide, scales
    )
    wide, dyn_cols = add_time_dynamics(wide, scales)
    wide, signed_cols = add_signed_cross_scale_features(wide, scales)
    wide, market_cols = add_market_features(wide)

    stock_cols = []
    if args.include_stock_features:
        stock = build_or_load_stock_features(
            out_dir, rebuild=args.rebuild_stock_features
        )
        stock = stock[["date"] + STOCK_FEATURE_COLUMNS].copy()
        wide = wide.merge(stock, on="date", how="left")
        stock_cols = list(STOCK_FEATURE_COLUMNS)

    feature_cols = (
        base_graph_cols
        + base_cross_cols
        + dyn_cols
        + signed_cols
        + market_cols
        + stock_cols
        + CONTROL_FEATURES
    )
    feature_cols = list(dict.fromkeys(feature_cols))
    return wide, feature_cols


def select_features_train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    max_features: int,
    corr_threshold: float,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    X = np.asarray(X_train, dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    n_features = X.shape[1]
    std = np.nanstd(X, axis=0)
    valid = np.isfinite(std) & (std > 1e-12)
    scores = np.zeros(n_features, dtype=float)
    if valid.any() and len(np.unique(y_train)) >= 2:
        try:
            vals, _ = f_classif(X[:, valid], y_train)
            scores[valid] = np.nan_to_num(
                vals, nan=0.0, posinf=0.0, neginf=0.0
            )
        except Exception:
            pass
    order = [int(i) for i in np.argsort(-scores) if valid[i]]
    if not order:
        order = [int(i) for i in range(n_features) if valid[i]]
    if not order:
        raise SystemExit("No valid features remain after variance screening.")

    if n_features > 1:
        corr = np.corrcoef(X, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        corr = np.ones((1, 1), dtype=float)

    selected = []
    for idx in order:
        if not selected:
            selected.append(idx)
        elif np.max(np.abs(corr[idx, selected])) <= float(corr_threshold):
            selected.append(idx)
        if max_features and len(selected) >= int(max_features):
            break
    if not selected:
        selected = [order[0]]
    return selected, scores, valid


def make_logistic(c_value: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    solver="lbfgs",
                    C=float(c_value),
                    random_state=42,
                ),
            ),
        ]
    )


def make_lightgbm(args) -> Pipeline:
    from lightgbm import LGBMClassifier

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                LGBMClassifier(
                    n_estimators=args.lgbm_n_estimators,
                    learning_rate=args.lgbm_learning_rate,
                    num_leaves=args.lgbm_num_leaves,
                    min_child_samples=args.lgbm_min_child_samples,
                    subsample=args.lgbm_subsample,
                    subsample_freq=1,
                    colsample_bytree=args.lgbm_colsample,
                    reg_lambda=args.lgbm_reg_lambda,
                    random_state=42,
                    n_jobs=args.n_jobs,
                    verbose=-1,
                ),
            ),
        ]
    )


def make_xgboost(args) -> Pipeline:
    from xgboost import XGBClassifier

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                XGBClassifier(
                    n_estimators=args.xgb_n_estimators,
                    max_depth=args.xgb_max_depth,
                    learning_rate=args.xgb_learning_rate,
                    min_child_weight=args.xgb_min_child_weight,
                    subsample=args.xgb_subsample,
                    colsample_bytree=args.xgb_colsample,
                    reg_lambda=args.xgb_reg_lambda,
                    tree_method="hist",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=args.n_jobs,
                    verbosity=0,
                ),
            ),
        ]
    )


def fit_predict_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    args,
) -> tuple[np.ndarray, np.ndarray]:
    if model_name == "logistic":
        fitted = make_logistic(args.logreg_c)
    elif model_name == "lightgbm":
        fitted = make_lightgbm(args)
    elif model_name == "xgboost":
        fitted = make_xgboost(args)
    else:
        raise ValueError(f"Unknown fitted model: {model_name}")
    fitted.fit(X_train, y_train)
    prob = np.asarray(fitted.predict_proba(X_test)[:, 1], dtype=float)
    train_prob = np.asarray(
        fitted.predict_proba(X_train)[:, 1], dtype=float
    )
    prob = np.clip(np.nan_to_num(prob, nan=0.5), 0.0, 1.0)
    train_prob = np.clip(
        np.nan_to_num(train_prob, nan=0.5), 0.0, 1.0
    )
    return prob, train_prob


def run_validation(
    panel: pd.DataFrame,
    label_col: str,
    label_meta: dict,
    feature_cols: list[str],
    args,
) -> tuple[pd.DataFrame, list[dict], int, bool]:
    end_col = label_meta["end_col"]
    years = sorted(
        panel["year"].dropna().unique().astype(int).tolist()
    )
    preds = []
    selection_records = []
    expected_test_rows = 0
    purge_ok = True

    for test_year in years:
        test = panel[panel["year"] == test_year].copy()
        if test.empty:
            continue
        test_start = test["date"].min()
        train = panel[panel["year"] < test_year].copy()
        train = train[
            train[end_col].notna() & (train[end_col] < test_start)
        ].copy()
        if train.empty or test.empty:
            continue
        if train["year"].nunique() < args.min_train_years:
            continue
        if train["year"].max() >= test_year:
            raise AssertionError("Training data include test year or later.")
        if train[end_col].max() >= test_start:
            purge_ok = False
            raise AssertionError(
                "Training label windows overlap the test period."
            )

        train = train.dropna(
            subset=[label_col] + feature_cols
        ).reset_index(drop=True)
        test = test.dropna(
            subset=[label_col] + feature_cols
        ).reset_index(drop=True)
        if train.empty or test.empty:
            continue

        y_train = train[label_col].astype(int).to_numpy()
        y_test = test[label_col].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2:
            print(
                f"  [skip] test_year={test_year}: training has one class"
            )
            continue

        expected_test_rows += len(test)
        engineered_models = [
            m for m in args.models if m != "vix_only"
        ]
        selected_names = []
        selected_set = set()
        if engineered_models:
            selected_idx, scores, valid = select_features_train(
                train[feature_cols].to_numpy(dtype=float),
                y_train,
                feature_cols,
                args.max_features,
                args.corr_threshold,
            )
            selected_set = set(selected_idx)
            selected_names = [
                feature_cols[i] for i in selected_idx
            ]
            for j, feature in enumerate(feature_cols):
                selection_records.append(
                    {
                        "test_year": int(test_year),
                        "feature": feature,
                        "selected": bool(j in selected_set),
                        "score": float(scores[j]),
                    }
                )
            print(
                f"  fold {test_year}: selected "
                f"{len(selected_names)}/{len(feature_cols)} features"
            )

        for model_name in args.models:
            if model_name == "vix_only":
                use_cols = ["vix"]
                X_train = train[use_cols].to_numpy(dtype=float)
                X_test = test[use_cols].to_numpy(dtype=float)
                prob, train_prob = fit_predict_model(
                    "logistic", X_train, y_train, X_test, args
                )
                n_input = 1
                n_selected = 1
            else:
                use_cols = selected_names
                X_train = train[use_cols].to_numpy(dtype=float)
                X_test = test[use_cols].to_numpy(dtype=float)
                prob, train_prob = fit_predict_model(
                    model_name, X_train, y_train, X_test, args
                )
                n_input = len(feature_cols)
                n_selected = len(selected_names)

            threshold = float(
                np.quantile(train_prob, args.threshold_quantile)
            )
            preds.append(
                pd.DataFrame(
                    {
                        "date": test["date"].to_numpy(),
                        "year": int(test_year),
                        "label": label_col,
                        "model": model_name,
                        "y_true": y_test,
                        "probability": prob,
                        "train_threshold": threshold,
                        "n_features_input": int(n_input),
                        "n_features_selected": int(n_selected),
                    }
                )
            )

    if not preds:
        raise SystemExit("No validation folds were produced.")
    return (
        pd.concat(preds, ignore_index=True),
        selection_records,
        expected_test_rows,
        purge_ok,
    )


def add_threshold_modes(
    predictions: pd.DataFrame,
    threshold_quantile: float,
    threshold_window_days: int = 756,
) -> pd.DataFrame:
    out_parts = []
    for _, g in predictions.groupby("model", sort=False):
        g = g.sort_values(["year", "date"]).copy()
        history = []
        prior_thresholds = []
        for _, gy in g.groupby("year", sort=True):
            if history:
                thr_prior = float(
                    np.quantile(
                        np.concatenate(history), threshold_quantile
                    )
                )
            else:
                thr_prior = float(gy["train_threshold"].iloc[0])
            prior_thresholds.append(
                np.full(len(gy), thr_prior, dtype=float)
            )
            history.append(
                gy["probability"].to_numpy(dtype=float)
            )
        probs = g["probability"].to_numpy(dtype=float)
        train_thr = g["train_threshold"].to_numpy(dtype=float)
        rolling_thresholds = np.empty(len(g), dtype=float)
        seen = []
        for i, p in enumerate(probs):
            if len(seen) >= 20:
                recent = seen[-int(threshold_window_days):]
                rolling_thresholds[i] = float(
                    np.quantile(recent, threshold_quantile)
                )
            else:
                rolling_thresholds[i] = train_thr[i]
            seen.append(float(p))
        g.loc[:, "threshold_prior_oos"] = np.concatenate(
            prior_thresholds
        )
        g.loc[:, "threshold_rolling_oos"] = rolling_thresholds
        g.loc[:, "alert_train"] = (
            g["probability"] >= g["train_threshold"]
        )
        g.loc[:, "alert_prior_oos"] = (
            g["probability"] >= g["threshold_prior_oos"]
        )
        g.loc[:, "alert_rolling_oos"] = (
            g["probability"] >= g["threshold_rolling_oos"]
        )
        out_parts.append(g)
    return pd.concat(out_parts, ignore_index=True)


def summarize_binary_metrics(
    predictions: pd.DataFrame,
    threshold_modes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows = []
    summary_rows = []
    for mode in threshold_modes:
        alert_col = THRESHOLD_MODE_COLUMNS[mode]
        for model_name, g in predictions.groupby("model", sort=True):
            pooled = P2A.binary_metrics(
                g["y_true"].to_numpy(),
                g["probability"].to_numpy(),
                g[alert_col].astype(bool).to_numpy(),
            )
            fold_parts = []
            for year, gy in g.groupby("year", sort=True):
                fold_metrics = P2A.binary_metrics(
                    gy["y_true"].to_numpy(),
                    gy["probability"].to_numpy(),
                    gy[alert_col].astype(bool).to_numpy(),
                )
                fold_metrics.update(
                    {
                        "threshold_mode": mode,
                        "model": model_name,
                        "test_year": int(year),
                        "n_test": int(len(gy)),
                        "n_events": int(gy["y_true"].sum()),
                        "n_features_input": int(
                            gy["n_features_input"].iloc[0]
                        ),
                        "n_features_selected": int(
                            gy["n_features_selected"].iloc[0]
                        ),
                    }
                )
                fold_parts.append(fold_metrics)
            fold_df = pd.DataFrame(fold_parts)
            fold_rows.extend(fold_parts)
            summary_rows.append(
                {
                    "threshold_mode": mode,
                    "model": model_name,
                    "n_test": int(len(g)),
                    "n_events": int(g["y_true"].sum()),
                    "pooled_auc": pooled["auc"],
                    "pooled_ap": pooled["ap"],
                    "pooled_brier": pooled["brier"],
                    "macro_auc": float(fold_df["auc"].mean()),
                    "macro_ap": float(fold_df["ap"].mean()),
                    "alert_rate": float(
                        g[alert_col].astype(bool).mean()
                    ),
                    "pooled_precision": pooled["precision"],
                    "pooled_recall": pooled["recall"],
                    "pooled_false_alarm_rate": pooled[
                        "false_alarm_rate"
                    ],
                    "macro_precision": float(
                        fold_df["precision"].mean()
                    ),
                    "macro_recall": float(
                        fold_df["recall"].mean()
                    ),
                    "macro_false_alarm_rate": float(
                        fold_df["false_alarm_rate"].mean()
                    ),
                    "mean_features_selected": float(
                        fold_df["n_features_selected"].mean()
                    ),
                }
            )
    return pd.DataFrame(fold_rows), pd.DataFrame(summary_rows)


def summarize_feature_selection(
    selection_records: list[dict],
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not selection_records:
        empty = pd.DataFrame(
            {"test_year": [], "feature": [], "selected": [], "score": []}
        )
        summary = pd.DataFrame(
            {
                "feature": feature_cols,
                "selected_folds": 0,
                "selected_share": 0.0,
                "mean_score": np.nan,
                "n_folds": 0,
            }
        )
        return empty, summary
    df = pd.DataFrame(selection_records)
    n_folds = int(df["test_year"].nunique())
    summary = (
        df.groupby("feature")
        .agg(
            selected_folds=("selected", "sum"),
            mean_score=("score", "mean"),
        )
        .reset_index()
    )
    summary.loc[:, "selected_share"] = (
        summary["selected_folds"] / max(n_folds, 1)
    )
    summary.loc[:, "n_folds"] = n_folds
    summary = summary.sort_values(
        ["selected_folds", "mean_score"], ascending=False
    ).reset_index(drop=True)
    return df, summary


def build_overlay(
    predictions: pd.DataFrame,
    market: pd.DataFrame,
    label_col: str,
    threshold_modes: list[str],
    args,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    mkt = market.sort_values("date").reset_index(drop=True).copy()
    mkt.loc[:, "next_date"] = mkt["date"].shift(-1)
    mkt.loc[:, "next_mkt_ret"] = mkt["mkt_ret"].shift(-1)
    mkt.loc[:, "next_rf"] = mkt["rf"].shift(-1)

    all_dates = sorted(predictions["date"].unique())
    start_date = pd.Timestamp(all_dates[0])
    end_date = pd.Timestamp(all_dates[-1])
    cal = mkt[
        (mkt["date"] >= start_date) & (mkt["date"] <= end_date)
    ].copy()
    cal = cal[cal["next_mkt_ret"].notna()].copy()
    if cal.empty:
        raise SystemExit("Risk-overlay calendar is empty.")

    overlay_parts = []

    benchmark = cal[
        ["date", "next_date", "next_mkt_ret", "next_rf"]
    ].copy()
    benchmark.loc[:, "label"] = label_col
    benchmark.loc[:, "threshold_mode"] = "benchmark"
    benchmark.loc[:, "model"] = "buy_and_hold"
    benchmark.loc[:, "probability"] = np.nan
    benchmark.loc[:, "alert"] = False
    benchmark.loc[:, "exposure"] = 1.0
    benchmark.loc[:, "turnover"] = 0.0
    benchmark.loc[:, "cost"] = 0.0
    benchmark.loc[:, "net_return"] = benchmark["next_mkt_ret"]
    overlay_parts.append(
        benchmark[
            [
                "date",
                "next_date",
                "label",
                "threshold_mode",
                "model",
                "probability",
                "alert",
                "exposure",
                "turnover",
                "next_mkt_ret",
                "next_rf",
                "cost",
                "net_return",
            ]
        ]
    )

    for mode in threshold_modes:
        alert_col = THRESHOLD_MODE_COLUMNS[mode]
        for model_name, g in predictions.groupby(
            "model", sort=True
        ):
            signal = g.sort_values("date").set_index("date")
            c = cal.copy()
            c.loc[:, "alert"] = (
                c["date"]
                .map(signal[alert_col].astype(bool))
                .ffill()
                .fillna(False)
                .astype(bool)
            )
            c.loc[:, "probability"] = (
                c["date"]
                .map(signal["probability"])
                .ffill()
            )
            exposure = np.where(
                c["alert"].to_numpy(),
                float(args.risk_off_exposure),
                1.0,
            )
            delay = int(getattr(args, "execution_delay_days", 1))
            if delay > 0 and len(exposure) > 0:
                exposure = np.concatenate(
                    [np.full(delay, exposure[0]), exposure[:-delay]]
                )
            turnover = np.abs(
                np.diff(exposure, prepend=exposure[0])
            )
            cost = (
                turnover
                * float(args.transaction_cost_bps)
                / 10000.0
            )
            next_ret = c["next_mkt_ret"].to_numpy(dtype=float)
            next_rf = c["next_rf"].to_numpy(dtype=float)
            net_ret = (
                exposure * next_ret
                + (1.0 - exposure) * next_rf
                - cost
            )
            c.loc[:, "label"] = label_col
            c.loc[:, "threshold_mode"] = mode
            c.loc[:, "model"] = model_name
            c.loc[:, "exposure"] = exposure
            c.loc[:, "turnover"] = turnover
            c.loc[:, "cost"] = cost
            c.loc[:, "net_return"] = net_ret
            overlay_parts.append(
                c[
                    [
                        "date",
                        "next_date",
                        "label",
                        "threshold_mode",
                        "model",
                        "probability",
                        "alert",
                        "exposure",
                        "turnover",
                        "next_mkt_ret",
                        "next_rf",
                        "cost",
                        "net_return",
                    ]
                ]
            )

    daily = pd.concat(overlay_parts, ignore_index=True)
    daily = daily.sort_values(
        ["label", "threshold_mode", "model", "date"]
    ).reset_index(drop=True)
    summary = summarize_overlay(daily)
    return daily, summary


def summarize_overlay(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, threshold_mode, model), g in daily.groupby(
        ["label", "threshold_mode", "model"], sort=True
    ):
        g = g.sort_values("date")
        ret = g["net_return"].to_numpy(dtype=float)
        rf = g["next_rf"].to_numpy(dtype=float)
        n_days = len(ret)
        if n_days == 0:
            continue
        wealth = np.cumprod(1.0 + ret)
        total_return = float(wealth[-1] - 1.0)
        annualized_return = (
            float((1.0 + total_return) ** (252.0 / n_days) - 1.0)
            if total_return > -1.0
            else np.nan
        )
        annualized_vol = (
            float(np.std(ret, ddof=1) * np.sqrt(252.0))
            if n_days > 1
            else np.nan
        )
        excess = ret - rf
        ex_std = float(np.std(excess, ddof=1)) if n_days > 1 else np.nan
        sharpe = (
            float(np.mean(excess) / ex_std * np.sqrt(252.0))
            if n_days > 1 and np.isfinite(ex_std) and ex_std > 0
            else np.nan
        )
        peak = np.maximum.accumulate(wealth)
        drawdown = wealth / peak - 1.0
        max_drawdown = float(np.min(drawdown))
        trough_idx = int(np.argmin(drawdown))
        peak_value = peak[trough_idx]
        peak_idx = int(
            np.flatnonzero(wealth[: trough_idx + 1] == peak_value)[-1]
        )
        end_dates = pd.to_datetime(g["next_date"]).dt.strftime(
            "%Y-%m-%d"
        ).to_numpy()
        turnover = g["turnover"].to_numpy(dtype=float)
        rows.append(
            {
                "label": label,
                "threshold_mode": threshold_mode,
                "model": model,
                "n_days": int(n_days),
                "total_return": total_return,
                "annualized_return": annualized_return,
                "annualized_vol": annualized_vol,
                "sharpe": sharpe,
                "max_drawdown": max_drawdown,
                "max_drawdown_peak_date": end_dates[peak_idx],
                "max_drawdown_trough_date": end_dates[trough_idx],
                "avg_exposure": float(g["exposure"].mean()),
                "total_turnover": float(turnover.sum()),
                "avg_turnover": float(turnover.mean()),
                "n_switches": int(np.sum(turnover > 1e-12)),
                "total_cost_drag": float(g["cost"].sum()),
                "alert_rate": float(g["alert"].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_validation_checks(
    path: Path,
    label: str,
    predictions: pd.DataFrame,
    overlay_daily: pd.DataFrame,
    expected_test_rows: int,
    purge_ok: bool,
    models: list[str],
) -> tuple[int, int]:
    checks = []
    checks.append(
        ("panel_nonempty", len(predictions) > 0,
         f"rows={len(predictions)}")
    )
    checks.append(
        (
            "probabilities_finite_0_1",
            bool(
                np.isfinite(predictions["probability"]).all()
                and (predictions["probability"] >= 0).all()
                and (predictions["probability"] <= 1).all()
            ),
            f"rows={len(predictions)}",
        )
    )
    checks.append(
        (
            "no_duplicate_keys",
            not predictions.duplicated(
                subset=["model", "date"]
            ).any(),
            "unique model/date keys",
        )
    )
    checks.append(
        (
            "both_classes_present",
            predictions["y_true"].nunique() == 2,
            f"classes={sorted(predictions['y_true'].unique().tolist())}",
        )
    )
    group_dates = predictions.groupby("model")["date"].apply(
        lambda s: tuple(sorted(s.unique()))
    )
    group_sizes = predictions.groupby("model").size()
    common_ok = bool(
        group_dates.nunique() == 1
        and group_sizes.nunique() == 1
        and int(group_sizes.iloc[0]) == int(expected_test_rows)
    )
    checks.append(
        (
            "common_sample_across_models",
            common_ok,
            f"rows_per_model={int(group_sizes.iloc[0])}, "
            f"dates={len(group_dates.iloc[0])}",
        )
    )
    checks.append(
        (
            "purge_horizon_overlap",
            bool(purge_ok),
            "train label windows end before test start",
        )
    )
    checks.append(
        (
            "vix_benchmark_present",
            "vix_only" in models
            and "vix_only" in predictions["model"].values,
            "VIX-only model is included",
        )
    )
    checks.append(
        (
            "overlay_returns_finite",
            bool(np.isfinite(overlay_daily["net_return"]).all()),
            f"rows={len(overlay_daily)}",
        )
    )
    all_ok = all(ok for _, ok, _ in checks)
    with open(path, "w") as f:
        f.write(f"P3-a validation checks ({label})\n")
        f.write("=" * 70 + "\n")
        for name, ok, detail in checks:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
        f.write("-" * 70 + "\n")
        f.write(
            f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed.\n"
        )
    return sum(ok for _, ok, _ in checks), len(checks)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P3-a business risk-overlay study"
    )
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--models", default=DEFAULT_MODEL_LIST)
    parser.add_argument(
        "--threshold-modes", default=DEFAULT_THRESHOLD_MODES
    )
    parser.add_argument("--q-values", default="0.005,0.01,0.02,0.05")
    parser.add_argument("--windows", default="35,70,120,180")
    parser.add_argument(
        "--q-sweep-window", type=int, default=DEFAULT_Q_SWEEP_WINDOW
    )
    parser.add_argument(
        "--w-sweep-q", type=float, default=DEFAULT_W_SWEEP_Q
    )
    parser.add_argument("--full-grid", action="store_true")
    parser.add_argument("--min-train-years", type=int, default=10)
    parser.add_argument("--threshold-quantile", type=float, default=0.90)
    parser.add_argument(
        "--threshold-window-days", type=int, default=756
    )
    parser.add_argument("--max-features", type=int, default=40)
    parser.add_argument("--corr-threshold", type=float, default=0.95)
    parser.add_argument("--logreg-c", type=float, default=1.0)
    parser.add_argument("--lgbm-n-estimators", type=int, default=300)
    parser.add_argument("--lgbm-learning-rate", type=float, default=0.03)
    parser.add_argument("--lgbm-num-leaves", type=int, default=15)
    parser.add_argument(
        "--lgbm-min-child-samples", type=int, default=50
    )
    parser.add_argument("--lgbm-subsample", type=float, default=0.8)
    parser.add_argument("--lgbm-colsample", type=float, default=0.8)
    parser.add_argument("--lgbm-reg-lambda", type=float, default=5.0)
    parser.add_argument("--xgb-n-estimators", type=int, default=300)
    parser.add_argument("--xgb-max-depth", type=int, default=4)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.03)
    parser.add_argument("--xgb-min-child-weight", type=float, default=5.0)
    parser.add_argument("--xgb-subsample", type=float, default=0.8)
    parser.add_argument("--xgb-colsample", type=float, default=0.8)
    parser.add_argument("--xgb-reg-lambda", type=float, default=5.0)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument(
        "--risk-off-exposure", type=float, default=0.0
    )
    parser.add_argument(
        "--transaction-cost-bps", type=float, default=10.0
    )
    parser.add_argument(
        "--execution-delay-days",
        type=int,
        default=1,
        help="Extra trading days between the signal and the traded position.",
    )
    parser.add_argument(
        "--include-stock-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add daily stock cross-section features from yearly stock files.",
    )
    parser.add_argument(
        "--rebuild-stock-features",
        action="store_true",
        help="Rebuild the cached stock cross-section feature file.",
    )
    parser.add_argument(
        "--p2b-dir",
        default="Data/policy_use_cases/P2-b_multiscale_early_warning",
    )
    parser.add_argument(
        "--output-dir",
        default="Data/policy_use_cases/P3-a_risk_overlay",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not (0.0 < args.threshold_quantile < 1.0):
        raise SystemExit("--threshold-quantile must be between 0 and 1.")
    if args.threshold_window_days < 1:
        raise SystemExit("--threshold-window-days must be at least 1.")
    if args.min_train_years < 1:
        raise SystemExit("--min-train-years must be at least 1.")
    if args.max_features < 0:
        raise SystemExit("--max-features must be zero or positive.")
    if not (0.0 < args.corr_threshold <= 1.0):
        raise SystemExit("--corr-threshold must be in (0, 1].")
    if not (0.0 <= args.risk_off_exposure <= 1.0):
        raise SystemExit("--risk-off-exposure must be in [0, 1].")
    if args.transaction_cost_bps < 0:
        raise SystemExit("--transaction-cost-bps must be non-negative.")
    if args.execution_delay_days < 0:
        raise SystemExit("--execution-delay-days must be non-negative.")

    labels = parse_labels(args.labels)
    models = parse_models(args.models)
    args.models = models
    threshold_modes = parse_threshold_modes(args.threshold_modes)
    args.threshold_modes = threshold_modes
    if "vix_only" not in models:
        raise SystemExit(
            "The VIX-only benchmark is required. Add 'vix_only' to --models."
        )

    q_values = parse_float_list(args.q_values)
    windows = parse_int_list(args.windows)
    scales = build_scales(
        windows,
        q_values,
        args.q_sweep_window,
        args.w_sweep_q,
        args.full_grid,
    )

    p2b_dir = Path(args.p2b_dir)
    if not p2b_dir.is_absolute():
        p2b_dir = PROJECT_ROOT / p2b_dir
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    output_files = []
    for label in labels:
        output_files.extend(
            [
                out_dir / f"metrics_summary_{label}.csv",
                out_dir / f"metrics_by_fold_{label}.csv",
                out_dir / f"predictions_{label}.csv.gz",
                out_dir / f"overlay_summary_{label}.csv",
                out_dir / f"overlay_daily_{label}.csv.gz",
                out_dir
                / f"feature_selection_by_fold_{label}.csv",
                out_dir
                / f"feature_selection_summary_{label}.csv",
                out_dir / f"validation_checks_{label}.txt",
            ]
        )
    if not args.overwrite and any(
        p.exists() for p in output_files
    ):
        raise SystemExit(
            f"Outputs already exist in {out_dir}; use --overwrite to replace them."
        )

    print("Loading market data and cached P2-b scale metrics...")
    market = P2A.load_market()
    market.loc[:, "date"] = pd.to_datetime(market["date"])
    if "year" not in market.columns:
        market.loc[:, "year"] = market["date"].dt.year.astype(int)
    scale_dfs = load_scale_dfs(p2b_dir, scales)
    wide, feature_cols = build_feature_panel(
        market, scale_dfs, scales, args, out_dir
    )
    print(
        f"Scales={len(scales)}; engineered input features={len(feature_cols)}"
    )

    label_sections = []
    for label in labels:
        label_meta = LABELS[label]
        panel = wide.dropna(
            subset=[label] + feature_cols
        ).copy()
        panel = panel.sort_values("date").reset_index(drop=True)
        if panel.empty:
            raise SystemExit(
                f"Common complete-case sample is empty for {label}."
            )
        print(
            f"Common complete-case sample ({label}): rows={len(panel)}, "
            f"dates {panel['date'].min().date()} to "
            f"{panel['date'].max().date()}, "
            f"events={int(panel[label].sum())}"
        )

        predictions, selection_records, expected_test_rows, purge_ok = (
            run_validation(panel, label, label_meta, feature_cols, args)
        )
        predictions = add_threshold_modes(
            predictions,
            args.threshold_quantile,
            args.threshold_window_days,
        )
        by_fold, summary = summarize_binary_metrics(
            predictions, threshold_modes
        )
        selection_by_fold, selection_summary = summarize_feature_selection(
            selection_records, feature_cols
        )
        overlay_daily, overlay_summary = build_overlay(
            predictions, market, label, threshold_modes, args
        )

        predictions.to_csv(
            out_dir / f"predictions_{label}.csv.gz", index=False
        )
        by_fold.to_csv(
            out_dir / f"metrics_by_fold_{label}.csv", index=False
        )
        summary.to_csv(
            out_dir / f"metrics_summary_{label}.csv", index=False
        )
        overlay_summary.to_csv(
            out_dir / f"overlay_summary_{label}.csv", index=False
        )
        overlay_daily.to_csv(
            out_dir / f"overlay_daily_{label}.csv.gz", index=False
        )
        selection_by_fold.to_csv(
            out_dir / f"feature_selection_by_fold_{label}.csv",
            index=False,
        )
        selection_summary.to_csv(
            out_dir / f"feature_selection_summary_{label}.csv",
            index=False,
        )

        passed, total = write_validation_checks(
            out_dir / f"validation_checks_{label}.txt",
            label,
            predictions,
            overlay_daily,
            expected_test_rows,
            purge_ok,
            models,
        )
        label_sections.append(
            (label, summary, overlay_summary, passed, total)
        )
        print(
            f"{label}: {passed}/{total} checks; "
            f"summary rows={len(summary)}"
        )

    for label, summary, overlay_summary, passed, total in label_sections:
        print(f"\n=== {label}: prediction metrics ===")
        print(
            summary[
                [
                    "threshold_mode",
                    "model",
                    "pooled_auc",
                    "pooled_ap",
                    "pooled_brier",
                    "alert_rate",
                    "pooled_recall",
                    "pooled_false_alarm_rate",
                ]
            ].to_string(index=False)
        )
        print(f"\n=== {label}: risk overlay metrics ===")
        print(
            overlay_summary[
                [
                    "threshold_mode",
                    "model",
                    "total_return",
                    "annualized_return",
                    "annualized_vol",
                    "sharpe",
                    "max_drawdown",
                    "avg_exposure",
                    "n_switches",
                ]
            ].to_string(index=False)
        )
    print(
        f"\nOutputs written to {out_dir}. "
        "The consolidated report is THESIS_REPORT.md."
    )


if __name__ == "__main__":
    main()
