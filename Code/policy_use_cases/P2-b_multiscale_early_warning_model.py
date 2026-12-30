#!/usr/bin/env python3
"""P2-b: multi-scale early-warning model across trailing-correlation windows and q values.

This extends P2-a without changing the validation design:
  1. Builds daily trailing-correlation graph measures for several (window, q)
     scales, using only returns in [t-w+1, t] (no future data). Column names
     keep the historical `_iqd` suffix for compatibility.
     Default scales:
       - q sweep at w=120: q in {0.005, 0.01, 0.02, 0.05}
       - w sweep at q=0.01: w in {35, 70, 120, 180}
     Together these are 7 unique scales because (120, 0.01) is shared.
     With --full-grid, all 4 x 4 = 16 window/q combinations are built.
  2. Runs the same expanding-window validation and horizon purge as P2-a.
  3. Evaluates single-scale models for q_sweep and w_sweep, then a
     multi-scale model that combines selected scale features.
  4. Uses one common complete-case daily sample per label across all scales.
  5. Writes CSV outputs and validation checks for both crash labels by default.

This is a prediction study, not causal policy evaluation. The project report is
THESIS_REPORT.md; this script does not write a Markdown summary.

Outputs go to policy_use_cases/P2-b_multiscale_early_warning/.
"""

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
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

RAW_DIR = DATA_ROOT / "R01-0_raw_data"
GRAPH_CUBE_DIR = DATA_ROOT / "R02-1_trailing_corr"
IQD_DIR = DATA_ROOT / "R02-0_IQD_data"
OUT_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P2-b_multiscale_early_warning"
P2A_OUT_DIR = DATA_ROOT / "policy_use_cases" / "P2-a_early_warning"
YEARS = list(range(1984, 2026))
DEFAULT_Q_VALUES = [0.005, 0.01, 0.02, 0.05]
DEFAULT_WINDOWS = [35, 70, 120, 180]
DEFAULT_Q_SWEEP_WINDOW = 120
DEFAULT_W_SWEEP_Q = 0.01
DEFAULT_LABELS = "crash_20d_10pct,crash_60d_15pct"
STAGES = ["q_sweep", "w_sweep", "multi_scale"]
CROSS_SCALE_METRICS = ["mean_iqd", "giant_frac", "degree_cv"]


def load_p2a_module():
    path = CODE_ROOT / "policy_use_cases" / "P2-a_early_warning_model.py"
    if not path.exists():
        raise SystemExit(f"Missing P2-a module: {path}")
    spec = importlib.util.spec_from_file_location("p2a_helpers_for_p2b", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P2A = load_p2a_module()
GRAPH_FEATURES = list(P2A.GRAPH_FEATURES)
CONTROL_FEATURES = list(P2A.CONTROL_FEATURES)
LABELS = dict(P2A.LABELS)
LABEL_CHOICES = sorted(LABELS)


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


def scale_key(window: int, q: float) -> tuple[int, float]:
    return int(window), round(float(q), 12)


def scale_tag(window: int, q: float) -> str:
    return f"w{int(window)}_q{format_q(q)}"


def scale_file(out_dir: Path, window: int, q: float) -> Path:
    return out_dir / f"daily_trailing_graph_metrics_w{int(window)}_q{format_q(q)}.csv"


def compute_year_window_metrics(
    year: int,
    window: int,
    q_values: list[float],
) -> dict[float, pd.DataFrame]:
    """Compute daily graph measures for all requested q values for one year.

    The trailing-correlation cube is loaded once per year/window. Each day's
    valid off-diagonal values are sorted once, then each q threshold is applied.
    """
    base = f"sp500_daily_ciz_{year}"
    cube_path = GRAPH_CUBE_DIR / f"tcorr_cube_{base}_w{window}.npy"
    dates_path = GRAPH_CUBE_DIR / f"metadata_dates_{base}.csv"
    if not cube_path.exists() and (IQD_DIR / f"metadata_dates_{base}.csv").exists():
        dates_path = IQD_DIR / f"metadata_dates_{base}.csv"
    if not cube_path.exists() or not dates_path.exists():
        print(
            f"  [skip] {year} w={window}: missing trailing-correlation cube or "
            "dates metadata. Run 02-b_trailing_correlation.py first."
        )
        return {}

    dates_df = pd.read_csv(dates_path, usecols=["dlycaldt"])
    dates = pd.to_datetime(dates_df["dlycaldt"]).to_numpy()
    cube = np.load(cube_path, mmap_mode="r")
    if cube.ndim != 3 or cube.shape[1] != cube.shape[2]:
        raise ValueError(
            f"Unexpected trailing-correlation cube shape for {year} w={window}: {cube.shape}"
        )
    T, N, _ = cube.shape
    if T != len(dates):
        raise ValueError(
            f"{year} w={window}: cube has {T} days but metadata has {len(dates)}."
        )

    iu = np.triu_indices(N, 1)
    max_edges = N * (N - 1) / 2.0
    rows_by_q = {float(q): [] for q in q_values}
    t0 = time.time()

    for t in range(T):
        C = np.asarray(cube[t], dtype=float)
        finite_off = np.isfinite(C).copy()
        np.fill_diagonal(finite_off, False)
        active = finite_off.any(axis=1)
        n_active = int(active.sum())
        vec = C[iu]
        values = vec[np.isfinite(vec)]
        n_valid = values.size
        if n_valid == 0:
            for q in q_values:
                rows_by_q[float(q)].append(
                    {
                        "date": dates[t],
                        "matrix_index": t,
                        "n_stocks": N,
                        "n_active_stocks": n_active,
                        "n_valid_pairs": 0,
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
                        "window": int(window),
                        "q": float(q),
                    }
                )
            continue

        sorted_vals = np.sort(values)
        mean_iqd = float(values.mean())
        median_iqd = float(np.median(values))
        std_iqd = float(values.std())

        for q in q_values:
            qf = float(q)
            idx = min(n_valid - 1, int(np.floor((1.0 - qf) * (n_valid - 1))))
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
            if n_active > 0:
                comp_sizes = np.bincount(comp_labels)
                giant_frac = float(comp_sizes.max() / n_active)
                nonisolated_frac = float(np.mean(deg > 0))
            else:
                giant_frac = np.nan
                nonisolated_frac = np.nan
            max_edges_active = n_active * (n_active - 1) / 2.0
            density = (
                float(n_edges / max_edges_active)
                if max_edges_active > 0 else np.nan
            )
            mean_deg = float(deg.mean()) if n_active > 0 else np.nan
            if np.isfinite(mean_deg) and mean_deg > 0:
                degree_cv = float(deg.std() / mean_deg)
                degree_max_frac = float(deg.max() / mean_deg)
            else:
                degree_cv = np.nan
                degree_max_frac = np.nan

            rows_by_q[qf].append(
                {
                    "date": dates[t],
                    "matrix_index": t,
                    "n_stocks": N,
                    "n_active_stocks": n_active,
                    "n_valid_pairs": int(n_valid),
                    "threshold_iqd": threshold,
                    "mean_iqd": mean_iqd,
                    "median_iqd": median_iqd,
                    "std_iqd": std_iqd,
                    "mean_iqd_excess": float(mean_iqd - threshold),
                    "edge_count": n_edges,
                    "density": density,
                    "giant_frac": giant_frac,
                    "n_components": int(n_comp),
                    "n_components_frac": (
                        float(n_comp / n_active) if n_active > 0 else np.nan
                    ),
                    "nonisolated_frac": nonisolated_frac,
                    "degree_cv": degree_cv,
                    "degree_max_frac": degree_max_frac,
                    "window": int(window),
                    "q": qf,
                }
            )

    out = {
        q: pd.DataFrame(rows)
        for q, rows in rows_by_q.items()
    }
    print(
        f"  {year} w={window} q={','.join(format_q(q) for q in q_values)}: "
        f"{T} days, N={N} [{time.time() - t0:.1f}s]"
    )
    return out


def read_or_reuse_baseline(out_dir: Path, window: int, q: float) -> pd.DataFrame | None:
    """Reuse the P2-a baseline w=120, q=0.01 metrics when available."""
    target = scale_file(out_dir, window, q)
    if target.exists():
        df = pd.read_csv(target, parse_dates=["date"])
        return df
    if int(window) == 120 and abs(float(q) - 0.01) < 1e-12:
        p2a_file = P2A_OUT_DIR / "daily_trailing_graph_metrics_w120_q0.01.csv"
        if p2a_file.exists():
            print(f"Reusing P2-a baseline metrics: {p2a_file}")
            df = pd.read_csv(p2a_file, parse_dates=["date"])
            if "window" not in df.columns:
                df.loc[:, "window"] = 120
            if "q" not in df.columns:
                df.loc[:, "q"] = 0.01
            out_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(target, index=False)
            return df
    return None


def load_or_build_scale_metrics(
    out_dir: Path,
    window: int,
    q_values: list[float],
    rebuild: bool,
) -> dict[float, pd.DataFrame]:
    """Load cached scale CSVs or build them for one window."""
    results = {}
    missing = []
    for q in q_values:
        qf = float(q)
        target = scale_file(out_dir, window, qf)
        if target.exists() and not rebuild:
            results[qf] = pd.read_csv(target, parse_dates=["date"])
        else:
            reused = None if rebuild else read_or_reuse_baseline(out_dir, window, qf)
            if reused is not None:
                results[qf] = reused
            else:
                missing.append(qf)
    if not missing:
        return results

    print(
        f"Building daily trailing-correlation graph metrics: window={window}, "
        f"q={','.join(format_q(q) for q in missing)}"
    )
    parts = {qf: [] for qf in missing}
    for year in YEARS:
        year_out = compute_year_window_metrics(year, window, missing)
        for qf, df in year_out.items():
            if not df.empty:
                parts[qf].append(df)

    out_dir.mkdir(parents=True, exist_ok=True)
    for qf, chunks in parts.items():
        if not chunks:
            raise SystemExit(f"No metrics built for window={window}, q={format_q(qf)}")
        df = pd.concat(chunks, ignore_index=True)
        df.loc[:, "date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
        df.loc[:, "year"] = df["date"].dt.year.astype(int)
        target = scale_file(out_dir, window, qf)
        df.to_csv(target, index=False)
        print(f"Wrote {target}")
        results[qf] = df
    return results


def parse_stages(text: str) -> list[str]:
    stages = [x.strip() for x in str(text).split(",") if x.strip()]
    bad = [s for s in stages if s not in STAGES and s != "all"]
    if bad:
        raise SystemExit(f"Unknown stage(s): {bad}. Choose from {STAGES} or all")
    if not stages or "all" in stages:
        return list(STAGES)
    return stages


def parse_labels(text: str) -> list[str]:
    labels = [x.strip() for x in str(text).split(",") if x.strip()]
    bad = [x for x in labels if x not in LABELS]
    if bad:
        raise SystemExit(f"Unknown label(s): {bad}. Choose from {LABEL_CHOICES}")
    if not labels:
        raise SystemExit("No labels selected.")
    return labels


def build_scale_lists(
    stages: list[str],
    windows: list[int],
    q_values: list[float],
    q_sweep_window: int,
    w_sweep_q: float,
    full_grid: bool,
) -> tuple[list[tuple[int, float]], list[tuple[int, float]], list[tuple[int, float]]]:
    q_scales = [(int(q_sweep_window), float(q)) for q in q_values]
    w_scales = [(int(w), float(w_sweep_q)) for w in windows]
    if full_grid:
        multi_scales = [(int(w), float(q)) for w in windows for q in q_values]
    else:
        multi_scales = []
        for pair in q_scales + w_scales:
            if scale_key(*pair) not in [scale_key(*p) for p in multi_scales]:
                multi_scales.append(pair)
    return q_scales, w_scales, multi_scales


def make_logistic_pipeline(c_value: float) -> Pipeline:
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


def run_feature_models(
    panel: pd.DataFrame,
    label_col: str,
    label_meta: dict,
    feature_models: dict[str, list[str]],
    min_train_years: int,
    threshold_quantile: float,
    logreg_c: float,
) -> tuple[pd.DataFrame, pd.DataFrame, int, bool]:
    """Expanding-window validation with horizon purge, shared with P2-a logic."""
    end_col = label_meta["end_col"]
    all_features = sorted(
        {c for cols in feature_models.values() for c in cols}
    )
    data = panel.dropna(subset=[label_col] + all_features).copy()
    if "year" not in data.columns:
        data.loc[:, "year"] = pd.to_datetime(data["date"]).dt.year.astype(int)
    else:
        data.loc[:, "year"] = data["year"].astype(int)
    years = sorted(data["year"].dropna().unique().astype(int).tolist())
    preds = []
    fold_rows = []
    expected_test_rows = 0
    purge_ok = True

    for test_year in years:
        test = data[data["year"] == test_year].copy()
        if test.empty:
            continue
        test_start = test["date"].min()
        train = data[data["year"] < test_year].copy()
        train = train[
            train[end_col].notna()
            & (train[end_col] < test_start)
        ].copy()
        if train.empty or test.empty:
            continue
        if train["year"].nunique() < min_train_years:
            continue
        if train["year"].max() >= test_year:
            raise AssertionError("Training data include test year or later.")
        if train[end_col].max() >= test_start:
            purge_ok = False
            raise AssertionError("Training label windows overlap the test period.")

        y_train = train[label_col].astype(int).to_numpy()
        y_test = test[label_col].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2:
            print(f"  [skip] test_year={test_year}: training has one class")
            continue

        expected_test_rows += len(test)
        for model_name, features in feature_models.items():
            X_train = train[features].to_numpy(dtype=float)
            X_test = test[features].to_numpy(dtype=float)
            model = make_logistic_pipeline(logreg_c)
            model.fit(X_train, y_train)
            prob = np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)
            prob = np.clip(prob, 0.0, 1.0)
            train_prob = np.asarray(model.predict_proba(X_train)[:, 1], dtype=float)
            train_prob = np.clip(train_prob, 0.0, 1.0)
            threshold = float(np.quantile(train_prob, threshold_quantile))
            alert = prob >= threshold

            fold_metrics = P2A.binary_metrics(y_test, prob, alert)
            fold_metrics.update(
                {
                    "model": model_name,
                    "label": label_col,
                    "test_year": int(test_year),
                    "train_years": int(train["year"].nunique()),
                    "n_train": int(len(train)),
                    "n_train_events": int(y_train.sum()),
                    "n_test": int(len(test)),
                    "n_test_events": int(y_test.sum()),
                    "alert_threshold": threshold,
                }
            )
            fold_rows.append(fold_metrics)
            preds.append(
                pd.DataFrame(
                    {
                        "date": test["date"].to_numpy(),
                        "year": int(test_year),
                        "label": label_col,
                        "model": model_name,
                        "y_true": y_test,
                        "probability": prob,
                        "alert": alert,
                        "alert_threshold": threshold,
                    }
                )
            )

    if not preds:
        raise SystemExit("No validation folds were produced.")
    return (
        pd.concat(preds, ignore_index=True),
        pd.DataFrame(fold_rows),
        expected_test_rows,
        purge_ok,
    )


def summarize_predictions(
    predictions: pd.DataFrame,
    by_fold: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["stage", "window", "q", "model"]
    summary_rows = []
    for key, g in predictions.groupby(keys, dropna=False):
        stage, window, q, model_name = key
        fold_match = by_fold
        for col, val in zip(keys, key):
            fold_match = fold_match[fold_match[col] == val]
        pooled = P2A.binary_metrics(
            g["y_true"].to_numpy(),
            g["probability"].to_numpy(),
            g["alert"].to_numpy(),
        )
        summary_rows.append(
            {
                "stage": stage,
                "window": window,
                "q": q,
                "model": model_name,
                "n_test": int(len(g)),
                "n_events": int(g["y_true"].sum()),
                "pooled_auc": pooled["auc"],
                "pooled_ap": pooled["ap"],
                "pooled_brier": pooled["brier"],
                "pooled_brier_skill": pooled["brier_skill"],
                "macro_auc": float(fold_match["auc"].mean()),
                "macro_ap": float(fold_match["ap"].mean()),
                "macro_brier_skill": float(fold_match["brier_skill"].mean()) if "brier_skill" in fold_match.columns else np.nan,
                "alert_rate": float(g["alert"].mean()),
                "pooled_precision": pooled["precision"],
                "pooled_recall": pooled["recall"],
                "pooled_false_alarm_rate": pooled["false_alarm_rate"],
                "macro_precision": float(fold_match["precision"].mean()),
                "macro_recall": float(fold_match["recall"].mean()),
                "macro_false_alarm_rate": float(fold_match["false_alarm_rate"].mean()),
            }
        )
    return pd.DataFrame(summary_rows)


def add_common_columns(
    preds: pd.DataFrame,
    folds: pd.DataFrame,
    stage: str,
    window: int,
    q: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = preds.copy()
    folds = folds.copy()
    preds.loc[:, "stage"] = stage
    preds.loc[:, "window"] = int(window)
    preds.loc[:, "q"] = float(q)
    folds.loc[:, "stage"] = stage
    folds.loc[:, "window"] = int(window)
    folds.loc[:, "q"] = float(q)
    return preds, folds


def build_wide_scale_panel(
    market: pd.DataFrame,
    scale_dfs: dict[tuple[int, float], pd.DataFrame],
    scales: list[tuple[int, float]],
) -> pd.DataFrame:
    """Merge all requested scale graph features into one wide daily panel."""
    panel = market.copy()
    for window, q in scales:
        tag = scale_tag(window, q)
        key = scale_key(window, q)
        g = scale_dfs[key][["date"] + GRAPH_FEATURES].copy()
        rename = {c: f"{tag}__{c}" for c in GRAPH_FEATURES}
        g = g.rename(columns=rename)
        panel = panel.merge(g, on="date", how="inner")
    panel = panel.sort_values("date").reset_index(drop=True)
    if "year" not in panel.columns:
        panel.loc[:, "year"] = panel["date"].dt.year.astype(int)
    return panel


def add_cross_scale_features(
    panel: pd.DataFrame,
    scales: list[tuple[int, float]],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Add cross-scale range and mean features to a wide scale panel."""
    panel = panel.copy()
    graph_cols = [
        f"{scale_tag(window, q)}__{metric}"
        for window, q in scales
        for metric in GRAPH_FEATURES
    ]
    cross_cols = []
    for metric in CROSS_SCALE_METRICS:
        cols = [f"{scale_tag(window, q)}__{metric}" for window, q in scales]
        if len(cols) < 2:
            continue
        range_col = f"cross_scale__{metric}__range"
        mean_col = f"cross_scale__{metric}__mean"
        panel.loc[:, range_col] = panel[cols].max(axis=1) - panel[cols].min(axis=1)
        panel.loc[:, mean_col] = panel[cols].mean(axis=1)
        cross_cols.extend([range_col, mean_col])
    return panel, graph_cols, cross_cols


def build_multiscale_panel(
    market: pd.DataFrame,
    scale_dfs: dict[tuple[int, float], pd.DataFrame],
    scales: list[tuple[int, float]],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    panel = build_wide_scale_panel(market, scale_dfs, scales)
    return add_cross_scale_features(panel, scales)


def build_common_panels(
    market: pd.DataFrame,
    scale_dfs: dict[tuple[int, float], pd.DataFrame],
    needed_scales: list[tuple[int, float]],
    multi_scales: list[tuple[int, float]],
    labels: list[str],
) -> tuple[dict[str, pd.DataFrame], list[str], list[str]]:
    """Build one complete-case daily sample per label across all scales.

    The sample requires the label, all graph features from all needed scales,
    all cross-scale features used by the multi-scale model, and all controls.
    Every model and scale then uses exactly these dates.
    """
    wide = build_wide_scale_panel(market, scale_dfs, needed_scales)
    wide, multi_graph_cols, cross_cols = add_cross_scale_features(
        wide, multi_scales
    )
    all_scale_cols = [
        f"{scale_tag(window, q)}__{metric}"
        for window, q in needed_scales
        for metric in GRAPH_FEATURES
    ]
    required = all_scale_cols + cross_cols + CONTROL_FEATURES
    common: dict[str, pd.DataFrame] = {}
    for label in labels:
        data = wide.dropna(subset=[label] + required).copy()
        common[label] = data.sort_values("date").reset_index(drop=True)
    return common, multi_graph_cols, cross_cols


def make_scale_view(
    common_panel: pd.DataFrame,
    window: int,
    q: float,
) -> pd.DataFrame:
    """Return a single-scale view of the common complete-case panel."""
    tag = scale_tag(window, q)
    base_cols = [c for c in common_panel.columns if "__" not in c]
    view = common_panel[base_cols].copy()
    for metric in GRAPH_FEATURES:
        view.loc[:, metric] = common_panel[f"{tag}__{metric}"].to_numpy()
    return view


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P2-b multi-scale IQD early-warning study"
    )
    parser.add_argument(
        "--stages",
        default="all",
        help="Comma list: q_sweep,w_sweep,multi_scale, or all.",
    )
    parser.add_argument("--q-values", default="0.005,0.01,0.02,0.05")
    parser.add_argument("--windows", default="35,70,120,180")
    parser.add_argument("--q-sweep-window", type=int, default=DEFAULT_Q_SWEEP_WINDOW)
    parser.add_argument("--w-sweep-q", type=float, default=DEFAULT_W_SWEEP_Q)
    parser.add_argument(
        "--full-grid",
        action="store_true",
        help="Use all window x q combinations for the multi-scale model.",
    )
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--min-train-years", type=int, default=10)
    parser.add_argument("--threshold-quantile", type=float, default=0.90)
    parser.add_argument("--logreg-c", type=float, default=1.0)
    parser.add_argument(
        "--output-dir",
        default="Data/policy_use_cases/P2-b_multiscale_early_warning",
    )
    parser.add_argument(
        "--rebuild-scale-metrics",
        action="store_true",
        help="Rebuild all daily scale metric files instead of reusing cache.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not (0.0 < args.threshold_quantile < 1.0):
        raise SystemExit("--threshold-quantile must be between 0 and 1.")
    if args.min_train_years < 1:
        raise SystemExit("--min-train-years must be at least 1.")

    stages = parse_stages(args.stages)
    labels = parse_labels(args.labels)
    q_values = parse_float_list(args.q_values)
    windows = parse_int_list(args.windows)
    q_scales, w_scales, multi_scales = build_scale_lists(
        stages,
        windows,
        q_values,
        args.q_sweep_window,
        args.w_sweep_q,
        args.full_grid,
    )

    needed_scales = []
    for stage_scales in (q_scales, w_scales, multi_scales):
        for pair in stage_scales:
            if scale_key(*pair) not in [scale_key(*p) for p in needed_scales]:
                needed_scales.append(pair)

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
                out_dir / f"validation_checks_{label}.txt",
            ]
        )
    if not args.overwrite and any(p.exists() for p in output_files):
        raise SystemExit(
            f"Outputs already exist in {out_dir}; use --overwrite to replace them."
        )

    # Group needed scales by window so each IQD cube is loaded once per window.
    by_window: dict[int, list[float]] = {}
    for w, q in needed_scales:
        by_window.setdefault(int(w), []).append(float(q))

    scale_dfs: dict[tuple[int, float], pd.DataFrame] = {}
    for w in sorted(by_window):
        qs = sorted(set(round(q, 12) for q in by_window[w]))
        result = load_or_build_scale_metrics(
            out_dir, w, qs, args.rebuild_scale_metrics
        )
        for q, df in result.items():
            df.loc[:, "date"] = pd.to_datetime(df["date"])
            df = df.drop_duplicates("date").reset_index(drop=True)
            if "year" not in df.columns:
                df.loc[:, "year"] = df["date"].dt.year.astype(int)
            scale_dfs[scale_key(w, q)] = df

    print("Loading market data...")
    market = P2A.load_market()
    market.loc[:, "date"] = pd.to_datetime(market["date"])
    if "year" not in market.columns:
        market.loc[:, "year"] = market["date"].dt.year.astype(int)
    print(
        f"Market rows={len(market)}, dates {market['date'].min().date()} "
        f"to {market['date'].max().date()}"
    )

    common_panels, multi_graph_cols, cross_cols = build_common_panels(
        market, scale_dfs, needed_scales, multi_scales, labels
    )
    for label, panel in common_panels.items():
        if panel.empty:
            raise SystemExit(f"Common complete-case sample is empty for {label}.")
        print(
            f"Common complete-case sample ({label}): rows={len(panel)}, "
            f"dates {panel['date'].min().date()} to {panel['date'].max().date()}, "
            f"events={int(panel[label].sum())}"
        )

    all_preds = []
    all_folds = []
    all_summaries = []

    # Stage 1: q sweep at fixed window.
    if "q_sweep" in stages:
        for window, q in q_scales:
            feature_models = {
                "graph_only": GRAPH_FEATURES,
                "graph_plus_controls": GRAPH_FEATURES + CONTROL_FEATURES,
            }
            for label in labels:
                panel = make_scale_view(common_panels[label], window, q)
                preds, folds, _, purge_ok = run_feature_models(
                    panel,
                    label,
                    LABELS[label],
                    feature_models,
                    args.min_train_years,
                    args.threshold_quantile,
                    args.logreg_c,
                )
                if not purge_ok:
                    raise AssertionError("Purge check failed.")
                preds, folds = add_common_columns(
                    preds, folds, "q_sweep", window, q
                )
                all_preds.append(preds)
                all_folds.append(folds)
            print(f"Finished q_sweep scale w={window}, q={format_q(q)}")

    # Stage 2: w sweep at fixed q.
    if "w_sweep" in stages:
        for window, q in w_scales:
            feature_models = {
                "graph_only": GRAPH_FEATURES,
                "graph_plus_controls": GRAPH_FEATURES + CONTROL_FEATURES,
            }
            for label in labels:
                panel = make_scale_view(common_panels[label], window, q)
                preds, folds, _, purge_ok = run_feature_models(
                    panel,
                    label,
                    LABELS[label],
                    feature_models,
                    args.min_train_years,
                    args.threshold_quantile,
                    args.logreg_c,
                )
                if not purge_ok:
                    raise AssertionError("Purge check failed.")
                preds, folds = add_common_columns(
                    preds, folds, "w_sweep", window, q
                )
                all_preds.append(preds)
                all_folds.append(folds)
            print(f"Finished w_sweep scale w={window}, q={format_q(q)}")

    # Stage 3: multi-scale model.
    if "multi_scale" in stages:
        multi_features = multi_graph_cols + cross_cols
        feature_models = {
            "multiscale_graph_only": multi_features,
            "multiscale_graph_plus_controls": multi_features + CONTROL_FEATURES,
            "vix_only": ["vix"],
            "controls_only": CONTROL_FEATURES,
        }
        for label in labels:
            panel_multi = common_panels[label]
            preds, folds, _, purge_ok = run_feature_models(
                panel_multi,
                label,
                LABELS[label],
                feature_models,
                args.min_train_years,
                args.threshold_quantile,
                args.logreg_c,
            )
            if not purge_ok:
                raise AssertionError("Purge check failed.")
            preds, folds = add_common_columns(
                preds, folds, "multi_scale", -1, -1.0
            )
            all_preds.append(preds)
            all_folds.append(folds)
        print(
            f"Finished multi_scale: {len(multi_scales)} scales, "
            f"{len(multi_features)} graph features"
        )

    if not all_preds:
        raise SystemExit("No stages were evaluated.")

    predictions = pd.concat(all_preds, ignore_index=True)
    by_fold = pd.concat(all_folds, ignore_index=True)

    # Write per-label files and summaries.
    label_sections = []
    for label in labels:
        pred_l = predictions[predictions["label"] == label].copy()
        fold_l = by_fold[by_fold["label"] == label].copy()
        sum_l = summarize_predictions(pred_l, fold_l)
        sum_l.insert(0, "label", label)

        pred_l.to_csv(out_dir / f"predictions_{label}.csv.gz", index=False)
        fold_l.to_csv(out_dir / f"metrics_by_fold_{label}.csv", index=False)
        sum_l.to_csv(out_dir / f"metrics_summary_{label}.csv", index=False)

        # Item 11: raw-VIX AUC on exactly the same test dates as vix_only.
        raw_vix_info = None
        vp = pred_l[
            pred_l["stage"].eq("multi_scale") & pred_l["model"].eq("vix_only")
        ].copy()
        if not vp.empty and "vix" in market.columns:
            vix_s = market[["date", "vix"]].drop_duplicates("date").copy()
            vix_s["date"] = pd.to_datetime(vix_s["date"])
            vp["date"] = pd.to_datetime(vp["date"])
            mrg = vp.merge(vix_s, on="date", how="left")
            mrg["vix"] = pd.to_numeric(mrg["vix"], errors="coerce")
            mrg = mrg[np.isfinite(mrg["vix"].to_numpy(dtype=float))]
            if len(mrg) > 0 and mrg["y_true"].nunique() > 1:
                auc_raw = P2A.safe_auc(
                    mrg["y_true"].to_numpy(dtype=int),
                    mrg["vix"].to_numpy(dtype=float),
                )
                auc_log = P2A.safe_auc(
                    mrg["y_true"].to_numpy(dtype=int),
                    mrg["probability"].to_numpy(dtype=float),
                )
                raw_vix_info = {
                    "label": label,
                    "n_dates": int(len(mrg)),
                    "n_events": int(mrg["y_true"].sum()),
                    "vix_only_auc_same_dates": auc_log,
                    "raw_vix_auc": auc_raw,
                    "difference": float(auc_raw - auc_log),
                }
                pd.DataFrame([raw_vix_info]).to_csv(
                    out_dir / f"raw_vix_auc_{label}.csv", index=False
                )

        checks = []
        checks.append(
            (
                "raw_vix_auc_compared",
                raw_vix_info is not None
                and np.isfinite(raw_vix_info["raw_vix_auc"])
                and np.isfinite(raw_vix_info["vix_only_auc_same_dates"]),
                (
                    f"raw={raw_vix_info['raw_vix_auc']:.4f}, "
                    f"vix_only={raw_vix_info['vix_only_auc_same_dates']:.4f}, "
                    f"n={raw_vix_info['n_dates']}"
                    if raw_vix_info is not None else "raw-VIX comparison not produced"
                ),
            )
        )
        checks.append(("panel_nonempty", len(pred_l) > 0, f"rows={len(pred_l)}"))
        checks.append(
            (
                "probabilities_finite_0_1",
                bool(
                    np.isfinite(pred_l["probability"]).all()
                    and (pred_l["probability"] >= 0).all()
                    and (pred_l["probability"] <= 1).all()
                ),
                f"rows={len(pred_l)}",
            )
        )
        checks.append(
            (
                "no_duplicate_keys",
                not pred_l.duplicated(
                    subset=["stage", "window", "q", "model", "date"]
                ).any(),
                "unique stage/window/q/model/date keys",
            )
        )
        checks.append(
            (
                "both_classes_present",
                pred_l["y_true"].nunique() == 2,
                f"classes={sorted(pred_l['y_true'].unique().tolist())}",
            )
        )
        # Each model should have the same number of test rows within its stage/scale.
        coverage_ok = True
        for _, sub in pred_l.groupby(["stage", "window", "q"]):
            counts = sub.groupby("model").size()
            if counts.nunique() > 1:
                coverage_ok = False
        checks.append(
            (
                "row_coverage_per_model",
                coverage_ok,
                f"groups={pred_l.groupby(['stage', 'window', 'q']).ngroups}",
            )
        )
        if pred_l.empty:
            common_sample_ok = False
            common_detail = "no prediction rows"
        else:
            group_dates = pred_l.groupby(
                ["stage", "window", "q", "model"], dropna=False
            )["date"].apply(lambda s: tuple(sorted(s.unique())))
            group_sizes = pred_l.groupby(
                ["stage", "window", "q", "model"], dropna=False
            ).size()
            common_sample_ok = bool(group_dates.nunique() == 1)
            common_detail = (
                f"rows_per_group={int(group_sizes.iloc[0])}, "
                f"dates={len(group_dates.iloc[0])}"
            )
        checks.append(
            (
                "common_sample_across_stages_models",
                common_sample_ok,
                common_detail,
            )
        )
        if "multi_scale" in stages:
            checks.append(
                (
                    "baseline_models_present",
                    bool(
                        ("vix_only" in pred_l["model"].values)
                        or ("controls_only" in pred_l["model"].values)
                    ),
                    "VIX/control model present in multi-scale stage",
                )
            )
        all_ok = all(ok for _, ok, _ in checks)
        with open(out_dir / f"validation_checks_{label}.txt", "w") as f:
            f.write(f"P2-b validation checks ({label})\n")
            f.write("=" * 70 + "\n")
            for name, ok, detail in checks:
                f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
            f.write("-" * 70 + "\n")
            f.write(
                f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed.\n"
            )
        label_sections.append(
            (label, sum_l, checks)
        )

    for label, sum_l, checks in label_sections:
        print(
            f"{label}: {sum(ok for _, ok, _ in checks)}/{len(checks)} checks; "
            f"summary rows={len(sum_l)}"
        )


if __name__ == "__main__":
    main()
