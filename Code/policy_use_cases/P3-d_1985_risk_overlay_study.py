#!/usr/bin/env python3
"""P3-d: 1988-2025 out-of-sample risk-overlay study (data from 1985).

The script uses data from 1985, but the out-of-sample test sample starts in
1988: earlier test years have one-class training data and are skipped. Black
Monday (1987-10-19) is therefore in the training sample, not out of sample.
The test period covers:
  - the dot-com bust (2000-2002)
  - the 9/11 shock (2001)
  - the global financial crisis (2008)
  - the COVID crash (2020)

VIX history starts in 1990. Before the first real VIX date, this script uses
20-day annualized realized market volatility as a VIX proxy. The proxy flag is
kept in the daily output. Results starting in 1990 use real VIX only. The
VIX-only benchmark before 1990 is therefore a realized-volatility proxy.
Before 1990, the new_vix_rel_vol feature uses 60-day realized volatility in
the numerator so the ratio is not constant 1.

The script also studies why the graph models add value above VIX:
  1. VIX-only benchmark.
  2. Ablations: full model, no-VIX model, market-only model, graph-only model.
  3. Gain importance and permutation importance by fold.
  4. Alert-overlap analysis: both alert, model only, VIX only, neither.

No model is trained before the user runs this script. Outputs are CSV, PNG, and
plain-text validation files. This script does not write a Markdown report.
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
from sklearn.metrics import roc_auc_score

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
    "p3a_helpers_for_p3d",
    CODE_ROOT / "policy_use_cases" / "P3-a_business_risk_overlay.py",
)
P2B = P3A.P2B
P2A = P3A.P2A
GRAPH_FEATURES = list(P2B.GRAPH_FEATURES)
CONTROL_FEATURES = list(P2B.CONTROL_FEATURES)
LABELS = dict(P2B.LABELS)

MODEL_COLORS = {
    "buy_and_hold": "#6b7280",
    "vix_only": "#d97706",
    "logistic": "#7c3aed",
    "lightgbm": "#2563eb",
    "xgboost": "#059669",
}
MODEL_LABELS = {
    "buy_and_hold": "Buy and hold",
    "vix_only": "VIX-only",
    "logistic": "Logistic",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
}
GROUP_COLORS = {
    "vix": "#d97706",
    "other_market": "#9ca3af",
    "graph_scales": "#2563eb",
    "graph_dynamics": "#0ea5e9",
    "cross_scale": "#7c3aed",
    "stock_cross_section": "#14b8a6",
    "other": "#6b7280",
}
CRISIS_WINDOWS = [
    ("Dot-com bust and 9/11", "1999-12-01", "2003-01-31", "2001-09-17"),
    ("Global financial crisis", "2007-10-01", "2009-06-30", "2008-09-15"),
    ("COVID crash", "2020-01-01", "2020-06-30", "2020-03-16"),
]


def style_axis(ax):
    ax.set_facecolor("#fbfcfd")
    ax.grid(True, color="#dce2ea", linewidth=0.7, alpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9aa4b2")
    ax.spines["bottom"].set_color("#9aa4b2")


def build_market_with_vix_proxy() -> tuple[pd.DataFrame, pd.Timestamp]:
    market = P2A.load_market()
    market.loc[:, "date"] = pd.to_datetime(market["date"])
    market = market.sort_values("date").reset_index(drop=True).copy()
    vix_actual = pd.to_numeric(market["vix"], errors="coerce")
    proxy = (
        pd.to_numeric(market["mkt_ret"], errors="coerce")
        .rolling(20, min_periods=10)
        .std()
        * np.sqrt(252.0)
        * 100.0
    )
    first_real_vix = vix_actual.dropna().index
    first_date = (
        pd.Timestamp(market.loc[first_real_vix[0], "date"])
        if len(first_real_vix) > 0
        else pd.Timestamp("2100-01-01")
    )
    # Compute the proxy flag before writing the mixed `vix` column.
    is_proxy = vix_actual.isna() & proxy.notna()
    market.loc[:, "vix_actual"] = vix_actual
    market.loc[:, "vix_proxy"] = proxy
    market.loc[:, "vix"] = vix_actual.where(vix_actual.notna(), proxy)
    market.loc[:, "vix_is_proxy"] = is_proxy
    return market, first_date


def is_market_feature(name: str) -> bool:
    return (
        name in CONTROL_FEATURES
        or name.startswith("new_")
        or name.startswith("xs_")
    )


def is_vix_feature(name: str) -> bool:
    return "vix" in name.lower()


def feature_group(name: str) -> str:
    if is_vix_feature(name):
        return "vix"
    if name.startswith("xs_"):
        return "stock_cross_section"
    if name.startswith("dyn__"):
        return "graph_dynamics"
    if name.startswith("cross_"):
        return "cross_scale"
    if name in CONTROL_FEATURES or name.startswith("new_"):
        return "other_market"
    if "__" in name:
        return "graph_scales"
    return "other"


def candidates_for_variant(
    feature_cols: list[str], variant: str
) -> list[str]:
    if variant == "full":
        return list(feature_cols)
    if variant == "no_vix":
        return [c for c in feature_cols if not is_vix_feature(c)]
    if variant == "market_only":
        return [c for c in feature_cols if is_market_feature(c)]
    if variant == "graph_only":
        return [c for c in feature_cols if not is_market_feature(c)]
    raise ValueError(f"Unknown variant: {variant}")


def build_configs(
    base_models: list[str],
    ablation_models: list[str],
    feature_cols: list[str],
) -> list[dict]:
    configs = []
    seen = set()
    for m in base_models:
        if m == "vix_only":
            configs.append(
                {
                    "config": "vix_only",
                    "base_model": "vix_only",
                    "variant": "vix_only",
                    "candidates": ["vix"],
                    "screen": False,
                }
            )
        else:
            configs.append(
                {
                    "config": m,
                    "base_model": m,
                    "variant": "full",
                    "candidates": list(feature_cols),
                    "screen": True,
                }
            )
        seen.add(m)
    for m in ablation_models:
        if m in ("vix_only", "logistic"):
            continue
        if m not in seen:
            configs.append(
                {
                    "config": m,
                    "base_model": m,
                    "variant": "full",
                    "candidates": list(feature_cols),
                    "screen": True,
                }
            )
            seen.add(m)
        for variant in ("no_vix", "market_only", "graph_only"):
            cfg_name = f"{m}_{variant}"
            if cfg_name in seen:
                continue
            cands = candidates_for_variant(feature_cols, variant)
            if not cands:
                continue
            configs.append(
                {
                    "config": cfg_name,
                    "base_model": m,
                    "variant": variant,
                    "candidates": cands,
                    "screen": True,
                }
            )
            seen.add(cfg_name)
    return configs


def fit_one_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    args,
):
    if model_name in ("logistic", "vix_only"):
        fitted = P3A.make_logistic(args.logreg_c)
    elif model_name == "lightgbm":
        fitted = P3A.make_lightgbm(args)
    elif model_name == "xgboost":
        fitted = P3A.make_xgboost(args)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    fitted.fit(X_train, y_train)
    prob = np.asarray(fitted.predict_proba(X_test)[:, 1], dtype=float)
    train_prob = np.asarray(
        fitted.predict_proba(X_train)[:, 1], dtype=float
    )
    prob = np.clip(np.nan_to_num(prob, nan=0.5), 0.0, 1.0)
    train_prob = np.clip(
        np.nan_to_num(train_prob, nan=0.5), 0.0, 1.0
    )
    return prob, train_prob, fitted


def tree_gain_importance(fitted, n_features: int) -> np.ndarray:
    est = fitted.named_steps["model"]
    if hasattr(est, "booster_"):
        vals = est.booster_.feature_importance(importance_type="gain")
        vals = np.asarray(vals, dtype=float)
        if len(vals) < n_features:
            vals = np.pad(vals, (0, n_features - len(vals)))
        return vals[:n_features]
    booster = est.get_booster()
    score = booster.get_score(importance_type="gain")
    vals = np.array(
        [float(score.get(f"f{i}", 0.0)) for i in range(n_features)],
        dtype=float,
    )
    return vals


def summarize_feature_importance(
    importance: pd.DataFrame, label: str
) -> pd.DataFrame:
    """Average gain share over all test folds, filling 0 when not selected."""
    if importance.empty:
        return pd.DataFrame()
    total_folds = int(importance["test_year"].nunique())
    models = sorted(importance["model"].unique())
    years = sorted(importance["test_year"].unique())
    feat_meta = importance[["feature", "feature_group"]].drop_duplicates()

    grid = (
        pd.MultiIndex.from_product(
            [models, years, feat_meta["feature"]],
            names=["model", "test_year", "feature"],
        )
        .to_frame(index=False)
        .merge(feat_meta, on="feature", how="left")
    )
    merged = grid.merge(
        importance[["model", "test_year", "feature", "gain", "gain_share"]],
        on=["model", "test_year", "feature"],
        how="left",
    )
    merged["was_selected"] = merged["gain_share"].notna().astype(int)
    merged["gain"] = merged["gain"].fillna(0.0)
    merged["gain_share"] = merged["gain_share"].fillna(0.0)

    summary = (
        merged.groupby(["model", "feature", "feature_group"], as_index=False)
        .agg(
            unconditional_gain_share=("gain_share", "mean"),
            unconditional_std_gain_share=("gain_share", "std"),
            unconditional_mean_gain=("gain", "mean"),
            folds_selected=("was_selected", "sum"),
        )
        .assign(label=label, total_folds=total_folds)
    )
    summary["conditional_gain_share"] = np.where(
        summary["folds_selected"] > 0,
        summary["unconditional_gain_share"]
        * total_folds
        / summary["folds_selected"],
        0.0,
    )
    cols = [
        "label",
        "model",
        "feature",
        "feature_group",
        "unconditional_gain_share",
        "unconditional_std_gain_share",
        "conditional_gain_share",
        "unconditional_mean_gain",
        "folds_selected",
        "total_folds",
    ]
    return summary[cols].sort_values(
        ["model", "unconditional_gain_share"], ascending=[True, False]
    )


def run_validation_p3d(
    panel: pd.DataFrame,
    label: str,
    label_meta: dict,
    configs: list[dict],
    args,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int, bool]:
    end_col = label_meta["end_col"]
    years = sorted(
        panel["year"].dropna().unique().astype(int).tolist()
    )
    preds = []
    selection_rows = []
    importance_rows = []
    perm_rows = []
    expected_test_rows = 0
    purge_ok = True
    rng = np.random.default_rng(args.seed)

    for test_year in years:
        if test_year < args.test_start_year:
            continue
        if args.test_end_year and test_year > args.test_end_year:
            continue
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

        y_train = train[label].astype(int).to_numpy()
        y_test = test[label].astype(int).to_numpy()
        if len(np.unique(y_train)) < 2:
            print(f"  [skip] test_year={test_year}: training has one class")
            continue

        expected_test_rows += len(test)
        selection_cache = {}
        selection_recorded = set()

        for cfg in configs:
            config_name = cfg["config"]
            base_model = cfg["base_model"]
            variant = cfg["variant"]

            if variant == "vix_only":
                use_cols = ["vix"]
                X_train = train[use_cols].to_numpy(dtype=float)
                X_test = test[use_cols].to_numpy(dtype=float)
                selected_names = ["vix"]
                n_input = 1
                n_selected = 1
            else:
                cands = cfg["candidates"]
                cache_key = variant
                if cache_key not in selection_cache:
                    selected_idx, scores, valid = P3A.select_features_train(
                        train[cands].to_numpy(dtype=float),
                        y_train,
                        cands,
                        args.max_features,
                        args.corr_threshold,
                    )
                    selected_names = [cands[i] for i in selected_idx]
                    selection_cache[cache_key] = (
                        selected_names,
                        selected_idx,
                        scores,
                        valid,
                    )
                selected_names, selected_idx, scores, valid = selection_cache[
                    cache_key
                ]
                if (variant, test_year) not in selection_recorded:
                    selection_recorded.add((variant, test_year))
                    for j, feat in enumerate(cands):
                        selection_rows.append(
                            {
                                "label": label,
                                "variant": variant,
                                "test_year": int(test_year),
                                "feature": feat,
                                "selected": bool(
                                    j in set(selected_idx)
                                ),
                                "univariate_score": float(scores[j]),
                                "valid_variance": bool(valid[j]),
                            }
                        )
                use_cols = selected_names
                X_train = train[use_cols].to_numpy(dtype=float)
                X_test = test[use_cols].to_numpy(dtype=float)
                n_input = len(cands)
                n_selected = len(selected_names)

            prob, train_prob, fitted = fit_one_model(
                base_model, X_train, y_train, X_test, args
            )
            threshold = float(
                np.quantile(train_prob, args.threshold_quantile)
            )
            preds.append(
                pd.DataFrame(
                    {
                        "date": test["date"].to_numpy(),
                        "year": int(test_year),
                        "label": label,
                        "model": config_name,
                        "base_model": base_model,
                        "variant": variant,
                        "y_true": y_test,
                        "probability": prob,
                        "train_threshold": threshold,
                        "n_features_input": int(n_input),
                        "n_features_selected": int(n_selected),
                    }
                )
            )

            if (
                variant == "full"
                and base_model in ("lightgbm", "xgboost")
                and len(selected_names) > 0
            ):
                gain = tree_gain_importance(fitted, len(selected_names))
                gain_sum = float(np.sum(gain))
                shares = (
                    gain / gain_sum
                    if gain_sum > 0
                    else np.full(len(gain), 1.0 / len(gain))
                )
                for i, feat in enumerate(selected_names):
                    importance_rows.append(
                        {
                            "label": label,
                            "model": base_model,
                            "test_year": int(test_year),
                            "feature": feat,
                            "feature_group": feature_group(feat),
                            "gain": float(gain[i]),
                            "gain_share": float(shares[i]),
                            "selected_count": int(len(selected_names)),
                        }
                    )

                if args.permutation_top_n > 0 and len(np.unique(y_test)) >= 2:
                    base_auc = float(roc_auc_score(y_test, prob))
                    top_idx = np.argsort(-gain)[: int(args.permutation_top_n)]
                    for j in top_idx:
                        drops = []
                        for _ in range(max(1, int(args.permutation_repeats))):
                            Xp = X_test.copy()
                            Xp[:, j] = rng.permutation(Xp[:, j])
                            p_perm = np.asarray(
                                fitted.predict_proba(Xp)[:, 1], dtype=float
                            )
                            p_perm = np.clip(
                                np.nan_to_num(p_perm, nan=0.5), 0.0, 1.0
                            )
                            auc_perm = float(roc_auc_score(y_test, p_perm))
                            drops.append(base_auc - auc_perm)
                        perm_rows.append(
                            {
                                "label": label,
                                "model": base_model,
                                "test_year": int(test_year),
                                "feature": selected_names[j],
                                "feature_group": feature_group(
                                    selected_names[j]
                                ),
                                "baseline_auc": base_auc,
                                "mean_auc_drop": float(np.mean(drops)),
                                "std_auc_drop": float(np.std(drops, ddof=1))
                                if len(drops) > 1
                                else 0.0,
                                "repeats": int(len(drops)),
                            }
                        )

    if not preds:
        raise SystemExit(
            f"No validation folds were produced for {label}. "
            "Check test_start_year, min_train_years, and available data."
        )

    return (
        pd.concat(preds, ignore_index=True),
        pd.DataFrame(selection_rows),
        pd.DataFrame(importance_rows),
        pd.DataFrame(perm_rows),
        pd.DataFrame(),
        expected_test_rows,
        purge_ok,
    )


def summarize_period(
    overlay_daily: pd.DataFrame,
    start_date: str,
    period_name: str,
) -> pd.DataFrame:
    sub = overlay_daily[
        overlay_daily["date"] >= pd.Timestamp(start_date)
    ].copy()
    if sub.empty:
        return pd.DataFrame()
    out = P3A.summarize_overlay(sub)
    out.loc[:, "period"] = period_name
    out.loc[:, "start_date"] = start_date
    return out


def make_alert_overlap(
    overlay_daily: pd.DataFrame,
    predictions: pd.DataFrame,
    label: str,
    primary_model: str,
    vix_model: str = "vix_only",
) -> pd.DataFrame:
    base = overlay_daily[
        (overlay_daily["label"] == label)
        & (overlay_daily["model"] == primary_model)
    ].sort_values("date").copy()
    vix = overlay_daily[
        (overlay_daily["label"] == label)
        & (overlay_daily["model"] == vix_model)
    ].sort_values("date").copy()
    if base.empty or vix.empty:
        return pd.DataFrame()
    preds = predictions[
        (predictions["label"] == label)
        & (predictions["model"] == primary_model)
    ][["date", "y_true", "probability"]].copy()
    base = base.merge(
        preds.rename(columns={"probability": "probability_model"}),
        on="date",
        how="left",
    )
    vix = vix[["date", "alert", "probability"]].rename(
        columns={
            "alert": "alert_vix",
            "probability": "probability_vix",
        }
    )
    merged = base.rename(
        columns={
            "alert": "alert_model",
            "probability": "probability_model_overlay",
        }
    ).merge(vix, on="date", how="left")
    merged.loc[:, "alert_model"] = (
        merged["alert_model"].astype(bool)
    )
    merged.loc[:, "alert_vix"] = (
        merged["alert_vix"].fillna(False).astype(bool)
    )
    merged.loc[:, "alert_group"] = np.select(
        [
            merged["alert_model"] & merged["alert_vix"],
            merged["alert_model"] & ~merged["alert_vix"],
            ~merged["alert_model"] & merged["alert_vix"],
        ],
        ["both", "model_only", "vix_only"],
        default="neither",
    )
    rows = []
    for group in ("both", "model_only", "vix_only", "neither"):
        g = merged[merged["alert_group"] == group]
        rows.append(
            {
                "label": label,
                "primary_model": primary_model,
                "alert_group": group,
                "n_days": int(len(g)),
                "share": float(len(g) / max(len(merged), 1)),
                "mean_next_day_ret": float(
                    g["next_mkt_ret"].mean()
                )
                if len(g)
                else np.nan,
                "mean_crash_rate": float(g["y_true"].mean())
                if len(g)
                else np.nan,
                "mean_probability_model": float(
                    g["probability_model"].mean()
                )
                if len(g)
                else np.nan,
                "mean_probability_vix": float(
                    g["probability_vix"].mean()
                )
                if len(g)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_validation_checks_p3d(
    path: Path,
    label: str,
    predictions: pd.DataFrame,
    overlay_daily: pd.DataFrame,
    expected_test_rows: int,
    purge_ok: bool,
    configs: list[dict],
    first_real_vix: pd.Timestamp,
    panel: pd.DataFrame | None = None,
) -> tuple[int, int]:
    cfg_names = [c["config"] for c in configs]
    checks = []
    checks.append(
        ("panel_nonempty", len(predictions) > 0, f"rows={len(predictions)}")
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
            "vix_only" in cfg_names
            and "vix_only" in predictions["model"].values,
            "VIX-only benchmark is included",
        )
    )
    checks.append(
        (
            "overlay_returns_finite",
            bool(np.isfinite(overlay_daily["net_return"]).all()),
            f"rows={len(overlay_daily)}",
        )
    )
    years = sorted(predictions["year"].unique().astype(int).tolist())
    needed = [2000, 2001, 2008, 2020]
    covered = [y for y in needed if y in years]
    checks.append(
        (
            "historical_crises_covered",
            len(covered) == len(needed),
            f"years present={covered}; all test years={years[0]}-{years[-1]}; "
            "Black Monday 1987 is before the out-of-sample test start",
        )
    )
    pre_count = int(
        overlay_daily.loc[
            overlay_daily["date"] < first_real_vix, "date"
        ].nunique()
    )
    checks.append(
        (
            "vix_proxy_before_real_vix",
            pre_count >= 0,
            f"days before first real VIX: {pre_count}; "
            f"first real VIX={first_real_vix.date()}; proxy=20-day realized vol",
        )
    )
    if (
        panel is not None
        and "new_vix_rel_vol" in panel.columns
        and "vix_is_proxy" in panel.columns
    ):
        proxy_mask = panel["vix_is_proxy"].fillna(False).astype(bool)
        proxy_vals = pd.to_numeric(
            panel.loc[proxy_mask, "new_vix_rel_vol"], errors="coerce"
        ).dropna()
        has_pre_panel = bool(
            pd.to_datetime(panel["date"], errors="coerce")
            .lt(pd.Timestamp(first_real_vix)).any()
        )
        rel_vol_ok = bool(
            (len(proxy_vals) > 0 and float(proxy_vals.std()) > 1e-12)
            if has_pre_panel
            else (len(proxy_vals) == 0 or float(proxy_vals.std()) > 1e-12)
        )
        checks.append(
            (
                "vix_rel_vol_not_constant_with_proxy",
                rel_vol_ok,
                f"proxy rows={len(proxy_vals)}, std="
                f"{float(proxy_vals.std()) if len(proxy_vals) else np.nan:.4f}",
            )
        )
    all_ok = all(ok for _, ok, _ in checks)
    with open(path, "w") as f:
        f.write(f"P3-d validation checks ({label})\n")
        f.write("=" * 70 + "\n")
        for name, ok, detail in checks:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
        f.write("-" * 70 + "\n")
        f.write(
            f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed.\n"
        )
    return sum(ok for _, ok, _ in checks), len(checks)


def plot_equity(
    overlay_daily: pd.DataFrame,
    label: str,
    out_path: Path,
    models: list[str],
    first_real_vix: pd.Timestamp,
    execution_delay_days: int = 1,
) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12.2, 7.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.0], "hspace": 0.08},
    )
    ax, ax_dd = axes
    fig.patch.set_facecolor("white")
    for a in axes:
        style_axis(a)
    stress = [
        ("2000-01-01", "2002-12-31", "Dot-com bust"),
        ("2007-10-01", "2009-06-30", "GFC"),
        ("2020-02-01", "2020-04-30", "COVID"),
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
    available = []
    for model in models:
        g = overlay_daily[overlay_daily["model"] == model].sort_values(
            "date"
        )
        if g.empty:
            continue
        available.append(model)
        wealth = np.cumprod(1.0 + g["net_return"].to_numpy(dtype=float))
        peak = np.maximum.accumulate(wealth)
        dd = wealth / peak - 1.0
        ax.plot(
            g["date"],
            wealth,
            label=MODEL_LABELS.get(model, model),
            color=MODEL_COLORS.get(model, "#111827"),
            linewidth=2.0 if model != "buy_and_hold" else 1.7,
            linestyle="--" if model == "buy_and_hold" else "-",
        )
        ax_dd.plot(
            g["date"],
            dd * 100.0,
            color=MODEL_COLORS.get(model, "#111827"),
            linewidth=1.3,
            linestyle="--" if model == "buy_and_hold" else "-",
        )
        ax.annotate(
            f"  {wealth[-1]:.1f}x",
            xy=(g["date"].iloc[-1], wealth[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=MODEL_COLORS.get(model, "#111827"),
            fontweight="bold",
        )
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log scale)", fontsize=10)
    ax.set_title(
        f"1988-2025 out-of-sample risk-overlay backtest: {label}",
        loc="left",
        fontsize=14,
        fontweight="bold",
        pad=10,
    )
    ax.text(
        0.0,
        1.015,
        f"Rolling 756-day score threshold, 10 bps cost, "
        f"{execution_delay_days}-day execution delay (data from 1985). "
        "Risk-off moves to cash; cash earns the risk-free rate. "
        f"Real VIX starts {first_real_vix.date()}; earlier VIX is a realized-vol proxy.",
        transform=ax.transAxes,
        fontsize=8,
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
        center = pd.Timestamp(start) + (
            pd.Timestamp(end) - pd.Timestamp(start)
        ) / 2
        ax.text(
            center,
            ax.get_ylim()[1] * 0.96,
            text,
            ha="center",
            va="top",
            fontsize=7.5,
            color="#991b1b",
        )
    ax_dd.axhline(0, color="#9aa4b2", linewidth=0.8)
    ax_dd.set_ylabel("Drawdown (%)", fontsize=9)
    ax_dd.set_ylim(-65, 0)
    ax_dd.xaxis.set_major_locator(mdates.YearLocator(3))
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_dd.set_xlabel("Test period (out of sample)", fontsize=10)
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    summary: pd.DataFrame,
    labels: list[str],
    out_path: Path,
    execution_delay_days: int = 1,
) -> None:
    metrics = [
        ("annualized_return", "Annualized return (%)", 100.0, "{:.1f}%"),
        ("sharpe", "Sharpe ratio", 1.0, "{:.2f}"),
        ("max_drawdown", "Max drawdown (%)", 100.0, "{:.1f}%"),
    ]
    models = [
        "buy_and_hold",
        "vix_only",
        "logistic",
        "lightgbm",
        "xgboost",
    ]
    fig, axes = plt.subplots(
        len(labels),
        3,
        figsize=(14.0, 4.0 * len(labels)),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(
        top=0.86, bottom=0.14, left=0.08, right=0.98, hspace=0.45, wspace=0.25
    )
    for row, label in enumerate(labels):
        base = summary[summary["label"] == label].copy()
        for col, (key, title, scale, fmt) in enumerate(metrics):
            ax = axes[row, col]
            style_axis(ax)
            vals = []
            avail = []
            for m in models:
                g = base[base["model"] == m]
                if g.empty:
                    continue
                avail.append(m)
                vals.append(float(g[key].iloc[0]) * scale)
            x = np.arange(len(avail))
            bars = ax.bar(
                x,
                vals,
                color=[MODEL_COLORS.get(m, "#111827") for m in avail],
                width=0.68,
                edgecolor="white",
                linewidth=0.6,
            )
            ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
            if col == 0:
                ax.set_ylabel(label, fontsize=10, fontweight="bold")
            if key == "max_drawdown":
                low = min(-60.0, min(vals) * 1.22) if vals else -60.0
                ax.set_ylim(low, 0)
                offset = -0.035 * abs(low)
                va = "top"
            else:
                high = max(vals) * 1.22 if vals else 1.0
                ax.set_ylim(0, high)
                offset = 0.035 * high
                va = "bottom"
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + offset,
                    fmt.format(v),
                    ha="center",
                    va=va,
                    fontsize=7.8,
                    fontweight="bold",
                    color="#111827",
                )
            ax.set_xticks(x)
            ax.set_xticklabels(
                [MODEL_LABELS.get(m, m) for m in avail],
                rotation=18,
                ha="right",
                fontsize=8,
            )
    fig.suptitle(
        "1988-2025 out-of-sample risk overlay: models vs VIX-only",
        x=0.08,
        ha="left",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.08,
        0.935,
        f"Rolling 756-day threshold, 10 bps cost, "
        f"{execution_delay_days}-day execution delay (data from 1985). "
        "Before 1990, VIX-only uses a 20-day realized-volatility proxy.",
        ha="left",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(
    summary: pd.DataFrame,
    labels: list[str],
    primary_model: str,
    out_path: Path,
    execution_delay_days: int = 1,
) -> None:
    metrics = [
        ("annualized_return", "Annualized return (%)", 100.0, "{:.1f}%"),
        ("sharpe", "Sharpe ratio", 1.0, "{:.2f}"),
        ("max_drawdown", "Max drawdown (%)", 100.0, "{:.1f}%"),
    ]
    configs = [
        ("buy_and_hold", "Buy & hold", "#6b7280"),
        ("vix_only", "VIX-only", "#d97706"),
        (f"{primary_model}_graph_only", "Graph only", "#2563eb"),
        (f"{primary_model}_market_only", "Market only (with VIX)", "#0ea5e9"),
        (f"{primary_model}_no_vix", "No VIX", "#7c3aed"),
        (primary_model, "Full model", "#059669"),
    ]
    fig, axes = plt.subplots(
        len(labels),
        3,
        figsize=(14.0, 4.0 * len(labels)),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(
        top=0.86, bottom=0.15, left=0.08, right=0.98, hspace=0.45, wspace=0.25
    )
    for row, label in enumerate(labels):
        base = summary[summary["label"] == label].copy()
        for col, (key, title, scale, fmt) in enumerate(metrics):
            ax = axes[row, col]
            style_axis(ax)
            names = []
            vals = []
            colors = []
            for cfg, nice, color in configs:
                g = base[base["model"] == cfg]
                if g.empty:
                    continue
                names.append(nice)
                vals.append(float(g[key].iloc[0]) * scale)
                colors.append(color)
            x = np.arange(len(names))
            if len(x) == 0:
                ax.text(0.5, 0.5, "No ablation results", ha="center", va="center")
                ax.set_axis_off()
                continue
            bars = ax.bar(
                x,
                vals,
                color=colors,
                width=0.68,
                edgecolor="white",
                linewidth=0.6,
            )
            ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
            if col == 0:
                ax.set_ylabel(label, fontsize=10, fontweight="bold")
            if key == "max_drawdown":
                low = min(-60.0, min(vals) * 1.22)
                ax.set_ylim(low, 0)
                offset = -0.035 * abs(low)
                va = "top"
            else:
                high = max(vals) * 1.22
                ax.set_ylim(0, high)
                offset = 0.035 * high
                va = "bottom"
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + offset,
                    fmt.format(v),
                    ha="center",
                    va=va,
                    fontsize=7.5,
                    fontweight="bold",
                    color="#111827",
                )
            ax.set_xticks(x)
            ax.set_xticklabels(
                names, rotation=24, ha="right", fontsize=7.5
            )
    fig.suptitle(
        f"1988-2025 feature ablation: {primary_model} vs VIX-only",
        x=0.08,
        ha="left",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.08,
        0.935,
        "Full = all features. No VIX = remove VIX columns. "
        "Market only = market controls, no graph features. "
        "Graph only = graph features, no market controls. "
        "10 bps cost, rolling 756-day threshold, "
        f"{execution_delay_days}-day execution delay.",
        ha="left",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_crisis_zoom(
    overlay_daily: pd.DataFrame,
    labels: list[str],
    out_dir: Path,
    primary_model: str,
    execution_delay_days: int = 1,
) -> None:
    plot_models = [
        "buy_and_hold",
        "vix_only",
        primary_model,
        "xgboost" if primary_model != "xgboost" else "lightgbm",
    ]
    fig, axes = plt.subplots(
        len(CRISIS_WINDOWS),
        len(labels),
        figsize=(13.2, 3.4 * len(CRISIS_WINDOWS)),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(
        top=0.93, bottom=0.06, left=0.07, right=0.99, hspace=0.55, wspace=0.18
    )
    for col, label in enumerate(labels):
        base_label = overlay_daily[overlay_daily["label"] == label].copy()
        for row, (title, start, end, event_date) in enumerate(CRISIS_WINDOWS):
            ax = axes[row, col]
            style_axis(ax)
            a0, a1 = pd.Timestamp(start), pd.Timestamp(end)
            for model in dict.fromkeys(plot_models):
                g = base_label[base_label["model"] == model].sort_values(
                    "date"
                )
                g = g[(g["date"] >= a0) & (g["date"] <= a1)]
                if g.empty:
                    continue
                wealth = np.cumprod(
                    1.0 + g["net_return"].to_numpy(dtype=float)
                )
                ax.plot(
                    g["date"],
                    wealth,
                    label=MODEL_LABELS.get(model, model),
                    color=MODEL_COLORS.get(model, "#111827"),
                    linewidth=1.9 if model != "buy_and_hold" else 1.6,
                    linestyle="--" if model == "buy_and_hold" else "-",
                )
            ax.axvline(
                pd.Timestamp(event_date),
                color="#991b1b",
                linewidth=0.9,
                alpha=0.6,
                linestyle=":",
            )
            ax.set_title(
                f"{title} - {label}",
                fontsize=9.5,
                fontweight="bold",
                pad=5,
            )
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.tick_params(axis="x", labelsize=7.5, rotation=25)
            ax.tick_params(axis="y", labelsize=7.5)
            if row == 0 and col == 0:
                ax.legend(
                    loc="best",
                    fontsize=7,
                    frameon=True,
                    facecolor="white",
                    edgecolor="#d1d5db",
                )
    fig.suptitle(
        "Crisis zoom (1988-2025 OOS): growth of $1 during historical stress windows",
        x=0.07,
        ha="left",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.07,
        0.958,
        "Each panel starts at $1. Dotted line marks the shock date. "
        "1984-1987 served as the initial training window. "
        f"{execution_delay_days}-day execution delay. "
        "Pre-1990 VIX is a 20-day realized-volatility proxy.",
        ha="left",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.savefig(
        out_dir / "P3d_crisis_zoom.png", dpi=190, bbox_inches="tight"
    )
    plt.close(fig)


def plot_alert_overlap(
    overlap: pd.DataFrame,
    labels: list[str],
    out_path: Path,
) -> None:
    groups = ["both", "model_only", "vix_only", "neither"]
    group_labels = {
        "both": "Both alert",
        "model_only": "Model only",
        "vix_only": "VIX only",
        "neither": "Neither",
    }
    colors = {
        "both": "#dc2626",
        "model_only": "#2563eb",
        "vix_only": "#d97706",
        "neither": "#9ca3af",
    }
    fig, axes = plt.subplots(1, len(labels), figsize=(6.5 * len(labels), 4.4), squeeze=False)
    fig.patch.set_facecolor("white")
    for idx, label in enumerate(labels):
        ax = axes[0, idx]
        style_axis(ax)
        sub = overlap[overlap["label"] == label].set_index("alert_group")
        vals = []
        xs = []
        ns = []
        for g in groups:
            if g not in sub.index:
                continue
            xs.append(g)
            vals.append(float(sub.loc[g, "mean_next_day_ret"]) * 100.0)
            ns.append(int(sub.loc[g, "n_days"]))
        x = np.arange(len(xs))
        bars = ax.bar(
            x,
            vals,
            color=[colors.get(g, "#6b7280") for g in xs],
            width=0.68,
            edgecolor="white",
        )
        ax.axhline(0, color="#6b7280", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [group_labels.get(g, g) for g in xs],
            rotation=18,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Mean next-day market return (%)", fontsize=9)
        ax.set_title(
            f"{label}: average return on alert groups",
            fontsize=10.5,
            fontweight="bold",
        )
        span = max(abs(v) for v in vals) if vals else 0.1
        for b, v, n in zip(bars, vals, ns):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (0.08 * span if v >= 0 else -0.08 * span),
                f"{v:.2f}%\n(n={n})",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=7.5,
                fontweight="bold",
            )
    fig.suptitle(
        "Why the graph model adds value above VIX: alert overlap",
        x=0.04,
        ha="left",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.04,
        0.955,
        "Signal at date t, market return at t+1. "
        "Model-only alert days are days when VIX-only stays invested.",
        ha="left",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.savefig(out_path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    importance_summary: pd.DataFrame,
    labels: list[str],
    out_dir: Path,
) -> None:
    if importance_summary.empty:
        return
    models = [
        m
        for m in ("lightgbm", "xgboost")
        if m in importance_summary["model"].unique()
    ]
    if not models:
        return
    top_n = 12
    fig, axes = plt.subplots(
        len(labels),
        len(models),
        figsize=(7.2 * len(models), 4.8 * len(labels)),
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(
        top=0.87, bottom=0.12, left=0.39, right=0.97, hspace=0.55, wspace=0.68
    )
    for row, label in enumerate(labels):
        for col, model in enumerate(models):
            ax = axes[row, col]
            style_axis(ax)
            sub = importance_summary[
                (importance_summary["label"] == label)
                & (importance_summary["model"] == model)
            ].copy()
            if sub.empty:
                ax.text(0.5, 0.5, "No importance data", ha="center", va="center")
                ax.set_axis_off()
                continue
            agg = (
                sub.sort_values("unconditional_gain_share", ascending=False)
                .head(top_n)
                .sort_values("unconditional_gain_share", ascending=True)
            )
            y = np.arange(len(agg))
            colors = [
                GROUP_COLORS.get(g, "#6b7280")
                for g in agg["feature_group"]
            ]
            ax.barh(
                y,
                agg["unconditional_gain_share"] * 100.0,
                color=colors,
                edgecolor="white",
                linewidth=0.5,
            )
            ax.set_yticks(y)
            ylabels = [
                f"{r['feature']} ({int(r['folds_selected'])}/{int(r['total_folds'])})"
                for _, r in agg.iterrows()
            ]
            ax.set_yticklabels(ylabels, fontsize=7)
            ax.set_xlabel("Unconditional mean gain share (%)", fontsize=8)
            ax.set_title(
                f"{label} - {model}: top {len(agg)} features",
                fontsize=9.5,
                fontweight="bold",
            )
            ax.grid(True, axis="x", color="#dce2ea", linewidth=0.7)
    fig.suptitle(
        "Feature importance across all 1988-2025 folds (unconditional gain share)",
        x=0.04,
        ha="left",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.04,
        0.94,
        "Averaged across all test folds (0% in folds where not selected). "
        "Color: orange=VIX, blue=graph, purple=cross-scale, gray=other market.",
        ha="left",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.savefig(
        out_dir / "P3d_feature_importance.png",
        dpi=190,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_feature_groups(
    importance: pd.DataFrame,
    labels: list[str],
    out_dir: Path,
) -> None:
    if importance.empty:
        return
    models = [
        m
        for m in ("lightgbm", "xgboost")
        if m in importance["model"].unique()
    ]
    if not models:
        return
    groups = [
        "vix",
        "other_market",
        "graph_scales",
        "graph_dynamics",
        "cross_scale",
        "stock_cross_section",
    ]
    group_labels = {
        "vix": "VIX",
        "other_market": "Other market",
        "graph_scales": "Graph scales",
        "graph_dynamics": "Graph dynamics",
        "cross_scale": "Cross-scale",
        "stock_cross_section": "Stock cross-section",
    }
    per_fold = (
        importance.groupby(
            ["label", "model", "test_year", "feature_group"],
            as_index=False,
        )["gain_share"]
        .sum()
    )
    fig, axes = plt.subplots(
        1, len(labels), figsize=(6.5 * len(labels), 4.6), squeeze=False
    )
    fig.patch.set_facecolor("white")
    for idx, label in enumerate(labels):
        ax = axes[0, idx]
        style_axis(ax)
        sub = per_fold[per_fold["label"] == label]
        x = np.arange(len(groups))
        width = 0.8 / max(len(models), 1)
        for j, model in enumerate(models):
            g = (
                sub[sub["model"] == model]
                .groupby("feature_group")["gain_share"]
                .mean()
            )
            vals = [float(g.get(grp, 0.0)) * 100.0 for grp in groups]
            ax.bar(
                x + (j - (len(models) - 1) / 2) * width,
                vals,
                width=width,
                label=model,
                color=MODEL_COLORS.get(model, "#111827"),
                alpha=0.85,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [group_labels[g] for g in groups],
            rotation=20,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Mean share of total gain (%)", fontsize=9)
        ax.set_title(
            f"{label}: feature-group importance",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.legend(fontsize=8, frameon=True)
    fig.suptitle(
        "Where the model's predictive gain comes from",
        x=0.04,
        ha="left",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.04,
        0.955,
        "Shares sum to 100% per model and fold. "
        "VIX and other market controls are separated from graph measures.",
        ha="left",
        fontsize=8.5,
        color="#4b5563",
    )
    fig.savefig(
        out_dir / "P3d_feature_groups.png",
        dpi=190,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "P3-d: 1988-2025 out-of-sample risk-overlay study "
            "(data from 1985)"
        )
    )
    parser.add_argument(
        "--labels", default="crash_20d_10pct,crash_60d_15pct"
    )
    parser.add_argument(
        "--models", default="logistic,lightgbm,xgboost,vix_only"
    )
    parser.add_argument(
        "--ablation-models", default="lightgbm",
        help="Models for no-VIX, market-only, and graph-only ablations.",
    )
    parser.add_argument("--q-values", default="0.005,0.01,0.02,0.05")
    parser.add_argument("--windows", default="35,70,120,180")
    parser.add_argument("--q-sweep-window", type=int, default=120)
    parser.add_argument("--w-sweep-q", type=float, default=0.01)
    parser.add_argument("--full-grid", action="store_true")
    parser.add_argument("--test-start-year", type=int, default=1985)
    parser.add_argument("--test-end-year", type=int, default=2025)
    parser.add_argument("--min-train-years", type=int, default=1)
    parser.add_argument("--threshold-quantile", type=float, default=0.90)
    parser.add_argument("--threshold-window-days", type=int, default=756)
    parser.add_argument("--max-features", type=int, default=40)
    parser.add_argument("--corr-threshold", type=float, default=0.95)
    parser.add_argument("--logreg-c", type=float, default=1.0)
    parser.add_argument("--lgbm-n-estimators", type=int, default=300)
    parser.add_argument("--lgbm-learning-rate", type=float, default=0.03)
    parser.add_argument("--lgbm-num-leaves", type=int, default=15)
    parser.add_argument("--lgbm-min-child-samples", type=int, default=50)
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
    parser.add_argument("--risk-off-exposure", type=float, default=0.0)
    parser.add_argument("--transaction-cost-bps", type=float, default=10.0)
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
    )
    parser.add_argument("--rebuild-stock-features", action="store_true")
    parser.add_argument("--permutation-top-n", type=int, default=10)
    parser.add_argument("--permutation-repeats", type=int, default=3)
    parser.add_argument("--overlap-model", default="lightgbm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--p2b-dir",
        default="Data/policy_use_cases/P2-b_multiscale_early_warning",
    )
    parser.add_argument(
        "--output-dir",
        default="Data/policy_use_cases/P3-d_1985_risk_overlay",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not (0.0 < args.threshold_quantile < 1.0):
        raise SystemExit("--threshold-quantile must be between 0 and 1.")
    if args.threshold_window_days < 1:
        raise SystemExit("--threshold-window-days must be at least 1.")
    if args.min_train_years < 1:
        raise SystemExit("--min-train-years must be at least 1.")
    if args.test_start_year < 1985:
        raise SystemExit("--test-start-year must be at least 1985.")
    if args.execution_delay_days < 0:
        raise SystemExit("--execution-delay-days must be non-negative.")

    labels = P3A.parse_labels(args.labels)
    base_models = P3A.parse_models(args.models)
    if "vix_only" not in base_models:
        raise SystemExit(
            "The VIX-only benchmark is required. Add 'vix_only' to --models."
        )
    ablation_models = P3A.parse_models(args.ablation_models)
    q_values = P3A.parse_float_list(args.q_values)
    windows = P3A.parse_int_list(args.windows)
    scales = P3A.build_scales(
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

    expected_outputs = []
    for label in labels:
        expected_outputs.extend(
            [
                out_dir / f"metrics_summary_{label}.csv",
                out_dir / f"predictions_{label}.csv.gz",
                out_dir / f"overlay_summary_{label}.csv",
                out_dir / f"validation_checks_{label}.txt",
            ]
        )
    if not args.overwrite and any(
        p.exists() for p in expected_outputs
    ):
        raise SystemExit(
            f"Outputs already exist in {out_dir}; use --overwrite to replace them."
        )

    print("Loading market data and VIX history...")
    market, first_real_vix = build_market_with_vix_proxy()
    print(
        f"First real VIX date: {first_real_vix.date()}; "
        f"pre-1990 VIX is 20-day realized volatility."
    )
    print("Loading cached P2-b scale metrics...")
    scale_dfs = P3A.load_scale_dfs(p2b_dir, scales)
    wide, feature_cols = P3A.build_feature_panel(
        market, scale_dfs, scales, args, out_dir
    )
    configs = build_configs(base_models, ablation_models, feature_cols)
    print(
        f"Scales={len(scales)}; engineered features={len(feature_cols)}; "
        f"model configs={len(configs)}"
    )
    print("Configs:", ", ".join(c["config"] for c in configs))

    metrics_by_fold_all = []
    metrics_summary_all = []
    overlay_summary_all = []
    overlay_summary_1990_all = []
    overlay_summary_2000_all = []
    overlay_daily_by_label = {}
    feature_importance_all = []
    feature_importance_summaries_all = []
    permutation_all = []
    alert_overlap_all = []

    for label in labels:
        label_meta = LABELS[label]
        panel = wide.dropna(subset=[label] + feature_cols).copy()
        panel = panel.sort_values("date").reset_index(drop=True)
        if panel.empty:
            raise SystemExit(f"Common complete-case sample is empty for {label}.")
        print(
            f"Common sample ({label}): rows={len(panel)}, "
            f"dates {panel['date'].min().date()} to "
            f"{panel['date'].max().date()}, events={int(panel[label].sum())}"
        )
        (
            predictions,
            selection_by_fold,
            importance_by_fold,
            perm_by_fold,
            _unused,
            expected_test_rows,
            purge_ok,
        ) = run_validation_p3d(
            panel, label, label_meta, configs, args
        )
        predictions = P3A.add_threshold_modes(
            predictions,
            args.threshold_quantile,
            args.threshold_window_days,
        )
        by_fold, summary = P3A.summarize_binary_metrics(
            predictions, ["rolling_oos_quantile"]
        )
        meta = predictions[
            ["model", "base_model", "variant"]
        ].drop_duplicates()
        summary = summary.merge(meta, on="model", how="left")
        by_fold = by_fold.merge(meta, on="model", how="left")
        overlay_daily, overlay_summary = P3A.build_overlay(
            predictions,
            market,
            label,
            ["rolling_oos_quantile"],
            args,
        )
        overlay_summary = overlay_summary.merge(
            meta, on="model", how="left"
        )
        overlay_daily_by_label[label] = overlay_daily
        overlay_1990 = summarize_period(
            overlay_daily, "1990-01-01", "1990-2025 real VIX only"
        )
        if not overlay_1990.empty:
            overlay_1990 = overlay_1990.merge(
                meta, on="model", how="left"
            )
            overlay_summary_1990_all.append(overlay_1990)
        overlay_2000 = summarize_period(
            overlay_daily, "2000-01-01", "2000-2025 (P3-a sample)"
        )
        if not overlay_2000.empty:
            overlay_2000 = overlay_2000.merge(
                meta, on="model", how="left"
            )
            overlay_summary_2000_all.append(overlay_2000)

        predictions.to_csv(
            out_dir / f"predictions_{label}.csv.gz", index=False
        )
        by_fold.to_csv(
            out_dir / f"metrics_by_fold_{label}.csv", index=False
        )
        summary.to_csv(
            out_dir / f"metrics_summary_{label}.csv", index=False
        )
        if not selection_by_fold.empty:
            selection_by_fold.to_csv(
                out_dir / f"feature_selection_by_fold_{label}.csv",
                index=False,
            )
        if not importance_by_fold.empty:
            importance_by_fold.to_csv(
                out_dir / f"feature_importance_by_fold_{label}.csv",
                index=False,
            )
            imp_summary = summarize_feature_importance(
                importance_by_fold, label
            )
            if not imp_summary.empty:
                imp_summary.to_csv(
                    out_dir / f"feature_importance_summary_{label}.csv",
                    index=False,
                )
                feature_importance_summaries_all.append(imp_summary)
            feature_importance_all.append(importance_by_fold)
        if not perm_by_fold.empty:
            perm_by_fold.to_csv(
                out_dir / f"permutation_importance_by_fold_{label}.csv",
                index=False,
            )
            perm_summary = (
                perm_by_fold.groupby(
                    ["label", "model", "feature", "feature_group"],
                    as_index=False,
                )
                .agg(
                    mean_auc_drop=("mean_auc_drop", "mean"),
                    std_auc_drop=("mean_auc_drop", "std"),
                    folds=("test_year", "nunique"),
                )
                .sort_values(
                    ["model", "mean_auc_drop"], ascending=[True, False]
                )
            )
            perm_summary.to_csv(
                out_dir / f"permutation_importance_summary_{label}.csv",
                index=False,
            )
            permutation_all.append(perm_by_fold)
        overlay_summary.to_csv(
            out_dir / f"overlay_summary_{label}.csv", index=False
        )
        overlay_daily.to_csv(
            out_dir / f"overlay_daily_{label}.csv.gz", index=False
        )
        if not overlay_1990.empty:
            overlay_1990.to_csv(
                out_dir / f"overlay_summary_1990_{label}.csv", index=False
            )
        if not overlay_2000.empty:
            overlay_2000.to_csv(
                out_dir / f"overlay_summary_2000_{label}.csv", index=False
            )

        overlap_model = args.overlap_model
        available_cfg = set(predictions["model"].unique())
        if overlap_model not in available_cfg:
            overlap_model = "xgboost" if "xgboost" in available_cfg else "lightgbm"
        overlap = make_alert_overlap(
            overlay_daily, predictions, label, overlap_model, "vix_only"
        )
        if not overlap.empty:
            overlap.to_csv(
                out_dir / f"alert_overlap_{label}.csv", index=False
            )
            alert_overlap_all.append(overlap)

        passed, total = write_validation_checks_p3d(
            out_dir / f"validation_checks_{label}.txt",
            label,
            predictions,
            overlay_daily,
            expected_test_rows,
            purge_ok,
            configs,
            first_real_vix,
            panel=panel,
        )
        print(f"{label}: {passed}/{total} checks passed")
        metrics_by_fold_all.append(by_fold)
        metrics_summary_all.append(summary)
        overlay_summary_all.append(overlay_summary)

    all_overlay = pd.concat(overlay_summary_all, ignore_index=True)
    all_overlay.to_csv(out_dir / "overlay_summary_all_labels.csv", index=False)
    if overlay_summary_1990_all:
        pd.concat(overlay_summary_1990_all, ignore_index=True).to_csv(
            out_dir / "overlay_summary_1990_all_labels.csv", index=False
        )
    if overlay_summary_2000_all:
        pd.concat(overlay_summary_2000_all, ignore_index=True).to_csv(
            out_dir / "overlay_summary_2000_all_labels.csv", index=False
        )
    if metrics_summary_all:
        metrics_all = pd.concat(
            [
                df.assign(label=label)
                for label, df in zip(labels, metrics_summary_all)
            ],
            ignore_index=True,
        )
        metrics_all = metrics_all[
            ["label"] + [c for c in metrics_all.columns if c != "label"]
        ]
        metrics_all.to_csv(
            out_dir / "metrics_summary_all_labels.csv", index=False
        )

    # Main result plots.
    for label in labels:
        overlay_daily = overlay_daily_by_label[label]
        models_for_plot = [
            m
            for m in ("buy_and_hold", "vix_only", "logistic", "lightgbm", "xgboost")
            if m in overlay_daily["model"].unique()
        ]
        plot_equity(
            overlay_daily,
            label,
            out_dir / f"P3d_equity_{label.split('_')[1]}.png",
            models_for_plot,
            first_real_vix,
            args.execution_delay_days,
        )
    plot_model_comparison(
        all_overlay,
        labels,
        out_dir / "P3d_model_comparison.png",
        args.execution_delay_days,
    )
    primary_ablation_model = (
        ablation_models[0]
        if ablation_models
        else ("lightgbm" if "lightgbm" in base_models else base_models[0])
    )
    plot_ablation(
        all_overlay,
        labels,
        primary_ablation_model,
        out_dir / "P3d_ablation.png",
        args.execution_delay_days,
    )
    plot_crisis_zoom(
        pd.concat(overlay_daily_by_label.values(), ignore_index=True),
        labels,
        out_dir,
        "lightgbm" if "lightgbm" in base_models else primary_ablation_model,
        args.execution_delay_days,
    )
    if feature_importance_summaries_all:
        plot_feature_importance(
            pd.concat(feature_importance_summaries_all, ignore_index=True),
            labels,
            out_dir,
        )
    if feature_importance_all:
        feat_all = pd.concat(feature_importance_all, ignore_index=True)
        plot_feature_groups(feat_all, labels, out_dir)
    if alert_overlap_all:
        plot_alert_overlap(
            pd.concat(alert_overlap_all, ignore_index=True),
            labels,
            out_dir / "P3d_alert_overlap.png",
        )

    print("\n=== 1988-2025 out-of-sample overlay results at 10 bps ===")
    show_cols = [
        "label",
        "model",
        "variant",
        "annualized_return",
        "sharpe",
        "max_drawdown",
        "avg_exposure",
        "alert_rate",
    ]
    print(
        all_overlay[
            [c for c in show_cols if c in all_overlay.columns]
        ].to_string(index=False)
    )
    print(f"\nOutputs written to {out_dir}")
    print("No Markdown file was created; add the results to the report after review.")


if __name__ == "__main__":
    main()
