#!/usr/bin/env python3
"""
Shared exact tree-SHAP interpretability utilities for E2-c and E3-g.

The analysis uses the exact TreeSHAP contributions exposed directly by the
fitted LightGBM (`predict(..., pred_contrib=True)`) and XGBoost
(`Booster.predict(..., pred_contribs=True)`) models. No additional SHAP
dependency is required.

For each LOYO fold, a deterministic row sample is drawn from that fold's
held-out test rows. The same sampled rows are scored by all feature-set/model
combinations in that fold. Outputs include pooled mean |SHAP|, feature-family
shares, stress-vs-calm shares, fold stability, built-in importance agreement,
dependence plots and a compact Markdown summary.
"""

import json
import os
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import DMatrix

from pipeline_common import format_q, market_stress_calm_years

DEFAULT_Q = 0.01
DEFAULT_SAMPLE_PER_FOLD = 5000
DEFAULT_DEPENDENCE_SAMPLE_PER_FOLD = 500
DEFAULT_RANDOM_STATE = 42

FAMILY_ORDER = [
    "source_topology",
    "temporal_dynamics",
    "cross_window_state",
    "graph_summaries",
    "market_controls",
    "other",
]
FAMILY_COLORS = {
    "source_topology": "#1f77b4",
    "temporal_dynamics": "#ff7f0e",
    "cross_window_state": "#2ca02c",
    "graph_summaries": "#d62728",
    "market_controls": "#9467bd",
    "other": "#7f7f7f",
}


def edge_feature_filename(task, q, source_w, target_w, horizon):
    return (
        f"edge_features_{task}_q{format_q(q)}_ws{int(source_w)}"
        f"_wt{int(target_w)}_h{int(horizon)}.csv"
    )


def feature_family(feature):
    """Map a feature name to one of the interpretability feature families."""
    f = str(feature)
    if f.startswith("f_mkt_"):
        return "market_controls"
    if f.startswith("f_x_cross_"):
        return "cross_window_state"
    if f.startswith("f_cross_edge_"):
        return "cross_window_state"
    if f.startswith("f_graph_"):
        return "graph_summaries"
    if f.startswith("f_x_src_"):
        return "source_topology"
    if f.startswith("f_src_"):
        return "source_topology"
    if f.startswith("f_x_"):
        return "temporal_dynamics"
    return "other"


def fmt(v, nd=4):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.{nd}f}" if np.isfinite(f) else "nan"


def _load_importance_file(path, feature_sets, models, feature_cols):
    """Return per-feature mean built-in importance keyed by (fs, model)."""
    out = {}
    if not os.path.exists(path):
        for fs in feature_sets:
            for m in models:
                out[(fs, m)] = pd.Series(np.nan, index=feature_cols[fs], dtype=float)
        return out, False
    df = pd.read_csv(path)
    if not {"feature_set", "model", "feature", "importance"}.issubset(df.columns):
        for fs in feature_sets:
            for m in models:
                out[(fs, m)] = pd.Series(np.nan, index=feature_cols[fs], dtype=float)
        return out, False
    df["importance"] = pd.to_numeric(df["importance"], errors="coerce")
    for fs in feature_sets:
        for m in models:
            sub = df[df["feature_set"].eq(fs) & df["model"].eq(m)]
            if sub.empty:
                out[(fs, m)] = pd.Series(np.nan, index=feature_cols[fs], dtype=float)
                continue
            vals = sub.groupby("feature")["importance"].mean()
            out[(fs, m)] = vals.reindex(feature_cols[fs]).fillna(0.0).astype(float)
    return out, True


def _compute_contributions(fitted, model_name, X):
    if model_name == "lightgbm":
        contrib = fitted.predict(X, pred_contrib=True)
        raw = fitted.predict(X, raw_score=True)
    elif model_name == "xgboost":
        booster = fitted.get_booster()
        dmat = DMatrix(X)
        contrib = booster.predict(dmat, pred_contribs=True)
        raw = booster.predict(dmat, output_margin=True)
    else:
        raise ValueError(f"Unsupported tree model: {model_name}")
    contrib = np.asarray(contrib, dtype=np.float64)
    raw = np.asarray(raw, dtype=np.float64).reshape(-1)
    if contrib.ndim != 2 or contrib.shape[0] != X.shape[0] or contrib.shape[1] != X.shape[1] + 1:
        raise RuntimeError(
            f"Unexpected SHAP contribution shape {contrib.shape} for X={X.shape}"
        )
    if not np.isfinite(contrib).all():
        raise RuntimeError(f"Non-finite SHAP contributions for {model_name}")
    add_err = float(np.max(np.abs(contrib[:, :-1].sum(axis=1) + contrib[:, -1] - raw)))
    return contrib, add_err


def _rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    return ranks


def _spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan
    a = a[mask]
    b = b[mask]
    if np.all(a == a[0]) or np.all(b == b[0]):
        return np.nan
    ra = _rankdata(a)
    rb = _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = np.sqrt(np.sum(ra ** 2) * np.sum(rb ** 2))
    if den <= 0:
        return np.nan
    return float(np.sum(ra * rb) / den)


def _plot_top20(feature_df, feature_sets, models, out_path, qtag):
    n_panels = max(1, len(feature_sets) * len(models))
    ncols = 2
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.5, 4.6 * nrows), squeeze=False)
    panel = 0
    for fs in feature_sets:
        for m in models:
            ax = axes[panel // ncols][panel % ncols]
            sub = feature_df[
                feature_df["feature_set"].eq(fs) & feature_df["model"].eq(m)
            ].sort_values("mean_abs_shap", ascending=False).head(20)
            if sub.empty:
                ax.text(0.5, 0.5, "No data", ha="center", va="center")
                ax.set_axis_off()
            else:
                y = np.arange(len(sub))
                ax.barh(y, sub["mean_abs_shap"].to_numpy(dtype=float))
                ax.set_yticks(y)
                ax.set_yticklabels(sub["feature"].astype(str), fontsize=7)
                ax.invert_yaxis()
                for yy, vv in zip(y, sub["mean_abs_shap"].to_numpy(dtype=float)):
                    if np.isfinite(vv):
                        ax.text(vv, yy, f" {vv:.4f}", va="center", fontsize=6)
                ax.set_title(f"{fs} / {m}: top 20 mean |SHAP|", fontsize=9)
                ax.set_xlabel("mean |SHAP| (log-odds)", fontsize=8)
                ax.grid(axis="x", alpha=0.25)
            panel += 1
    for k in range(panel, nrows * ncols):
        axes[k // ncols][k % ncols].set_axis_off()
    fig.suptitle(f"Exact TreeSHAP feature importance (q={qtag})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_family_share(family_df, feature_sets, models, out_path, qtag):
    labels = [f"{fs}/{m}" for fs in feature_sets for m in models]
    families = [f for f in FAMILY_ORDER if f in set(family_df["family"])]
    shares = np.zeros((len(labels), len(families)), dtype=float)
    for i, fs in enumerate(feature_sets):
        for j, m in enumerate(models):
            idx = i * len(models) + j
            sub = family_df[
                family_df["feature_set"].eq(fs) & family_df["model"].eq(m)
            ]
            mp = dict(zip(sub["family"], sub["share"]))
            shares[idx, :] = [float(mp.get(f, 0.0)) for f in families]
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    bottom = np.zeros(len(labels), dtype=float)
    x = np.arange(len(labels))
    for j, fam in enumerate(families):
        vals = shares[:, j]
        ax.bar(x, vals, bottom=bottom, label=fam, color=FAMILY_COLORS.get(fam, None))
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Share of total mean |SHAP|")
    ax.set_ylim(0, 1.0)
    ax.set_title(f"TreeSHAP feature-family shares by model (q={qtag})", fontsize=11)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_stress_calm(sc_df, feature_sets, models, out_path, qtag):
    n_panels = max(1, len(feature_sets) * len(models))
    ncols = 2
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.0, 4.6 * nrows), squeeze=False)
    panel = 0
    for fs in feature_sets:
        for m in models:
            ax = axes[panel // ncols][panel % ncols]
            sub = sc_df[sc_df["feature_set"].eq(fs) & sc_df["model"].eq(m)]
            families = [f for f in FAMILY_ORDER if f in set(sub["family"])]
            x = np.arange(len(families))
            w = 0.38
            s_vals = []
            c_vals = []
            for fam in families:
                s = sub[sub["family"].eq(fam) & sub["group"].eq("stress")]["share"]
                c = sub[sub["family"].eq(fam) & sub["group"].eq("calm")]["share"]
                s_vals.append(float(s.iloc[0]) if not s.empty else 0.0)
                c_vals.append(float(c.iloc[0]) if not c.empty else 0.0)
            ax.bar(x - w / 2, s_vals, width=w, label="stress years", color="#d95f02")
            ax.bar(x + w / 2, c_vals, width=w, label="calm years", color="#1b9e77")
            ax.set_xticks(x)
            ax.set_xticklabels(families, rotation=25, ha="right", fontsize=7)
            ax.set_ylim(0, 1.0)
            ax.set_ylabel("Share of mean |SHAP|")
            ax.set_title(f"{fs} / {m}: stress vs calm family share", fontsize=9)
            ax.legend(fontsize=7)
            ax.grid(axis="y", alpha=0.25)
            panel += 1
    for k in range(panel, nrows * ncols):
        axes[k // ncols][k % ncols].set_axis_off()
    fig.suptitle(f"Stress vs calm TreeSHAP family shares (q={qtag})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_dependence(
    dependence_samples, feature_df, feature_cols, feature_sets, models,
    out_path, qtag, top_n=4,
):
    panels = []
    for fs in feature_sets:
        for m in models:
            sub = feature_df[
                feature_df["feature_set"].eq(fs) & feature_df["model"].eq(m)
            ].sort_values("mean_abs_shap", ascending=False).head(top_n)
            for _, r in sub.iterrows():
                panels.append((fs, m, r["feature"], float(r["mean_abs_shap"])))
    if not panels:
        return
    ncols = top_n
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.1 * nrows), squeeze=False)
    for k, (fs, m, feat, score) in enumerate(panels):
        ax = axes[k // ncols][k % ncols]
        idx = feature_cols[fs].index(feat)
        vals_parts, sh_parts = [], []
        for _yr, Xs, Cs in dependence_samples.get((fs, m), []):
            vals_parts.append(Xs[:, idx].astype(float))
            sh_parts.append(Cs[:, idx].astype(float))
        if not vals_parts:
            ax.text(0.5, 0.5, "No sample", ha="center", va="center")
            ax.set_axis_off()
            continue
        vals = np.concatenate(vals_parts)
        sh = np.concatenate(sh_parts)
        mask = np.isfinite(vals) & np.isfinite(sh)
        if mask.sum() == 0:
            ax.text(0.5, 0.5, "No finite values", ha="center", va="center")
            ax.set_axis_off()
            continue
        vals = vals[mask]
        sh = sh[mask]
        lo, hi = np.percentile(vals, [1, 99])
        if hi <= lo:
            hi = lo + 1e-12
        keep_plot = (vals >= lo) & (vals <= hi)
        # Scatter a deterministic subset for readability.
        n_plot = min(1200, int(keep_plot.sum()))
        if n_plot > 0:
            rng = np.random.default_rng(1000 + k)
            draw = rng.choice(np.flatnonzero(keep_plot), size=n_plot, replace=False)
            ax.scatter(vals[draw], sh[draw], s=4, alpha=0.18, color="#4c72b0", linewidths=0)
        # Quantile-binned mean SHAP curve.
        vv = vals[keep_plot]
        ss = sh[keep_plot]
        if vv.size >= 20:
            try:
                bins = pd.qcut(vv, q=20, duplicates="drop")
                g = pd.DataFrame({"x": vv, "s": ss, "b": bins}).groupby(
                    "b", observed=True
                ).agg(x=("x", "mean"), s=("s", "mean"))
                ax.plot(g["x"].to_numpy(), g["s"].to_numpy(), color="#c44e52", linewidth=1.6)
            except Exception:
                pass
        ax.axhline(0.0, color="black", linewidth=0.6)
        title = feat if len(feat) <= 38 else feat[:35] + "..."
        ax.set_title(f"{fs}/{m}\n{title} (|SHAP|={score:.4f})", fontsize=7.5)
        ax.set_xlabel("feature value", fontsize=7)
        ax.set_ylabel("SHAP contribution", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.2)
    fig.suptitle(f"SHAP dependence for leading features (q={qtag})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_builtin_vs_shap(feature_df, feature_sets, models, out_path, qtag):
    rows = []
    for fs in feature_sets:
        for m in models:
            sub = feature_df[
                feature_df["feature_set"].eq(fs) & feature_df["model"].eq(m)
            ]
            if sub.empty:
                continue
            for _, r in sub.iterrows():
                rows.append(
                    (
                        f"{fs}/{m}",
                        r["family"],
                        r["share_of_total_abs_shap"],
                        r["builtin_share"],
                    )
                )
    if not rows:
        return
    df = pd.DataFrame(rows, columns=["model", "family", "shap_share", "builtin_share"])
    agg = df.groupby(["model", "family"], as_index=False)[["shap_share", "builtin_share"]].sum()
    models_u = list(dict.fromkeys(agg["model"].tolist()))
    families = [f for f in FAMILY_ORDER if f in set(agg["family"])]
    ncols = 2
    nrows = int(np.ceil(len(models_u) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 4.2 * nrows), squeeze=False)
    for i, mod in enumerate(models_u):
        ax = axes[i // ncols][i % ncols]
        sub = agg[agg["model"].eq(mod)]
        x = np.arange(len(families))
        w = 0.38
        sv = [float(sub[sub["family"].eq(f)]["shap_share"].iloc[0]) if not sub[sub["family"].eq(f)].empty else 0.0 for f in families]
        bv = [float(sub[sub["family"].eq(f)]["builtin_share"].iloc[0]) if not sub[sub["family"].eq(f)].empty else 0.0 for f in families]
        ax.bar(x - w / 2, sv, width=w, label="TreeSHAP share", color="#4c72b0")
        ax.bar(x + w / 2, bv, width=w, label="built-in gain share", color="#dd8452")
        ax.set_xticks(x)
        ax.set_xticklabels(families, rotation=25, ha="right", fontsize=7)
        ax.set_ylim(0, 1.0)
        ax.set_title(mod, fontsize=9)
        ax.set_ylabel("Share")
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.25)
    for k in range(len(models_u), nrows * ncols):
        axes[k // ncols][k % ncols].set_axis_off()
    fig.suptitle(f"TreeSHAP vs built-in gain family shares (q={qtag})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_pair_interpretability(
    *,
    experiment_label,
    baseline_feature_dir,
    extended_feature_dir,
    model_dir,
    eval_dir,
    output_dir,
    source_w,
    target_w,
    q=DEFAULT_Q,
    horizon=0,
    sample_per_fold=DEFAULT_SAMPLE_PER_FOLD,
    dependence_sample_per_fold=DEFAULT_DEPENDENCE_SAMPLE_PER_FOLD,
    random_state=DEFAULT_RANDOM_STATE,
    overwrite=False,
):
    """Run exact TreeSHAP interpretability for one window pair."""
    qtag = format_q(q)
    os.makedirs(output_dir, exist_ok=True)
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    manifest_path = os.path.join(model_dir, f"run_manifest_q{qtag}.json")
    if not os.path.exists(manifest_path):
        raise SystemExit(f"Missing tree model manifest: {manifest_path}")
    with open(manifest_path) as f:
        tree_manifest = json.load(f)
    feature_sets = list(tree_manifest.get("feature_sets", []))
    models = list(tree_manifest.get("models", []))
    feature_cols = {
        k: list(v) for k, v in tree_manifest.get("feature_columns", {}).items()
    }
    if not feature_sets or not models:
        raise SystemExit(f"Tree manifest lacks feature_sets/models: {manifest_path}")
    if "baseline" not in feature_cols:
        raise SystemExit("Tree manifest lacks baseline feature_columns.")
    all_years = sorted(int(y) for y in tree_manifest.get("years", []))
    if not all_years:
        raise SystemExit("Tree manifest lacks years.")

    # Leakage guard on model feature columns.
    leaky = []
    for fs, cols in feature_cols.items():
        for c in cols:
            if (
                c.startswith("f_tgt_")
                or c.startswith(f"f_graph_w{target_w}_")
                or c == f"f_cross_edge_w{target_w}"
                or c.endswith(f"_w{target_w}")
                or f"_w{target_w}_" in c
            ):
                leaky.append((fs, c))
    if leaky:
        raise SystemExit(f"Target-window feature detected in model manifest: {leaky[:5]}")

    base_cols = feature_cols["baseline"]
    ext_cols_all = feature_cols.get("extended", [])
    ext_only = [c for c in ext_cols_all if c not in set(base_cols)]
    base_path = os.path.join(
        baseline_feature_dir,
        edge_feature_filename("persistence", q, source_w, target_w, horizon),
    )
    ext_path = os.path.join(
        extended_feature_dir,
        edge_feature_filename("persistence", q, source_w, target_w, horizon)
        .replace("edge_features_", "edge_features_extended_only_"),
    )
    for p in (base_path, ext_path):
        if not os.path.exists(p):
            raise SystemExit(f"Missing feature table: {p}")

    print(f"\n=== {experiment_label} interpretability w{source_w}->w{target_w} ===")
    print(f"Loading baseline features: {base_path}")
    read_cols = ["row_index", "year"] + base_cols
    dtype_map = {c: np.float32 for c in base_cols}
    base_df = pd.read_csv(base_path, usecols=read_cols, dtype=dtype_map)
    row_index = base_df["row_index"].to_numpy(dtype=np.int64)
    year_arr = base_df["year"].to_numpy(dtype=np.int64)
    base_mat = base_df[base_cols].to_numpy(dtype=np.float32, copy=True)
    del base_df
    if not np.array_equal(row_index, np.arange(len(row_index), dtype=np.int64)):
        print("Warning: baseline row_index is not sequential; using file row order.")
    base_idx = {c: i for i, c in enumerate(base_cols)}

    print(f"Loading extended-only features: {ext_path} ({len(ext_only)} cols)")
    ext_mat = None
    ext_idx = {}
    if ext_cols_all:
        ext_df = pd.read_csv(
            ext_path,
            usecols=["row_index"] + ext_only,
            dtype={c: np.float32 for c in ext_only},
        )
        if len(ext_df) != len(row_index) or not np.array_equal(
            ext_df["row_index"].to_numpy(dtype=np.int64), row_index
        ):
            raise SystemExit("Extended feature table row alignment mismatch.")
        ext_mat = ext_df[ext_only].to_numpy(dtype=np.float32, copy=True)
        del ext_df
        ext_idx = {c: i for i, c in enumerate(ext_only)}

    def make_X(fs, positions):
        cols = feature_cols[fs]
        X = np.empty((len(positions), len(cols)), dtype=np.float32)
        for j, c in enumerate(cols):
            if c in base_idx:
                X[:, j] = base_mat[positions, base_idx[c]]
            elif c in ext_idx and ext_mat is not None:
                X[:, j] = ext_mat[positions, ext_idx[c]]
            else:
                raise RuntimeError(f"Feature {c} missing from loaded feature matrices.")
        return X

    # Stress/calm years from market data (mean VIX), not model performance.
    eval_fold_path = os.path.join(eval_dir, f"metrics_by_fold_q{qtag}.csv")
    if not os.path.exists(eval_fold_path):
        raise SystemExit(f"Missing tree evaluation metrics: {eval_fold_path}")
    stress_years, calm_years = market_stress_calm_years(all_years, n=3)
    print(f"Stress years={stress_years}, calm years={calm_years}")

    # Deterministic sampled rows per test year, shared across models/feature sets.
    sampled_pos = {}
    for yr in all_years:
        pos_year = np.flatnonzero(year_arr == int(yr))
        if pos_year.size == 0:
            raise RuntimeError(f"No rows found for test year {yr}")
        rng = np.random.default_rng(int(random_state) + int(yr))
        n_take = min(int(sample_per_fold), int(pos_year.size))
        chosen = rng.choice(pos_year.size, size=n_take, replace=False)
        sampled_pos[int(yr)] = np.sort(pos_year[chosen])

    # Built-in importance aggregation.
    imp_path = os.path.join(model_dir, f"feature_importance_q{qtag}.csv")
    builtin_by_model, builtin_ok = _load_importance_file(
        imp_path, feature_sets, models, feature_cols
    )
    if not builtin_ok:
        print(f"Warning: built-in importance file missing or malformed: {imp_path}")

    all_sum_abs = {}
    all_sum_shap = {}
    all_n = {}
    group_sum_abs = {}
    group_n = {}
    fold_rows = []
    dep_samples = {}
    additivity_max = 0.0
    model_files_loaded = 0
    expected_fold_models = len(all_years) * len(feature_sets) * len(models)
    checks = []

    def add_check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    t0 = time.time()
    for yr in all_years:
        pos = sampled_pos[int(yr)]
        n_fold = int(pos.size)
        print(f"  year {yr}: sampled_rows={n_fold}")
        X_by_fs = {fs: make_X(fs, pos) for fs in feature_sets}
        group = "stress" if yr in stress_years else ("calm" if yr in calm_years else None)
        for fs in feature_sets:
            X = X_by_fs[fs]
            cols = feature_cols[fs]
            key = (fs,)
            for m in models:
                model_path = os.path.join(
                    model_dir, "models", f"{fs}_{m}_year{int(yr)}.joblib"
                )
                if not os.path.exists(model_path):
                    raise SystemExit(f"Missing fitted model: {model_path}")
                fitted = joblib.load(model_path)
                n_model_features = getattr(fitted, "n_features_in_", None)
                if n_model_features is None and m == "xgboost":
                    n_model_features = fitted.get_booster().num_features()
                if n_model_features is not None and int(n_model_features) != X.shape[1]:
                    raise RuntimeError(
                        f"Model feature count mismatch {model_path}: "
                        f"{n_model_features} vs {X.shape[1]}"
                    )
                contrib, add_err = _compute_contributions(fitted, m, X)
                additivity_max = max(additivity_max, add_err)
                model_files_loaded += 1
                abs_c = np.abs(contrib[:, :-1])
                signed_c = contrib[:, :-1]
                k = (fs, m)
                if k not in all_sum_abs:
                    all_sum_abs[k] = np.zeros(len(cols), dtype=np.float64)
                    all_sum_shap[k] = np.zeros(len(cols), dtype=np.float64)
                    all_n[k] = 0
                all_sum_abs[k] += abs_c.sum(axis=0)
                all_sum_shap[k] += signed_c.sum(axis=0)
                all_n[k] += n_fold
                if group is not None:
                    gk = (fs, m, group)
                    if gk not in group_sum_abs:
                        group_sum_abs[gk] = np.zeros(len(cols), dtype=np.float64)
                        group_n[gk] = 0
                    group_sum_abs[gk] += abs_c.sum(axis=0)
                    group_n[gk] += n_fold
                mean_abs_fold = abs_c.mean(axis=0)
                for j, c in enumerate(cols):
                    fold_rows.append({
                        "feature_set": fs,
                        "model": m,
                        "year": int(yr),
                        "feature": c,
                        "family": feature_family(c),
                        "mean_abs_shap": float(mean_abs_fold[j]),
                        "n_sampled_rows": n_fold,
                    })
                n_dep = min(int(dependence_sample_per_fold), n_fold)
                if n_dep > 0:
                    dep_samples.setdefault(k, []).append(
                        (
                            int(yr),
                            X[:n_dep].copy(),
                            contrib[:n_dep, :-1].astype(np.float32).copy(),
                        )
                    )
                del fitted, contrib, abs_c, signed_c
        del X_by_fs
        print(f"    done year {yr} in {time.time() - t0:.1f}s")

    # ---------------- Feature table ----------------
    feature_rows = []
    for fs in feature_sets:
        cols = feature_cols[fs]
        for m in models:
            k = (fs, m)
            n = max(1, int(all_n.get(k, 0)))
            mean_abs = all_sum_abs[k] / n
            mean_shap = all_sum_shap[k] / n
            total_abs = float(mean_abs.sum())
            share = mean_abs / total_abs if total_abs > 0 else np.zeros_like(mean_abs)
            built = builtin_by_model.get(k, pd.Series(index=cols, dtype=float))
            bvals = np.asarray(
                [float(built.get(c, np.nan)) for c in cols], dtype=float
            )
            bsum = np.nansum(bvals)
            bshare = bvals / bsum if bsum > 0 else np.full(len(cols), np.nan)
            for j, c in enumerate(cols):
                feature_rows.append({
                    "feature_set": fs,
                    "model": m,
                    "feature": c,
                    "family": feature_family(c),
                    "mean_abs_shap": float(mean_abs[j]),
                    "mean_shap": float(mean_shap[j]),
                    "share_of_total_abs_shap": float(share[j]),
                    "builtin_mean_importance": float(bvals[j]),
                    "builtin_share": float(bshare[j]),
                    "n_sampled_rows": int(n),
                    "n_folds": int(len(all_years)),
                })
    feature_df = pd.DataFrame(feature_rows)
    feature_df["shap_rank"] = feature_df.groupby(["feature_set", "model"])[
        "mean_abs_shap"
    ].rank(ascending=False, method="min").astype(int)
    feature_df["builtin_rank"] = feature_df.groupby(["feature_set", "model"])[
        "builtin_mean_importance"
    ].rank(ascending=False, method="min").astype(int)

    # ---------------- Family table ----------------
    fam_parts = []
    for fs in feature_sets:
        for m in models:
            sub_fam = feature_df[
                feature_df["feature_set"].eq(fs) & feature_df["model"].eq(m)
            ]
            agg = sub_fam.groupby("family", as_index=False).agg(
                mean_abs_shap=("mean_abs_shap", "sum"),
                builtin_mean_importance=("builtin_mean_importance", "sum"),
                n_features=("feature", "nunique"),
            ).set_index("family").reindex(FAMILY_ORDER).reset_index()
            agg["n_features"] = agg["n_features"].fillna(0).astype(int)
            agg["mean_abs_shap"] = pd.to_numeric(
                agg["mean_abs_shap"], errors="coerce"
            ).fillna(0.0)
            agg["builtin_mean_importance"] = pd.to_numeric(
                agg["builtin_mean_importance"], errors="coerce"
            ).fillna(0.0)
            agg["feature_set"] = fs
            agg["model"] = m
            tot = float(agg["mean_abs_shap"].sum())
            agg["share"] = agg["mean_abs_shap"] / tot if tot > 0 else 0.0
            btot = float(agg["builtin_mean_importance"].sum())
            agg["builtin_share"] = (
                agg["builtin_mean_importance"] / btot if btot > 0 else np.nan
            )
            fam_parts.append(agg)
    fam = pd.concat(fam_parts, ignore_index=True)[
        [
            "feature_set", "model", "family", "n_features", "mean_abs_shap",
            "share", "builtin_mean_importance", "builtin_share",
        ]
    ]
    fam = fam.sort_values(
        ["feature_set", "model", "mean_abs_shap"], ascending=[True, True, False]
    ).reset_index(drop=True)

    # ---------------- Fold stability and built-in agreement ----------------
    fold_df = pd.DataFrame(fold_rows)
    stability_rows = []
    for fs in feature_sets:
        cols = feature_cols[fs]
        for m in models:
            sub_f = fold_df[
                fold_df["feature_set"].eq(fs) & fold_df["model"].eq(m)
            ]
            piv = sub_f.pivot(index="year", columns="feature", values="mean_abs_shap")
            piv = piv.reindex(columns=cols)
            years_present = [int(y) for y in piv.index.tolist()]
            pair_corrs = []
            top10_sets = []
            for i in range(len(years_present)):
                v = piv.loc[years_present[i]].to_numpy(dtype=float)
                top10_sets.append(set(np.asarray(cols)[np.argsort(-np.nan_to_num(v))[:10]].tolist()))
                for j in range(i + 1, len(years_present)):
                    w = piv.loc[years_present[j]].to_numpy(dtype=float)
                    r = _spearman(v, w)
                    if np.isfinite(r):
                        pair_corrs.append(r)
            # Top-10 overlap across all fold pairs.
            overlaps = []
            for i in range(len(top10_sets)):
                for j in range(i + 1, len(top10_sets)):
                    overlaps.append(len(top10_sets[i] & top10_sets[j]) / 10.0)
            feat_sub = feature_df[
                feature_df["feature_set"].eq(fs) & feature_df["model"].eq(m)
            ]
            shap_vals = feat_sub["mean_abs_shap"].to_numpy(dtype=float)
            built_vals = feat_sub["builtin_mean_importance"].to_numpy(dtype=float)
            agree_rho = _spearman(shap_vals, built_vals)
            s_top = set(feat_sub.sort_values("mean_abs_shap", ascending=False).head(10)["feature"].tolist())
            b_top = set(feat_sub.sort_values("builtin_mean_importance", ascending=False).head(10)["feature"].tolist())
            stability_rows.append({
                "feature_set": fs,
                "model": m,
                "n_folds": len(years_present),
                "fold_spearman_mean": float(np.mean(pair_corrs)) if pair_corrs else np.nan,
                "fold_spearman_min": float(np.min(pair_corrs)) if pair_corrs else np.nan,
                "fold_top10_overlap_mean": float(np.mean(overlaps)) if overlaps else np.nan,
                "builtin_vs_shap_spearman": agree_rho,
                "builtin_vs_shap_top10_overlap": len(s_top & b_top) / 10.0,
                "builtin_vs_shap_top10_overlap_count": len(s_top & b_top),
                "total_mean_abs_shap": float(np.sum(shap_vals)),
                "total_builtin_importance": float(np.nansum(built_vals)),
            })
    stability_df = pd.DataFrame(stability_rows)

    # ---------------- Stress vs calm ----------------
    sc_family_rows = []
    sc_feature_rows = []
    for fs in feature_sets:
        cols = feature_cols[fs]
        for m in models:
            for group in ("all", "stress", "calm"):
                if group == "all":
                    mean_abs = all_sum_abs[(fs, m)] / max(1, int(all_n[(fs, m)]))
                    n_group = int(all_n[(fs, m)])
                else:
                    gk = (fs, m, group)
                    if gk not in group_sum_abs:
                        continue
                    mean_abs = group_sum_abs[gk] / max(1, int(group_n[gk]))
                    n_group = int(group_n[gk])
                total = float(mean_abs.sum())
                for fam_name in FAMILY_ORDER:
                    idx = [j for j, c in enumerate(cols) if feature_family(c) == fam_name]
                    if not idx:
                        continue
                    val = float(mean_abs[idx].sum())
                    sc_family_rows.append({
                        "feature_set": fs,
                        "model": m,
                        "group": group,
                        "family": fam_name,
                        "n_features": len(idx),
                        "mean_abs_shap": val,
                        "share": val / total if total > 0 else np.nan,
                        "total_mean_abs_shap_per_row": total,
                        "n_sampled_rows": n_group,
                    })
            for group in ("stress", "calm"):
                gk = (fs, m, group)
                if gk not in group_sum_abs:
                    continue
                mean_abs = group_sum_abs[gk] / max(1, int(group_n[gk]))
                for j, c in enumerate(cols):
                    sc_feature_rows.append({
                        "feature_set": fs,
                        "model": m,
                        "group": group,
                        "feature": c,
                        "family": feature_family(c),
                        "mean_abs_shap": float(mean_abs[j]),
                        "n_sampled_rows": int(group_n[gk]),
                    })
    sc_family_df = pd.DataFrame(sc_family_rows)
    sc_feature_df = pd.DataFrame(sc_feature_rows)
    if not sc_feature_df.empty:
        piv = sc_feature_df.pivot_table(
            index=["feature_set", "model", "feature", "family"],
            columns="group", values="mean_abs_shap", aggfunc="first",
        ).reset_index()
        piv.columns.name = None
        if "stress" in piv.columns and "calm" in piv.columns:
            piv["stress_minus_calm"] = piv["stress"] - piv["calm"]
            piv["stress_over_calm"] = np.where(
                piv["calm"].abs() > 1e-15, piv["stress"] / piv["calm"], np.nan
            )
            piv = piv.rename(columns={
                "stress": "stress_mean_abs_shap",
                "calm": "calm_mean_abs_shap",
            })
            sc_feature_df = piv

    # ---------------- Save outputs ----------------
    outputs = {
        "feature_importance": os.path.join(
            output_dir, f"shap_feature_importance_q{qtag}.csv"
        ),
        "family_importance": os.path.join(
            output_dir, f"shap_family_importance_q{qtag}.csv"
        ),
        "fold_importance": os.path.join(
            output_dir, f"shap_importance_by_fold_q{qtag}.csv"
        ),
        "stress_calm_family": os.path.join(
            output_dir, f"shap_stress_calm_family_q{qtag}.csv"
        ),
        "stress_calm_feature": os.path.join(
            output_dir, f"shap_stress_calm_feature_q{qtag}.csv"
        ),
        "stability_agreement": os.path.join(
            output_dir, f"shap_stability_and_agreement_q{qtag}.csv"
        ),
        "top20": os.path.join(output_dir, f"shap_top20_features_q{qtag}.csv"),
        "dependence_sample": os.path.join(
            output_dir, f"shap_dependence_sample_q{qtag}.csv"
        ),
        "summary": os.path.join(output_dir, f"shap_interpretability_summary_q{qtag}.md"),
        "checks": os.path.join(output_dir, f"validation_checks_q{qtag}.txt"),
        "manifest": os.path.join(output_dir, f"interpretability_manifest_q{qtag}.json"),
        "plots": {
            "top20": os.path.join(plots_dir, f"top20_shap_q{qtag}.png"),
            "family_share": os.path.join(plots_dir, f"family_shap_share_q{qtag}.png"),
            "stress_calm": os.path.join(plots_dir, f"stress_calm_family_share_q{qtag}.png"),
            "dependence": os.path.join(plots_dir, f"dependence_top_features_q{qtag}.png"),
            "builtin_vs_shap": os.path.join(plots_dir, f"builtin_vs_shap_family_share_q{qtag}.png"),
        },
    }
    feature_df.to_csv(outputs["feature_importance"], index=False)
    top20_df = feature_df[feature_df["shap_rank"] <= 20].sort_values(
        ["feature_set", "model", "shap_rank"]
    )
    top20_df.to_csv(outputs["top20"], index=False)
    fam.to_csv(outputs["family_importance"], index=False)
    fold_df.to_csv(outputs["fold_importance"], index=False)
    sc_family_df.to_csv(outputs["stress_calm_family"], index=False)
    sc_feature_df.to_csv(outputs["stress_calm_feature"], index=False)
    stability_df.to_csv(outputs["stability_agreement"], index=False)

    dep_rows = []
    for fs in feature_sets:
        for m in models:
            top_feats = feature_df[
                feature_df["feature_set"].eq(fs) & feature_df["model"].eq(m)
            ].sort_values("shap_rank").head(4)["feature"].tolist()
            for feat in top_feats:
                idx = feature_cols[fs].index(feat)
                fam_name = feature_family(feat)
                for yr, Xs, Cs in dep_samples.get((fs, m), []):
                    vals = Xs[:, idx].astype(float)
                    shv = Cs[:, idx].astype(float)
                    n_dep_rows = len(vals)
                    dep_rows.append(pd.DataFrame({
                        "feature_set": fs,
                        "model": m,
                        "year": np.full(n_dep_rows, int(yr), dtype=np.int32),
                        "feature": feat,
                        "family": fam_name,
                        "feature_value": vals,
                        "shap_value": shv,
                    }))
    dep_df = (
        pd.concat(dep_rows, ignore_index=True) if dep_rows
        else pd.DataFrame(columns=[
            "feature_set", "model", "year", "feature", "family",
            "feature_value", "shap_value",
        ])
    )
    dep_df.to_csv(outputs["dependence_sample"], index=False)

    _plot_top20(feature_df, feature_sets, models, outputs["plots"]["top20"], qtag)
    _plot_family_share(fam, feature_sets, models, outputs["plots"]["family_share"], qtag)
    _plot_stress_calm(sc_family_df, feature_sets, models, outputs["plots"]["stress_calm"], qtag)
    _plot_dependence(
        dep_samples, feature_df, feature_cols, feature_sets, models,
        outputs["plots"]["dependence"], qtag,
    )
    _plot_builtin_vs_shap(feature_df, feature_sets, models, outputs["plots"]["builtin_vs_shap"], qtag)

    # ---------------- Validation checks ----------------
    add_check(
        "model_files_loaded",
        model_files_loaded == expected_fold_models and expected_fold_models > 0,
        f"loaded={model_files_loaded}, expected={expected_fold_models}",
    )
    add_check(
        "shap_additivity",
        np.isfinite(additivity_max) and additivity_max < 1e-3,
        f"max_abs_error={additivity_max:.3e}",
    )
    add_check(
        "all_features_mapped_to_family",
        not feature_df["family"].eq("other").any(),
        f"unmapped={sorted(feature_df.loc[feature_df['family'].eq('other'), 'feature'].unique().tolist())[:10]}",
    )
    add_check(
        "target_window_not_used",
        len(leaky) == 0 and tree_manifest.get("target_window_used_for_features") is False,
        f"leaky={leaky[:5]}",
    )
    add_check(
        "feature_importance_finite",
        np.isfinite(feature_df["mean_abs_shap"]).all()
        and (feature_df["mean_abs_shap"] >= 0).all()
        and len(feature_df) == sum(len(feature_cols[fs]) for fs in feature_sets) * len(models),
        f"rows={len(feature_df)}",
    )
    add_check(
        "stress_calm_groups_present",
        set(["stress", "calm"]).issubset(set(sc_family_df["group"]))
        and len(stress_years) > 0 and len(calm_years) > 0,
        f"stress_years={stress_years}, calm_years={calm_years}",
    )
    add_check(
        "fold_stability_computed",
        stability_df["fold_spearman_mean"].notna().all()
        and (stability_df["n_folds"] == len(all_years)).all(),
        f"rows={len(stability_df)}",
    )
    fam_totals = fam.groupby(["feature_set", "model"])["share"].sum()
    fam_buckets = fam.groupby(["feature_set", "model"])["family"].nunique()
    add_check(
        "six_family_buckets_and_shares",
        bool(
            (fam_buckets == len(FAMILY_ORDER)).all()
            and np.allclose(fam_totals.to_numpy(dtype=float), 1.0, atol=1e-9)
        ),
        f"buckets={sorted(fam_buckets.unique().tolist())}, share_sums={fam_totals.round(6).unique().tolist()}",
    )
    add_check(
        "tables_and_plots_written",
        all(os.path.exists(p) for p in [
            outputs["feature_importance"], outputs["top20"],
            outputs["family_importance"], outputs["fold_importance"],
            outputs["stress_calm_family"], outputs["stress_calm_feature"],
            outputs["stability_agreement"], outputs["dependence_sample"],
        ]) and all(os.path.exists(p) for p in outputs["plots"].values()),
        "tables and plots written",
    )

    # ---------------- Summary Markdown ----------------
    lines = []
    lines.append(
        f"# {experiment_label} tree-model interpretability "
        f"(q={qtag}, w{source_w}->w{target_w}, h={horizon})"
    )
    lines.append("")
    lines.append(
        "Exact TreeSHAP contributions were computed from the saved LOYO fold "
        "models on deterministic held-out row samples (up to "
        f"{sample_per_fold} rows per fold; dependence plots use up to "
        f"{dependence_sample_per_fold} rows per fold). Contributions are in "
        "log-odds (margin) space. Sampled rows are shared across all models "
        "within a fold. No target-window feature is used."
    )
    lines.append("")
    lines.append(f"- Stress years (highest mean VIX): {stress_years}")
    lines.append(f"- Calm years (lowest mean VIX): {calm_years}")
    lines.append(f"- Models: {', '.join(f'{fs}/{m}' for fs in feature_sets for m in models)}")
    lines.append(f"- Sampled rows per model: {int(all_n[(feature_sets[0], models[0])])}")
    lines.append("")
    lines.append("## Top 10 features by mean |SHAP|")
    lines.append("")
    for fs in feature_sets:
        for m in models:
            sub = feature_df[
                feature_df["feature_set"].eq(fs) & feature_df["model"].eq(m)
            ].sort_values("mean_abs_shap", ascending=False).head(10)
            lines.append(f"### {fs} / {m}")
            lines.append("")
            lines.append("| rank | feature | family | mean \\|SHAP\\| | share | built-in rank |")
            lines.append("|---:|---|---|---:|---:|---:|")
            for _, r in sub.iterrows():
                lines.append(
                    f"| {int(r['shap_rank'])} | {r['feature']} | {r['family']} | "
                    f"{fmt(r['mean_abs_shap'])} | {fmt(r['share_of_total_abs_shap'])} | "
                    f"{int(r['builtin_rank'])} |"
                )
            lines.append("")
    lines.append("## Feature-family SHAP shares")
    lines.append("")
    lines.append("| feature_set | model | family | n_features | mean \\|SHAP\\| | SHAP share | built-in share |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for _, r in fam.iterrows():
        lines.append(
            f"| {r['feature_set']} | {r['model']} | {r['family']} | "
            f"{int(r['n_features'])} | {fmt(r['mean_abs_shap'])} | "
            f"{fmt(r['share'])} | {fmt(r['builtin_share'])} |"
        )
    lines.append("")
    lines.append("## Stress vs calm family shares")
    lines.append("")
    lines.append("| feature_set | model | family | stress share | calm share | stress - calm |")
    lines.append("|---|---|---|---:|---:|---:|")
    if not sc_family_df.empty:
        for fs in feature_sets:
            for m in models:
                sub = sc_family_df[
                    sc_family_df["feature_set"].eq(fs) & sc_family_df["model"].eq(m)
                ]
                fams = [f for f in FAMILY_ORDER if f in set(sub["family"])]
                for f in fams:
                    s = sub[sub["family"].eq(f) & sub["group"].eq("stress")]["share"]
                    c = sub[sub["family"].eq(f) & sub["group"].eq("calm")]["share"]
                    sv = float(s.iloc[0]) if not s.empty else np.nan
                    cv = float(c.iloc[0]) if not c.empty else np.nan
                    lines.append(
                        f"| {fs} | {m} | {f} | {fmt(sv)} | {fmt(cv)} | {fmt(sv - cv)} |"
                    )
    lines.append("")
    lines.append("## Fold stability and built-in importance agreement")
    lines.append("")
    lines.append(
        "| feature_set | model | folds | fold Spearman mean | fold Spearman min | "
        "fold top-10 overlap | built-in vs SHAP Spearman | built-in vs SHAP top-10 overlap |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for _, r in stability_df.iterrows():
        lines.append(
            f"| {r['feature_set']} | {r['model']} | {int(r['n_folds'])} | "
            f"{fmt(r['fold_spearman_mean'], 3)} | {fmt(r['fold_spearman_min'], 3)} | "
            f"{fmt(r['fold_top10_overlap_mean'], 3)} | "
            f"{fmt(r['builtin_vs_shap_spearman'], 3)} | "
            f"{fmt(r['builtin_vs_shap_top10_overlap'], 3)} |"
        )
    lines.append("")
    lines.append("## Plots")
    lines.append("")
    rel = lambda p: os.path.relpath(p, output_dir).replace(os.sep, "/")
    lines.append(f"- `{rel(outputs['plots']['top20'])}`")
    lines.append(f"- `{rel(outputs['plots']['family_share'])}`")
    lines.append(f"- `{rel(outputs['plots']['stress_calm'])}`")
    lines.append(f"- `{rel(outputs['plots']['dependence'])}`")
    lines.append(f"- `{rel(outputs['plots']['builtin_vs_shap'])}`")
    lines.append("")
    lines.append("## Tables")
    lines.append("")
    lines.append(f"- `{rel(outputs['feature_importance'])}`")
    lines.append(f"- `{rel(outputs['top20'])}`")
    lines.append(f"- `{rel(outputs['family_importance'])}`")
    lines.append(f"- `{rel(outputs['fold_importance'])}`")
    lines.append(f"- `{rel(outputs['stress_calm_family'])}`")
    lines.append(f"- `{rel(outputs['stress_calm_feature'])}`")
    lines.append(f"- `{rel(outputs['stability_agreement'])}`")
    lines.append(f"- `{rel(outputs['dependence_sample'])}`")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- TreeSHAP values are exact for the saved LightGBM/XGBoost trees on the "
        "sampled held-out rows; additivity was verified against the model raw margin."
    )
    lines.append(
        "- Feature families: source topology, temporal dynamics, cross-window "
        "state, graph summaries, market controls."
    )
    lines.append(
        "- Stress/calm groups use market data: the three highest and lowest "
        "mean-VIX years in the sample; shares normalize each group's total "
        "mean |SHAP|."
    )
    with open(outputs["summary"], "w") as f:
        f.write("\n".join(lines) + "\n")
    add_check(
        "summary_written",
        os.path.exists(outputs["summary"]),
        f"summary={os.path.basename(outputs['summary'])}",
    )

    # Write validation checks.
    n_pass = sum(1 for _, ok, _ in checks if ok)
    check_lines = [
        f"{experiment_label} interpretability validation checks "
        f"(q={qtag}, w{source_w}->w{target_w}, h={horizon})",
        "=" * 78,
    ]
    for name, ok, detail in checks:
        check_lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    check_lines.append("-" * 78)
    check_lines.append(f"{n_pass}/{len(checks)} checks passed.")
    with open(outputs["checks"], "w") as f:
        f.write("\n".join(check_lines) + "\n")

    manifest = {
        "experiment": experiment_label,
        "task": "persistence",
        "q": q,
        "source_w": int(source_w),
        "target_w": int(target_w),
        "horizon": int(horizon),
        "shap_method": "exact TreeSHAP via LightGBM pred_contrib and XGBoost pred_contribs",
        "contributions_scale": "log_odds_margin",
        "sampling": "uniform without replacement within each LOYO test year; same row sample across models within a fold",
        "sample_per_fold": int(sample_per_fold),
        "dependence_sample_per_fold": int(dependence_sample_per_fold),
        "random_state": int(random_state),
        "sample_seed_formula": "random_state + test_year",
        "years": all_years,
        "feature_sets": feature_sets,
        "models": models,
        "n_sampled_rows_per_model": {
            f"{fs}/{m}": int(all_n[(fs, m)]) for fs in feature_sets for m in models
        },
        "stress_years": stress_years,
        "calm_years": calm_years,
        "model_dir": model_dir,
        "baseline_feature_table": base_path,
        "extended_feature_table": ext_path,
        "evaluation_dir": eval_dir,
        "builtin_importance_available": bool(builtin_ok),
        "additivity_max_abs_error": float(additivity_max),
        "feature_families": {
            "source_topology": "source-window topology and source pair attributes",
            "temporal_dynamics": "strictly earlier-day source-pair dynamics",
            "cross_window_state": "same-day non-target cross-window edge/graph summaries",
            "graph_summaries": "source-window graph summary statistics",
            "market_controls": "market control features",
        },
        "outputs": {k: v for k, v in outputs.items() if k != "plots"},
        "plots": outputs["plots"],
        "validation_checks": [
            {"name": n, "pass": bool(ok), "detail": d} for n, ok, d in checks
        ],
        "seconds_total": round(time.time() - t0, 2),
    }
    with open(outputs["manifest"], "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n".join(check_lines))
    print(f"Saved summary: {outputs['summary']}")
    print(f"{experiment_label} interpretability complete in {time.time() - t0:.1f}s")
    return {
        "feature_importance": feature_df,
        "family_importance": fam,
        "stability": stability_df,
        "stress_calm_family": sc_family_df,
        "outputs": outputs,
        "checks": checks,
    }
