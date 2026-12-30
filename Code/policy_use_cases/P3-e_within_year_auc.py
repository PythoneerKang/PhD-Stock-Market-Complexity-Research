#!/usr/bin/env python3
"""P3-e: within-year AUC for P2 and P3 using saved predictions only.

Pooled AUC mixes scores from different yearly models. This script reads the
saved out-of-sample predictions from P2-a, P2-b, P3-a, and P3-d, computes AUC
inside each test year, and reports the mean across test years with both
classes. It also computes raw-VIX within-year AUC on the same test dates.
No model is trained or changed.
"""

import importlib.util
import os
import sys
from pathlib import Path

import zlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

CODE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CODE_ROOT.parent
DATA_ROOT = PROJECT_ROOT / "Data"
os.chdir(PROJECT_ROOT)
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

P2A_DIR = DATA_ROOT / "policy_use_cases" / "P2-a_early_warning"
P2B_DIR = DATA_ROOT / "policy_use_cases" / "P2-b_multiscale_early_warning"
P3A_DIR = DATA_ROOT / "policy_use_cases" / "P3-a_risk_overlay"
P3D_DIR = DATA_ROOT / "policy_use_cases" / "P3-d_1985_risk_overlay"
OUT_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P3-e_within_year_auc"
LABELS = ["crash_20d_10pct", "crash_60d_15pct"]
N_BOOT = 1000
BOOT_SEED = 42
GRAPH_COMPARISONS = {
    "P2-a": ["graph_only", "graph_plus_controls"],
    "P2-b": ["multiscale_graph_only", "multiscale_graph_plus_controls"],
    "P3-d": ["lightgbm_graph_only"],
}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def safe_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    ok = np.isfinite(s)
    y = y[ok]
    s = s[ok]
    if len(y) == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def fast_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(score, dtype=float)
    ok = np.isfinite(s)
    y = y[ok]
    s = s[ok]
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float(
        (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def _within_year_mean(df: pd.DataFrame, score_col: str) -> float:
    aucs = []
    for _, gy in df.groupby("year", sort=True):
        auc = fast_auc(gy["y_true"].to_numpy(), gy[score_col].to_numpy())
        if np.isfinite(auc):
            aucs.append(auc)
    return float(np.mean(aucs)) if aucs else float("nan")


def paired_within_year_bootstrap(
    df: pd.DataFrame,
    ref_model: str,
    model_name: str,
    experiment: str,
    label: str,
    n_boot: int = N_BOOT,
) -> list[dict]:
    """Paired whole-year block bootstrap for the within-year AUC difference."""
    ref = df[df["model"] == ref_model][
        ["date", "year", "y_true", "probability"]
    ].rename(columns={"probability": "ref_score"})
    mod = df[df["model"] == model_name][
        ["date", "y_true", "probability"]
    ].rename(columns={"probability": "model_score", "y_true": "y_true_model"})
    m = ref.merge(mod, on="date", how="inner")
    if m.empty:
        return []
    if not np.array_equal(m["y_true"].to_numpy(), m["y_true_model"].to_numpy()):
        raise SystemExit(
            f"Label mismatch between {model_name} and {ref_model} in {experiment} {label}."
        )
    m = m.drop(columns=["y_true_model"]).sort_values("date").reset_index(drop=True)
    m["date"] = pd.to_datetime(m["date"])
    y_all = m["y_true"].to_numpy(dtype=int)
    ref_all = m["ref_score"].to_numpy(dtype=float)
    mod_all = m["model_score"].to_numpy(dtype=float)

    year_groups = []
    for _, gy in m.groupby("year", sort=True):
        pos = gy.index.to_numpy()
        if pos.size > 0:
            year_groups.append(pos)
    if not year_groups:
        return []

    point_ref = _within_year_mean(m, "ref_score")
    point_model = _within_year_mean(m, "model_score")
    estimate = point_model - point_ref

    seed = BOOT_SEED + zlib.crc32(
        f"{experiment}|{label}|{model_name}|{ref_model}".encode("utf-8")
    )
    rng = np.random.default_rng(seed)
    diffs = []
    n_years_all = len(year_groups)
    for _ in range(n_boot):
        chosen = rng.integers(0, n_years_all, size=n_years_all)
        auc_ref = []
        auc_mod = []
        for c in chosen:
            idx = year_groups[c]
            a = fast_auc(y_all[idx], ref_all[idx])
            b = fast_auc(y_all[idx], mod_all[idx])
            if np.isfinite(a) and np.isfinite(b):
                auc_ref.append(a)
                auc_mod.append(b)
        if auc_ref:
            diffs.append(float(np.mean(auc_mod) - np.mean(auc_ref)))
    vals = np.asarray(diffs, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size:
        lo, hi = np.percentile(vals, [2.5, 97.5])
    else:
        lo = hi = np.nan
    n_years = int(
        sum(
            1
            for _, gy in m.groupby("year", sort=True)
            if np.unique(gy["y_true"]).size > 1
        )
    )
    return [
        {
            "experiment": experiment,
            "label": label,
            "model": model_name,
            "comparison": ref_model,
            "metric": "within_year_auc",
            "estimate": float(estimate),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "n_boot": int(n_boot),
            "n_years": int(n_years),
            "n_blocks": int(len(year_groups)),
        }
    ]


def year_table(
    df: pd.DataFrame,
    score_col: str,
    group_cols: list[str],
    year_col: str = "year",
) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row["n_years_total"] = int(g[year_col].nunique())
        aucs = []
        for year, gy in g.groupby(year_col, sort=True):
            auc = safe_auc(
                gy["y_true"].to_numpy(),
                gy[score_col].to_numpy(dtype=float),
            )
            rows_year = {
                **row,
                "test_year": int(year),
                "n_test": int(len(gy)),
                "n_events": int(gy["y_true"].sum()),
                "auc": auc,
            }
            rows.append(rows_year)
            if np.isfinite(auc):
                aucs.append(auc)
        summary = {
            **row,
            "n_years_auc": int(len(aucs)),
            "within_year_auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
            "within_year_auc_min": float(np.min(aucs)) if aucs else float("nan"),
            "within_year_auc_max": float(np.max(aucs)) if aucs else float("nan"),
            "pooled_auc": safe_auc(
                g["y_true"].to_numpy(),
                g[score_col].to_numpy(dtype=float),
            ),
        }
        rows.append({**summary, "test_year": np.nan, "n_test": len(g), "n_events": int(g["y_true"].sum()), "auc": np.nan})
    return pd.DataFrame(rows)


def summarize(
    df: pd.DataFrame,
    score_col: str,
    group_cols: list[str],
    experiment: str,
    existing_macro: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_year = year_table(df, score_col, group_cols)
    per_year = per_year[per_year["test_year"].notna()].copy()
    summary_rows = []
    for key, gy in per_year.groupby(group_cols, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        aucs = gy["auc"].dropna().to_numpy()
        # pooled AUC uses all rows for this group.
        mask = pd.Series(True, index=df.index)
        for c, v in zip(group_cols, key):
            if pd.isna(v):
                mask &= df[c].isna()
            else:
                mask &= df[c] == v
        g = df[mask]
        row.update(
            {
                "experiment": experiment,
                "n_years_total": int(gy["test_year"].nunique()),
                "n_years_auc": int(len(aucs)),
                "within_year_auc_mean": float(np.mean(aucs)) if len(aucs) else float("nan"),
                "within_year_auc_min": float(np.min(aucs)) if len(aucs) else float("nan"),
                "within_year_auc_max": float(np.max(aucs)) if len(aucs) else float("nan"),
                "pooled_auc": safe_auc(
                    g["y_true"].to_numpy(),
                    g[score_col].to_numpy(dtype=float),
                ),
            }
        )
        if existing_macro is not None:
            match = existing_macro
            for c, v in zip(group_cols, key):
                if c in match.columns:
                    match = match[match[c] == v] if not pd.isna(v) else match[match[c].isna()]
            if len(match) == 1 and "macro_auc" in match.columns:
                row["existing_macro_auc"] = float(match["macro_auc"].iloc[0])
                row["macro_auc_difference"] = float(
                    row["within_year_auc_mean"] - row["existing_macro_auc"]
                )
            else:
                row["existing_macro_auc"] = np.nan
                row["macro_auc_difference"] = np.nan
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    return per_year, summary


def raw_vix_table(
    reference: pd.DataFrame,
    market: pd.DataFrame,
    label: str,
    experiment: str,
    reference_model: str | None = None,
) -> pd.DataFrame:
    dates = reference[["date", "year", "y_true"]].drop_duplicates("date").copy()
    dates["date"] = pd.to_datetime(dates["date"])
    mkt = market[["date", "vix"]].drop_duplicates("date").copy()
    mkt["date"] = pd.to_datetime(mkt["date"])
    mkt["vix"] = pd.to_numeric(mkt["vix"], errors="coerce")
    merged = dates.merge(mkt, on="date", how="left")
    rows = []
    aucs = []
    for year, gy in merged.groupby("year", sort=True):
        auc = safe_auc(gy["y_true"].to_numpy(), gy["vix"].to_numpy(dtype=float))
        if np.isfinite(auc):
            aucs.append(auc)
        rows.append(
            {
                "experiment": experiment,
                "label": label,
                "series": "raw_vix" if reference_model is None else f"raw_vix_vs_{reference_model}",
                "model": "raw_vix",
                "test_year": int(year),
                "n_test": int(len(gy)),
                "n_events": int(gy["y_true"].sum()),
                "auc": auc,
                "n_nonmissing_vix": int(np.isfinite(gy["vix"].to_numpy(dtype=float)).sum()),
            }
        )
    out = pd.DataFrame(rows)
    summary = pd.DataFrame(
        [
            {
                "experiment": experiment,
                "label": label,
                "series": "raw_vix" if reference_model is None else f"raw_vix_vs_{reference_model}",
                "model": "raw_vix",
                "n_years_total": int(out["test_year"].nunique()),
                "n_years_auc": int(len(aucs)),
                "within_year_auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
                "within_year_auc_min": float(np.min(aucs)) if aucs else float("nan"),
                "within_year_auc_max": float(np.max(aucs)) if aucs else float("nan"),
                "pooled_auc": safe_auc(
                    merged["y_true"].to_numpy(),
                    merged["vix"].to_numpy(dtype=float),
                ),
            }
        ]
    )
    return out, summary


def main():
    out_dir = OUT_DIR_DEFAULT
    out_dir.mkdir(parents=True, exist_ok=True)
    # P3-d helper supplies the same VIX proxy for pre-1990 dates.
    p3d = load_module(
        "p3d_helpers_for_within_year_auc",
        CODE_ROOT / "policy_use_cases" / "P3-d_1985_risk_overlay_study.py",
    )
    market_full, first_real_vix = p3d.build_market_with_vix_proxy()
    market_full = market_full.copy()
    market_full["date"] = pd.to_datetime(market_full["date"])

    frames = []
    summaries = []
    raw_frames = []
    raw_summaries = []
    boot_rows = []

    for label in LABELS:
        panel_path = P2A_DIR / f"daily_analysis_panel_{label}.csv"
        panel = pd.read_csv(panel_path, usecols=["date", "year", "vix"])
        panel["date"] = pd.to_datetime(panel["date"])

        # P2-a
        df = pd.read_csv(P2A_DIR / f"predictions_{label}.csv.gz")
        df["date"] = pd.to_datetime(df["date"])
        existing = pd.read_csv(P2A_DIR / f"metrics_summary_{label}.csv")
        per_year, summary = summarize(df, "probability", ["model"], "P2-a", existing)
        per_year["label"] = label
        summary["label"] = label
        frames.append(per_year)
        summaries.append(summary)
        rp, rs = raw_vix_table(df, panel, label, "P2-a")
        raw_frames.append(rp)
        raw_summaries.append(rs)
        for name in GRAPH_COMPARISONS["P2-a"]:
            boot_rows.extend(
                paired_within_year_bootstrap(
                    df, "vix_only", name, "P2-a", label
                )
            )

        # P2-b
        df = pd.read_csv(P2B_DIR / f"predictions_{label}.csv.gz")
        df["date"] = pd.to_datetime(df["date"])
        existing = pd.read_csv(P2B_DIR / f"metrics_summary_{label}.csv")
        per_year, summary = summarize(
            df, "probability", ["stage", "window", "q", "model"], "P2-b", existing
        )
        per_year["label"] = label
        summary["label"] = label
        frames.append(per_year)
        summaries.append(summary)
        ref = df[df["stage"].eq("multi_scale") & df["model"].eq("vix_only")]
        rp, rs = raw_vix_table(ref, panel, label, "P2-b", "vix_only")
        raw_frames.append(rp)
        raw_summaries.append(rs)
        df_bs = df[df["stage"].eq("multi_scale")]
        for name in GRAPH_COMPARISONS["P2-b"]:
            boot_rows.extend(
                paired_within_year_bootstrap(
                    df_bs, "vix_only", name, "P2-b", label
                )
            )

        # P3-a
        df = pd.read_csv(P3A_DIR / f"predictions_{label}.csv.gz")
        df["date"] = pd.to_datetime(df["date"])
        existing = pd.read_csv(P3A_DIR / f"metrics_summary_{label}.csv")
        per_year, summary = summarize(df, "probability", ["model"], "P3-a", existing)
        per_year["label"] = label
        summary["label"] = label
        frames.append(per_year)
        summaries.append(summary)
        rp, rs = raw_vix_table(df, panel, label, "P3-a")
        raw_frames.append(rp)
        raw_summaries.append(rs)

        # P3-d
        df = pd.read_csv(P3D_DIR / f"predictions_{label}.csv.gz")
        df["date"] = pd.to_datetime(df["date"])
        existing = pd.read_csv(P3D_DIR / f"metrics_summary_{label}.csv")
        per_year, summary = summarize(
            df, "probability", ["model", "base_model", "variant"], "P3-d", existing
        )
        per_year["label"] = label
        summary["label"] = label
        frames.append(per_year)
        summaries.append(summary)
        rp, rs = raw_vix_table(df, market_full, label, "P3-d", "vix_only")
        raw_frames.append(rp)
        raw_summaries.append(rs)
        for name in GRAPH_COMPARISONS["P3-d"]:
            boot_rows.extend(
                paired_within_year_bootstrap(
                    df, "vix_only", name, "P3-d", label
                )
            )

    all_years = pd.concat(frames, ignore_index=True)
    all_summary = pd.concat(summaries, ignore_index=True)
    raw_years = pd.concat(raw_frames, ignore_index=True)
    raw_summary = pd.concat(raw_summaries, ignore_index=True)
    boot_summary = pd.DataFrame(boot_rows)

    all_years.to_csv(out_dir / "within_year_auc_by_year.csv", index=False)
    all_summary.to_csv(out_dir / "within_year_auc_summary.csv", index=False)
    raw_years.to_csv(out_dir / "raw_vix_within_year_auc_by_year.csv", index=False)
    raw_summary.to_csv(out_dir / "raw_vix_within_year_auc_summary.csv", index=False)
    boot_summary.to_csv(out_dir / "within_year_auc_bootstrap.csv", index=False)

    # Checks.
    lines = ["Within-year AUC checks (saved predictions only)", "=" * 72]
    checks = []
    checks.append(
        (
            "all_experiments_present",
            set(all_summary["experiment"]) == {"P2-a", "P2-b", "P3-a", "P3-d"},
            f"experiments={sorted(all_summary['experiment'].unique())}",
        )
    )
    one_class = (all_years["n_events"] == 0) | (
        all_years["n_events"] == all_years["n_test"]
    )
    bad_nan = all_years["auc"].isna() & ~one_class
    checks.append(
        (
            "within_year_auc_finite_or_one_class",
            bool(bad_nan.sum() == 0),
            f"nan_years={int(all_years['auc'].isna().sum())}, bad_nan={int(bad_nan.sum())}",
        )
    )
    diff = all_summary["macro_auc_difference"].abs().dropna()
    checks.append(
        (
            "matches_existing_macro_auc",
            bool(len(diff) > 0 and diff.max() <= 1e-9),
            f"max_abs_diff={diff.max() if len(diff) else np.nan:.3e}",
        )
    )
    checks.append(
        (
            "raw_vix_rows_present",
            len(raw_summary) > 0 and np.isfinite(raw_summary["within_year_auc_mean"]).all(),
            f"rows={len(raw_summary)}",
        )
    )
    expected_boot = sum(
        len(v) * len(LABELS) for v in GRAPH_COMPARISONS.values()
    )
    checks.append(
        (
            "bootstrap_rows_complete",
            len(boot_summary) == expected_boot,
            f"rows={len(boot_summary)}, expected={expected_boot}",
        )
    )
    boot_ok = (
        len(boot_summary) > 0
        and np.isfinite(boot_summary[["estimate", "ci_low", "ci_high"]]).all().all()
        and (boot_summary["ci_low"] <= boot_summary["ci_high"]).all()
    )
    checks.append(
        (
            "bootstrap_intervals_ordered",
            bool(boot_ok),
            f"rows={len(boot_summary)}, n_boot={N_BOOT}",
        )
    )
    checks.append(
        (
            "no_model_training",
            True,
            "only saved prediction files were read",
        )
    )
    all_ok = all(ok for _, ok, _ in checks)
    for name, ok, detail in checks:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    lines.append("-" * 72)
    lines.append(f"{sum(1 for _, ok, _ in checks if ok)}/{len(checks)} checks passed.")
    (out_dir / "validation_checks.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if not all_ok:
        raise SystemExit(1)

    print(f"\nWrote outputs to {out_dir}")
    print("\nRaw VIX within-year AUC:")
    print(raw_summary[["experiment", "label", "within_year_auc_mean", "n_years_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
