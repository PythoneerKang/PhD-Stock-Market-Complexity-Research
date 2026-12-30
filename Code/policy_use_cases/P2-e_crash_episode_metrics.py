#!/usr/bin/env python3
"""P2-e: crash-episode detection, lead time, and false-alarm episodes.

This is a prediction study, not a causal policy evaluation.

The script uses saved P2-a, P2-d and P2-f predictions. It does not retrain any
model. It evaluates the saved alerts on the same labels and test dates as
P2-a and P2-d.

Definitions:
  - A crash trough is the date of minimum market wealth in the next h trading
    days after a test date with label=1.
  - Crash troughs within h trading days are merged into one crash episode.
    The episode crash date is the deepest trough in the merged group.
  - The episode warning window starts at the earliest test date with label=1
    in the h trading days up to and including the crash date, and ends on the
    crash date.
  - An episode is detected if the model has at least one alert on a day with
    label=1 inside its warning window. Lead time is the number of trading days
    from the first such alert to the crash date. A missed episode has no alert
    on a label=1 day in the window.
  - An alert episode is a run of consecutive test days with alert=True.
    A run that contains at least one label=1 day is a true alert episode.
    A run with no label=1 day is a false-alarm episode.
  - The chance baseline shifts each model's alerts by many random offsets.
    Each shift keeps the number of alert days and the alert-run lengths.

Outputs go to policy_use_cases/P2-e_crash_episode_metrics/:
  episodes_{label}.csv
  episode_detection_{label}.csv
  metrics_summary_{label}.csv
  chance_baseline_{label}.csv
  validation_checks_{label}.txt
"""

import argparse
import importlib.util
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

OUT_DIR_DEFAULT = DATA_ROOT / "policy_use_cases" / "P2-e_crash_episode_metrics"
SOURCES = {
    "p2a": DATA_ROOT / "policy_use_cases" / "P2-a_early_warning",
    "p2d": DATA_ROOT / "policy_use_cases" / "P2-d_graph_vs_vix_simple_corr",
    "p2f": DATA_ROOT / "policy_use_cases" / "P2-f_macro_early_warning",
}
DEFAULT_SOURCES = "p2a,p2d,p2f"


def load_p2a_module():
    path = CODE_ROOT / "policy_use_cases" / "P2-a_early_warning_model.py"
    if not path.exists():
        raise SystemExit(f"Missing P2-a module: {path}")
    spec = importlib.util.spec_from_file_location("p2a_helpers_for_p2e", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P2A = load_p2a_module()
LABELS = dict(P2A.LABELS)
LABEL_CHOICES = sorted(LABELS)


def parse_sources(text: str) -> list[str]:
    sources = [x.strip() for x in str(text).split(",") if x.strip()]
    bad = [s for s in sources if s not in SOURCES]
    if bad:
        raise SystemExit(f"Unknown source(s): {bad}. Choose from {sorted(SOURCES)}")
    if not sources:
        raise SystemExit("No sources selected.")
    return sources


def load_predictions(source: str, label_col: str) -> pd.DataFrame:
    path = SOURCES[source] / f"predictions_{label_col}.csv.gz"
    if not path.exists():
        raise SystemExit(f"Missing saved predictions: {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    needed = ["date", "model", "y_true", "probability", "alert"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns: {missing}")
    df = df.assign(
        alert=df["alert"].astype(bool),
        y_true=df["y_true"].astype(int),
    )
    return df


def build_market_episodes(
    market: pd.DataFrame,
    label_col: str,
    test_dates: pd.Series,
) -> pd.DataFrame:
    meta = LABELS[label_col]
    horizon = int(meta["horizon"])

    mkt = market.reset_index(drop=True).copy()
    mkt = mkt.assign(wealth=(1.0 + mkt["mkt_ret"]).cumprod())
    wealth = mkt["wealth"].to_numpy(dtype=float)
    label = mkt[label_col].fillna(0).astype(int).to_numpy()
    pos_by_date = {d: i for i, d in enumerate(mkt["date"])}

    test_positions = np.array(
        [pos_by_date[d] for d in pd.to_datetime(test_dates)], dtype=int
    )
    if len(test_positions) == 0:
        raise SystemExit("No test dates were found in the saved predictions.")

    trough_positions = []
    for i in test_positions:
        if label[i] != 1:
            continue
        end = min(len(mkt), i + 1 + horizon)
        if i + 1 >= end:
            continue
        fw = wealth[i + 1 : end]
        trough_positions.append(i + 1 + int(np.argmin(fw)))

    if not trough_positions:
        raise SystemExit(f"No crash troughs were found for {label_col}.")

    unique_troughs = sorted(set(trough_positions))
    clusters: list[list[int]] = []
    for tp in unique_troughs:
        if not clusters or tp - clusters[-1][-1] > horizon:
            clusters.append([tp])
        else:
            clusters[-1].append(tp)

    test_set = set(test_positions.tolist())
    rows = []
    for episode_id, cluster in enumerate(clusters, start=1):
        crash_pos = min(cluster, key=lambda p: wealth[p])
        candidates = [
            int(p)
            for p in test_positions
            if p in test_set
            and crash_pos - horizon <= p <= crash_pos
            and label[p] == 1
        ]
        if not candidates:
            raise AssertionError(
                f"Episode {episode_id} has no label=1 test day before the trough."
            )
        start_pos = min(candidates)
        n_test_days = int(
            np.sum(
                (test_positions >= start_pos) & (test_positions <= crash_pos)
            )
        )
        rows.append(
            {
                "episode_id": episode_id,
                "warning_start": mkt.loc[start_pos, "date"],
                "crash_date": mkt.loc[crash_pos, "date"],
                "n_test_days_in_window": n_test_days,
                "n_troughs_merged": int(len(cluster)),
                "warning_start_pos": start_pos,
                "crash_pos": crash_pos,
            }
        )

    return pd.DataFrame(rows)


def alert_runs_from_positions(
    alert_positions: np.ndarray,
) -> list[tuple[int, int, int]]:
    """Return runs of alert days as (start_pos, end_pos, length)."""
    positions = np.sort(np.unique(np.asarray(alert_positions, dtype=int)))
    runs: list[tuple[int, int, int]] = []
    start = None
    last = None
    for p in positions:
        p = int(p)
        if start is None:
            start = p
            last = p
        elif p == last + 1:
            last = p
        else:
            runs.append((start, last, last - start + 1))
            start = p
            last = p
    if start is not None:
        runs.append((start, last, last - start + 1))
    return runs


def evaluate_alerts(
    alert_positions: np.ndarray,
    episodes: pd.DataFrame,
    mkt: pd.DataFrame,
    label_col: str,
) -> tuple[list[dict], dict]:
    positions = np.sort(np.unique(np.asarray(alert_positions, dtype=int)))
    label_arr = mkt[label_col].fillna(0).astype(int).to_numpy()

    detection_rows = []
    for ep in episodes.itertuples(index=False):
        start_pos = int(ep.warning_start_pos)
        crash_pos = int(ep.crash_pos)
        in_window = positions[
            (positions >= start_pos) & (positions <= crash_pos)
        ]
        in_window = in_window[label_arr[in_window] == 1]
        detected = bool(len(in_window) > 0)
        if detected:
            first_pos = int(in_window.min())
            lead = crash_pos - first_pos
            first_alert = mkt.loc[first_pos, "date"]
        else:
            lead = np.nan
            first_alert = pd.NaT
        detection_rows.append(
            {
                "episode_id": int(ep.episode_id),
                "warning_start": ep.warning_start,
                "crash_date": ep.crash_date,
                "detected": detected,
                "first_alert_date": first_alert,
                "lead_time_days": lead,
            }
        )

    runs = alert_runs_from_positions(positions)
    n_true_runs = 0
    n_false_runs = 0
    false_days = 0
    false_lengths = []
    false_runs_with_label = 0
    for r_start, r_end, r_len in runs:
        run_has_label = bool(
            np.any(label_arr[int(r_start) : int(r_end) + 1] == 1)
        )
        if run_has_label:
            n_true_runs += 1
        else:
            n_false_runs += 1
            false_days += int(r_len)
            false_lengths.append(int(r_len))
            if np.any(label_arr[int(r_start) : int(r_end) + 1] == 1):
                false_runs_with_label += 1

    detected_leads = [
        int(r["lead_time_days"]) for r in detection_rows if r["detected"]
    ]
    n_episodes = len(detection_rows)
    n_detected = len(detected_leads)
    metrics = {
        "n_episodes": n_episodes,
        "detected_episodes": n_detected,
        "missed_episodes": n_episodes - n_detected,
        "detection_rate": n_detected / n_episodes if n_episodes else np.nan,
        "mean_lead_time_days": float(np.mean(detected_leads))
        if detected_leads
        else np.nan,
        "median_lead_time_days": float(np.median(detected_leads))
        if detected_leads
        else np.nan,
        "n_alert_days": int(len(positions)),
        "n_alert_episodes": len(runs),
        "n_true_alert_episodes": n_true_runs,
        "n_false_alarm_episodes": n_false_runs,
        "false_alarm_episode_rate": (
            n_false_runs / len(runs) if runs else np.nan
        ),
        "n_false_alarm_days": false_days,
        "median_false_alarm_length": float(np.median(false_lengths))
        if false_lengths
        else np.nan,
        "n_false_alarm_runs_with_label_1": false_runs_with_label,
    }
    return detection_rows, metrics


def evaluate_model(
    g: pd.DataFrame,
    episodes: pd.DataFrame,
    mkt: pd.DataFrame,
    label_col: str,
) -> tuple[list[dict], dict]:
    pos_by_date = {d: i for i, d in enumerate(mkt["date"])}
    g = g.sort_values("date")
    positions = np.array([pos_by_date[d] for d in g["date"]], dtype=int)
    alerts = g["alert"].to_numpy(dtype=bool)
    return evaluate_alerts(
        positions[alerts], episodes, mkt, label_col
    )


def run_chance_baseline(
    g: pd.DataFrame,
    episodes: pd.DataFrame,
    mkt: pd.DataFrame,
    label_col: str,
    repeats: int,
    min_shift: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Shift alerts by random offsets while keeping alert days and run lengths."""
    pos_by_date = {d: i for i, d in enumerate(mkt["date"])}
    g = g.sort_values("date")
    positions = np.array([pos_by_date[d] for d in g["date"]], dtype=int)
    alerts = g["alert"].to_numpy(dtype=bool)
    n_days = len(alerts)
    if n_days == 0:
        return pd.DataFrame()
    orig_lengths = sorted(
        r[2] for r in alert_runs_from_positions(positions[alerts])
    )
    low = int(min_shift) if n_days > 2 * int(min_shift) else 1
    high = n_days - low + 1
    if high <= low:
        low, high = 1, n_days + 1

    rows = []
    for repeat in range(1, int(repeats) + 1):
        last_metrics = None
        last_shift = 1
        preserved = False
        for _ in range(100):
            shift = int(rng.integers(low, high))
            shifted = np.roll(alerts, shift)
            shifted_positions = positions[shifted]
            lengths = sorted(
                r[2] for r in alert_runs_from_positions(shifted_positions)
            )
            last_shift = shift
            if lengths == orig_lengths:
                _, last_metrics = evaluate_alerts(
                    shifted_positions, episodes, mkt, label_col
                )
                preserved = True
                break
        if last_metrics is None:
            shifted = np.roll(alerts, last_shift)
            shifted_positions = positions[shifted]
            _, last_metrics = evaluate_alerts(
                shifted_positions, episodes, mkt, label_col
            )
        row = {
            "repeat": int(repeat),
            "shift_trading_days": int(last_shift),
            "run_lengths_preserved": bool(preserved),
        }
        row.update(last_metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="P2-e crash-episode detection, lead time, false alarms"
    )
    parser.add_argument(
        "--label-col",
        choices=LABEL_CHOICES,
        default="crash_60d_15pct",
    )
    parser.add_argument(
        "--sources",
        default=DEFAULT_SOURCES,
        help="Comma-separated saved prediction sources: p2a,p2d,p2f",
    )
    parser.add_argument(
        "--output-dir",
        default=str(OUT_DIR_DEFAULT.relative_to(PROJECT_ROOT)),
    )
    parser.add_argument("--chance-repeats", type=int, default=1000)
    parser.add_argument("--chance-min-shift", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.chance_repeats < 1:
        raise SystemExit("--chance-repeats must be at least 1.")
    if args.chance_min_shift < 1:
        raise SystemExit("--chance-min-shift must be at least 1.")

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    label_col = args.label_col
    sources = parse_sources(args.sources)
    output_files = {
        "episodes": out_dir / f"episodes_{label_col}.csv",
        "detection": out_dir / f"episode_detection_{label_col}.csv",
        "summary": out_dir / f"metrics_summary_{label_col}.csv",
        "chance": out_dir / f"chance_baseline_{label_col}.csv",
        "checks": out_dir / f"validation_checks_{label_col}.txt",
    }
    if not args.overwrite and any(p.exists() for p in output_files.values()):
        raise SystemExit(
            f"Outputs already exist in {out_dir}; use --overwrite to replace them."
        )

    preds_by_source = {}
    models_by_source = {}
    for source in sources:
        df = load_predictions(source, label_col)
        preds_by_source[source] = df
        models_by_source[source] = list(pd.unique(df["model"]))

    first_source = sources[0]
    test_dates = (
        preds_by_source[first_source][["date"]]
        .drop_duplicates()
        .sort_values("date")["date"]
        .reset_index(drop=True)
    )

    market = P2A.load_market().reset_index(drop=True)
    episodes = build_market_episodes(market, label_col, test_dates)
    episodes_out = episodes[
        [
            "episode_id",
            "warning_start",
            "crash_date",
            "n_test_days_in_window",
            "n_troughs_merged",
        ]
    ].copy()
    episodes_out.to_csv(output_files["episodes"], index=False)

    detection_parts = []
    summary_rows = []
    chance_parts = []
    rng = np.random.default_rng(args.seed)
    for source in sources:
        df = preds_by_source[source]
        for model in models_by_source[source]:
            g = df[df["model"] == model]
            det_rows, metrics = evaluate_model(
                g, episodes, market, label_col
            )
            det = pd.DataFrame(det_rows)
            det.insert(0, "model", model)
            det.insert(0, "source", source)
            det.insert(0, "label", label_col)
            detection_parts.append(det)
            row = {"label": label_col, "source": source, "model": model}
            row.update(metrics)

            chance = run_chance_baseline(
                g,
                episodes,
                market,
                label_col,
                args.chance_repeats,
                args.chance_min_shift,
                rng,
            )
            if not chance.empty:
                chance.insert(0, "model", model)
                chance.insert(0, "source", source)
                chance.insert(0, "label", label_col)
                chance_parts.append(chance)
                chance_det = chance["detection_rate"].to_numpy(dtype=float)
                chance_fa = chance["false_alarm_episode_rate"].to_numpy(
                    dtype=float
                )
                n_chance = int(len(chance))
                row.update(
                    {
                        "chance_n_repeats": n_chance,
                        "chance_detection_rate_mean": float(
                            np.nanmean(chance_det)
                        ),
                        "chance_detection_rate_std": float(
                            np.nanstd(chance_det, ddof=1)
                        )
                        if n_chance > 1
                        else 0.0,
                        "chance_detection_p_value": float(
                            (1 + int(np.sum(chance_det >= metrics["detection_rate"])))
                            / (n_chance + 1)
                        ),
                        "chance_false_alarm_episode_rate_mean": float(
                            np.nanmean(chance_fa)
                        ),
                        "chance_false_alarm_episode_rate_std": float(
                            np.nanstd(chance_fa, ddof=1)
                        )
                        if n_chance > 1
                        else 0.0,
                        "chance_false_alarm_p_value": float(
                            (
                                1
                                + int(
                                    np.sum(
                                        chance_fa
                                        <= metrics["false_alarm_episode_rate"]
                                    )
                                )
                            )
                            / (n_chance + 1)
                        ),
                        "chance_false_alarm_episodes_mean": float(
                            chance["n_false_alarm_episodes"].mean()
                        ),
                    }
                )
            summary_rows.append(row)

    detection = pd.concat(detection_parts, ignore_index=True)
    summary = pd.DataFrame(summary_rows)
    detection.to_csv(output_files["detection"], index=False)
    summary.to_csv(output_files["summary"], index=False)
    if chance_parts:
        chance_all = pd.concat(chance_parts, ignore_index=True)
    else:
        chance_all = pd.DataFrame()
    chance_all.to_csv(output_files["chance"], index=False)

    checks = []
    checks.append(
        ("episodes_nonempty", len(episodes) > 0, f"episodes={len(episodes)}")
    )
    valid_dates = bool(
        (episodes["warning_start"] <= episodes["crash_date"]).all()
        and episodes["crash_date"].notna().all()
    )
    checks.append(
        (
            "episode_warning_start_before_crash",
            valid_dates,
            "all warning starts are on or before the crash date",
        )
    )
    non_overlap = bool(
        (episodes["crash_pos"].to_numpy()[:-1] < episodes["warning_start_pos"].to_numpy()[1:]).all()
    ) if len(episodes) > 1 else True
    checks.append(
        (
            "warning_windows_nonoverlapping",
            non_overlap,
            "episode warning windows do not overlap",
        )
    )
    label_values = market.set_index("date").loc[episodes["warning_start"], label_col]
    checks.append(
        (
            "episode_start_has_label_1",
            bool((label_values.to_numpy() == 1).all()),
            "early date of each warning window has label=1",
        )
    )
    checks.append(
        (
            "episode_crash_dates_after_test_start",
            bool((episodes["crash_date"] >= test_dates.min()).all()),
            f"test start={test_dates.min().date()}",
        )
    )

    checks.append(
        (
            "probabilities_finite_0_1",
            all(
                np.isfinite(df["probability"]).all()
                and (df["probability"] >= 0).all()
                and (df["probability"] <= 1).all()
                for df in preds_by_source.values()
            ),
            "saved probabilities are finite and between 0 and 1",
        )
    )
    checks.append(
        (
            "alerts_boolean",
            all(df["alert"].dtype == bool for df in preds_by_source.values()),
            "saved alerts are boolean",
        )
    )
    checks.append(
        (
            "no_duplicate_model_date",
            all(
                not df.duplicated(subset=["model", "date"]).any()
                for df in preds_by_source.values()
            ),
            "unique model/date keys in every source",
        )
    )
    identical_models = True
    for source, df in preds_by_source.items():
        ref = set(df[df["model"] == models_by_source[source][0]]["date"])
        for model in models_by_source[source]:
            if set(df[df["model"] == model]["date"]) != ref:
                identical_models = False
    checks.append(
        (
            "identical_test_dates_across_models",
            identical_models,
            "all models in each source use the same test dates",
        )
    )
    source_date_sets = [
        set(preds_by_source[s][["date"]].drop_duplicates()["date"])
        for s in sources
    ]
    identical_sources = all(
        dates == source_date_sets[0] for dates in source_date_sets[1:]
    )
    checks.append(
        (
            "identical_test_dates_across_sources",
            identical_sources,
            f"test_dates={len(test_dates)} rows={len(source_date_sets[0])}",
        )
    )

    y_true_ok = True
    ref_y = (
        preds_by_source[first_source]
        .drop_duplicates("date")
        .sort_values("date")
        .set_index("date")["y_true"]
    )
    for source in sources[1:]:
        y = (
            preds_by_source[source]
            .drop_duplicates("date")
            .sort_values("date")
            .set_index("date")["y_true"]
        )
        if not ref_y.equals(y.reindex(ref_y.index)):
            y_true_ok = False
    checks.append(
        (
            "same_y_true_across_sources",
            y_true_ok,
            "saved labels match across sources on shared dates",
        )
    )
    checks.append(
        (
            "model_rows_match_episode_rows",
            all(row["n_episodes"] == len(episodes) for row in summary_rows),
            f"models={len(summary_rows)}, episodes={len(episodes)}",
        )
    )
    checks.append(
        (
            "detection_counts_valid",
            bool(
                (detection.groupby(["source", "model"])["detected"].sum().to_numpy()
                 <= len(episodes)).all()
                and (summary["detected_episodes"] + summary["missed_episodes"]
                     == summary["n_episodes"]).all()
                and detection.loc[detection["detected"], "lead_time_days"].ge(0).all()
            ),
            "detected + missed = episodes, and lead times are non-negative",
        )
    )
    detected_rows = detection[detection["detected"]].copy()
    if len(detected_rows):
        label_by_date = market.set_index("date")[label_col].fillna(0).astype(int)
        first_labels = label_by_date.reindex(
            pd.to_datetime(detected_rows["first_alert_date"])
        )
        detection_label_ok = bool((first_labels.to_numpy() == 1).all())
    else:
        detection_label_ok = True
    checks.append(
        (
            "detections_only_on_label_1_days",
            detection_label_ok,
            "first alert of each detected episode has label=1",
        )
    )
    checks.append(
        (
            "false_alarm_runs_have_no_label_1",
            bool((summary["n_false_alarm_runs_with_label_1"] == 0).all()),
            "no false-alarm run contains a label=1 day",
        )
    )
    checks.append(
        (
            "alert_episode_partition",
            bool(
                (summary["n_true_alert_episodes"]
                 + summary["n_false_alarm_episodes"]
                 == summary["n_alert_episodes"]).all()
            ),
            "true alert episodes + false-alarm episodes = all alert episodes",
        )
    )
    chance_present = bool(
        len(chance_all) > 0
        and (summary["chance_n_repeats"] == args.chance_repeats).all()
        and len(chance_all) == len(summary_rows) * args.chance_repeats
    )
    checks.append(
        (
            "chance_baseline_present",
            chance_present,
            f"repeats={args.chance_repeats}, rows={len(chance_all)}",
        )
    )
    if chance_present:
        chance_days_ok = True
        for row in summary_rows:
            sub = chance_all[
                (chance_all["source"] == row["source"])
                & (chance_all["model"] == row["model"])
            ]
            if int(sub["n_alert_days"].nunique()) != 1 or int(
                sub["n_alert_days"].iloc[0]
            ) != int(row["n_alert_days"]):
                chance_days_ok = False
        checks.append(
            (
                "chance_preserves_alert_days",
                chance_days_ok,
                "every shifted alert series has the same number of alert days",
            )
        )
        checks.append(
            (
                "chance_preserves_run_lengths",
                bool(chance_all["run_lengths_preserved"].all()),
                "every shifted alert series has the same alert-run lengths",
            )
        )

    all_ok = all(ok for _, ok, _ in checks)
    with open(output_files["checks"], "w") as f:
        f.write(f"P2-e validation checks ({label_col})\n")
        f.write("=" * 70 + "\n")
        for name, ok, detail in checks:
            f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
        f.write("-" * 70 + "\n")
        f.write(f"{sum(ok for _, ok, _ in checks)}/{len(checks)} checks passed.\n")
        f.write(
            "Inputs: saved P2-a, P2-d and P2-f predictions; no model retraining. "
            f"Horizon={LABELS[label_col]['horizon']} trading days; "
            f"label={label_col}; chance repeats={args.chance_repeats}.\n"
        )

    print(f"Episodes: {len(episodes)}")
    print(f"Wrote {output_files['episodes']}")
    print(f"Wrote {output_files['detection']}")
    print(f"Wrote {output_files['summary']}")
    print(f"Validation checks: {'PASS' if all_ok else 'FAIL'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
