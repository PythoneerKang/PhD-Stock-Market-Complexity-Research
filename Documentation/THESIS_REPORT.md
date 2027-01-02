# Stock correlation networks: edge persistence and crash early warning

## 1. Summary

**Question:** does studying stock correlations at several time scales help a financial-market decision? **So far this has not been shown.**

- **Edge persistence (retrospective, E1–E5).** After removing longer-window leakage from `E3-d`, tree models still predict same-day cross-scale persistence substantially better than logistic regression across all tested window pairs (Section 3). This is structural persistence rather than a forward forecast.
- **Forecasting test (E6, CRSP 1987–2025).** On 150 CRSP S&P 500 stocks (1,930 evaluation dates, 1988–2025), a blend of four equal-weighted windows beats a single equal-weighted window (`0.20776` vs. `0.20928` MAE), but does not beat a single exponentially weighted (EWMA) correlation (`0.20662` MAE, `9.83%` min-variance portfolio volatility vs. `10.18%`). Past-only IQD is never the best standalone forecaster.
- **Regulatory use (P2).** Graph features, single- or multi-scale, do not improve crash early warning. After enforcing the 1-day FRED H.15 publication lag, daily credit and yield-curve spreads (`macro_only`) beat VIX on 20-day within-year AUC (`+0.092`, 95% CI `+0.009 to +0.188`), though 60-day within-year AUC gains cross zero (`+0.086`, 95% CI `-0.036 to +0.235`) and false-alarm runs remain high (`81%–88%`).
- **Volatility forecast (P2-g).** Adding the 83 multi-scale graph features to a HAR + VIX model raises out-of-sample 20-day QLIKE loss (`0.497` vs. `0.385`). The pre-specified pass rule is not met on any of its three criteria (Section 7).
- **Business use (P3).** No graph or tree overlay beats buy-and-hold on return. At 10 bps cost with a 1-day delay, the 60-day `vix_only` overlay edges out buy-and-hold on return (`8.65%` vs. `8.35%`) and Sharpe (`0.512` vs. `0.411`; placebo `p = 0.031`), while `macro_only` (`8.45%` return, `0.468` Sharpe, `p = 0.046`) loses its Sharpe advantage at 20 bps or higher (`P3-g`).
- **Policy limit.** The data support prediction and simulation, not causal intervention: there are no holdings, leverage, margin-loan, order-book or funding data.

### 1.1 Use cases

| | intended user and decision | success criterion | evidence for multi-scale |
|---|---|---|---|
| **P2: regulatory** (avoid excessive volatility) | A supervisor decides when to raise scrutiny or buffers ahead of a market fall | Detects falls earlier than VIX at a tolerable false-alarm rate | None. P2 as built predicts large drawdowns; the separate volatility test (`P2-g`) also fails (Section 7) |
| **P3: business** (make money) | An investor decides when to move from equity to cash | Beats buy-and-hold and a VIX rule after costs, and passes a placebo test | None |
| **Candidate: risk management** (E6) | A risk desk forecasts correlations to build lower-risk portfolios | Lower forecast error and portfolio volatility than EWMA | Not met on CRSP (`1987–2025`) |

### 1.2 Purpose of each experiment

| experiment | question | type | what it can support |
|---|---|---|---|
| **E1** | Can a linear model tell which top-1% edges at w=120 are also edges at w=180 on the same day? | retrospective | Scales share structure |
| **E2** | Do tree models find non-linear structure that E1 misses? | retrospective | Model comparison on E1 |
| **E3** | Does the E1/E2 result hold for other window pairs, shorter-to-longer and longer-to-shorter? | retrospective | Robustness across pairs |
| **E5** | Does it hold over all stock pairs, not only source-window edges (pilot)? | retrospective | Robustness to candidate selection |
| **E6** | Using past data only, do IQD or multiple windows forecast correlation better than simple estimators? | forecast | Whether a business use is plausible |
| **P2** | Do graph or macro features warn of crashes better than VIX? | forecast | Regulatory use |
| **P2-g** | Do multi-scale graph features improve 20-day volatility forecasts over HAR + VIX? | forecast | Regulatory use (volatility) |
| **P3** | Does acting on those scores make money? | backtest | Business use |

There is no E4 in the current code. E1–E5 use centred IQD, so none of them is evidence for a trading or warning use.

## 2. Data and method

- **Data:** daily CRSP S&P 500 stocks, Fama-French factors and VIX, 1984–2025 (10,583 market days). Before 1990, VIX is proxied by realized volatility. Macro and credit series (19 columns: `t10y3m`, `t10y2y`, `funding_spread`, `baa_t10y_spread`, `aaa_t10y_spread`, `baa_aaa_spread`, changes, and rolling z-scores) come from WRDS `frb_all.rates_daily` (`01-b_fetch_macro_wrds.py`). `P2-f` uses 9 of these columns, lagged by 1 business day to match FRED H.15 publication timing. `baa_t10y_spread` and `aaa_t10y_spread` are Moody's Baa and Aaa corporate yields minus the 10-year Treasury yield, not high-yield or option-adjusted spreads.
- **IQD** (integrated quasi-differentiation; Cheong, Kang and Yen, 2025) is a smoothed correlation using returns from `t-w` to `t+w-1`, with its level set by the calendar-year correlation. It is two-sided, so it is used only for retrospective work (E1–E5). As coded in `02-0`, the integral telescopes: within a segment without gaps, IQD equals the `w`-day moving average of the `w`-day rolling correlation plus a constant (checked numerically). A past-only IQD is therefore that average ending at `t`; the "trailing average" of `P2-c` is essentially this. Gaps in returns leave small jumps between segments.
- **Trailing correlation** uses returns up to `t` only and is the forecasting input (P2, P3).
- **Graphs:** the top fraction `q = 0.01` of pairs, windows 35, 70, 120 and 180 days. E1–E5 use Ollivier-Ricci post-surgery graphs, available for 12 years (2008, 2014–2023, 2025).
- **Known limitation (`03-0`):** an edge can involve a stock with no return that day, while the density denominator excludes that stock. A check of the `q = 0.01` graphs (`03-c_edge_activity_check.py`) found 17–23 such edges per window out of 11.5–13.6 million (fewer than 2 in a million), on 3–10 of 10,583 days. That is too few to affect the results, so the `03`–`05` stages were not rebuilt; near-threshold AP was not recomputed.

**Code:** scripts `01`–`05` in `Code/` build the data (`01-b` WRDS macro/credit, `02-0` IQD, `02-b` trailing correlation); E1–E3, E5 and E6 are in `Code/exploratory_studies/`; P2 and P3 (`P2-a`–`P2-f`, `P3-a`–`P3-g`) are in `Code/policy_use_cases/`; `pipeline_common.py` holds shared functions. Data goes to `Data/`. This report is in `Documentation/`.

**Environment:** Python 3.14.3, scikit-learn 1.8.0, NumPy 2.4.4, pandas 2.2.3, SciPy 1.17.1, LightGBM 4.6.0, XGBoost 3.5.0. Results can differ in the third decimal under other library versions.

## 3. Edge persistence (E1–E5)

IQD is used here only to describe structure after the fact. Tables 3.1 and 3.2 include a source-IQD-only logistic baseline, so the gain from the other features is visible.

**Task:** for an edge in the source-window graph on day `t`, predict whether it is also an edge in the target-window graph on day `t`. Target-window features and windows longer than the target are excluded. Validation is leave-one-year-out with a 360-trading-day buffer.

**Buffer check:** the buffer was raised from 180 to 360 trading days so that training and test return windows cannot overlap for `w = 180`. With the old 180-day buffer the anchor LightGBM gain was +0.076 (95% CI 0.065 to 0.091), against +0.076 (0.064 to 0.092) now. Against the earlier 180-day runs of the other four pairs, the LightGBM and XGBoost Gini gains moved by no more than about 0.005, so the longer buffer did not change the conclusions.

### 3.1 Anchor pair, 120→180 (E1, E2)

| model | AP | Gini | Brier |
|---|---:|---:|---:|
| Prevalence null | 0.882 | 0.000 | 0.104 |
| Source IQD only, logistic | 0.976 | 0.732 | 0.081 |
| Logistic, 37 features | 0.979 | 0.781 | 0.075 |
| Logistic, 68 features | 0.982 | 0.816 | 0.071 |
| LightGBM, 68 features | 0.988 | 0.857 | 0.064 |
| XGBoost, 68 features | 0.988 | 0.857 | 0.064 |

- The LightGBM Gini gain over the 37-feature logistic model is +0.076 (95% CI 0.064 to 0.092).
- Stress years (highest mean VIX) are harder than calm years: LightGBM Gini 0.81 vs 0.86.

### 3.2 Forward pairs after longer-window leak fix (E3)

`E3-d` through `E3-h` were rerun with `--overwrite` after restricting cross-window features strictly to non-target windows shorter than `target_w`:

| pair | prevalence | IQD-only Gini | logistic Gini | LightGBM Gini | LightGBM gain (95% CI) | XGBoost Gini | XGBoost gain |
|---|---:|---:|---:|---:|---|---:|---:|
| 35→70 | 0.696 | 0.561 | 0.688 | 0.801 | +0.113 (+0.100, +0.121) | 0.803 | +0.115 |
| 35→120 | 0.598 | 0.538 | 0.837 | 0.900 | +0.063 (+0.058, +0.080) | 0.898 | +0.061 |
| 70→120 | 0.816 | 0.662 | 0.703 | 0.818 | +0.115 (+0.069, +0.133) | 0.815 | +0.113 |
| 70→180 | 0.753 | 0.614 | 0.847 | 0.916 | +0.069 (+0.062, +0.080) | 0.916 | +0.069 |
| 120→180 (anchor) | 0.887 | 0.732 | 0.781 | 0.857 | +0.076 (+0.064, +0.092) | 0.857 | +0.077 |

- Every 95% month-block bootstrap interval for Gini and Average Precision gain over `all_logistic` excludes zero after the fix.
- For Brier score, every forward pair interval excludes zero except `35→120` (`-0.0048`, 95% CI `-0.0153 to +0.0002`) and `70→180` (`-0.0030`, 95% CI `-0.0078 to +0.0027`).
- Reverse pairs (`180→120`, `120→70`, `70→35`) were not part of the default `E3-d`–`E3-h` rerun set; if cited in the thesis, rerun `120→70` and `70→35` with `--allow-any-direction` so their cross-window exclusion matches.
- The leading TreeSHAP family (from the 180-day models) differs by pair (source topology or cross-window state), but the pairs have different cross windows available, so this is not evidence of different mechanisms.

### 3.3 All pairs, 120→180 (E5, pilot)

All valid pairs; positives are 0.89% of the population. Negatives are sampled and reweighted.

| model | all pairs: AP | all pairs: Brier | near threshold: AP | near threshold: Brier |
|---|---:|---:|---:|---:|
| Logistic, baseline | 0.944 | 0.0016 | 0.754 | 0.129 |
| LightGBM, extended | 0.963 | 0.0014 | 0.828 | 0.110 |

Most non-edges are easy, so read the near-threshold columns (source IQD within 5% of the threshold; prevalence 0.297).

## 4. Crash early warning (P2)

**Labels:** the market falls at least 10% below day `t`'s level within 20 days (`6,519` out-of-sample test days, `353` events), or 15% within 60 days (`6,479` test days, `501` events). Days in the final 20 or 60 trading days of the sample without a complete forward window are set to `NaN` (`P2-a` fix). Testing is expanding-window from 2000 (26 test years), with overlapping training labels purged.

**Use case:** regulatory early warning (Section 1.1).

### 4.1 Daily performance (P2-a, P2-b)

| model | 20-day AUC | 20-day AP | 60-day AUC | 60-day AP |
|---|---:|---:|---:|---:|
| VIX only | 0.707 | 0.186 | 0.548 | 0.151 |
| Market controls | 0.671 | 0.183 | 0.547 | 0.157 |
| Graph only | 0.556 | 0.065 | 0.363 | 0.081 |
| Graph + controls | 0.609 | 0.127 | 0.372 | 0.069 |
| Boosted trees | 0.571 | 0.063 | 0.595 | 0.124 |
| Multi-scale graph only | 0.457 | 0.050 | 0.467 | 0.078 |

- These are pooled AUCs, which mix yearly models. Raw VIX scores `0.748` and `0.683` on the same dates.
- Graph-only Brier scores (`0.061` at 20d, `0.083` at 60d) are worse than a constant base-rate forecast (`pooled_brier_skill` `-0.189` and `-0.160`). Other window and threshold choices (`q_sweep`, `w_sweep` in `P2-b`) do not change the picture.

### 4.2 Added value over VIX (P2-d, P3-e)

Difference in AUC against VIX only, with 95% bootstrap intervals. The bootstrap resamples whole test years with replacement (26 year blocks):

| model | 20-day, pooled | 60-day, pooled |
|---|---|---|
| Graph only | -0.151 (-0.279, -0.010) | -0.186 (-0.495, +0.087) |
| Graph + VIX | -0.062 (-0.161, +0.021) | -0.178 (-0.466, +0.077) |
| Average correlation + VIX | +0.030 (-0.018, +0.080) | +0.030 (-0.038, +0.114) |

- Graph models are below VIX at 20 days (`graph_only`: interval strictly below zero). At 60 days the point estimates are lower, but the intervals are wide and include zero.
- **Within-year AUC** (mean of yearly AUCs across 15 valid test years at 20d and 13 at 60d) has intervals that cross zero for all graph models: `graph_only` `+0.030 (-0.103, +0.147)` at 20d and `+0.017 (-0.226, +0.254)` at 60d; `average correlation + VIX` `+0.041 (-0.001, +0.079)` at 20d and `+0.093 (+0.0005, +0.190)` at 60d.
- **Multi-scale, 60-day (`P2-b` / `P3-e`):** `multiscale_graph_only` is `+0.128` above VIX within year (`0.490` vs. `0.362`), but the 95% interval includes zero `(-0.048, +0.318)`. Both score near chance (`0.50`), so this is not evidence of skill.
- Whole-year blocks give wide 60-day intervals because only 13 test years have both crash and non-crash days.

### 4.3 Effect of look-ahead (P2-c)

| graph source, graph-only model | 20-day AUC | 60-day AUC |
|---|---:|---:|
| Centered IQD (uses future data) | 0.778 | 0.759 |
| Trailing correlation | 0.555 | 0.364 |
| Trailing average (past-only) | 0.424 | 0.481 |

The high IQD scores do not survive the switch to past-only data. The trailing average gives the same picture: both past-only sources score near or below chance (`0.50`). These `6,420` test days (`1990–2025` common panel) differ slightly from the other tables. All 12 `P2-c` checks passed for each label.

### 4.4 Crash episodes (P2-e)

A crash is detected only by an alert on a `label=1` day. A false alarm is an alert run with no such day, so alerts late in a fall count as false. `p` compares detection with 1,000 time-shifted alert series. The run includes the updated `P2-f` predictions (last row).

| model | 20-day detected (of 25) | p | false-alarm runs | 60-day detected (of 15) | p | false-alarm runs |
|---|---:|---:|---:|---:|---:|---:|
| VIX only | 9 | 0.042 | 89% | 5 | 0.291 | 92% |
| Average correlation only | 13 | 0.049 | 63% | 4 | 0.550 | 83% |
| Average correlation + VIX | 10 | 0.010 | 83% | 4 | 0.327 | 88% |
| Graph only | 13 | 0.125 | 89% | 4 | 0.811 | 92% |
| Graph + VIX | 9 | 0.127 | 87% | 4 | 0.487 | 85% |
| Boosted trees (`P2-a`) | 14 | 0.050 | 88% | 9 | 0.121 | 90% |
| Macro + multi-scale graph (`P2-f`) | 10 | 0.151 | 91% | 4 | 0.861 | 94% |

- False alarms are very common for every model (`63%–94%` of alert episodes).
- No detection result survives a Bonferroni correction across the tested models, and no 60-day model beats chance at the 5% level even before correction.

### 4.5 Macro and credit context vs. VIX (P2-f)

Tested on `6,519` (20-day) and `6,479` (60-day) out-of-sample days (`2000–2025`, 26 year blocks) using 9 daily WRDS Treasury and corporate bond spread features (`01-b_fetch_macro_wrds.py`), shifted forward by 1 business day to account for FRED H.15 publication timing.

| model | 20-day pooled / within-year AUC | 20-day episodes (of 25, p) / FA | 60-day pooled / within-year AUC | 60-day episodes (of 15, p) / FA |
|---|---:|---:|---:|---:|
| VIX only | 0.707 / 0.535 | 9 (0.053) / 89% | 0.548 / 0.362 | 5 (0.279) / 92% |
| Macro only | 0.657 / 0.627 | 9 (0.031) / 81% | 0.438 / 0.448 | 7 (0.054) / 88% |
| VIX + Macro | 0.660 / 0.611 | 9 (0.018) / 87% | 0.434 / 0.438 | 6 (0.182) / 90% |
| VIX + Macro (GBDT) | 0.678 / 0.557 | 10 (0.018) / 80% | 0.560 / 0.471 | 7 (0.082) / 86% |

Episode p-values in this section come from `P2-f`'s own 1,000-shift runs. They differ slightly from Section 4.4 (`P2-e`), because each script draws its shifts from a different random stream.

- **Within-year AUC:** after removing the 1-day publication look-ahead, `macro_only` still beats `vix_only` at 20 days by `+0.092` (95% CI `+0.009 to +0.188`), while the 60-day gain (`+0.086`, 95% CI `-0.036 to +0.235`) now includes zero. Pooled AUCs remain below raw VIX (`0.748` and `0.683`) due to multi-decade intercept drift.
- **Episodes and false alarms:** `macro_only` detects `9/25` 20-day episodes (`p = 0.031`, mean lead time `17.0` days) and `7/15` 60-day episodes (`p = 0.054`, mean lead time `39.4` days), while `VIX + Macro (GBDT)` reduces false-alarm runs to `80%` (20d) and `86%` (60d).
- **Adding multi-scale graph features (`P2-f`, `macro_plus_graph`):** adding the 83 `P2-b` multi-scale graph features to `macro_only` hurts performance. At 20 days, pooled AUC drops from `0.657` to `0.455` (difference `-0.203`, 95% CI `-0.372 to -0.038`) and within-year AUC from `0.627` to `0.577` (difference `-0.050`, 95% CI `-0.180 to +0.077`). At 60 days, within-year AUC is `0.481` vs. `0.448` (difference `+0.033`, 95% CI `-0.115 to +0.185`), detected episodes drop from `7/15` to `4/15` (`p = 0.868`), and the 60-day overlay Sharpe falls from `0.468` to `0.274` (placebo `p = 0.809`).
- **Continuous sizing (`P3-f` on `P2-f` scores):** with `q75–q95` sizing, 10 bps cost, and a 1-day delay, `macro_plus_graph` returns `5.27%` at 20 days (Sharpe `0.275`, placebo `p = 0.756`) and `4.77%` at 60 days (Sharpe `0.247`, `p = 0.928`), versus `8.08%` / `0.471` (`p = 0.066`) and `8.27%` / `0.469` (`p = 0.060`) for `macro_only`, and `8.39%` / `0.412` (20d) and `8.35%` / `0.411` (60d) for buy-and-hold.

## 5. Risk overlay (P3)

**Use case:** business, timing equity exposure to make money (Section 1.1).

The overlay moves to cash when the crash score is in the top 10% of the previous 756 days of out-of-sample scores. It trades with a 1-day delay and 10 bps cost.

| strategy | 2000–2025 (P3-a): return / Sharpe / max drawdown | 1988–2025 (P3-d): return / Sharpe / max drawdown |
|---|---|---|
| Buy and hold | 8.4% / 0.41 / -54.6% | 11.4% / 0.53 / -54.6% |
| VIX, 20-day | 7.2% / 0.42 / -49.1% | 9.5% / 0.52 / -43.2% |
| LightGBM, 20-day | 4.2% / 0.22 / -56.2% | 5.5% / 0.23 / -65.5% |
| Graph-only LightGBM, 20-day | — | 9.4% / 0.47 / -46.5% |
| VIX, 60-day | 8.5% / 0.50 / -37.6% | 10.6% / 0.58 / -39.7% |
| LightGBM, 60-day | 5.1% / 0.27 / -56.7% | 6.6% / 0.30 / -45.6% |
| Graph-only LightGBM, 60-day | — | 8.5% / 0.41 / -47.4% |

- No tree overlay in `P3-a` passes the time-shift placebo test (1,000 shifts; `p = 0.318` to `0.990`).
- The graph-only `P3-d` overlay does better than the full model, but still trails both buy-and-hold and `vix_only` on return and Sharpe.
- The `VIX, 60-day` row above comes from the `P3-a` pipeline. Section 5.1 refits the same VIX-only logistic model inside `P2-f`, with its own code path and training panel, and gets `8.65%` / `0.512` for 60 days. The two runs differ slightly, and Sections 1, 5.1 and 7 quote the `P2-f` rerun.

### 5.1 Continuous sizing, macro overlays and cost (P3-f, P2-f, P3-g)

Evaluated over `2000–2025` with a 1-day delay, 10 bps cost, and 1,000-shift placebo tests. `P3-g` repeats the macro overlay at 10, 20, and 50 bps.

| strategy | 20-day: return / Sharpe / max DD (placebo p) | 60-day: return / Sharpe / max DD (placebo p) |
|---|---:|---:|
| Buy and hold | 8.4% / 0.41 / -54.6% (—) | 8.3% / 0.41 / -54.6% (—) |
| Continuous VIX (P3-f, q75–q95) | 6.1% / 0.36 / -49.7% (0.322) | 6.8% / 0.41 / -40.9% (0.131) |
| Continuous LightGBM (P3-f, q75–q95) | 4.1% / 0.21 / -50.9% (0.967) | 6.4% / 0.34 / -44.3% (0.318) |
| VIX only (P2-f, top 10%) | 7.2% / 0.42 / -50.2% (0.106) | 8.6% / 0.51 / -36.9% (0.031) |
| Macro only (P2-f, top 10%) | 8.2% / 0.47 / -41.3% (0.060) | 8.4% / 0.47 / -50.6% (0.046) |
| VIX + Macro (P2-f, top 10%) | 7.8% / 0.44 / -45.7% (0.095) | 8.1% / 0.45 / -50.6% (0.085) |

- **Continuous sizing (`P3-f`):** scaling exposure linearly between the 75th and 95th rolling percentiles does not rescue graph models (`p = 0.318` at 60d; `p = 0.967` at 20d) and underperforms binary 90th-percentile VIX due to earlier cash drag.
- **Macro overlay and cost (`P2-f`, `P3-g`):** with a 1-day delay and 10 bps cost, the 60-day `vix_only` overlay beats buy-and-hold on return (`8.65%` vs. `8.35%`) and Sharpe (`0.512` vs. `0.411`; placebo `p = 0.031` for Sharpe, `0.064` for return). The 60-day `macro_only` overlay slightly beats buy-and-hold at 10 bps (`8.45%` return, `0.468` Sharpe, Sharpe placebo `p = 0.046`, return `p = 0.101`), while the 20-day `macro_only` overlay has higher Sharpe (`0.468` vs. `0.412`, `p = 0.060`) but lower return (`8.25%` vs. `8.39%`). Transaction costs erase the gain (`P3-g`): at 20 bps, `macro_only` drops to `7.57%` (`0.427` Sharpe) at 20d and `7.74%` (`0.427` Sharpe) at 60d; at 50 bps, returns fall to `5.56%` and `5.64%` (`0.305` Sharpe). Adding VIX (`vix_plus_macro`) or using the GBDT weakens the overlay.

## 6. Correlation forecasting test (E6, CRSP 1987–2025)

**Purpose:** decide whether IQD, or using several time scales, earns its place in a forecast. Every forecast at day `t` uses returns up to `t`.

**Data:** CRSP daily S&P 500 stocks (`Data/R01-0_raw_data`, 1987–2025; 150 stocks sampled per year, ~51 evaluation dates per year; 1,930 blend evaluation dates from 1988-01-04 to 2025-11-25, and 493 monthly portfolio dates).

**Methods:** last `w`-day rolling correlation; its 7-day simple and exponential averages (`sma7`, `ema7`); past-only IQD (`iqd`, returns `t-2w+2` to `t`), and without the annual anchor (`iqd_raw`); one `(2w-1)`-day correlation (`pearson2w`); EWMA correlation (`ewma`, half-life `w/2`).

**IQD result.** Target: correlation over the next 20 trading days (`future20`), mean absolute error across 1987–2025 CRSP.

| w | last | SMA-7 | EMA-7 | IQD | IQD, no anchor | (2w-1)-day | EWMA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 35 | 0.2396 | 0.2383 | 0.2365 | 0.2412 | 0.2278 | **0.2205** | 0.2228 |
| 70 | 0.2203 | 0.2210 | 0.2205 | 0.2357 | 0.2197 | 0.2137 | **0.2123** |
| 120 | 0.2150 | 0.2155 | 0.2153 | 0.2365 | 0.2169 | 0.2121 | **0.2086** |
| 180 | 0.2124 | 0.2130 | 0.2128 | 0.2348 | 0.2165 | 0.2127 | **0.2076** |

- Standalone `iqd` performs worst at every window (`+0.0016` to `+0.0225` higher MAE than `last`, and lower Top-1% pair hit rates across every horizon).
- For the `w`-day rolling correlation at `t+1` (`rolling_h1`) or `t+7` (`rolling_h7`), `last` wins (`0.0051` and `0.0176` MAE at `w=180`) because the rolling windows overlap mechanically.
- **Decision:** do not use IQD as a forecasting input. Keep it, if at all, as a retrospective smoother.

**Multiple time scales.** Out-of-sample expanding least squares fitted on earlier years, target `future20` (1,930 dates, 1988–2025) and minimum-variance portfolio annualized volatility (493 dates, 1988–2025):

| model | `future20` MAE | min-var portfolio volatility |
|---|---:|---:|
| Single equal-weighted window (`one_w120`) | 0.20983 | 10.21% |
| Single equal-weighted window (`one_w180`) | 0.20928 | 10.19% |
| Four equal-weighted windows (`multi_window`) | 0.20776 | 10.18% |
| Single EWMA (`one_ewma_w120`) | **0.20662** | **9.83%** |
| Four EWMA (`multi_ewma`) | 0.20682 | 9.80% |

- Four equal-weighted windows beat one equal-weighted window on MAE (`-0.00152`, 95% CI `-0.00253 to -0.00066`), but do not improve portfolio volatility (`-0.00012`, 95% CI `-0.00037 to +0.00027`).
- A single EWMA (`one_ewma_w120`) beats `multi_window` on both correlation MAE (`-0.00114`, 95% CI `-0.00169 to -0.00047`) and minimum-variance portfolio volatility (`9.83%` vs. `10.18%`, difference `-0.350%`, 95% CI `-0.506% to -0.223%`).
- Combining four EWMAs (`multi_ewma`) yields no statistically significant improvement over a single EWMA on either MAE (`+0.00019`, 95% CI `-0.00112 to +0.00183`) or portfolio volatility (`-0.027%`, 95% CI `-0.052% to +0.004%`).

## 7. Volatility forecast test (P2-g)

**Use case:** regulatory, avoiding excessive volatility (Section 1.1). The crash labels in P2 do not test this, so this is a direct test: do multi-scale correlation graphs improve next-20-day volatility forecasts beyond what VIX and a HAR model already give?

**Design (fixed in advance, tag `prespec-items-1-2`).** Target: log realized variance of the market over days `t+1` to `t+20`, from daily squared returns. Benchmark: HAR (1-, 5- and 22-day past realized variance) plus log VIX. Graph model: the benchmark plus the 83 multi-scale graph features that `P2-f` uses. Ridge regression (penalty `1.0`, no tuning), refit every year, test years `2000–2025` (`6,519` days), training labels purged for the 20-day overlap. Loss: QLIKE on the variance forecast `exp(prediction)`. Interval: whole-year bootstrap, 1,000 resamples, 97.5% CI.

| model | mean QLIKE (lower is better) | MSE of log variance | features |
|---|---|---|---|
| HAR only | 0.393 | 0.522 | 3 |
| VIX only | 0.409 | 0.462 | 1 |
| HAR + VIX (benchmark) | 0.385 | 0.449 | 4 |
| HAR + VIX + graph features (4 + 83) | 0.497 | 0.641 | 87 |

| pass criterion | result | met |
|---|---|---|
| Mean QLIKE gain of the graph model is positive | `-0.112` | fail |
| 97.5% CI lower bound above zero | `-0.279` to `+0.022` | fail |
| Graph model better in at least 60% of test years | `12` of `26` years (`46%`) | fail |

- **The pre-specified test does not pass.** The graph model does worse than the benchmark on average, and it wins in fewer than half the years. By the stopping rule, the model, penalty and features are not changed to rescue the result.
- **The benchmark is not a weak one.** HAR + VIX has the lowest QLIKE of the three reference models, and beats HAR-only in `15` and VIX-only in `17` of `26` years.
- **The shortfall sits in a few stress years (after the fact; not part of the verdict).** The three worst years, `2020`, `2002`, `2008`, account for `71%` of the summed yearly shortfalls. Without them the mean yearly difference is `-0.0024`, and the median year is `-0.016`. A plausible but untested reason is that a linear model on 83 correlated features extrapolates badly when market stress pushes the features outside their training range.
- **Implementation note.** VIX starts in 1990, so all models train from 1990. That still gives 10 training years before the first test year (2000). All seven run checks passed, and the script was run once (commit `c9db5ac`).

## 8. Conclusions and future work

Graph structure persists predictably across scales (`E1`–`E5`), but equity correlation networks do not provide a reliable crash warning or profitable risk overlay—even with continuous position sizing (`P3-f`). Daily corporate credit and yield-curve spreads (`macro_only`) improve 20-day within-year ranking (`+0.092` AUC) and episode detection over VIX, though false-alarm runs remain high (`81%–88%`). At 10 bps cost the 60-day VIX-only overlay beats buy-and-hold on return (`8.65%` vs. `8.35%`) and Sharpe (`0.512` vs. `0.411`); the 60-day `macro_only` overlay edges out buy-and-hold at 10 bps (`8.45%` return, `0.468` Sharpe, placebo `p = 0.046`), but transaction costs remove its advantage at 20 bps or more (`P3-g`). Multi-scale graph features add no crash-warning, overlay, or correlation-forecasting value over a single EWMA (`E6`); their contribution is the cross-scale structural persistence result in Section 3. The pre-specified volatility test (`P2-g`) also failed: adding them to HAR + VIX raised QLIKE loss (`0.497` vs. `0.385`; Section 7).

- Test `macro_only` on data not used so far, such as a non-US market, to check multiple-testing robustness.
- Run feature ablations on `macro_only` (corporate credit spreads vs. Treasury curve).
- Reduce overlay turnover (for example, a trade deadband or a slower threshold) so the overlay can survive 20–50 bps costs.
- Keep multi-scale graph features out of the crash model.
- Complete E5 without negative sampling.
- Causal policy work needs holdings, leverage and liquidity data.

The crash tests (`P2-b`, `P2-e`, `P2-f`, `P3-f`) show no gain from graph features, and `E6` on full CRSP shows no gain over EWMA from multiple windows. Of the two candidates for a multi-scale use case, one is still untested:

- **Forward edge persistence.** Will a top-1% edge still be one after a horizon at least as long as the window? Shorter horizons are mostly mechanical because the windows overlap. The benchmark must be EWMA correlation alone.

The volatility candidate (`P2-g`, Section 7) did not beat its benchmark. If forward edge persistence also fails, the defensible thesis claim is structural (scales share predictable structure), not a financial use.

## To do

Before running item 1, commit its target, benchmark, metric and success threshold, and do not change them after seeing results. Choose models, features and hyperparameters on data before 2000 only. Report a failed test in the same detail as a passed one.

- [ ] **1. Test forward edge persistence against EWMA correlation** (new script on the trailing cubes, modelled on E5). Will a top-1% edge still be one after a horizon at least as long as the window?
  - Target: an edge in the top-1% window-180 graph at `t+180`, given the window-120 graphs at `t`.
  - Benchmark: logistic on EWMA pair correlation at `t`, plus current edge status.
  - Metric: Gini gain on near-threshold edges, with AP as secondary; leave-one-year-out with a 360-day buffer and whole-year bootstrap.
  - Success: the multi-scale model beats the benchmark by at least +0.02 Gini with the 97.5% CI excluding zero.
  - Fixed choices:
    - Data: trailing correlation cubes in `Data/R02-1_trailing_corr`, windows 35, 70, 120 and 180. "Top-1% edge" = pair in the top 1% of valid pairs for that window and day.
    - Candidates: pairs in the top 5% of the window-120 trailing correlation on day `t`. Every fifth trading day. Training rows capped at 500 per day, seed 42, as in `E2-a`. Days without a label (last 180 days of the sample) are dropped.
    - Label: the pair is in the top-1% window-180 graph at `t+180`.
    - Benchmark: logistic regression (max_iter 150, as in `E1-b`) on EWMA pair correlation, its within-day rank, and whether the pair is a top-1% window-180 edge at `t`. EWMA half-life chosen from {30, 60, 120} days by log-loss in leave-one-year-out on 1984–1999 only, then fixed.
    - Multi-scale model: LightGBM with the `E3-e` defaults (250 trees, learning rate 0.05, 31 leaves, min child 50, subsample 0.8, colsample 0.8, lambda 5), no tuning. Features: pair correlation, within-day rank and top-1% flag at each of the four windows, plus the benchmark features.
    - Evaluation: leave-one-year-out over 1984–2025 with a 360-trading-day buffer, which covers the 180-day label horizon. Gini = 2·AUC − 1. Whole-year bootstrap, 1,000 reps, seed 42, 97.5% CI.
- [ ] **2. Optional: validate `macro_only` on a non-US equity index and ablate credit vs. Treasury spreads.** The 60-day `macro_only` overlay Sharpe gain (`p = 0.046`) vanishes at 20 bps (`P3-g`). This is a side finding, not a multi-scale one.

Item 1 is the second of two pre-specified tests (the first, volatility, did not pass; Section 7), so it is judged at the 2.5% level; count both with the other tests in Section 4. If it does not pass, stop: the thesis claim is structural (scales share predictable structure, Section 3), not a financial use. Do not add new targets, benchmarks or features to rescue a result.
