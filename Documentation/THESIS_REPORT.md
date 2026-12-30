# Stock correlation networks: edge persistence and crash early warning

## 1. Summary

**Question:** does studying stock correlations at several time scales help a financial-market decision? **So far this has not been shown.**

- **Edge persistence (retrospective, E1–E5).** Tree models predict same-day persistence better than logistic regression. This is not a forecast, and several E3 pairs need a rerun (Section 7).
- **Forecasting test (E6, public data).** A blend of four windows beats one equal-weighted window on the long sample, but not one exponentially weighted (EWMA) correlation. Past-only IQD is not the best method in any setting tested.
- **Regulatory use (P2).** Graph features, single- or multi-scale, do not improve crash early warning. Credit and yield-curve spreads alone show some improvement over VIX, with many false alarms.
- **Business use (P3).** No graph or tree overlay beats buy-and-hold on return.
- **Pending reruns.** The CRSP numbers in Sections 4–5 predate two code fixes (Section 7).
- **Policy limit.** The data support prediction and simulation, not causal intervention: there are no holdings, leverage, margin-loan, order-book or funding data.

### 1.1 Use cases

| | intended user and decision | success criterion | evidence for multi-scale |
|---|---|---|---|
| **P2: regulatory** (avoid excessive volatility) | A supervisor decides when to raise scrutiny or buffers ahead of a market fall | Detects falls earlier than VIX at a tolerable false-alarm rate | None. P2 as built predicts large drawdowns, not volatility |
| **P3: business** (make money) | An investor decides when to move from equity to cash | Beats buy-and-hold and a VIX rule after costs, and passes a placebo test | None |
| **Candidate: risk management** (E6) | A risk desk forecasts correlations to build lower-risk portfolios | Lower forecast error and portfolio volatility than EWMA | Not met on public data |

### 1.2 Purpose of each experiment

| experiment | question | type | what it can support |
|---|---|---|---|
| **E1** | Can a linear model tell which top-1% edges at w=120 are also edges at w=180 on the same day? | retrospective | Scales share structure |
| **E2** | Do tree models find non-linear structure that E1 misses? | retrospective | Model comparison on E1 |
| **E3** | Does the E1/E2 result hold for other window pairs, shorter-to-longer and longer-to-shorter? | retrospective | Robustness across pairs |
| **E5** | Does it hold over all stock pairs, not only source-window edges (pilot)? | retrospective | Robustness to candidate selection |
| **E6** | Using past data only, do IQD or multiple windows forecast correlation better than simple estimators? | forecast | Whether a business use is plausible |
| **P2** | Do graph or macro features warn of crashes better than VIX? | forecast | Regulatory use |
| **P3** | Does acting on those scores make money? | backtest | Business use |

There is no E4 in the current code. E1–E5 use centred IQD, so none of them is evidence for a trading or warning use.

## 2. Data and method

- **Data:** daily CRSP S&P 500 stocks, Fama-French factors and VIX, 1984–2025 (10,583 market days). Before 1990, VIX is proxied by realized volatility. Macro and credit series (19 columns: `t10y3m`, `t10y2y`, `funding_spread`, `hy_oas`, `ig_oas`, `baa_aaa_spread`, changes, and rolling z-scores) come from WRDS `frb_all.rates_daily` (`01-b_fetch_macro_wrds.py`). `P2-f` uses 9 of these columns.
- **IQD** (integrated quasi-differentiation; Cheong, Kang and Yen, 2025) is a smoothed correlation using returns from `t-w` to `t+w-1`, with its level set by the calendar-year correlation. It is two-sided, so it is used only for retrospective work (E1–E5). As coded in `02-0`, the integral telescopes: within a segment without gaps, IQD equals the `w`-day moving average of the `w`-day rolling correlation plus a constant (checked numerically). A past-only IQD is therefore that average ending at `t`; the "trailing average" of `P2-c` is essentially this. Gaps in returns leave small jumps between segments.
- **Trailing correlation** uses returns up to `t` only and is the forecasting input (P2, P3).
- **Graphs:** the top fraction `q = 0.01` of pairs, windows 35, 70, 120 and 180 days. E1–E5 use Ollivier-Ricci post-surgery graphs, available for 12 years (2008, 2014–2023, 2025).

**Code:** scripts `01`–`05` in `Code/` build the data (`01-b` WRDS macro/credit, `02-0` IQD, `02-b` trailing correlation); E1–E3, E5 and E6 are in `Code/exploratory_studies/`; P2 and P3 (`P2-a`–`P2-f`, `P3-a`–`P3-g`) are in `Code/policy_use_cases/`; `pipeline_common.py` holds shared functions. Data goes to `Data/`. This report is in `Documentation/`.

## 3. Edge persistence (E1–E5)

IQD is used here only to describe structure after the fact. The E1–E3 tables do not show a source-IQD-only baseline; `E1-b` computes one (`iqd_only`), and it should be added so the gain from other features is visible.

**Task:** for an edge in the source-window graph on day `t`, predict whether it is also an edge in the target-window graph on day `t`. Target-window features are excluded. Validation is leave-one-year-out with a 180-trading-day buffer.

### 3.1 Anchor pair, 120→180 (E1, E2)

| model | AP | Gini | Brier |
|---|---:|---:|---:|
| Prevalence null | 0.883 | 0.000 | 0.104 |
| Logistic, 37 features | 0.979 | 0.782 | 0.075 |
| Logistic, 68 features | 0.984 | 0.824 | 0.070 |
| LightGBM, 68 features | 0.989 | 0.859 | 0.064 |
| XGBoost, 68 features | 0.989 | 0.859 | 0.064 |

- The LightGBM Gini gain over the 37-feature logistic model is +0.076 (95% CI 0.064 to 0.090).
- Stress years (highest mean VIX) are harder than calm years: LightGBM Gini 0.81 vs 0.86.

### 3.2 Forward and reverse pairs (E3)

| pair | prevalence | logistic Gini | LightGBM Gini | gain |
|---|---:|---:|---:|---:|
| 35→70 | 0.70 | 0.690 | 0.802 | +0.112 |
| 35→120 | 0.60 | 0.835 | 0.901 | +0.066 |
| 70→120 | 0.82 | 0.700 | 0.818 | +0.119 |
| 70→180 | 0.75 | 0.847 | 0.919 | +0.072 |
| 180→120 | 0.89 | 0.876 | 0.911 | +0.034 |
| 120→70 | 0.82 | 0.816 | 0.864 | +0.048 |
| 70→35 | 0.73 | 0.665 | 0.708 | +0.043 |

- **Rerun needed for 35→70, 35→120, 70→120, 120→70 and 70→35.** With default arguments, `E3-d` gave the tree models cross features from windows longer than the target, which the logistic baseline did not see. Treat those LightGBM Gini values and gains as unverified. The `cross_windows_used` field in each `E3-d` manifest shows what a past run used.
- Gini intervals for the gains exclude zero. For Brier, the 70→180 interval includes zero.
- Only non-target windows shorter than the target are used as cross windows.
- The leading TreeSHAP family differs by pair (source topology or cross-window state), but the pairs have different cross windows available, so this is not evidence of different mechanisms.

### 3.3 All pairs, 120→180 (E5, pilot)

All valid pairs; positives are 0.89% of the population. Negatives are sampled and reweighted.

| model | all pairs: AP | all pairs: Brier | near threshold: AP | near threshold: Brier |
|---|---:|---:|---:|---:|
| Logistic, baseline | 0.946 | 0.0016 | 0.757 | 0.128 |
| LightGBM, extended | 0.964 | 0.0014 | 0.827 | 0.109 |

Most non-edges are easy, so read the near-threshold columns (source IQD within 5% of the threshold; prevalence 0.297).

## 4. Crash early warning (P2)

**Labels:** the market falls at least 10% below day `t`'s level within 20 days, or 15% within 60 days. Testing is expanding-window from 2000, with overlapping training labels purged.

**Use case:** regulatory early warning (Section 1.1).

### 4.1 Daily performance (P2-a, P2-b)

| model | 20-day AUC | 20-day AP | 60-day AUC | 60-day AP |
|---|---:|---:|---:|---:|
| VIX only | 0.707 | 0.186 | 0.548 | 0.151 |
| Market controls | 0.672 | 0.183 | 0.548 | 0.156 |
| Graph only | 0.557 | 0.065 | 0.365 | 0.080 |
| Graph + controls | 0.609 | 0.127 | 0.373 | 0.069 |
| Boosted trees | 0.571 | 0.063 | 0.593 | 0.123 |
| Multi-scale graph only | 0.458 | 0.050 | 0.469 | 0.077 |

- These are pooled AUCs, which mix yearly models. Raw VIX scores 0.748 and 0.684 on the same dates.
- Graph-only Brier scores are worse than a constant base-rate forecast. Other window and threshold choices do not change the picture.

### 4.2 Added value over VIX (P2-d, P3-e)

Difference in AUC against VIX only, with 95% bootstrap intervals. The bootstrap resamples whole test years with replacement (26 year blocks):

| model | 20-day, pooled | 60-day, pooled |
|---|---|---|
| Graph only | -0.150 (-0.276, -0.010) | -0.183 (-0.495, 0.091) |
| Graph + VIX | -0.061 (-0.161, 0.022) | -0.176 (-0.466, 0.080) |
| Average correlation + VIX | +0.029 (-0.018, 0.079) | +0.029 (-0.038, 0.112) |

- Graph models are below VIX at 20 days (graph only: interval below zero). At 60 days the point estimates are lower, but the intervals are wide and include zero.
- **Within-year AUC** (mean of yearly AUCs) is kinder to graph models, but every 95% interval includes zero: graph only +0.032 (-0.096, 0.149) and +0.034 (-0.204, 0.268); average correlation + VIX +0.040 (-0.001, 0.078) and +0.084 (-0.002, 0.175).
- **Multi-scale, 60-day:** graph models are +0.142 above VIX within year, but the interval includes zero (-0.027, 0.339). Both score about 0.50 (chance); VIX scores 0.363. This is not evidence of skill.
- Whole-year blocks give wide 60-day intervals: only 13 test years have valid 60-day yearly AUCs. Many comparisons were made. P3-a models have no bootstrap, and only one P3-d model does.

### 4.3 Effect of look-ahead (P2-c)

| graph source, graph-only model | 20-day AUC | 60-day AUC |
|---|---:|---:|
| Centered IQD (uses future data) | 0.778 | 0.759 |
| Trailing correlation | 0.555 | 0.364 |
| Trailing average (past-only) | 0.408 | 0.481 |

The high IQD scores do not survive the switch to past-only data. The trailing average gives the same picture: both past-only sources score near or below chance (0.50). These 6,420 test days differ from the other tables. All 12 P2-c checks passed for each label.

### 4.4 Crash episodes (P2-e)

A crash is detected only by an alert on a `label=1` day. A false alarm is an alert run with no such day, so alerts late in a fall count as false. `p` compares detection with 1,000 time-shifted alert series. The run includes the saved P2-f predictions (last row).

| model | 20-day detected (of 25) | p | false-alarm runs | 60-day detected (of 15) | p | false-alarm runs |
|---|---:|---:|---:|---:|---:|---:|
| VIX only | 9 | 0.031 | 89% | 5 | 0.294 | 92% |
| Average correlation only | 13 | 0.055 | 63% | 4 | 0.572 | 83% |
| Average correlation + VIX | 10 | 0.009 | 83% | 4 | 0.318 | 89% |
| Graph only | 13 | 0.129 | 89% | 4 | 0.803 | 92% |
| Graph + VIX | 9 | 0.115 | 87% | 4 | 0.478 | 85% |
| Boosted trees | 14 | 0.040 | 88% | 9 | 0.121 | 90% |
| Macro + multi-scale graph (`P2-f`) | 10 | 0.159 | 90% | 5 | 0.764 | 92% |

- False alarms are very common for every model.
- No detection result survives a Bonferroni correction for 18 tests. No 60-day model beats chance even before correction.

### 4.5 Macro and credit context vs. VIX (P2-f)

Tested on 6,538 out-of-sample days (2000–2025, 26 year blocks) using 9 daily WRDS Treasury and corporate bond spread features (`01-b_fetch_macro_wrds.py`), without graph features. The macro file ends on 2025-02-11: for later test dates the logistic models fill missing values with the training median and the tree model treats them as missing. The model list also names VIX term-structure, ICSA and NFCI features, but these columns are not in the current file and were not used.

| model | 20-day pooled / within-year AUC | 20-day episodes (of 25, p) / FA | 60-day pooled / within-year AUC | 60-day episodes (of 15, p) / FA |
|---|---:|---:|---:|---:|
| VIX only | 0.707 / 0.536 | 9 (0.043) / 89% | 0.548 / 0.363 | 5 (0.329) / 92% |
| Macro only | 0.668 / 0.628 | 10 (0.017) / 85% | 0.439 / 0.465 | 8 (0.008) / 89% |
| VIX + Macro | 0.662 / 0.621 | 9 (0.022) / 85% | 0.436 / 0.453 | 7 (0.063) / 88% |
| VIX + Macro (GBDT) | 0.689 / 0.588 | 10 (0.024) / 80% | 0.557 / 0.466 | 7 (0.091) / 85% |

- **Within-year AUC:** `macro_only` beats `vix_only` by +0.092 (95% CI +0.007 to +0.189) at 20 days and +0.102 (95% CI +0.002 to +0.232) at 60 days. Pooled AUCs remain below raw VIX (0.748 and 0.684) due to multi-decade intercept drift.
- **Episodes and false alarms:** `macro_only` detects 8/15 60-day episodes (`p = 0.008`, mean lead time 36.4 days), and `VIX + Macro (GBDT)` reduces false-alarm runs to 80% (20d) and 85% (60d), though false alarms remain high.
- **Adding multi-scale graph features (`P2-f`, `macro_plus_graph`):** adding the 83 P2-b multi-scale graph features to `macro_only` does not help. At 20 days, pooled AUC drops from 0.668 to 0.465 (difference -0.203, 95% CI -0.376 to -0.040) and within-year AUC from 0.628 to 0.580 (difference -0.048, 95% CI -0.178 to +0.079). At 60 days, within-year AUC is 0.488 vs. 0.465 (difference +0.023, 95% CI -0.146 to +0.187), and detected episodes fall from 8/15 to 5/15 (`p = 0.761`). The 60-day overlay Sharpe falls from 0.448 to 0.310 (placebo `p = 0.606`).
- **Multiscale model in the standard checks (`P2-e`, `P3-f`):** `macro_plus_graph` does not improve on the other P2-f models in the episode or continuous-sizing tests. In `P2-e` it detects 10/25 20-day episodes (`p = 0.159`, false-alarm runs 90%) and 5/15 60-day episodes (`p = 0.764`, false-alarm runs 92%). In `P3-f` (q75–q95 sizing, 10 bps, 1-day delay) it returns 5.70% at 20 days (Sharpe 0.299, placebo `p = 0.624`) and 5.23% at 60 days (Sharpe 0.271, `p = 0.807`). `macro_only` scores 6.58% / 0.376 (Sharpe `p = 0.297`) and 8.20% / 0.460 (`p = 0.070`), against 8.36% / 0.411 for buy-and-hold. All 19 `P2-e` checks and 3 `P3-f` checks pass for both labels.

## 5. Risk overlay (P3)

**Use case:** business, timing equity exposure to make money (Section 1.1).

The overlay moves to cash when the crash score is in the top 10% of the previous 756 days of out-of-sample scores. It trades with a 1-day delay and 10 bps cost.

| strategy | 2000–2025 (P3-a): return / Sharpe / max drawdown | 1988–2025 (P3-d): return / Sharpe / max drawdown |
|---|---|---|
| Buy and hold | 8.4% / 0.41 / -54.6% | 11.4% / 0.53 / -54.6% |
| VIX, 20-day | 7.2% / 0.42 / -49.1% | 9.4% / 0.52 / -43.2% |
| LightGBM, 20-day | 4.2% / 0.22 / -56.2% | 5.4% / 0.23 / -65.5% |
| Graph-only LightGBM, 20-day | — | 9.4% / 0.47 / -46.5% |
| VIX, 60-day | 8.4% / 0.49 / -37.6% | 10.5% / 0.57 / -39.7% |
| LightGBM, 60-day | 5.3% / 0.27 / -56.7% | 6.6% / 0.30 / -45.6% |
| Graph-only LightGBM, 60-day | — | 8.5% / 0.41 / -47.4% |

- No tree overlay in P3-a passes the time-shift placebo test (1,000 shifts).
- The graph-only P3-d overlay does better than the full model, but has no placebo test, so it is not evidence of skill.
- The factor features assume availability after one day; real publication is later. Model and threshold choices were made on the test years.

### 5.1 Continuous sizing, macro overlays and cost (P3-f, P2-f, P3-g)

Evaluated over 2000–2025 with a 1-day delay, 10 bps cost, and 1,000-shift placebo tests. `P3-g` repeats the macro overlay at 20 and 50 bps.

| strategy | 20-day: return / Sharpe / max DD (placebo p) | 60-day: return / Sharpe / max DD (placebo p) |
|---|---:|---:|
| Buy and hold | 8.4% / 0.41 / -54.6% (—) | 8.4% / 0.41 / -54.6% (—) |
| Continuous VIX (P3-f, q75–q95) | 6.1% / 0.36 / -49.7% (0.317) | 6.7% / 0.41 / -40.9% (0.158) |
| Continuous LightGBM (P3-f, q75–q95) | 4.1% / 0.21 / -50.9% (0.970) | 6.4% / 0.34 / -44.3% (0.297) |
| VIX only (P2-f, top 10%) | 7.2% / 0.41 / -50.2% (0.109) | 8.5% / 0.50 / -36.9% (0.025) |
| Macro only (P2-f, top 10%) | 7.1% / 0.40 / -45.4% (0.188) | 8.2% / 0.45 / -52.4% (0.065) |
| VIX + Macro (P2-f, top 10%) | 5.7% / 0.31 / -55.9% (0.657) | 7.3% / 0.39 / -52.5% (0.191) |

- **Continuous sizing (`P3-f`):** Scaling exposure linearly between the 75th and 95th rolling percentiles does not rescue graph models (`p = 0.297` at 60d; counter-cyclical `p = 0.970` at 20d) and underperforms binary 90th-percentile VIX due to earlier cash drag.
- **Macro overlay and cost (`P2-f`, `P3-g`):** With one 1-day delay and 10 bps cost, the 60-day `vix_only` overlay beats buy-and-hold on return (8.51% vs. 8.36%) and Sharpe (0.501 vs. 0.411; placebo `p = 0.025` for Sharpe, 0.071 for return). The 60-day `macro_only` overlay has higher Sharpe than buy-and-hold (0.448 vs. 0.411) but lower return (8.21% vs. 8.36%). Its placebo `p`-values are 0.065 for Sharpe and 0.119 for return, so it does not pass at 5%. Transaction costs remove the gain: at 20 bps the `macro_only` return is 7.43% (Sharpe 0.404), and at 50 bps it is 5.14% (Sharpe 0.272). At 20 days it trails buy-and-hold even at 10 bps (7.11% vs. 8.36%). Adding VIX (`vix_plus_macro`) or using the GBDT weakens the overlay. `P2-f` now applies the 1-day delay once; the earlier table applied it twice. The same continuous q75–q95 sizing (`P3-f`) on the P2-f scores gives 60-day `macro_only` 8.20% / 0.460 (Sharpe placebo `p = 0.070`) and `macro_plus_graph` 5.23% / 0.271 (`p = 0.807`); at 20 days `macro_plus_graph` returns 5.70% / 0.299 (`p = 0.624`), below buy-and-hold (Section 4.5).

## 6. Correlation forecasting test (E6)

**Purpose:** decide whether IQD, or using several time scales, earns its place in a forecast. Every forecast at day `t` uses returns up to `t`.

**Data:** public prices, not CRSP: 20 large S&P 500 stocks (1990–2022, from the `skfolio` package; first forecasts 1993, blends 1994) and 100 randomly drawn stocks from the `plotly/datasets` 2013–2018 S&P 500 file (first forecasts 2016, blends 2017). Both have survivorship bias, and the second is short.

**Methods:** last `w`-day rolling correlation; its 7-day simple and exponential averages; past-only IQD (returns `t-2w+2` to `t`), with and without a trailing 250-day anchor; one `(2w-1)`-day correlation; EWMA correlation (half-life `w/2`).

**IQD result.** Target: correlation over the next 20 days, mean absolute error, 20-stock sample.

| w | last | SMA-7 | EMA-7 | IQD | IQD, no anchor | (2w-1)-day | EWMA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 35 | 0.240 | 0.239 | 0.238 | 0.244 | 0.230 | **0.221** | 0.223 |
| 70 | 0.221 | 0.222 | 0.221 | 0.239 | 0.222 | 0.216 | **0.213** |
| 120 | 0.217 | 0.218 | 0.218 | 0.241 | 0.222 | 0.217 | **0.211** |
| 180 | 0.216 | 0.217 | 0.217 | 0.240 | 0.223 | 0.218 | **0.211** |

- The 100-stock sample also ranks the longer correlation or EWMA first at every window.
- For the `w`-day rolling correlation at `t+1` or `t+7`, the last value or EWMA wins. This target shares most of its returns with the input, so it says little about forecasting.
- **Decision:** do not use IQD as a forecasting input. Keep it, if at all, as a retrospective smoother.

**Multiple time scales.** Least squares fitted on earlier years, target as above.

| model | 20 stocks, 1994–2022 | 100 stocks, 2017 to Jan 2018 |
|---|---:|---:|
| Best single equal-weighted window (w=120) | 0.2130 | 0.2091 |
| Four equal-weighted windows | 0.2105 | 0.2099 |
| Best single EWMA (w=120) | 0.2096 | 0.2057 |
| Four EWMA | 0.2096 | 0.2049 |

- Four windows beat one window on the long sample (-0.0025, 95% CI -0.0039 to -0.0014) but was slightly worse on the short one (+0.0008).
- One EWMA is at least as good as four equal-weighted windows on both samples. Four EWMA add little to one (0.0000 long; -0.0008, or 0.4%, short).
- Minimum-variance portfolios show no consistent gain from multiple windows.
- IQD features added to the blend do not change its error materially (95% intervals include zero).
- The "best single" models were picked after seeing results, and several comparisons were made.

Rerun on CRSP:

```
python Code/exploratory_studies/E6_correlation_forecast.py --crsp-dir Data/R01-0_raw_data
```

## 7. Code fixes, reruns and open issues

| fixed in code | effect | rerun |
|---|---|---|
| `E3-d` used windows longer than the target | May inflate E3 tree results for five pairs | `E3-d` to `E3-h` with `--overwrite` |
| Crash labels near the end of the sample used a shortened forward window | Last 20 or 60 days could be wrongly labelled as no crash | `P2` and `P3` |
| `P2-f` used H.15 rates on their own date, but they are published the next business day | One-day look-ahead in all macro results | `P2-f`, then `P2-e`, `P3-f`, `P3-g` |

Open, not changed:

- `hy_oas` and `ig_oas` are Moody's Baa and Aaa yields minus the 10-year Treasury yield. They are not high-yield or option-adjusted spreads; describe them accordingly.
- The 180-day leave-one-year-out buffer is shorter than the `2w` = 360 days needed to keep training and test return windows fully apart. Check E1–E5 with `--loyo-buffer-days 360`.
- `03-0` can keep an edge for a stock with no return that day, while the density denominator excludes that stock.

## 8. Conclusions and future work

Graph structure persists predictably, but equity correlation networks do not provide a reliable crash warning or profitable risk overlay—even with continuous position sizing (`P3-f`). Daily corporate credit and yield-curve spreads (`macro_only`) improve within-year ranking and episode detection over VIX, though false-alarm runs remain high (80%–89%). At 10 bps cost the 60-day VIX-only overlay beats buy-and-hold on return (8.51% vs. 8.36%) and Sharpe (0.501 vs. 0.411); the `macro_only` overlay does not beat buy-and-hold on return, and transaction costs remove its Sharpe gain at 20 bps or more (`P3-g`). Multi-scale graph features add no crash-warning or overlay value; their value is the edge-persistence result in Section 3.

- Test `macro_only` on data not used so far, such as a non-US market, to check multiple-testing robustness.
- Run feature ablations on `macro_only` (corporate credit spreads vs. Treasury curve).
- Reduce overlay turnover (for example, a trade deadband or a slower threshold) so the overlay can survive 20–50 bps costs.
- Keep multi-scale graph features out of the crash model.
- Complete E5 without negative sampling.
- Causal policy work needs holdings, leverage and liquidity data.

The crash tests (`P2-b`, `P2-e`, `P2-f`, `P3-f`) show no gain from graph features, and E6 shows no gain over EWMA from multiple windows. Candidates for a multi-scale use case that are still untested:

- **Forward edge persistence.** Will a top-1% edge still be one after a horizon at least as long as the window? Shorter horizons are mostly mechanical because the windows overlap. The benchmark must be EWMA correlation alone.
- **Volatility forecasting.** Forecast next-20-day realized volatility from correlation at several scales. This matches the "excessive volatility" purpose of P2 better than crash labels. The benchmarks must be VIX and a HAR model.

If neither beats its benchmark, the defensible thesis claim is structural (scales share predictable structure), not a financial use.

## To do

- [x] **1. Fix the trailing average (`P2-c`).** Stocks that have stopped trading stay in the graph for up to 119 days. In `build_trailing_average_metrics`, use `active_idx = np.sort(rec["cols"][mask.any(axis=1)])`, rerun with `--rebuild-graph-metrics`, and add the results to Section 4.3. Done.
- [x] **2. Check the bootstrap with longer blocks (`P2-d`, `P3-e`).** Resample whole years and update Section 4.2, especially the 60-day results. Done.
- [x] **3. Confirm the trailing cubes are current.** Their file dates should be later than the last change to `02-b`; rebuild and rerun P2 and P3 if not. Done.
- [x] **4. Evaluate continuous overlay sizing (`P3-f`) and WRDS macro/credit context (`01-b`, `P2-f`).** Add results to Sections 4.5 and 5.1. Check cost sensitivity at 10, 20 and 50 bps (`P3-g`) and fix the double delay in the `P2-f` overlay. Done.
- [ ] **5. Validate `macro_only` on an external market and ablate credit vs. Treasury spreads.** At 10 bps the 60-day `macro_only` overlay Sharpe gain is not significant (`p = 0.065`), and it vanishes at 20 bps (`P3-g`). Check if the signal holds on a non-US equity index.
- [ ] **6. Rerun the results affected by the fixes in Section 7.**
- [ ] **7. Run E6 on CRSP.**
