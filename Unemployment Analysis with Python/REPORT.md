# Unemployment Analysis with Python — Task 2 Report

**Datasets used** (already present in this folder, no download needed):

| File | Coverage | Granularity |
|---|---|---|
| `Unemployment in India.csv` | May 2019 – Jun 2020 | State x Rural/Urban |
| `Unemployment_Rate_upto_11_2020.csv` | Jan 2020 – Oct 2020 | State x Zone, with lat/long |

Run `python unemployment_analysis.py` to regenerate everything in `outputs/` (cleaned CSVs, 10 charts, summary stats, model metrics).

## 1. Data cleaning

- Stripped whitespace baked into every column name and string value (source CSVs use `", "` as the delimiter, e.g. `"Region, Date, ..."`).
- Dropped 28 fully-blank rows in the India dataset (trailing empty records).
- Parsed `Date` as `datetime` (`dd-mm-yyyy`), coerced numeric columns, dropped unparseable rows.
- Enforced `0% <= Unemployment Rate <= 100%`, removed exact duplicate rows, dropped the constant `Frequency` column.
- Engineered `Year`, `Month`, `Month_Name`, `Is_Covid` (>= 1 Apr 2020), and cyclic `Month_sin`/`Month_cos` features.
- Result: 740 clean records (India, 2019–2020) and 267 clean records (2020 zone dataset).

## 2. Key findings

### COVID-19 impact — confirmed and large
- Pre-COVID average unemployment: **9.61%** (n=588). During lockdown (Apr–Jun 2020): **20.19%** (n=152).
- **+10.58 percentage points**, Welch's t-test t=7.85, p=4.6e-13 — highly statistically significant, not noise.
- Both rural and urban unemployment spiked (chart `03_covid_impact_bar.png`), with **urban areas hit harder** (~22% vs ~18% during lockdown) — consistent with urban informal/gig/service-sector jobs being more exposed to lockdown restrictions than agriculture-linked rural work.
- The national trend (`01_national_trend.png`) shows unemployment jumping from ~10% to a peak of ~24.9% in May 2020, then a partial recovery to ~12% by June 2020 as the first lockdown eased.
- Extending into October 2020 with the second dataset (`07_recovery_trend_2020.png`) confirms recovery continued through mid-2020 as unlock phases progressed, though not fully back to pre-COVID levels within the observed window.

### Seasonal trends (pre-COVID baseline)
- Excluding the COVID shock, unemployment has a mild but real seasonal rhythm (`04_seasonal_pattern.png`): a **peak in March** (~10.7%) and a **trough around May/September** (~8.8–9.0%), likely tied to agricultural labor cycles (sowing/harvest) and the fiscal-year-end hiring lull.
- The swing is modest (~2 points) compared to the COVID shock (~11 points) — seasonality is a second-order effect next to the pandemic disruption.

### Regional disparities
- Highest average unemployment: **Tripura (28.4%)**, **Haryana (26.3%)**, **Jharkhand (20.6%)**, **Bihar (18.9%)**, **Himachal Pradesh (18.5%)**.
- Lowest: **Meghalaya (4.8%)**, **Odisha (5.7%)**, **Assam (6.4%)**, **Uttarakhand (6.6%)**, **Gujarat (6.7%)**.
- By zone (`06_zone_comparison.png`): **North** and **East** zones run highest through 2020; **West** is consistently lowest — a >2x gap in unemployment rate between the best- and worst-performing zones.

### What predicts unemployment rate
- A Random Forest regressor reaches R²=0.67 on held-out test data, meaning the relationship is meaningfully non-linear/state-specific — tree splits capture per-state effects that a straight-line model would blur.
- Feature importance (`09_feature_importance.png`) ranks `Is_Covid` as the single strongest predictor, followed by state identity (Puducherry, Tripura, Haryana) and Labour Participation Rate — confirming COVID and geography, not season, dominate the signal.

## 3. Modeling — train/test split

- Target: `Estimated Unemployment Rate (%)`. Features: `Region`, `Area` (one-hot encoded), `Year`, cyclic month, `Labour_Participation_Rate`, `Is_Covid`.
- Split: **80% train / 20% test** (`train_test_split(..., test_size=0.2, random_state=42)`) — 592 train rows, 148 test rows, held out from training entirely and used only for evaluation.
- Model: **Random Forest Regressor** (300 trees).

| Model | R² (test) | MAE | RMSE |
|---|---|---|---|
| **Random Forest** | **0.67** | **3.22** | **5.67** |

The actual-vs-predicted diagnostic (`10_actual_vs_predicted.png`) shows it tracks the bulk of the data well but under-predicts a handful of extreme outlier states/months (e.g. Tripura's 70%+ spike), which is expected given how few extreme examples exist to learn from.

*A Linear Regression baseline was tried earlier and dropped from the pipeline at the user's request — it scored R²=0.49, meaningfully worse than the Random Forest, so nothing was lost by removing it.*

## 4. Policy implications

1. **Targeted state relief, not a national blanket policy.** Tripura, Haryana, Jharkhand, and Bihar consistently run 2–4x the unemployment rate of Gujarat, Meghalaya, or Odisha — employment schemes and stimulus should be weighted toward these states rather than distributed uniformly.
2. **Urban safety nets need to scale faster in a crisis.** Urban unemployment rose more sharply than rural during lockdown, suggesting urban informal/gig workers need faster-disbursing income support (vs. rural workers who could partially fall back on agriculture/MGNREGA-style programs).
3. **Build in a March-hiring-lull buffer.** The mild but real seasonal peak in March suggests a recurring fiscal-year-end pattern worth smoothing with counter-cyclical hiring incentives.
4. **Monitor Labour Participation Rate alongside the unemployment rate.** It's the top non-categorical predictor in the model — a falling participation rate can mask true labor-market distress (discouraged workers leaving the workforce rather than being recorded as unemployed).
5. **Recovery is real but partial.** The Jan–Oct 2020 trend shows unemployment easing after peak lockdown but not returning to pre-COVID baseline within the observed window — continued support was warranted through late 2020, not a sharp policy cutoff at the end of the first lockdown.

## 5. Output index

```
outputs/
  cleaned_unemployment_india.csv       cleaned Dataset 1
  cleaned_unemployment_2020.csv        cleaned Dataset 2
  summary_stats_india.csv              descriptive statistics
  state_avg_unemployment.csv           state ranking
  covid_impact_ttest.txt               pre vs during COVID t-test
  model_metrics.csv                    Random Forest R²/MAE/RMSE
  charts/
    01_national_trend.png
    02_rural_vs_urban_trend.png
    03_covid_impact_bar.png
    04_seasonal_pattern.png
    05_state_ranking_top15.png
    06_zone_comparison.png
    07_recovery_trend_2020.png
    08_correlation_heatmap.png
    09_feature_importance.png
    10_actual_vs_predicted.png
```
