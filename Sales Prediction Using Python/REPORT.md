# Sales Prediction using Python — Task 4 Report

**Dataset:** `archive/Advertising.csv`: 200 markets, each with advertising spend on **TV, Radio and Newspaper** and the resulting **Sales**. Units follow the standard documentation for this dataset (the ISLR *Advertising* data; the CSV itself has no units): spend is in **$ thousands** and sales in **thousands of units**.

**Run it:**

```bash
pip install -r requirements.txt
python sales_prediction.py                       # full pipeline -> outputs/ (CSVs + 9 charts)
python sales_prediction.py --predict 150 30 10   # forecast one plan: TV Radio [Newspaper], $k
```

**Headline results**

| | |
|---|---|
| Forecast accuracy (40 held-out markets) | **R² = 0.995**, average error **±350 units (3.0%)** |
| Best-value platform | **Radio**: about **213 extra units per extra $1,000** in a typical market, vs 38 for TV |
| Newspaper | **No measurable effect** on sales (95% CI −0.6 to +5.5 units per $1,000) |
| Same budget, better mix | **+32% to +39% predicted sales** from moving Newspaper money into Radio |

---

## 1. Problem framing

- **Regression, not time series.** The data has no date column; each row is a *different market*, not a different month. A time-series model (ARIMA, Prophet, …) would have no time order to learn from. The task is therefore set up as regression: *given an advertising plan, how many units will it sell?*
- **"Platform"** = TV / Radio / Newspaper (the three spend columns).
- **"Target segment"**: the dataset has **no customer-segment column**. The segmentation it does support is by **spend profile**: each market is tagged Low / Mid / High on TV and on Radio (tertiles), giving 9 market segments (Section 6). If segment-level data (demographics, region, customer type) becomes available, it can be added as a feature in the same pipeline.

## 2. Data cleaning & preparation

| Check | Result |
|---|---|
| Rows / columns | 200 rows; dropped the unnamed `1..200` row-counter column (an R export artifact, not data) |
| Missing values | 0 |
| Negative spend / sales | 0 |
| Duplicate rows | 0 |
| Outliers (1.5×IQR rule) | 2 in Newspaper ($114k, $100.9k). **Kept**: unusual but plausible spend levels, and deleting real markets would bias the model |
| Skew | All near-symmetric except Newspaper (+0.89, right-skewed) |

Columns are validated as numeric, so a malformed CSV fails loudly instead of silently producing wrong results. The clean data is saved to `outputs/cleaned_advertising.csv`.

**Train/test split:** 80/20 (`random_state=42`): **160 training markets, 40 held-out test markets**. The split happens *before* feature selection and model choice, so the test score is an honest estimate of real-world accuracy.

## 3. Exploratory findings

- **Correlation with sales:** TV 0.78, Radio 0.58, Newspaper 0.23 (`03_correlation_heatmap.png`).
- **TV has diminishing returns.** Sales climb steeply over the first ~$100k of TV, then flatten (`02_spend_vs_sales.png`).
- **TV and Radio reinforce each other (synergy).** Average sales by segment (`04_tv_radio_synergy_heatmap.png`), straight from the raw data with no model involved:

| | Low TV | Mid TV | High TV |
|---|---|---|---|
| **High Radio** | 10.4 | 18.6 | **22.9** |
| **Mid Radio** | 9.0 | 14.6 | 18.0 |
| **Low Radio** | 8.2 | 11.2 | 13.0 |

  Going from Low to High Radio adds +2.2k units in low-TV markets but **+9.9k units in high-TV markets**. Radio is far more effective when TV is also running.

## 4. Feature engineering & selection

**Transformations** (based on the patterns in Section 3):

| Feature | Why |
|---|---|
| `sqrt(TV)` | Captures TV's diminishing returns |
| `Radio` | Linear. No sign of saturation within the observed $0–50k range |
| `sqrt(TV) × Radio` | Captures the TV–Radio synergy |

**Should Newspaper be in the model?** No. The evidence, all from training data (`feature_selection.csv`):

1. **Its raw correlation with sales is borrowed from Radio.** Newspaper correlates 0.39 with Radio, so markets that buy newspaper ads also tend to buy radio. Once Radio is in a linear model, Newspaper's p-value is **0.70**.
2. **The effect is not caused by collinearity.** All VIFs are ≤ 1.18.
3. **The effect is practically negligible.** In the engineered model Newspaper reaches p = 0.04 on the training set, but its size is **+3.9 units per $1k vs ~211 for Radio**. Refit on all 200 markets it is not significant at all (p = 0.11, 95% CI −0.6 to +5.5 units).
4. **It doesn't improve out-of-sample accuracy.** Adding it changes CV RMSE from 0.4655 to 0.4639, a gain of 0.002, well inside one standard error (0.013).

## 5. Modeling

Eight candidate models were compared with **5-fold cross-validation repeated 10 times** (50 folds) on the training set. The final model was chosen by the **one-standard-error rule**: among models within one standard error of the best CV score, pick the simplest. The test set was not used for model selection.

| Model | CV R² | CV RMSE | Test R² | Test RMSE | Test MAPE |
|---|---|---|---|---|---|
| Engineered: sqrt(TV) × Radio + Newspaper | 0.991 | 0.464 | 0.994 | 0.433 | 3.1% |
| **Engineered: sqrt(TV) × Radio — selected** | **0.991** | **0.465** | **0.995** | **0.416** | **3.0%** |
| Polynomial degree 2 (Ridge) | 0.983 | 0.615 | 0.988 | 0.603 | 4.8% |
| Gradient Boosting (tuned) | 0.971 | 0.824 | 0.984 | 0.712 | 5.0% |
| Random Forest | 0.970 | 0.849 | 0.982 | 0.749 | 5.6% |
| Linear: TV × Radio interaction | 0.961 | 0.949 | 0.974 | 0.902 | 7.3% |
| Linear: TV + Radio | 0.884 | 1.658 | 0.901 | 1.771 | 15.1% |
| Linear: TV + Radio + Newspaper (baseline) | 0.882 | 1.673 | 0.899 | 1.782 | 15.2% |

*RMSE is in thousands of units. Full table: `model_comparison.csv`, chart: `05_model_comparison.png`.*

**Why a regression with engineered features beats Random Forest and Gradient Boosting here:** with only 160 training rows, tree ensembles must learn the TV curve and the synergy piece by piece, in steps. The engineered model is told their shape directly. The result is **44% lower error than the best tree model**, plus an equation a marketing team can read.

**Final model**, refit on all 200 markets (`final_model_coefficients.csv`). All terms have p < 0.001.

```
Sales = 4.444 + 0.4384·sqrt(TV) − 0.0501·Radio + 0.02151·sqrt(TV)·Radio
        R² = 0.993, residual std = 0.45k units
```

How to read it: Radio's effect per $1k is `−0.050 + 0.0215·sqrt(TV)`. It is positive once TV spend passes about $5k, and it grows with TV spend. In other words, **Radio needs TV to work, and works harder the more TV is running.**

**Diagnostics** (`06_actual_vs_predicted.png`): test predictions sit on the diagonal, and residuals show no pattern and no bias across Radio tiers. The largest errors are in the two markets with almost no TV spend (TV < $5k), where data is sparse.

## 6. How advertising changes affect sales

### Return on the next $1,000 (`08_marginal_return_by_channel.png`, `marginal_returns.csv`)

In a typical market (median spend: TV $150k, Radio $23k):

| Channel | Extra units per extra $1k |
|---|---|
| **Radio** | **213** |
| TV | 38 |
| Newspaper | 2.5 (not distinguishable from 0) |

Radio is the better next dollar in **85% of markets**. The exceptions are markets with very little TV, where TV's own steep early curve wins.

### Response curves (`07_response_curves.png`)

At $200k of TV, predicted sales are 10.6k units with no radio, 17.0k with $25k radio, and 23.2k with ~$50k radio.

### By market segment (`segment_insights.csv`)

| Segment | Markets | Avg sales | Next $1k → TV | Next $1k → Radio | Put the next $ into |
|---|---|---|---|---|---|
| Low TV / Low Radio | 25 | 8.2 | 39 | 108 | Radio |
| Low TV / Mid Radio | 19 | 9.0 | 71 | 90 | Radio |
| **Low TV / High Radio** | 23 | 10.4 | **100** | 89 | **TV** |
| Mid TV / Low Radio | 23 | 11.2 | 24 | 208 | Radio |
| Mid TV / Mid Radio | 25 | 14.6 | 36 | 218 | Radio |
| Mid TV / High Radio | 18 | 18.6 | 53 | 219 | Radio |
| **High TV / Low Radio** | 20 | 13.0 | 18 | **288** | **Radio** |
| High TV / Mid Radio | 21 | 18.0 | 31 | 284 | Radio |
| High TV / High Radio | 26 | 22.9 | 42 | 284 | Radio |

The biggest missed opportunity is **High TV / Low Radio** markets. They already pay for TV reach but get the least out of it: 13.0k units on ~$280k of spend. There, each extra $1k of radio returns ~288 units, about **16× the return on extra TV**.

### Budget re-mix at constant spend (`budget_reallocation_by_market.csv`, `09_budget_allocation.png`)

For every market, total spend was held fixed while the best TV/Radio split was searched. The search was **limited to spend levels actually seen in the data** (Radio ≤ $49.6k, TV ≤ $296.4k), so the model is never extrapolated.

- Predicted sales: **2,804k → 3,895k units (+38.9%)**, with the median market at +36%. 94% of markets gain more than 10%.
- Almost all Newspaper money moves out ($6,111k → $340k; what remains is in 10 markets whose budgets exceed what TV + Radio absorbed in the data).
- **Robustness check** (`reallocation_robustness.csv`): the same re-mixed plans, scored by models that assume no curve or synergy, still show **+32.5% (Random Forest)** and **+34.7% (Gradient Boosting)**. The gain is not an artifact of the chosen equation.

**Best split for a given budget** (`optimal_budget_split.csv`):

| Total budget | TV | Radio | Predicted sales |
|---|---|---|---|
| $50k | $32k | $18k | 8.2k units |
| $100k | $51k | $49k | 12.6k units |
| $150k | $100k | $50k | 17.0k units |
| $200k | $150k | $50k | 20.4k units |
| $300k | $250k | $50k | 25.8k units |

**Rule of thumb:** fund Radio up to ~$50k first, put the rest into TV, and spend nothing on Newspaper.

### Sample forecasts with 95% prediction intervals (`sample_forecasts.csv`)

| Plan | TV | Radio | Newspaper | Forecast (k units) |
|---|---|---|---|---|
| Current average mix | 147.0 | 23.3 | 30.6 | 14.7 (13.8–15.6) |
| **Same $201k budget, Newspaper → Radio** | 147.0 | 49.6 | 4.3 | **20.2 (19.3–21.1)** |
| TV-heavy | 250 | 10 | 10 | 14.3 (13.4–15.2) |
| Radio-heavy | 100 | 49 | 10 | 16.9 (16.0–17.8) |
| High budget | 280 | 49 | 0 | 27.0 (26.1–27.9) |

The TV-heavy plan spends **$111k more** than the radio-heavy plan and sells **2,600 fewer units**.

## 7. Recommendations for marketing strategy

1. **Stop funding Newspaper; move that budget to Radio.** Newspaper shows no measurable sales effect. For the average market this one change moves predicted sales from 14.7k to 20.2k units (+38%) at **zero extra cost**.
2. **Fix High-TV / Low-Radio markets first.** These 20 markets pay for TV reach but get the least from it. Adding radio there earns about 288 units per $1k, the highest return anywhere in the data.
3. **Always run TV and Radio together.** Radio barely moves sales without TV, and at $150k of TV each extra TV dollar earns ~3.4× more when Radio is near $50k than when it is zero (61 vs 18 units per $1k). Plan them as one campaign, not two separate budgets.
4. **Watch TV saturation.** With Radio at the typical $23k, an extra $1k of TV returns 66 units at $50k of TV, 38 units at $150k and 30 units at $250k. Once TV passes ~$100k, extra budget belongs in Radio (up to ~$50k).
5. **Test before scaling Radio past $50k.** The optimizer hits the highest Radio level seen in the data in 81% of markets, so the true optimum may be higher. Radio's returns above $50k are unknown, so run a controlled test (e.g., $60–80k in a few markets) before committing.
6. **Validate with a controlled experiment.** Run the re-mix in a randomly chosen group of markets and compare against similar markets that keep their current plan. This turns the model's estimate into a measured result.

## 8. Limitations

- **Correlation, not proven causation.** This is observational data. If high-potential markets were deliberately given more radio, part of the measured effect is selection rather than advertising. Recommendation 6 addresses this.
- **No time dimension.** The model forecasts sales *for a given spend plan*. It cannot capture seasonality, trends or ad carry-over effects (adstock). Dated, weekly data would allow a time-series or marketing-mix model.
- **Observed spend range only.** Forecasts are reliable within TV $0.7–296k and Radio $0–50k. The `--predict` command warns when a plan falls outside that range.
- **Small sample.** With 200 markets, the 95% prediction interval for any single market is about ±0.9k units.
- **Spend-profile segments only.** True customer or target-segment analysis needs segment data that this dataset does not include.

## 9. Files

| Path | Contents |
|---|---|
| `sales_prediction.py` | Full pipeline + `--predict` command-line forecaster |
| `outputs/cleaned_advertising.csv` | Validated dataset |
| `outputs/feature_selection.csv` | p-values, VIFs, Newspaper tests |
| `outputs/model_comparison.csv` | CV + hold-out metrics for all 8 models |
| `outputs/final_model_coefficients.csv` | Coefficients, standard errors, 95% CIs |
| `outputs/marginal_returns.csv` | Units gained per extra $1k, per channel |
| `outputs/segment_insights.csv` | 9 spend-profile segments + where the next dollar should go |
| `outputs/budget_reallocation_by_market.csv` | Optimal re-mix and predicted lift for each of the 200 markets |
| `outputs/reallocation_robustness.csv` | The same lift scored by Random Forest and Gradient Boosting |
| `outputs/optimal_budget_split.csv` | Best TV/Radio split for $50k–$300k budgets |
| `outputs/sample_forecasts.csv` | Example plans with 95% prediction intervals |
| `outputs/charts/01`–`09` | Distributions, scatter, correlation, synergy heatmap, model comparison, diagnostics, response curves, marginal returns, budget allocation |
