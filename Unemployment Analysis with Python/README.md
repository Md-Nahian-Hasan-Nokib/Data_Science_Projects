# Unemployment Analysis with Python

CodeAlpha Data Science Internship: analyze unemployment in India from 2019 to 2020, covering the impact of COVID-19, seasonal patterns, and differences between states, regions, and rural and urban areas.

**Full write-up: [REPORT.md](REPORT.md)**

## Results

- **COVID-19 impact:** average unemployment rose from **9.61%** before COVID to **20.19%** during the April–June 2020 lockdown, an increase of 10.58 percentage points (Welch's t-test, p = 4.6 × 10⁻¹³). Urban areas were hit harder than rural ones.
- **Peak and recovery:** unemployment peaked at about 24.9% in May 2020 and eased through October 2020, though it had not returned to pre-COVID levels by then.
- **Seasonality:** a mild pattern before COVID, peaking in March (~10.7%) and lowest around May and September (~8.8–9.0%).
- **Regional gaps:** highest average unemployment in Tripura (28.4%), Haryana (26.3%) and Jharkhand (20.6%); lowest in Meghalaya (4.8%), Odisha (5.7%) and Assam (6.4%).
- **Model:** a Random Forest predicting the unemployment rate reaches R² = 0.67 on held-out data. The COVID period and the state are its strongest predictors.

## Data

| File | Coverage | Detail |
|---|---|---|
| `data/Unemployment in India.csv` | May 2019 – Jun 2020 | By state, rural vs urban |
| `data/Unemployment_Rate_upto_11_2020.csv` | Jan 2020 – Oct 2020 | By state and geographic zone |

## Run

```bash
pip install -r requirements.txt
python unemployment_analysis.py
```

This regenerates everything in `outputs/`: cleaned data, summary statistics, the t-test result, model metrics and 10 charts.

## Files

| Path | Contents |
|---|---|
| `unemployment_analysis.py` | Cleaning, analysis, statistical test, model and charts |
| `REPORT.md` | Methods, findings and policy implications |
| `requirements.txt` | Python packages needed |
| `outputs/*.csv` | Cleaned datasets, state ranking, summary statistics, model metrics |
| `outputs/covid_impact_ttest.txt` | Before vs during COVID t-test |
| `outputs/charts/01`–`10` | National trend, rural vs urban, COVID impact, seasonality, state and zone comparisons, recovery, correlation, feature importance, actual vs predicted |
