# Sales Prediction using Python

CodeAlpha Data Science Internship, Task 4: predict product sales from advertising spend on TV, Radio and Newspaper, measure how changes in advertising affect sales, and turn that into budget recommendations.

**Full write-up: [REPORT.md](REPORT.md)**

## Results

- **Model:** linear regression on engineered features (√TV, Radio, √TV × Radio), selected from 8 candidates by repeated cross-validation.
- **Accuracy on 40 held-out markets:** R² = 0.995, mean absolute error ≈ 350 units (3%).
- **Return on the next $1,000 (typical market):** Radio ≈ 213 units, TV ≈ 38 units, Newspaper ≈ 0.
- **Recommendation:** with the same total budget, moving Newspaper spend into Radio raises predicted sales by 32–39%.

## Run

```bash
pip install -r requirements.txt
python sales_prediction.py                       # full pipeline -> outputs/ (tables + 9 charts)
python sales_prediction.py --predict 150 30 10   # forecast one plan: TV Radio [Newspaper], in $ thousands
```

## Layout

| Path | Contents |
|---|---|
| `data/Advertising.csv` | Dataset (200 markets) |
| `sales_prediction.py` | Cleaning, feature selection, model comparison, impact analysis, budget optimization, forecasting |
| `outputs/` | Result tables (CSV) |
| `outputs/charts/` | Charts `01`–`09` |
| `REPORT.md` | Methods, findings, recommendations, limitations |
| `requirements.txt` | Python packages needed |
