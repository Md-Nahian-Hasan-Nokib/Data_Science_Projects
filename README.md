# Data Science Projects — CodeAlpha Internship

Four data science projects completed for the **CodeAlpha Data Science Internship**, covering classification, exploratory and statistical analysis, and regression. Each project is self-contained, with its own dataset, script, results, charts and README.

## Projects

| Task | Project | Type | Model | Key result |
|---|---|---|---|---|
| 1 | [Iris Flower Classification](Iris%20Flower%20Classification/) | Multi-class classification | Support Vector Machine (RBF) | 96.7% test accuracy, ROC-AUC 0.997 |
| 2 | [Unemployment Analysis with Python](Unemployment%20Analysis%20with%20Python/) | Exploratory and statistical analysis | Random Forest, Welch t-test | COVID lockdown raised unemployment from 9.6% to 20.2% (p < 0.001) |
| 3 | [Car Price Prediction with Machine Learning](Car%20Price%20Prediction%20with%20Machine%20Learning/) | Regression | Gradient Boosting | Test R² 0.825, MAE ≈ 1.03 lakhs |
| 4 | [Sales Prediction Using Python](Sales%20Prediction%20Using%20Python/) | Regression and marketing analysis | Linear regression on engineered features | Test R² 0.995; same budget re-mixed: +32% to +39% sales |

## Repository structure

Every project follows the same layout:

```
<Project>/
├── README.md            what the project does, results, how to run it
├── requirements.txt     Python packages for this project
├── data/                raw dataset(s)
├── <script>.py          the full pipeline: cleaning -> analysis -> model -> outputs
├── outputs/             result tables (CSV / TXT)
│   └── charts/          generated charts (PNG)
└── REPORT.md            detailed write-up (Tasks 2 and 4)
```

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Md-Nahian-Hasan-Nokib/Data_Science_Projects.git
cd Data_Science_Projects
pip install -r requirements.txt          # installs packages for all four projects
```

Then run any project's script. Scripts locate their own data, so they work from any folder:

```bash
python "Iris Flower Classification/iris_classification.py"
python "Unemployment Analysis with Python/unemployment_analysis.py"
python "Car Price Prediction with Machine Learning/car_price_prediction.py"
python "Sales Prediction Using Python/sales_prediction.py"
```

Each run regenerates that project's `outputs/` folder. All random splits and models use `random_state=42`, so results are reproducible.

## Tools

Python · pandas · NumPy · scikit-learn · statsmodels · SciPy · Matplotlib · seaborn

## Author

**Md Nahian Hasan Nokib** · [GitHub](https://github.com/Md-Nahian-Hasan-Nokib)
