"""
Car price prediction (CodeAlpha Task 3).

Predicts the selling price of a used car (in lakhs) with a Gradient Boosting
Regressor.

    python car_price_prediction.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "car data.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUT_DIR, "charts")

RANDOM_STATE = 42
TARGET = "Selling_Price"
CATEGORICAL_COLUMNS = ["Fuel_Type", "Selling_type", "Transmission"]
GB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=1.0,
                 random_state=RANDOM_STATE)


def save_chart(filename):
    plt.savefig(os.path.join(CHART_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved outputs/charts/{filename}")


def load_data(path):
    df = pd.read_csv(path)
    if df.isnull().values.any():
        raise ValueError("Dataset has missing values")

    rows = len(df)
    df = df.drop_duplicates()
    print(f"Loaded {rows} rows, removed {rows - len(df)} duplicates -> {len(df)} rows")
    return df


def add_features(df):
    # Age drives depreciation better than the raw year. Car_Name has ~100
    # distinct values in 300 rows, too sparse to be a useful feature.
    df = df.copy()
    df["Car_Age"] = df["Year"].max() + 1 - df["Year"]
    return df.drop(columns=["Year", "Car_Name"])


def split_data(df):
    encoded = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True)
    X = encoded.drop(columns=[TARGET])
    y = encoded[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def plot_correlations(df):
    plt.figure(figsize=(7, 6))
    sns.heatmap(df.select_dtypes(include="number").corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    save_chart("correlation_heatmap.png")


def plot_predictions(y_test, y_pred):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="k")
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([0, max_val], [0, max_val], color="gray", linestyle="--", lw=1)
    plt.xlabel("Actual Selling Price (lakhs)")
    plt.ylabel("Predicted Selling Price (lakhs)")
    plt.title("Actual vs Predicted Selling Price - Gradient Boosting Regressor")
    save_chart("actual_vs_predicted.png")


def plot_feature_importance(model, feature_names):
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    plt.figure(figsize=(7, 5))
    importances.plot(kind="barh", color="#1f77b4")
    plt.xlabel("Importance")
    plt.title("Feature Importance - Gradient Boosting Regressor")
    save_chart("feature_importance.png")


def main():
    os.makedirs(CHART_DIR, exist_ok=True)

    df = add_features(load_data(DATA_PATH))
    plot_correlations(df)

    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    model = GradientBoostingRegressor(**GB_PARAMS)
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results = {
        "Model": "Gradient Boosting Regressor",
        "Test R2": r2_score(y_test, y_pred),
        "Test MAE": mean_absolute_error(y_test, y_pred),
        "Test RMSE": mean_squared_error(y_test, y_pred) ** 0.5,
        "CV Mean R2": cv_scores.mean(),
        "CV Std R2": cv_scores.std(),
    }
    pd.DataFrame([results]).to_csv(os.path.join(OUT_DIR, "model_results.csv"), index=False)

    plot_predictions(y_test, y_pred)
    plot_feature_importance(model, X_train.columns)

    print(f"\nTest R2:   {results['Test R2']:.4f}")
    print(f"Test MAE:  {results['Test MAE']:.4f} lakhs")
    print(f"Test RMSE: {results['Test RMSE']:.4f} lakhs")
    print(f"CV R2:     {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")


if __name__ == "__main__":
    main()
