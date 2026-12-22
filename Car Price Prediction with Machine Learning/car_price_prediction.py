"""
Car Price Prediction with Machine Learning - CodeAlpha Internship, Task 3
=========================================================================

Predicts the selling price of a used car (in lakhs) from its original
showroom price, age, mileage, fuel type, seller type, transmission and
number of previous owners, using a Gradient Boosting Regressor.

Usage:
    python car_price_prediction.py

Input:  data/car data.csv
Output: outputs/model_results.csv and charts in outputs/charts/
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "car data.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUT_DIR, "charts")

RANDOM_STATE = 42
CATEGORICAL_COLUMNS = ["Fuel_Type", "Selling_type", "Transmission"]

# Gradient Boosting settings: 300 shallow trees (depth 4) with a small learning
# rate (0.05), a standard setup that limits overfitting on a ~300-row dataset.
GB_PARAMS = dict(
    n_estimators=300, max_depth=4, learning_rate=0.05, subsample=1.0,
    random_state=RANDOM_STATE,
)


def load_dataset(path):
    """Read the car price CSV file into a DataFrame."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from "
          f"'{os.path.relpath(path, BASE_DIR)}'")
    return df


def clean_dataset(df):
    """Remove duplicates, validate the data, and check for missing values."""
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        raise ValueError(f"Dataset has {missing_count} missing values - please investigate.")

    rows_before = len(df)
    df = df.drop_duplicates()
    duplicates_removed = rows_before - len(df)
    print(f"Removed {duplicates_removed} duplicate row(s) -> {len(df)} rows remain")
    return df


def engineer_features(df):
    """
    Replace Year with Car_Age (how many years old the car is), which is what
    actually drives depreciation. Car_Name is dropped: it has ~100 distinct
    values across 300 rows, too sparse to encode as a feature reliably, and
    Present_Price already captures the brand's market positioning.
    """
    reference_year = df["Year"].max() + 1
    df["Car_Age"] = reference_year - df["Year"]
    df = df.drop(columns=["Year", "Car_Name"])
    print(f"Engineered Car_Age (reference year: {reference_year}); dropped Year and Car_Name")
    return df


def save_exploratory_plots(df):
    """Save a correlation heatmap of the numeric features against Selling_Price."""
    numeric_df = df.select_dtypes(include="number")
    plt.figure(figsize=(7, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.savefig(os.path.join(CHART_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved outputs/charts/correlation_heatmap.png")


def encode_and_split(df):
    """One-hot encode categorical columns, then split into train/test sets."""
    df_encoded = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True)

    X = df_encoded.drop(columns=["Selling_Price"])
    y = df_encoded["Selling_Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Held out {len(X_test)} test samples; "
          f"{len(X_train)} remain for training/cross-validation")
    return X_train, X_test, y_train, y_test, X.columns


def cross_validate_model(X_train, y_train):
    """Run 5-fold cross-validation on the training portion only (never the held-out test set)."""
    model = GradientBoostingRegressor(**GB_PARAMS)
    r2_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    return r2_scores


def train_model(X_train, y_train):
    """
    Train the final Gradient Boosting Regressor on the training set.
    Boosted trees handle the mix of numeric and one-hot features and the
    non-linear effect of age and mileage on price without manual feature
    transformations.
    """
    model = GradientBoostingRegressor(**GB_PARAMS)
    model.fit(X_train, y_train)
    return model


def save_prediction_plot(y_test, y_pred):
    """Save a scatter plot comparing actual vs predicted selling prices."""
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="k")
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([0, max_val], [0, max_val], color="gray", linestyle="--", lw=1)
    plt.xlabel("Actual Selling Price (lakhs)")
    plt.ylabel("Predicted Selling Price (lakhs)")
    plt.title("Actual vs Predicted Selling Price - Gradient Boosting Regressor")
    plt.savefig(os.path.join(CHART_DIR, "actual_vs_predicted.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved outputs/charts/actual_vs_predicted.png")


def save_feature_importance_plot(model, feature_names):
    """Save a bar chart of feature importances from the trained model."""
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    plt.figure(figsize=(7, 5))
    importances.plot(kind="barh", color="#1f77b4")
    plt.xlabel("Importance")
    plt.title("Feature Importance - Gradient Boosting Regressor")
    plt.savefig(os.path.join(CHART_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved outputs/charts/feature_importance.png")


def save_results_summary(test_r2, test_mae, test_rmse, cv_r2_scores):
    """Save a one-row CSV summarizing every metric computed for this model."""
    pd.DataFrame({
        "Model": ["Gradient Boosting Regressor"],
        "Test R2": [test_r2],
        "Test MAE": [test_mae],
        "Test RMSE": [test_rmse],
        "CV Mean R2": [cv_r2_scores.mean()],
        "CV Std R2": [cv_r2_scores.std()],
    }).to_csv(os.path.join(OUT_DIR, "model_results.csv"), index=False)
    print("Saved outputs/model_results.csv")


def main():
    os.makedirs(CHART_DIR, exist_ok=True)

    print("STEP 1: Load & clean the dataset")
    df = load_dataset(DATA_PATH)
    df = clean_dataset(df)

    print("\nSTEP 2: Feature engineering")
    df = engineer_features(df)

    print("\nSTEP 3: Exploratory data analysis")
    save_exploratory_plots(df)

    print("\nSTEP 4: Encode categorical features and split the data")
    X_train, X_test, y_train, y_test, feature_names = encode_and_split(df)

    print("\nSTEP 5: Cross-validate on the training set, then fit the final model")
    cv_r2_scores = cross_validate_model(X_train, y_train)
    model = train_model(X_train, y_train)

    print("\nSTEP 6: Evaluate once on the held-out test set")
    y_pred = model.predict(X_test)
    test_r2 = r2_score(y_test, y_pred)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_rmse = mean_squared_error(y_test, y_pred) ** 0.5

    save_prediction_plot(y_test, y_pred)
    save_feature_importance_plot(model, feature_names)
    save_results_summary(test_r2, test_mae, test_rmse, cv_r2_scores)

    print("\n=== Gradient Boosting Regressor - Final Results ===")
    print(f"Test R2:            {test_r2:.4f}")
    print(f"Test MAE:           {test_mae:.4f} lakhs")
    print(f"Test RMSE:          {test_rmse:.4f} lakhs")
    print(f"5-Fold CV R2:       {cv_r2_scores.mean():.4f} (+/- {cv_r2_scores.std():.4f})")


if __name__ == "__main__":
    main()
