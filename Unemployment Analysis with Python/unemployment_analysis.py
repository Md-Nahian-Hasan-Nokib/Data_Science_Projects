

"""
Unemployment Analysis with Python - CodeAlpha Internship, Task 2
================================================================

Analyzes unemployment in India (2019-2020): data cleaning, trends over time,
rural vs urban gaps, the COVID-19 lockdown shock (tested with a Welch t-test),
seasonal patterns, state and zone rankings, and a Random Forest model that
predicts the unemployment rate.

Usage:
    python unemployment_analysis.py

Input:  data/Unemployment in India.csv, data/Unemployment_Rate_upto_11_2020.csv
Output: cleaned data, statistics and model metrics in outputs/, charts in outputs/charts/
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")


# =============================================================================
# SETTINGS
# Everything that might need tweaking lives here, in one place.
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUT_DIR, "charts")

INDIA_CSV = os.path.join(BASE_DIR, "data", "Unemployment in India.csv")
CSV_2020 = os.path.join(BASE_DIR, "data", "Unemployment_Rate_upto_11_2020.csv")

# India's national COVID-19 lockdown was announced on 24 March 2020 and took
# effect the next day. We treat April 2020 onward as "the COVID period".
LOCKDOWN_START = pd.Timestamp("2020-03-25")
COVID_CUTOFF = pd.Timestamp("2020-04-01")

# The source CSVs use ", " (comma + space) as their column separator, which
# leaves a leading space baked into every column name after the first.
# This map turns the (stripped) original names into short, code-friendly ones.
COLUMN_RENAME = {
    "Estimated Unemployment Rate (%)": "Unemployment_Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate",
}

# Chart colors, taken from a validated, colorblind-safe palette so every
# chart in this project looks consistent and stays readable for everyone.
COLORS = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
    "magenta": "#e87ba4", "green": "#008300", "violet": "#4a3aa7", "red": "#e34948",
}
CATEGORY_COLOR_ORDER = [COLORS["blue"], COLORS["orange"], COLORS["aqua"], COLORS["yellow"],
                        COLORS["magenta"], COLORS["green"], COLORS["violet"], COLORS["red"]]
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
GRIDLINE, CHART_SURFACE = "#e1e0d9", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": CHART_SURFACE, "axes.facecolor": CHART_SURFACE,
    "axes.edgecolor": GRIDLINE, "axes.labelcolor": INK_SECONDARY, "text.color": INK,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "grid.color": GRIDLINE,
    "axes.grid": True, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10.5, "figure.dpi": 130, "legend.frameon": False,
})


def section(title):
    """Print a banner so the console output is easy to scan while it runs."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def savefig(fig, filename):
    """Save a chart into outputs/charts and free its memory."""
    fig.savefig(os.path.join(CHART_DIR, filename), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {filename}")


# =============================================================================
# STEP 1 - LOAD & CLEAN THE DATA
# =============================================================================

def _strip_whitespace(df):
    """Remove the stray leading/trailing spaces baked into the raw CSVs."""
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include="object").columns:
        # .str.strip() leaves real missing values (NaN) as NaN.
        # Using .astype(str) instead would wrongly turn NaN into the literal text "nan".
        df[col] = df[col].str.strip()
    return df


def load_india_dataset():
    """
    Load 'Unemployment in India.csv' (May 2019 - Jun 2020, by state and
    Rural/Urban area) and return a clean, ready-to-analyze DataFrame.
    """
    df = pd.read_csv(INDIA_CSV)
    df = _strip_whitespace(df)

    # Drop rows that are entirely blank, then drop rows missing anything essential.
    df = df.dropna(how="all")
    df = df.dropna(subset=["Region", "Date", "Estimated Unemployment Rate (%)"])

    df = df.rename(columns=COLUMN_RENAME)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
    df = df.dropna(subset=["Date"])

    numeric_columns = ["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric_columns)

    # A rate has to be between 0% and 100% - drop anything outside that as bad data.
    df = df[df["Unemployment_Rate"].between(0, 100)]
    df = df.drop_duplicates()
    df = df.drop(columns=["Frequency"])  # every row says "Monthly" - not useful

    # Extra columns used later for grouping, charts, and the model.
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Is_Covid"] = df["Date"] >= COVID_CUTOFF
    df["Period"] = np.where(df["Is_Covid"], "COVID (Apr-Jun 2020)", "Pre-COVID")

    return df.sort_values("Date").reset_index(drop=True)


def load_2020_dataset():
    """
    Load 'Unemployment_Rate_upto_11_2020.csv' (Jan-Oct 2020, by state and
    geographic zone) and return a clean, ready-to-analyze DataFrame.
    """
    df = pd.read_csv(CSV_2020)
    df = _strip_whitespace(df)
    df = df.dropna(how="all")

    df = df.rename(columns=COLUMN_RENAME)
    df = df.rename(columns={"Region.1": "Zone"})  # 2nd "Region" column = geographic zone
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
    df = df.dropna(subset=["Date"])

    numeric_columns = ["Unemployment_Rate", "Employed", "Labour_Participation_Rate",
                       "longitude", "latitude"]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Unemployment_Rate", "Employed", "Labour_Participation_Rate"])

    df = df[df["Unemployment_Rate"].between(0, 100)]
    df = df.drop_duplicates()
    df = df.drop(columns=["Frequency"])

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Is_Covid"] = df["Date"] >= COVID_CUTOFF

    return df.sort_values("Date").reset_index(drop=True)


def load_and_clean_data():
    """Load both datasets, save the cleaned versions, and return them."""
    section("STEP 1 - LOAD & CLEAN")

    india = load_india_dataset()
    r2020 = load_2020_dataset()

    print(f"Unemployment in India.csv          -> {india.shape}, "
          f"{india['Date'].min().date()} to {india['Date'].max().date()}")
    print(f"Unemployment_Rate_upto_11_2020.csv -> {r2020.shape}, "
          f"{r2020['Date'].min().date()} to {r2020['Date'].max().date()}")

    india.to_csv(os.path.join(OUT_DIR, "cleaned_unemployment_india.csv"), index=False)
    r2020.to_csv(os.path.join(OUT_DIR, "cleaned_unemployment_2020.csv"), index=False)

    return india, r2020


# =============================================================================
# STEP 2 - EXPLORE THE DATA
# =============================================================================

def explore_data(india):
    """Print summary statistics and rank states by average unemployment rate."""
    section("STEP 2 - EXPLORATORY SUMMARY")

    summary = india[["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]].describe()
    print(summary)
    summary.to_csv(os.path.join(OUT_DIR, "summary_stats_india.csv"))

    state_avg = (india.groupby("Region")["Unemployment_Rate"]
                 .mean().sort_values(ascending=False))
    state_avg.to_csv(os.path.join(OUT_DIR, "state_avg_unemployment.csv"))

    print("\nTop 5 states by average unemployment rate:")
    print(state_avg.head(5).round(2))
    print("\nBottom 5 states by average unemployment rate:")
    print(state_avg.tail(5).round(2))

    return state_avg


# =============================================================================
# STEP 3 - VISUALIZE THE TRENDS
# =============================================================================

def chart_national_trend(india):
    """Chart 1: national average unemployment rate over time."""
    national = india.groupby("Date")["Unemployment_Rate"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(national["Date"], national["Unemployment_Rate"], color=COLORS["blue"], linewidth=2)
    ax.axvline(LOCKDOWN_START, color=COLORS["red"], linestyle="--", linewidth=1.3)
    ax.text(LOCKDOWN_START, ax.get_ylim()[1] * 0.95, "  Lockdown\n  announced",
            color=COLORS["red"], fontsize=9, va="top")
    ax.set_title("National Average Unemployment Rate Over Time (India)", fontsize=13, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%Y"))
    fig.autofmt_xdate()
    savefig(fig, "01_national_trend.png")


def chart_rural_vs_urban(india):
    """Chart 2: rural vs urban unemployment rate over time."""
    area_trend = india.groupby(["Date", "Area"])["Unemployment_Rate"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for area, color in zip(["Rural", "Urban"], [COLORS["blue"], COLORS["orange"]]):
        subset = area_trend[area_trend["Area"] == area]
        ax.plot(subset["Date"], subset["Unemployment_Rate"], color=color, linewidth=2, label=area)
    ax.axvline(LOCKDOWN_START, color=COLORS["red"], linestyle="--", linewidth=1.1, alpha=0.7)
    ax.set_title("Rural vs Urban Unemployment Rate Over Time", fontsize=13, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%Y"))
    fig.autofmt_xdate()
    savefig(fig, "02_rural_vs_urban_trend.png")


def chart_covid_impact(india):
    """Chart 3: average unemployment before COVID vs during lockdown, by area."""
    grouped = india.groupby(["Period", "Area"])["Unemployment_Rate"].mean().unstack()
    grouped = grouped.loc[["Pre-COVID", "COVID (Apr-Jun 2020)"]]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x_positions = np.arange(len(grouped.index))
    bar_width = 0.35
    for i, (area, color) in enumerate(zip(["Rural", "Urban"], [COLORS["blue"], COLORS["orange"]])):
        ax.bar(x_positions + (i - 0.5) * bar_width, grouped[area], width=bar_width,
               color=color, label=area, edgecolor=CHART_SURFACE, linewidth=2)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(grouped.index)
    ax.set_ylabel("Average Unemployment Rate (%)")
    ax.set_title("COVID-19 Impact on Unemployment (Pre vs During Lockdown)",
                 fontsize=12.5, loc="left")
    ax.legend()
    savefig(fig, "03_covid_impact_bar.png")


def chart_seasonal_pattern(india):
    """Chart 4: average unemployment by calendar month, using pre-COVID data
    only so the lockdown shock doesn't distort the seasonal picture."""
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    seasonal = (india[~india["Is_Covid"]].groupby("Month_Name")["Unemployment_Rate"]
                .mean().reindex(month_order).dropna())

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(seasonal.index, seasonal.values, color=COLORS["blue"],
           edgecolor=CHART_SURFACE, linewidth=1.5)
    ax.set_title("Seasonal Pattern - Avg Unemployment Rate by Month (Pre-COVID)",
                 fontsize=12.5, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    savefig(fig, "04_seasonal_pattern.png")


def chart_state_ranking(state_avg):
    """Chart 5: the 15 states with the highest average unemployment rate."""
    top_15 = state_avg.head(15).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_15.index, top_15.values, color=COLORS["blue"])
    ax.set_title("Top 15 States by Average Unemployment Rate", fontsize=12.5, loc="left")
    ax.set_xlabel("Unemployment Rate (%)")
    savefig(fig, "05_state_ranking_top15.png")


def chart_zone_comparison(r2020):
    """Chart 6: average unemployment rate by geographic zone (2020 dataset)."""
    zone_avg = r2020.groupby("Zone")["Unemployment_Rate"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(zone_avg.index, zone_avg.values, color=CATEGORY_COLOR_ORDER[:len(zone_avg)])
    ax.set_title("Average Unemployment Rate by Zone (Jan-Oct 2020)", fontsize=12.5, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    savefig(fig, "06_zone_comparison.png")


def chart_recovery_trend(r2020):
    """Chart 7: national trend through October 2020, showing the recovery
    after lockdown as India's economy gradually reopened."""
    national_2020 = r2020.groupby("Date")["Unemployment_Rate"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(national_2020["Date"], national_2020["Unemployment_Rate"],
            color=COLORS["blue"], linewidth=2)
    ax.axvline(LOCKDOWN_START, color=COLORS["red"], linestyle="--", linewidth=1.3)
    ax.text(LOCKDOWN_START, ax.get_ylim()[1] * 0.95, "  Lockdown",
            color=COLORS["red"], fontsize=9, va="top")
    ax.set_title("National Unemployment Rate: Lockdown to Recovery (Jan-Oct 2020)",
                 fontsize=12.5, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    savefig(fig, "07_recovery_trend_2020.png")


def chart_correlation_heatmap(india):
    """Chart 8: how strongly the numeric columns relate to one another."""
    correlation = india[["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]].corr()

    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(correlation, annot=True, fmt=".2f",
                cmap=sns.light_palette(COLORS["blue"], as_cmap=True),
                cbar=True, linewidths=1, linecolor=CHART_SURFACE, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation Matrix", fontsize=12.5, loc="left")
    savefig(fig, "08_correlation_heatmap.png")


def make_all_charts(india, r2020, state_avg):
    """Draw and save every chart for this project."""
    section("STEP 3 - VISUALIZATIONS")
    chart_national_trend(india)
    chart_rural_vs_urban(india)
    chart_covid_impact(india)
    chart_seasonal_pattern(india)
    chart_state_ranking(state_avg)
    chart_zone_comparison(r2020)
    chart_recovery_trend(r2020)
    chart_correlation_heatmap(india)


# =============================================================================
# STEP 4 - IS THE COVID-19 IMPACT STATISTICALLY REAL?
# =============================================================================

def test_covid_impact(india):
    """
    Compare average unemployment before COVID vs during lockdown using a
    Welch's t-test - this tells us whether the increase we see in the charts
    is a genuine effect, or could just be random month-to-month noise.
    """
    section("STEP 4 - COVID-19 IMPACT (WELCH T-TEST)")

    pre_covid = india.loc[~india["Is_Covid"], "Unemployment_Rate"]
    during_covid = india.loc[india["Is_Covid"], "Unemployment_Rate"]
    t_stat, p_value = stats.ttest_ind(during_covid, pre_covid, equal_var=False)

    is_significant = p_value < 0.05
    print(f"Pre-COVID mean:    {pre_covid.mean():.2f}%  (n={len(pre_covid)})")
    print(f"COVID period mean: {during_covid.mean():.2f}%  (n={len(during_covid)})")
    print(f"Difference: +{during_covid.mean() - pre_covid.mean():.2f} points")
    print(f"Welch t-test: t={t_stat:.2f}, p={p_value:.2e} "
          f"({'statistically significant' if is_significant else 'not significant'} at alpha=0.05)")

    with open(os.path.join(OUT_DIR, "covid_impact_ttest.txt"), "w") as f:
        f.write(f"Pre-COVID mean unemployment rate: {pre_covid.mean():.2f}% "
                f"(n={len(pre_covid)})\n")
        f.write(f"COVID period mean unemployment rate: {during_covid.mean():.2f}% "
                f"(n={len(during_covid)})\n")
        f.write(f"Absolute increase: {during_covid.mean() - pre_covid.mean():.2f} "
                f"percentage points\n")
        f.write(f"Welch t-test: t={t_stat:.4f}, p={p_value:.6e}\n")


# =============================================================================
# STEP 5 - PREDICT THE UNEMPLOYMENT RATE WITH A MACHINE LEARNING MODEL
# =============================================================================

# Which columns the model is allowed to look at.
CATEGORY_FEATURES = ["Region", "Area"]
NUMERIC_FEATURES = ["Year", "Month_sin", "Month_cos", "Labour_Participation_Rate", "Is_Covid"]
TARGET_COLUMN = "Unemployment_Rate"


def build_model_features(india):
    """
    Turn the cleaned data into a feature table the model can learn from.
    Month is encoded as sin/cos (instead of plain 1-12) so the model
    understands that December and January are next to each other, not far apart.
    """
    model_df = india.copy()
    model_df["Month_sin"] = np.sin(2 * np.pi * model_df["Month"] / 12)
    model_df["Month_cos"] = np.cos(2 * np.pi * model_df["Month"] / 12)

    X = model_df[CATEGORY_FEATURES + NUMERIC_FEATURES]
    y = model_df[TARGET_COLUMN]
    return X, y


def train_and_evaluate_model(india):
    """
    Split the data 80/20 into training and test sets, train a Random Forest
    model on the training set, and measure its accuracy on the test set -
    data the model has never seen, so the score reflects real predictive power.
    """
    section("STEP 5 - MODELING: PREDICT UNEMPLOYMENT RATE")

    X, y = build_model_features(india)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train size: {X_train.shape[0]} rows | Test size: {X_test.shape[0]} rows "
          f"({X_test.shape[0] / len(X):.0%} held out)")

    # One-hot encode the categorical columns (Region, Area); pass the numeric
    # columns through unchanged.
    preprocessing = ColumnTransformer(
        transformers=[("category_encoder", OneHotEncoder(handle_unknown="ignore"),
                       CATEGORY_FEATURES)],
        remainder="passthrough",
    )
    model = Pipeline([
        ("prep", preprocessing),
        ("random_forest", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    print(f"Random Forest   R2={r2:.3f}   MAE={mae:.2f}   RMSE={rmse:.2f}")

    pd.DataFrame([{"Model": "Random Forest", "R2": r2, "MAE": mae, "RMSE": rmse}]) \
        .to_csv(os.path.join(OUT_DIR, "model_metrics.csv"), index=False)

    chart_feature_importance(model)
    chart_actual_vs_predicted(y_test, predictions)


def chart_feature_importance(model):
    """Chart 9: which features the model relied on most."""
    encoded_names = model.named_steps["prep"].named_transformers_["category_encoder"] \
        .get_feature_names_out(CATEGORY_FEATURES)
    all_feature_names = list(encoded_names) + NUMERIC_FEATURES

    importances = pd.Series(model.named_steps["random_forest"].feature_importances_,
                            index=all_feature_names)
    top_features = importances.sort_values(ascending=False).head(12).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_features.index, top_features.values, color=COLORS["aqua"])
    ax.set_title("Random Forest - Top 12 Feature Importances", fontsize=12.5, loc="left")
    savefig(fig, "09_feature_importance.png")


def chart_actual_vs_predicted(y_test, predictions):
    """Chart 10: how close the model's predictions are to reality. Points
    on the dashed diagonal are perfect predictions."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_test, predictions, color=COLORS["blue"], alpha=0.5, s=22, edgecolor="none")

    axis_limits = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
    ax.plot(axis_limits, axis_limits, color=COLORS["red"], linestyle="--", linewidth=1.3)

    ax.set_xlabel("Actual Unemployment Rate (%)")
    ax.set_ylabel("Predicted Unemployment Rate (%)")
    ax.set_title("Actual vs Predicted - Random Forest", fontsize=12.5, loc="left")
    savefig(fig, "10_actual_vs_predicted.png")


# =============================================================================
# RUN EVERYTHING
# =============================================================================

def main():
    os.makedirs(CHART_DIR, exist_ok=True)

    india, r2020 = load_and_clean_data()
    state_avg = explore_data(india)
    make_all_charts(india, r2020, state_avg)
    test_covid_impact(india)
    train_and_evaluate_model(india)

    section("DONE")
    print(f"Cleaned data, charts, and metrics written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
