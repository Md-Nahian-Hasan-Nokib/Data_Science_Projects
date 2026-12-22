"""
Unemployment analysis for India, 2019-2020 (CodeAlpha Task 2).

Cleans two unemployment datasets, charts the trends, tests the COVID-19
lockdown impact with a Welch t-test and fits a Random Forest that predicts the
unemployment rate.

    python unemployment_analysis.py
"""

import os
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUT_DIR, "charts")
INDIA_CSV = os.path.join(BASE_DIR, "data", "Unemployment in India.csv")
CSV_2020 = os.path.join(BASE_DIR, "data", "Unemployment_Rate_upto_11_2020.csv")

# The national lockdown was announced on 24 March 2020; April onward counts as the COVID period.
LOCKDOWN_START = pd.Timestamp("2020-03-25")
COVID_CUTOFF = pd.Timestamp("2020-04-01")

COLUMN_RENAME = {
    "Estimated Unemployment Rate (%)": "Unemployment_Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate",
}
RATE_COLUMNS = ["Unemployment_Rate", "Employed", "Labour_Participation_Rate"]

CATEGORY_FEATURES = ["Region", "Area"]
NUMERIC_FEATURES = ["Year", "Month_sin", "Month_cos", "Labour_Participation_Rate", "Is_Covid"]
TARGET = "Unemployment_Rate"

COLORS = {
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
    "magenta": "#e87ba4", "green": "#008300", "violet": "#4a3aa7", "red": "#e34948",
}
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
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def save_chart(fig, filename):
    fig.savefig(os.path.join(CHART_DIR, filename), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {filename}")


def save_csv(data, filename, **kwargs):
    data.to_csv(os.path.join(OUT_DIR, filename), **kwargs)


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------

def read_raw(path):
    # The CSVs use ", " as a separator, which leaves a leading space on every
    # column name and value.
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df.dropna(how="all")


def clean(df, numeric_columns):
    df = df.rename(columns=COLUMN_RENAME)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
    df = df.dropna(subset=["Date"])

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=RATE_COLUMNS)

    df = df[df["Unemployment_Rate"].between(0, 100)]
    df = df.drop_duplicates().drop(columns=["Frequency"])

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Is_Covid"] = df["Date"] >= COVID_CUTOFF
    return df


def load_india_dataset():
    """May 2019 - Jun 2020, by state and rural/urban area."""
    df = read_raw(INDIA_CSV)
    df = df.dropna(subset=["Region", "Date", "Estimated Unemployment Rate (%)"])
    df = clean(df, RATE_COLUMNS)
    df["Period"] = np.where(df["Is_Covid"], "COVID (Apr-Jun 2020)", "Pre-COVID")
    return df.sort_values("Date").reset_index(drop=True)


def load_2020_dataset():
    """Jan - Oct 2020, by state and geographic zone."""
    df = read_raw(CSV_2020).rename(columns={"Region.1": "Zone"})
    df = clean(df, RATE_COLUMNS + ["longitude", "latitude"])
    return df.sort_values("Date").reset_index(drop=True)


def load_data():
    section("LOAD & CLEAN")
    india = load_india_dataset()
    r2020 = load_2020_dataset()

    for name, df in [("India 2019-20", india), ("India 2020 by zone", r2020)]:
        print(f"{name:<20} {df.shape}, "
              f"{df['Date'].min().date()} to {df['Date'].max().date()}")

    save_csv(india, "cleaned_unemployment_india.csv", index=False)
    save_csv(r2020, "cleaned_unemployment_2020.csv", index=False)
    return india, r2020


def summarize(india):
    section("SUMMARY")
    summary = india[RATE_COLUMNS].describe()
    print(summary)
    save_csv(summary, "summary_stats_india.csv")

    state_avg = india.groupby("Region")["Unemployment_Rate"].mean().sort_values(ascending=False)
    save_csv(state_avg, "state_avg_unemployment.csv")

    print("\nHighest average unemployment:")
    print(state_avg.head(5).round(2))
    print("\nLowest average unemployment:")
    print(state_avg.tail(5).round(2))
    return state_avg


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def chart_national_trend(india):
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
    save_chart(fig, "01_national_trend.png")


def chart_rural_vs_urban(india):
    trend = india.groupby(["Date", "Area"])["Unemployment_Rate"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for area, color in [("Rural", COLORS["blue"]), ("Urban", COLORS["orange"])]:
        subset = trend[trend["Area"] == area]
        ax.plot(subset["Date"], subset["Unemployment_Rate"], color=color, linewidth=2, label=area)
    ax.axvline(LOCKDOWN_START, color=COLORS["red"], linestyle="--", linewidth=1.1, alpha=0.7)
    ax.set_title("Rural vs Urban Unemployment Rate Over Time", fontsize=13, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b-%Y"))
    fig.autofmt_xdate()
    save_chart(fig, "02_rural_vs_urban_trend.png")


def chart_covid_impact(india):
    grouped = india.groupby(["Period", "Area"])["Unemployment_Rate"].mean().unstack()
    grouped = grouped.loc[["Pre-COVID", "COVID (Apr-Jun 2020)"]]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(grouped.index))
    width = 0.35
    for i, (area, color) in enumerate([("Rural", COLORS["blue"]), ("Urban", COLORS["orange"])]):
        ax.bar(x + (i - 0.5) * width, grouped[area], width=width,
               color=color, label=area, edgecolor=CHART_SURFACE, linewidth=2)
    ax.set_xticks(x)
    ax.set_xticklabels(grouped.index)
    ax.set_ylabel("Average Unemployment Rate (%)")
    ax.set_title("COVID-19 Impact on Unemployment (Pre vs During Lockdown)",
                 fontsize=12.5, loc="left")
    ax.legend()
    save_chart(fig, "03_covid_impact_bar.png")


def chart_seasonal_pattern(india):
    # Pre-COVID months only, so the lockdown spike doesn't hide the seasonal pattern.
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    seasonal = (india[~india["Is_Covid"]].groupby("Month_Name")["Unemployment_Rate"]
                .mean().reindex(months).dropna())

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(seasonal.index, seasonal.values, color=COLORS["blue"],
           edgecolor=CHART_SURFACE, linewidth=1.5)
    ax.set_title("Seasonal Pattern - Avg Unemployment Rate by Month (Pre-COVID)",
                 fontsize=12.5, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    save_chart(fig, "04_seasonal_pattern.png")


def chart_state_ranking(state_avg):
    top_15 = state_avg.head(15).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_15.index, top_15.values, color=COLORS["blue"])
    ax.set_title("Top 15 States by Average Unemployment Rate", fontsize=12.5, loc="left")
    ax.set_xlabel("Unemployment Rate (%)")
    save_chart(fig, "05_state_ranking_top15.png")


def chart_zone_comparison(r2020):
    zone_avg = r2020.groupby("Zone")["Unemployment_Rate"].mean().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(zone_avg.index, zone_avg.values, color=list(COLORS.values())[:len(zone_avg)])
    ax.set_title("Average Unemployment Rate by Zone (Jan-Oct 2020)", fontsize=12.5, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    save_chart(fig, "06_zone_comparison.png")


def chart_recovery_trend(r2020):
    national = r2020.groupby("Date")["Unemployment_Rate"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(national["Date"], national["Unemployment_Rate"], color=COLORS["blue"], linewidth=2)
    ax.axvline(LOCKDOWN_START, color=COLORS["red"], linestyle="--", linewidth=1.3)
    ax.text(LOCKDOWN_START, ax.get_ylim()[1] * 0.95, "  Lockdown",
            color=COLORS["red"], fontsize=9, va="top")
    ax.set_title("National Unemployment Rate: Lockdown to Recovery (Jan-Oct 2020)",
                 fontsize=12.5, loc="left")
    ax.set_ylabel("Unemployment Rate (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save_chart(fig, "07_recovery_trend_2020.png")


def chart_correlation(india):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(india[RATE_COLUMNS].corr(), annot=True, fmt=".2f",
                cmap=sns.light_palette(COLORS["blue"], as_cmap=True),
                cbar=True, linewidths=1, linecolor=CHART_SURFACE, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation Matrix", fontsize=12.5, loc="left")
    save_chart(fig, "08_correlation_heatmap.png")


def make_charts(india, r2020, state_avg):
    section("CHARTS")
    chart_national_trend(india)
    chart_rural_vs_urban(india)
    chart_covid_impact(india)
    chart_seasonal_pattern(india)
    chart_state_ranking(state_avg)
    chart_zone_comparison(r2020)
    chart_recovery_trend(r2020)
    chart_correlation(india)


# ---------------------------------------------------------------------------
# COVID-19 impact test
# ---------------------------------------------------------------------------

def test_covid_impact(india):
    section("COVID-19 IMPACT (WELCH T-TEST)")
    pre = india.loc[~india["Is_Covid"], "Unemployment_Rate"]
    during = india.loc[india["Is_Covid"], "Unemployment_Rate"]
    t_stat, p_value = stats.ttest_ind(during, pre, equal_var=False)
    increase = during.mean() - pre.mean()

    print(f"Pre-COVID mean:    {pre.mean():.2f}%  (n={len(pre)})")
    print(f"COVID period mean: {during.mean():.2f}%  (n={len(during)})")
    print(f"Difference: +{increase:.2f} points")
    print(f"Welch t-test: t={t_stat:.2f}, p={p_value:.2e} "
          f"({'significant' if p_value < 0.05 else 'not significant'} at alpha=0.05)")

    with open(os.path.join(OUT_DIR, "covid_impact_ttest.txt"), "w") as f:
        f.write(f"Pre-COVID mean unemployment rate: {pre.mean():.2f}% (n={len(pre)})\n")
        f.write(f"COVID period mean unemployment rate: {during.mean():.2f}% "
                f"(n={len(during)})\n")
        f.write(f"Absolute increase: {increase:.2f} percentage points\n")
        f.write(f"Welch t-test: t={t_stat:.4f}, p={p_value:.6e}\n")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_features(india):
    df = india.copy()
    # Encode the month as a point on a circle so December sits next to January.
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
    return df[CATEGORY_FEATURES + NUMERIC_FEATURES], df[TARGET]


def train_model(india):
    section("MODEL: PREDICT UNEMPLOYMENT RATE")
    X, y = build_features(india)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    preprocessing = ColumnTransformer(
        [("category_encoder", OneHotEncoder(handle_unknown="ignore"), CATEGORY_FEATURES)],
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
    print(f"Random Forest  R2={r2:.3f}  MAE={mae:.2f}  RMSE={rmse:.2f}")
    save_csv(pd.DataFrame([{"Model": "Random Forest", "R2": r2, "MAE": mae, "RMSE": rmse}]),
             "model_metrics.csv", index=False)

    chart_feature_importance(model)
    chart_actual_vs_predicted(y_test, predictions)


def chart_feature_importance(model):
    encoder = model.named_steps["prep"].named_transformers_["category_encoder"]
    names = list(encoder.get_feature_names_out(CATEGORY_FEATURES)) + NUMERIC_FEATURES
    importances = pd.Series(model.named_steps["random_forest"].feature_importances_, index=names)
    top = importances.sort_values(ascending=False).head(12).sort_values()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color=COLORS["aqua"])
    ax.set_title("Random Forest - Top 12 Feature Importances", fontsize=12.5, loc="left")
    save_chart(fig, "09_feature_importance.png")


def chart_actual_vs_predicted(y_test, predictions):
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_test, predictions, color=COLORS["blue"], alpha=0.5, s=22, edgecolor="none")
    limits = [min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())]
    ax.plot(limits, limits, color=COLORS["red"], linestyle="--", linewidth=1.3)
    ax.set_xlabel("Actual Unemployment Rate (%)")
    ax.set_ylabel("Predicted Unemployment Rate (%)")
    ax.set_title("Actual vs Predicted - Random Forest", fontsize=12.5, loc="left")
    save_chart(fig, "10_actual_vs_predicted.png")


def main():
    os.makedirs(CHART_DIR, exist_ok=True)
    india, r2020 = load_data()
    state_avg = summarize(india)
    make_charts(india, r2020, state_avg)
    test_covid_impact(india)
    train_model(india)
    print(f"\nDone. Outputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
