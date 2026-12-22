"""
Sales Prediction using Python - CodeAlpha Internship, Task 4
=============================================================

Predicts product sales from advertising spend on three platforms
(TV, Radio, Newspaper), measures how changes in advertising change sales,
and turns that into budget recommendations.

Usage
-----
    python sales_prediction.py                       # full pipeline -> outputs/
    python sales_prediction.py --predict 150 30 10   # forecast one plan (TV Radio [Newspaper])

Data: archive/Advertising.csv - 200 markets, one row each.
Units (as documented for this classic dataset, the ISLR "Advertising" data;
the CSV itself carries no units): spend in thousands of dollars, Sales in
thousands of units sold.

There is no date column, so this is a cross-sectional REGRESSION problem,
not a time-series one: each row is a different market, not a different month.
"""

import argparse
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")


# =============================================================================
# SETTINGS
# =============================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "archive", "Advertising.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUT_DIR, "charts")

RANDOM_STATE = 42
TEST_SIZE = 0.2
CHANNELS = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"

# 5-fold CV repeated 10 times = 50 scores per model. With only 160 training
# rows, a single 5-fold split is noisy; repeating it makes the ranking stable.
CV = RepeatedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)

# Colors: the validated, colorblind-safe default palette (light mode).
# Each platform keeps the same color in every chart.
CHANNEL_COLORS = {"TV": "#257de0", "Radio": "#f47230", "Newspaper": "#00b894"}
NEUTRAL = "#8a8a8a"                                   # "everything else" gray
BLUE_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # sequential
ORDINAL_BLUES = ["#84b9f3", "#257de0", "#0e3d7e"]     # low -> mid -> high
# Diverging: negative = red, zero = neutral gray, positive = blue.
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", ["#ec4647", "#efefef", "#257de0"])
INK, INK_SECONDARY = "#191919", "#666666"
GRIDLINE, AXIS_LINE, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"

plt.rcParams.update({
    # Labels contain dollar amounts; without this, matplotlib reads "$...$" as math markup.
    "text.parse_math": False, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS_LINE, "axes.labelcolor": INK_SECONDARY, "text.color": INK,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "axes.grid": True, "grid.color": GRIDLINE, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12, "font.size": 10.5, "figure.dpi": 130,
    "legend.frameon": False, "lines.linewidth": 2,
})


def section(title):
    """Print a banner so the console output is easy to scan."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def savefig(fig, filename):
    """Save a chart into outputs/charts and free its memory."""
    fig.savefig(os.path.join(CHART_DIR, filename), bbox_inches="tight")
    plt.close(fig)
    print(f"  saved charts/{filename}")


def save_csv(df, filename, index=False):
    df.to_csv(os.path.join(OUT_DIR, filename), index=index, encoding="utf-8")
    print(f"  saved {filename}")


# =============================================================================
# FEATURE ENGINEERING
# Used by both the scikit-learn pipeline and the statsmodels fit, so the two
# can never drift apart.
# =============================================================================

def engineer_features(X, include_newspaper=False):
    """
    Turn raw spend into the features the final model uses:

    * sqrt_TV         - TV has DIMINISHING RETURNS: the first $50k of TV moves
                        sales far more than the jump from $250k to $300k.
                        A square root captures that curve.
    * Radio           - linear; within the observed range (0-50) its effect
                        shows no saturation.
    * sqrt_TV_x_Radio - SYNERGY: radio works much better in markets that also
                        run TV (and vice-versa). Without this term the model
                        misses ~10% of the variance in sales.
    """
    out = pd.DataFrame(index=X.index)
    out["sqrt_TV"] = np.sqrt(X["TV"])
    out["Radio"] = X["Radio"]
    out["sqrt_TV_x_Radio"] = out["sqrt_TV"] * X["Radio"]
    if include_newspaper:
        out["Newspaper"] = X["Newspaper"]
    return out


def engineer_with_newspaper(X):
    return engineer_features(X, include_newspaper=True)


# =============================================================================
# STEP 1 - LOAD & CLEAN
# =============================================================================

def load_and_clean(path=DATA_CSV, verbose=True):
    """Load the raw CSV and return a validated, analysis-ready DataFrame."""
    df = pd.read_csv(path)
    raw_rows = len(df)

    # The first column is an unnamed 1..200 row counter written by R - not data.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = df.columns.str.strip()

    missing_cols = set(CHANNELS + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    for col in CHANNELS + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    n_missing = int(df.isna().any(axis=1).sum())
    df = df.dropna()

    # Spend and sales can't be negative - anything below zero is a data error.
    n_negative = int((df[CHANNELS + [TARGET]] < 0).any(axis=1).sum())
    df = df[(df[CHANNELS + [TARGET]] >= 0).all(axis=1)]

    n_dupes = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    if verbose:
        print(f"  raw rows: {raw_rows} | dropped -> missing: {n_missing}, "
              f"negative: {n_negative}, duplicate: {n_dupes} | clean rows: {len(df)}")

        # Outliers are REPORTED, not removed: a market spending $114k on
        # newspaper is unusual but entirely plausible, and deleting real
        # markets would bias the model.
        for col in CHANNELS + [TARGET]:
            q1, q3 = df[col].quantile([0.25, 0.75])
            fence = q3 + 1.5 * (q3 - q1)
            n_out = int(((df[col] < q1 - 1.5 * (q3 - q1)) | (df[col] > fence)).sum())
            print(f"  {col:<10} range {df[col].min():>6.1f} - {df[col].max():>6.1f}  "
                  f"skew {df[col].skew():+.2f}  IQR outliers: {n_out}")
    return df


# =============================================================================
# STEP 2 - EXPLORATORY ANALYSIS
# =============================================================================

def add_spend_segments(df):
    """
    Segment markets by their advertising profile: Low/Mid/High TV spend x
    Low/Mid/High Radio spend (tertiles), giving 9 market segments.

    The dataset has no customer/target-segment column, so spend-profile
    segments are the segmentation the data actually supports.
    """
    df = df.copy()
    tiers = ["Low", "Mid", "High"]
    df["TV_Tier"] = pd.qcut(df["TV"], 3, labels=tiers)
    df["Radio_Tier"] = pd.qcut(df["Radio"], 3, labels=tiers)
    df["Segment"] = df["TV_Tier"].astype(str) + " TV / " + df["Radio_Tier"].astype(str) + " Radio"
    df["Total_Spend"] = df[CHANNELS].sum(axis=1)
    return df


def plot_distributions(df):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    colors = {**CHANNEL_COLORS, TARGET: INK_SECONDARY}
    for ax, col in zip(axes, CHANNELS + [TARGET]):
        ax.hist(df[col], bins=20, color=colors[col], edgecolor=SURFACE, linewidth=1.5)
        ax.set_title(col)
        ax.set_xlabel("Spend ($ thousands)" if col in CHANNELS else "Units sold (thousands)")
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[0].set_ylabel("Number of markets")
    fig.suptitle("How spend and sales are distributed across 200 markets", y=1.04,
                 fontweight="bold")
    savefig(fig, "01_distributions.png")


def plot_spend_vs_sales(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, col in zip(axes, CHANNELS):
        r = df[col].corr(df[TARGET])
        ax.scatter(df[col], df[TARGET], s=30, color=CHANNEL_COLORS[col], alpha=0.75,
                   edgecolor=SURFACE, linewidth=0.8)
        # LOWESS trend line shows the true shape (TV curves, Newspaper is flat).
        trend = sm.nonparametric.lowess(df[TARGET], df[col], frac=0.5)
        ax.plot(trend[:, 0], trend[:, 1], color=INK, linewidth=2)
        ax.set_title(f"{col}  (r = {r:.2f})")
        ax.set_xlabel(f"{col} spend ($ thousands)")
    axes[0].set_ylabel("Sales (thousand units)")
    fig.suptitle("TV: strong link that flattens at high spend. Radio: steady climb. "
                 "Newspaper: weak and noisy",
                 y=1.03, fontweight="bold")
    savefig(fig, "02_spend_vs_sales.png")


def plot_correlation(df):
    corr = df[CHANNELS + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=DIVERGING, vmin=-1, vmax=1, square=True,
                linewidths=2, linecolor=SURFACE, cbar_kws={"label": "Pearson r"}, ax=ax,
                annot_kws={"color": INK})
    ax.set_title("Correlation between spend and sales")
    ax.grid(False)
    savefig(fig, "03_correlation_heatmap.png")


def plot_synergy_heatmap(seg_df):
    """Mean ACTUAL sales by TV tier x Radio tier - shows synergy in raw data, no model."""
    pivot = seg_df.pivot_table(index="Radio_Tier", columns="TV_Tier", values=TARGET,
                               aggfunc="mean", observed=True).iloc[::-1]
    counts = seg_df.pivot_table(index="Radio_Tier", columns="TV_Tier", values=TARGET,
                                aggfunc="size", observed=True).iloc[::-1]
    labels = pivot.round(1).astype(str) + "\n(n=" + counts.astype(str) + ")"
    fig, ax = plt.subplots(figsize=(6.6, 5))
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    sns.heatmap(pivot, annot=labels, fmt="", cmap=cmap, linewidths=2, linecolor=SURFACE,
                cbar_kws={"label": "Mean sales (thousand units)"}, ax=ax)
    # Pick readable ink per cell (white on dark blue, ink on light blue).
    mid = (pivot.values.max() + pivot.values.min()) / 2
    for text, val in zip(ax.texts, pivot.values.flatten()):
        text.set_color("white" if val > mid else INK)
    ax.set_xlabel("TV spend tier")
    ax.set_ylabel("Radio spend tier")
    ax.set_title("Sales only peak when TV AND Radio are both high")
    ax.grid(False)
    savefig(fig, "04_tv_radio_synergy_heatmap.png")


# =============================================================================
# STEP 3 - FEATURE SELECTION
# =============================================================================

def feature_selection(train_df):
    """
    Decide which platforms belong in the model, using the TRAINING data only.

    Evidence gathered:
    1. OLS p-values of each platform when all three are in the model.
    2. Variance Inflation Factors - is collinearity distorting those p-values?
    3. Newspaper's coefficient after we model TV's curve and the TV x Radio synergy.
    The cross-validated comparison in step 4 then confirms the choice.
    """
    X = sm.add_constant(train_df[CHANNELS])
    ols = sm.OLS(train_df[TARGET], X).fit()
    ci = ols.conf_int()

    rows = []
    for i, col in enumerate(CHANNELS, start=1):
        rows.append({
            "Feature": col,
            "Corr_with_Sales": train_df[col].corr(train_df[TARGET]),
            "Linear_Coef": ols.params[col],
            "Coef_CI_low": ci.loc[col, 0], "Coef_CI_high": ci.loc[col, 1],
            "P_value": ols.pvalues[col],
            "VIF": variance_inflation_factor(X.values, i),
        })
    table = pd.DataFrame(rows)

    # Newspaper in the full engineered model.
    Xe = sm.add_constant(engineer_with_newspaper(train_df))
    ols_e = sm.OLS(train_df[TARGET], Xe).fit()
    news_p, news_coef = ols_e.pvalues["Newspaper"], ols_e.params["Newspaper"]
    radio_return = (ols_e.params["Radio"]
                    + ols_e.params["sqrt_TV_x_Radio"] * np.sqrt(train_df["TV"].median()))

    print(table.round(4).to_string(index=False))
    print(f"\n  Newspaper correlates {table.loc[2, 'Corr_with_Sales']:.2f} with Sales, but also "
          f"{train_df['Newspaper'].corr(train_df['Radio']):.2f} with Radio: markets that buy "
          "newspaper ads tend to buy radio too.")
    print(f"  Linear model: once Radio is included, Newspaper p = {table.loc[2, 'P_value']:.2f} "
          "-> no detectable effect of its own.")
    print(f"  Engineered model: Newspaper = {news_coef * 1000:+.1f} units per $1k "
          f"(p = {news_p:.2f}) vs ~{radio_return * 1000:.0f} units per $1k for Radio -> "
          "practically negligible.")
    print(f"  VIFs are all <= {table['VIF'].max():.2f}, so collinearity is not distorting this. "
          "Step 4 tests whether Newspaper improves out-of-sample accuracy.")
    table["Coef_engineered_model"] = [np.nan, np.nan, news_coef]
    table["P_value_engineered_model"] = [np.nan, np.nan, news_p]
    save_csv(table, "feature_selection.csv")
    return table


# =============================================================================
# STEP 4 - MODEL COMPARISON & TEST-SET EVALUATION
# =============================================================================

def candidate_models():
    """
    name -> (pipeline, complexity). Complexity = number of fitted inputs, used by
    the one-standard-error rule; tree ensembles get infinity (least interpretable).
    """
    def select(cols):
        return ColumnTransformer([("select", "passthrough", cols)])

    return {
        "Linear: TV + Radio + Newspaper": (LinearRegression(), 3),
        "Linear: TV + Radio": (make_pipeline(select(["TV", "Radio"]), LinearRegression()), 2),
        "Linear: TV x Radio interaction": (
            make_pipeline(select(["TV", "Radio"]),
                          PolynomialFeatures(2, interaction_only=True, include_bias=False),
                          LinearRegression()), 3),
        "Polynomial deg 2 (Ridge)": (
            make_pipeline(select(["TV", "Radio"]), PolynomialFeatures(2, include_bias=False),
                          StandardScaler(), RidgeCV(alphas=np.logspace(-4, 2, 30))), 5),
        "Engineered: sqrt(TV) x Radio": (
            make_pipeline(FunctionTransformer(engineer_features), LinearRegression()), 3),
        "Engineered: sqrt(TV) x Radio + Newspaper": (
            make_pipeline(FunctionTransformer(engineer_with_newspaper), LinearRegression()), 4),
        "Random Forest": (
            RandomForestRegressor(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1), np.inf),
        # Hyper-parameters chosen by grid search over n_estimators {300,600,1000},
        # learning_rate {0.02,0.05,0.1}, max_depth {2,3,4} with the same repeated CV.
        "Gradient Boosting": (
            GradientBoostingRegressor(n_estimators=600, learning_rate=0.02, max_depth=3,
                                      random_state=RANDOM_STATE), np.inf),
    }


def compare_models(X_train, y_train, X_test, y_test):
    """Cross-validate every candidate on the training set, then score on the hold-out."""
    rows, fitted = [], {}
    for name, (model, complexity) in candidate_models().items():
        cv = cross_validate(model, X_train, y_train, cv=CV, n_jobs=-1,
                            scoring=["r2", "neg_root_mean_squared_error",
                                     "neg_mean_absolute_error"])
        rmse = -cv["test_neg_root_mean_squared_error"]
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        rows.append({
            "Model": name, "Complexity": complexity,
            "CV_R2": cv["test_r2"].mean(), "CV_RMSE": rmse.mean(),
            "CV_RMSE_SE": rmse.std(ddof=1) / np.sqrt(len(rmse)),
            "CV_MAE": -cv["test_neg_mean_absolute_error"].mean(),
            "Test_R2": r2_score(y_test, pred),
            "Test_RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "Test_MAE": mean_absolute_error(y_test, pred),
            "Test_MAPE_%": np.mean(np.abs((y_test - pred) / y_test)) * 100,
        })
    results = pd.DataFrame(rows).sort_values("CV_RMSE").reset_index(drop=True)

    # One-standard-error rule: among models whose CV error is within one SE of
    # the best, choose the simplest. Model selection uses CV only - the test
    # set is never used to pick a model, so its score stays an honest estimate.
    best = results.iloc[0]
    eligible = results[results["CV_RMSE"] <= best["CV_RMSE"] + best["CV_RMSE_SE"]]
    chosen = eligible.sort_values(["Complexity", "CV_RMSE"]).iloc[0]["Model"]
    results["Selected"] = results["Model"] == chosen

    print(results.drop(columns=["Complexity"]).round(4).to_string(index=False))
    print(f"\n  Selected (one-SE rule): {chosen}")
    save_csv(results.replace({np.inf: "tree ensemble"}), "model_comparison.csv")
    return results, fitted[chosen], chosen


def plot_model_comparison(results):
    data = results.sort_values("CV_RMSE", ascending=False)
    colors = [CHANNEL_COLORS["TV"] if s else NEUTRAL for s in data["Selected"]]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.barh(data["Model"], data["CV_RMSE"], color=colors, height=0.6,
                   xerr=data["CV_RMSE_SE"], error_kw={"ecolor": INK_SECONDARY, "lw": 1})
    for bar, rmse, r2, se in zip(bars, data["CV_RMSE"], data["CV_R2"], data["CV_RMSE_SE"]):
        ax.text(bar.get_width() + se + 0.04, bar.get_y() + bar.get_height() / 2,
                f"RMSE {rmse:.2f}   R\u00b2 {r2:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlabel("Cross-validated RMSE (thousand units) - lower is better")
    ax.set_xlim(0, data["CV_RMSE"].max() * 1.45)
    ax.set_title("Model comparison (5-fold CV x 10 repeats, training set only)")
    ax.grid(axis="y", visible=False)
    savefig(fig, "05_model_comparison.png")


def plot_test_diagnostics(y_test, pred):
    resid = y_test - pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    lims = [0, max(y_test.max(), pred.max()) * 1.05]
    ax.plot(lims, lims, color=NEUTRAL, linestyle="--", linewidth=1.2, label="Perfect prediction")
    ax.scatter(y_test, pred, s=40, color=CHANNEL_COLORS["TV"], edgecolor=SURFACE, linewidth=1,
               label="Test markets")
    ax.set(xlim=lims, ylim=lims, xlabel="Actual sales (thousand units)",
           ylabel="Predicted sales (thousand units)",
           title=f"Hold-out test set: R\u00b2 = {r2_score(y_test, pred):.3f}")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.axhline(0, color=NEUTRAL, linestyle="--", linewidth=1.2)
    ax.scatter(pred, resid, s=40, color=CHANNEL_COLORS["TV"], edgecolor=SURFACE, linewidth=1)
    ax.set(xlabel="Predicted sales (thousand units)", ylabel="Residual (actual - predicted)",
           title="Residuals: no pattern left for the model to learn")
    savefig(fig, "06_actual_vs_predicted.png")


# =============================================================================
# STEP 5 - FINAL MODEL (refit on all data, with statistical inference)
# =============================================================================

class SalesModel:
    """
    The selected model, refit on all 200 markets for deployment.

    statsmodels OLS gives the same coefficients as scikit-learn's
    LinearRegression, plus standard errors and 95% prediction intervals.
    """

    def __init__(self, df):
        self.tv_range = (df["TV"].min(), df["TV"].max())
        self.radio_range = (df["Radio"].min(), df["Radio"].max())
        X = sm.add_constant(engineer_features(df))
        self.ols = sm.OLS(df[TARGET], X).fit()
        self.b = self.ols.params

    def predict(self, tv, radio):
        """Point forecast; tv and radio may be scalars or arrays."""
        tv, radio = np.asarray(tv, float), np.asarray(radio, float)
        s = np.sqrt(tv)
        return (self.b["const"] + self.b["sqrt_TV"] * s + self.b["Radio"] * radio
                + self.b["sqrt_TV_x_Radio"] * s * radio)

    def forecast(self, plans):
        """Forecast with 95% prediction intervals for a DataFrame of TV/Radio plans."""
        X = sm.add_constant(engineer_features(plans), has_constant="add")
        frame = self.ols.get_prediction(X).summary_frame(alpha=0.05)
        out = plans.copy()
        out["Predicted_Sales"] = frame["mean"].values
        out["PI95_low"] = frame["obs_ci_lower"].values
        out["PI95_high"] = frame["obs_ci_upper"].values
        out["In_observed_range"] = (plans["TV"].between(*self.tv_range)
                                    & plans["Radio"].between(*self.radio_range))
        return out

    # "Marginal return" = predicted gain from the NEXT $1k, computed as a real
    # difference rather than a derivative: sqrt(TV)'s slope is infinite at TV = 0,
    # but the gain from an actual extra $1k is always finite.
    def marginal_tv(self, tv, radio):
        """Extra sales (thousand units) from one more $1k of TV, at this spend level."""
        tv, radio = np.asarray(tv, float), np.asarray(radio, float)
        return self.predict(tv + 1, radio) - self.predict(tv, radio)

    def marginal_radio(self, tv, radio=0.0):
        """Extra sales (thousand units) from one more $1k of Radio, at this spend level."""
        tv, radio = np.asarray(tv, float), np.asarray(radio, float)
        return self.predict(tv, radio + 1) - self.predict(tv, radio)

    def optimal_split(self, budget, step=0.1):
        """
        Best TV/Radio split of a fixed budget, searched only INSIDE the spend
        ranges seen in the data (no extrapolation). Money that cannot be placed
        inside those ranges is left in Newspaper (which has ~0 effect).
        """
        radio = np.arange(self.radio_range[0], min(self.radio_range[1], budget) + 1e-9, step)
        tv = np.minimum(budget - radio, self.tv_range[1])
        ok = tv >= self.tv_range[0]
        if not ok.any():
            return np.nan, np.nan, np.nan
        radio, tv = radio[ok], tv[ok]
        sales = self.predict(tv, radio)
        i = int(np.argmax(sales))
        return round(float(tv[i]), 2), round(float(radio[i]), 2), float(sales[i])


def report_final_model(model):
    ols = model.ols
    ci = ols.conf_int()
    coefs = pd.DataFrame({
        "Coefficient": ols.params, "Std_Error": ols.bse,
        "CI95_low": ci[0], "CI95_high": ci[1], "P_value": ols.pvalues,
    })
    print(coefs.round(5).to_string())
    print(f"\n  R2 = {ols.rsquared:.4f}  adj R2 = {ols.rsquared_adj:.4f}  "
          f"residual std = {np.sqrt(ols.scale):.3f} thousand units")
    b = model.b
    print(f"\n  Sales = {b['const']:.3f} + {b['sqrt_TV']:.4f}*sqrt(TV) "
          f"{b['Radio']:+.4f}*Radio + {b['sqrt_TV_x_Radio']:.5f}*sqrt(TV)*Radio")
    save_csv(coefs.reset_index(names="Term"), "final_model_coefficients.csv")


# =============================================================================
# STEP 6 - HOW ADVERTISING CHANGES IMPACT SALES
# =============================================================================

def advertising_impact(df, model, news_coef):
    """Marginal returns: what one extra $1k on each platform buys, market by market."""
    mtv = model.marginal_tv(df["TV"], df["Radio"])
    mradio = model.marginal_radio(df["TV"])
    med_tv, med_radio = df["TV"].median(), df["Radio"].median()

    summary = pd.DataFrame({
        "Channel": CHANNELS,
        "Units_per_extra_1k_typical_market": [
            float(model.marginal_tv(med_tv, med_radio)) * 1000,
            float(model.marginal_radio(med_tv)) * 1000,
            news_coef * 1000,
        ],
        # Median, not mean: TV's return is steep near zero spend (sqrt curve), so a
        # handful of near-zero-TV markets would drag a mean upward.
        "Units_per_extra_1k_median_over_markets": [np.median(mtv) * 1000,
                                                   np.median(mradio) * 1000, news_coef * 1000],
        "Share_of_markets_where_best_channel_%": [
            (mtv > mradio).mean() * 100, (mradio >= mtv).mean() * 100, 0.0],
    })
    print(f"  Typical market = median spend (TV ${med_tv:.0f}k, Radio ${med_radio:.0f}k)")
    print(summary.round(1).to_string(index=False))
    save_csv(summary, "marginal_returns.csv")
    return summary


def plot_marginal_returns(df, summary, news_ci):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    vals = summary["Units_per_extra_1k_typical_market"]
    bars = ax.bar(summary["Channel"], vals, width=0.55,
                  color=[CHANNEL_COLORS[c] for c in summary["Channel"]])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 4, f"{v:,.0f} units",
                ha="center", fontsize=10, color=INK, fontweight="bold")
    ax.axhline(0, color=AXIS_LINE, linewidth=1)
    ax.set_ylabel("Extra units sold per extra $1,000")
    ax.set_title("Return on the next $1,000, in a typical market")
    ax.set_ylim(min(0, vals.min()) - 10, vals.max() * 1.18)
    ax.grid(axis="x", visible=False)
    fig.text(0.01, -0.03, f"Typical market = median spend (TV ${df['TV'].median():.0f}k, "
             f"Radio ${df['Radio'].median():.0f}k). Newspaper's "
             f"95% CI is {news_ci[0]:+.1f} to {news_ci[1]:+.1f} units: not distinguishable "
             "from zero.", fontsize=8.5, color=INK_SECONDARY)
    savefig(fig, "08_marginal_return_by_channel.png")


def plot_response_curves(df, model):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(df["TV"], df[TARGET], s=22, color=GRIDLINE, edgecolor=AXIS_LINE, linewidth=0.5,
               label="Actual markets", zorder=1)
    tv = np.linspace(df["TV"].min(), df["TV"].max(), 300)
    radio_levels = [0, 25, round(df["Radio"].max(), 1)]
    for color, r in zip(ORDINAL_BLUES, radio_levels):
        y = model.predict(tv, r)
        # Curves are named at their right-hand ends, so they need no legend entry.
        ax.plot(tv, y, color=color, linewidth=2.2, zorder=2)
        ax.text(tv[-1] + 4, y[-1], f"Radio ${r:g}k", va="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, df["TV"].max() * 1.13)
    ax.set_xlabel("TV spend ($ thousands)")
    ax.set_ylabel("Predicted sales (thousand units)")
    ax.set_title("Each TV dollar works harder when Radio spend is higher")
    ax.legend(loc="upper left")
    savefig(fig, "07_response_curves.png")


# =============================================================================
# STEP 7 - SEGMENTS, BUDGET OPTIMIZATION & FORECASTS
# =============================================================================

def segment_insights(seg_df, model):
    """Per spend-profile segment: actual performance + where the next dollar should go."""
    g = seg_df.groupby(["TV_Tier", "Radio_Tier"], observed=True)
    seg = g.agg(Markets=(TARGET, "size"), Avg_TV=("TV", "mean"), Avg_Radio=("Radio", "mean"),
                Avg_Newspaper=("Newspaper", "mean"), Avg_Sales=(TARGET, "mean")).reset_index()
    seg["TV_units_per_1k"] = model.marginal_tv(seg["Avg_TV"], seg["Avg_Radio"]) * 1000
    seg["Radio_units_per_1k"] = model.marginal_radio(seg["Avg_TV"]) * 1000
    seg["Next_dollar_to"] = np.where(seg["Radio_units_per_1k"] > seg["TV_units_per_1k"],
                                     "Radio", "TV")
    seg["Sales_per_1k_spend"] = seg["Avg_Sales"] / (
        seg[["Avg_TV", "Avg_Radio", "Avg_Newspaper"]].sum(axis=1)) * 1000
    seg.insert(0, "Segment", seg["TV_Tier"].astype(str) + " TV / "
               + seg["Radio_Tier"].astype(str) + " Radio")
    seg = seg.drop(columns=["TV_Tier", "Radio_Tier"])
    print(seg.round(1).to_string(index=False))
    save_csv(seg, "segment_insights.csv")
    return seg


def reallocation_analysis(df, model):
    """
    For every market, keep its TOTAL budget fixed and find the best TV/Radio
    split (within observed ranges). Compare predicted sales before vs after, so
    the lift comes purely from re-mixing, not from spending more.
    """
    rows = []
    for _, m in df.iterrows():
        budget = m["TV"] + m["Radio"] + m["Newspaper"]
        tv, radio, best = model.optimal_split(budget)
        current = float(model.predict(m["TV"], m["Radio"]))
        rows.append({"TV": m["TV"], "Radio": m["Radio"], "Newspaper": m["Newspaper"],
                     "Total_Budget": budget, "Current_Predicted": current,
                     "Opt_TV": tv, "Opt_Radio": radio,
                     "Opt_Newspaper": round(max(budget - tv - radio, 0.0), 2),
                     "Optimized_Predicted": best,
                     "Lift_units": (best - current) * 1000,
                     "Lift_%": (best - current) / current * 100})
    out = pd.DataFrame(rows)
    total_now, total_opt = out["Current_Predicted"].sum(), out["Optimized_Predicted"].sum()
    print(f"  Same total budget, re-mixed per market: predicted sales "
          f"{total_now:,.0f}k -> {total_opt:,.0f}k units "
          f"(+{(total_opt / total_now - 1) * 100:.1f}%)")
    print(f"  Median market lift: +{out['Lift_%'].median():.1f}%   "
          f"markets that gain >10%: {(out['Lift_%'] > 10).mean() * 100:.0f}%")
    print(f"  Newspaper spend freed up: ${out['Newspaper'].sum():,.0f}k -> "
          f"${out['Opt_Newspaper'].sum():,.0f}k")
    save_csv(out, "budget_reallocation_by_market.csv")
    return out


def reallocation_robustness(df, realloc):
    """
    Is the reallocation lift an artifact of the chosen model's shape? Re-score the
    SAME current and re-mixed plans with two tree ensembles, which make no
    assumption about curves or synergy (and flatten at the data's edges, so they
    are conservative).
    """
    X, y = df[CHANNELS], df[TARGET]
    current = realloc[CHANNELS]
    remixed = realloc[["Opt_TV", "Opt_Radio", "Opt_Newspaper"]].set_axis(CHANNELS, axis=1)
    rows = [{"Model": "Engineered sqrt(TV) x Radio (selected)",
             "Total_lift_%": (realloc["Optimized_Predicted"].sum()
                              / realloc["Current_Predicted"].sum() - 1) * 100,
             "Median_market_lift_%": realloc["Lift_%"].median()}]
    for name, (model, _) in candidate_models().items():
        if name not in ("Random Forest", "Gradient Boosting"):
            continue
        model.fit(X, y)
        now, new = model.predict(current), model.predict(remixed)
        rows.append({"Model": name, "Total_lift_%": (new.sum() / now.sum() - 1) * 100,
                     "Median_market_lift_%": np.median(new / now - 1) * 100})
    out = pd.DataFrame(rows)
    print("  Robustness - same re-mix scored by independent models:")
    print(out.round(1).to_string(index=False))
    save_csv(out, "reallocation_robustness.csv")
    return out


def plot_budget_split(df, model):
    """Predicted sales for the average market's budget, across every TV/Radio split."""
    budget = df[CHANNELS].sum(axis=1).mean()
    radio = np.linspace(0, min(model.radio_range[1], budget), 300)
    sales = model.predict(budget - radio, radio)
    opt_tv, opt_radio, opt_sales = model.optimal_split(budget)
    cur_tv, cur_radio, cur_news = df["TV"].mean(), df["Radio"].mean(), df["Newspaper"].mean()
    cur_sales = float(model.predict(cur_tv, cur_radio))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(radio, sales, color=CHANNEL_COLORS["TV"], linewidth=2.2,
            label=f"All ${budget:.0f}k in TV + Radio")
    ax.scatter([cur_radio], [cur_sales], s=90, color=NEUTRAL, edgecolor=SURFACE, linewidth=2,
               zorder=3, label="Current average mix")
    ax.scatter([opt_radio], [opt_sales], s=90, color=CHANNEL_COLORS["Radio"], edgecolor=SURFACE,
               linewidth=2, zorder=3, label="Best mix (within observed range)")
    ax.annotate(f"Today: TV ${cur_tv:.0f}k, Radio ${cur_radio:.0f}k,\n"
                f"Newspaper ${cur_news:.0f}k -> {cur_sales:.1f}k units",
                (cur_radio, cur_sales), xytext=(cur_radio - 2, cur_sales - 3.2), fontsize=9,
                ha="center", arrowprops={"arrowstyle": "-", "color": INK_SECONDARY})
    ax.annotate(f"Best: TV ${opt_tv:.0f}k, Radio ${opt_radio:.0f}k\n-> {opt_sales:.1f}k units "
                f"(+{(opt_sales / cur_sales - 1) * 100:.0f}%)",
                (opt_radio, opt_sales), xytext=(opt_radio - 9, opt_sales - 3.6), fontsize=9,
                ha="center", arrowprops={"arrowstyle": "-", "color": INK_SECONDARY})
    ax.set_xlabel(f"Radio spend ($ thousands); TV gets the rest of the ${budget:.0f}k budget")
    ax.set_ylabel("Predicted sales (thousand units)")
    ax.set_title("Same budget, better mix: move Newspaper money into Radio")
    ax.legend(loc="upper left")
    savefig(fig, "09_budget_allocation.png")


def budget_optimization_table(model):
    rows = []
    for budget in [50, 100, 150, 200, 250, 300]:
        tv, radio, sales = model.optimal_split(budget)
        rows.append({"Total_Budget_k": budget, "Opt_TV_k": tv, "Opt_Radio_k": radio,
                     "Opt_Newspaper_k": round(max(budget - tv - radio, 0.0), 2),
                     "Predicted_Sales_k": sales,
                     "Units_per_1k_spend": sales / budget * 1000})
    out = pd.DataFrame(rows)
    print(out.round(1).to_string(index=False))
    save_csv(out, "optimal_budget_split.csv")
    return out


def sample_forecasts(df, model):
    """Forecasts with 95% prediction intervals for a few illustrative plans."""
    avg = df[CHANNELS].mean().round(1)
    plans = pd.DataFrame({
        "Plan": ["Current average mix", "Same budget, Newspaper -> Radio", "TV-heavy",
                 "Radio-heavy", "Low budget, radio-first", "High budget"],
        "TV": [avg["TV"], avg["TV"], 250.0, 100.0, 40.0, 280.0],
        "Radio": [avg["Radio"], min(avg["Radio"] + avg["Newspaper"], model.radio_range[1]),
                  10.0, 49.0, 30.0, 49.0],
        "Newspaper": [avg["Newspaper"], max(avg["Radio"] + avg["Newspaper"]
                                            - model.radio_range[1], 0.0),
                      10.0, 10.0, 0.0, 0.0],
    })
    out = model.forecast(plans)
    out["Total_Spend"] = out[CHANNELS].sum(axis=1)
    print(out.round(2).to_string(index=False))
    save_csv(out, "sample_forecasts.csv")
    return out


# =============================================================================
# MAIN
# =============================================================================

def run_pipeline():
    os.makedirs(CHART_DIR, exist_ok=True)

    section("STEP 1 - LOAD & CLEAN")
    df = load_and_clean()
    save_csv(df, "cleaned_advertising.csv")

    section("STEP 2 - EXPLORATORY ANALYSIS")
    seg_df = add_spend_segments(df)
    plot_distributions(df)
    plot_spend_vs_sales(df)
    plot_correlation(df)
    plot_synergy_heatmap(seg_df)

    # Hold out 20% of markets before any modelling decision is made.
    X, y = df[CHANNELS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"\n  Train: {len(X_train)} markets | Test (held out): {len(X_test)} markets")

    section("STEP 3 - FEATURE SELECTION (training data only)")
    feature_selection(pd.concat([X_train, y_train], axis=1))

    section("STEP 4 - MODEL COMPARISON & HOLD-OUT EVALUATION")
    results, best_model, best_name = compare_models(X_train, y_train, X_test, y_test)
    plot_model_comparison(results)
    plot_test_diagnostics(y_test, best_model.predict(X_test))

    section("STEP 5 - FINAL MODEL (refit on all 200 markets)")
    model = SalesModel(df)
    report_final_model(model)

    section("STEP 6 - HOW ADVERTISING CHANGES IMPACT SALES")
    # Newspaper's effect, estimated alongside the full engineered model on all data.
    news_fit = sm.OLS(df[TARGET], sm.add_constant(engineer_with_newspaper(df))).fit()
    news_coef = news_fit.params["Newspaper"]
    lo, hi = news_fit.conf_int().loc["Newspaper"]
    print(f"  Newspaper: {news_coef * 1000:+.1f} units per $1k "
          f"(95% CI {lo * 1000:+.1f} to {hi * 1000:+.1f}, p = {news_fit.pvalues['Newspaper']:.2f})")
    marginal = advertising_impact(df, model, news_coef)
    plot_response_curves(df, model)
    plot_marginal_returns(df, marginal, (lo * 1000, hi * 1000))

    section("STEP 7a - SEGMENT INSIGHTS (spend-profile segments)")
    segment_insights(seg_df, model)

    section("STEP 7b - BUDGET OPTIMIZATION")
    realloc = reallocation_analysis(df, model)
    reallocation_robustness(df, realloc)
    budget_optimization_table(model)
    plot_budget_split(df, model)

    section("STEP 7c - SAMPLE SALES FORECASTS (95% prediction intervals)")
    sample_forecasts(df, model)

    section("DONE")
    print(f"  Outputs written to: {OUT_DIR}")


def predict_cli(values):
    """Forecast a single advertising plan from the command line."""
    if len(values) not in (2, 3):
        raise SystemExit("--predict needs TV RADIO [NEWSPAPER] spend in $ thousands")
    if any(v < 0 for v in values):
        raise SystemExit("Spend values cannot be negative.")
    tv, radio = values[0], values[1]
    news = values[2] if len(values) == 3 else 0.0
    model = SalesModel(load_and_clean(verbose=False))
    row = model.forecast(pd.DataFrame({"TV": [tv], "Radio": [radio], "Newspaper": [news]})).iloc[0]
    print(f"Plan: TV ${tv:g}k, Radio ${radio:g}k, Newspaper ${news:g}k")
    print(f"Forecast sales: {row['Predicted_Sales']:.2f} thousand units "
          f"(95% prediction interval {row['PI95_low']:.2f} - {row['PI95_high']:.2f})")
    print(f"Next $1k -> TV: {float(model.marginal_tv(tv, radio)) * 1000:,.0f} units, "
          f"Radio: {float(model.marginal_radio(tv)) * 1000:,.0f} units, Newspaper: ~0 units")
    if news > 0:
        print("Note: Newspaper spend has no measurable effect on sales, so it does not "
              "change the forecast.")
    if not row["In_observed_range"]:
        print(f"WARNING: outside the spend range seen in the data (TV {model.tv_range[0]:g}-"
              f"{model.tv_range[1]:g}, Radio {model.radio_range[0]:g}-{model.radio_range[1]:g}); "
              "treat this forecast as an extrapolation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sales prediction from advertising spend")
    parser.add_argument("--predict", nargs="+", type=float, metavar="SPEND",
                        help="forecast one plan: TV RADIO [NEWSPAPER] in $ thousands")
    args = parser.parse_args()
    if args.predict:
        predict_cli(args.predict)
    else:
        run_pipeline()
