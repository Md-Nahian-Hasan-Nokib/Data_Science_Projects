"""
Sales prediction from advertising spend (CodeAlpha Task 4).

Models sales from TV, Radio and Newspaper spend, measures what an extra $1k on
each platform returns, and looks for a better split of the same budget.

    python sales_prediction.py                      # full analysis -> outputs/
    python sales_prediction.py --predict 150 30 10  # forecast one plan: TV Radio [Newspaper]

Spend is in $ thousands and sales in thousands of units.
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "Advertising.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUT_DIR, "charts")

RANDOM_STATE = 42
CHANNELS = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"
CV = RepeatedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)

CHANNEL_COLORS = {"TV": "#257de0", "Radio": "#f47230", "Newspaper": "#00b894"}
NEUTRAL = "#8a8a8a"
BLUE_RAMP = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
ORDINAL_BLUES = ["#84b9f3", "#257de0", "#0e3d7e"]
DIVERGING = LinearSegmentedColormap.from_list("red_gray_blue", ["#ec4647", "#efefef", "#257de0"])
INK, INK_SECONDARY = "#191919", "#666666"
GRIDLINE, AXIS_LINE, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"

plt.rcParams.update({
    "text.parse_math": False,  # labels contain "$" amounts
    "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS_LINE, "axes.labelcolor": INK_SECONDARY, "text.color": INK,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "axes.grid": True, "grid.color": GRIDLINE, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12, "font.size": 10.5, "figure.dpi": 130,
    "legend.frameon": False, "lines.linewidth": 2,
})


def section(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def save_chart(fig, filename):
    fig.savefig(os.path.join(CHART_DIR, filename), bbox_inches="tight")
    plt.close(fig)
    print(f"saved charts/{filename}")


def save_csv(df, filename):
    df.to_csv(os.path.join(OUT_DIR, filename), index=False, encoding="utf-8")


def make_features(X, newspaper=False):
    # sqrt(TV) models diminishing returns on TV; the product term models TV and
    # Radio working better together.
    out = pd.DataFrame(index=X.index)
    out["sqrt_TV"] = np.sqrt(X["TV"])
    out["Radio"] = X["Radio"]
    out["sqrt_TV_x_Radio"] = out["sqrt_TV"] * X["Radio"]
    if newspaper:
        out["Newspaper"] = X["Newspaper"]
    return out


def make_features_with_newspaper(X):
    return make_features(X, newspaper=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(path=DATA_CSV, verbose=True):
    df = pd.read_csv(path)
    rows = len(df)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # row index written by R
    df.columns = df.columns.str.strip()

    columns = CHANNELS + [TARGET]
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    df = df[(df[columns] >= 0).all(axis=1)]
    df = df.drop_duplicates().reset_index(drop=True)

    if verbose:
        print(f"{rows} rows loaded, {len(df)} kept after cleaning")
        for col in columns:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            outliers = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
            print(f"  {col:<10} {df[col].min():>6.1f} - {df[col].max():>6.1f}  "
                  f"skew {df[col].skew():+.2f}  outliers {outliers}")
    return df


def add_spend_tiers(df):
    # The data has no customer-segment column, so markets are segmented by
    # how much they spend on TV and Radio (Low / Mid / High thirds).
    df = df.copy()
    tiers = ["Low", "Mid", "High"]
    df["TV_Tier"] = pd.qcut(df["TV"], 3, labels=tiers)
    df["Radio_Tier"] = pd.qcut(df["Radio"], 3, labels=tiers)
    return df


# ---------------------------------------------------------------------------
# Exploratory charts
# ---------------------------------------------------------------------------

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
    save_chart(fig, "01_distributions.png")


def plot_spend_vs_sales(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, col in zip(axes, CHANNELS):
        r = df[col].corr(df[TARGET])
        ax.scatter(df[col], df[TARGET], s=30, color=CHANNEL_COLORS[col], alpha=0.75,
                   edgecolor=SURFACE, linewidth=0.8)
        trend = sm.nonparametric.lowess(df[TARGET], df[col], frac=0.5)
        ax.plot(trend[:, 0], trend[:, 1], color=INK, linewidth=2)
        ax.set_title(f"{col}  (r = {r:.2f})")
        ax.set_xlabel(f"{col} spend ($ thousands)")
    axes[0].set_ylabel("Sales (thousand units)")
    fig.suptitle("TV: strong link that flattens at high spend. Radio: steady climb. "
                 "Newspaper: weak and noisy",
                 y=1.03, fontweight="bold")
    save_chart(fig, "02_spend_vs_sales.png")


def plot_correlation(df):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(df[CHANNELS + [TARGET]].corr(), annot=True, fmt=".2f", cmap=DIVERGING,
                vmin=-1, vmax=1, square=True, linewidths=2, linecolor=SURFACE,
                cbar_kws={"label": "Pearson r"}, ax=ax, annot_kws={"color": INK})
    ax.set_title("Correlation between spend and sales")
    ax.grid(False)
    save_chart(fig, "03_correlation_heatmap.png")


def plot_synergy_heatmap(tiers):
    pivot_args = dict(index="Radio_Tier", columns="TV_Tier", values=TARGET, observed=True)
    means = tiers.pivot_table(aggfunc="mean", **pivot_args).iloc[::-1]
    counts = tiers.pivot_table(aggfunc="size", **pivot_args).iloc[::-1]
    labels = means.round(1).astype(str) + "\n(n=" + counts.astype(str) + ")"

    fig, ax = plt.subplots(figsize=(6.6, 5))
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    sns.heatmap(means, annot=labels, fmt="", cmap=cmap, linewidths=2, linecolor=SURFACE,
                cbar_kws={"label": "Mean sales (thousand units)"}, ax=ax)
    midpoint = (means.values.max() + means.values.min()) / 2
    for text, value in zip(ax.texts, means.values.flatten()):
        text.set_color("white" if value > midpoint else INK)
    ax.set_xlabel("TV spend tier")
    ax.set_ylabel("Radio spend tier")
    ax.set_title("Sales only peak when TV AND Radio are both high")
    ax.grid(False)
    save_chart(fig, "04_tv_radio_synergy_heatmap.png")


# ---------------------------------------------------------------------------
# Feature selection and model comparison (training data only)
# ---------------------------------------------------------------------------

def feature_selection(train):
    X = sm.add_constant(train[CHANNELS])
    ols = sm.OLS(train[TARGET], X).fit()
    ci = ols.conf_int()

    table = pd.DataFrame([{
        "Feature": col,
        "Corr_with_Sales": train[col].corr(train[TARGET]),
        "Linear_Coef": ols.params[col],
        "Coef_CI_low": ci.loc[col, 0],
        "Coef_CI_high": ci.loc[col, 1],
        "P_value": ols.pvalues[col],
        "VIF": variance_inflation_factor(X.values, i),
    } for i, col in enumerate(CHANNELS, start=1)])

    # Does Newspaper still matter once TV's curve and the TV x Radio effect are modelled?
    full = sm.OLS(train[TARGET], sm.add_constant(make_features_with_newspaper(train))).fit()
    table["Coef_engineered_model"] = [np.nan, np.nan, full.params["Newspaper"]]
    table["P_value_engineered_model"] = [np.nan, np.nan, full.pvalues["Newspaper"]]

    print(table.round(4).to_string(index=False))
    print(f"\nNewspaper in the engineered model: {full.params['Newspaper'] * 1000:+.1f} "
          f"units per $1k (p = {full.pvalues['Newspaper']:.2f})")
    save_csv(table, "feature_selection.csv")


def candidate_models():
    """Model name -> (estimator, complexity). Trees count as most complex."""
    def columns(cols):
        return ColumnTransformer([("select", "passthrough", cols)])

    return {
        "Linear: TV + Radio + Newspaper": (LinearRegression(), 3),
        "Linear: TV + Radio": (make_pipeline(columns(["TV", "Radio"]), LinearRegression()), 2),
        "Linear: TV x Radio interaction": (
            make_pipeline(columns(["TV", "Radio"]),
                          PolynomialFeatures(2, interaction_only=True, include_bias=False),
                          LinearRegression()), 3),
        "Polynomial deg 2 (Ridge)": (
            make_pipeline(columns(["TV", "Radio"]), PolynomialFeatures(2, include_bias=False),
                          StandardScaler(), RidgeCV(alphas=np.logspace(-4, 2, 30))), 5),
        "Engineered: sqrt(TV) x Radio": (
            make_pipeline(FunctionTransformer(make_features), LinearRegression()), 3),
        "Engineered: sqrt(TV) x Radio + Newspaper": (
            make_pipeline(FunctionTransformer(make_features_with_newspaper),
                          LinearRegression()), 4),
        "Random Forest": (
            RandomForestRegressor(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1),
            np.inf),
        # Tuned with a grid search over n_estimators, learning_rate and max_depth.
        "Gradient Boosting": (
            GradientBoostingRegressor(n_estimators=600, learning_rate=0.02, max_depth=3,
                                      random_state=RANDOM_STATE), np.inf),
    }


def compare_models(X_train, y_train, X_test, y_test):
    rows, fitted = [], {}
    for name, (model, complexity) in candidate_models().items():
        cv = cross_validate(model, X_train, y_train, cv=CV, n_jobs=-1,
                            scoring=["r2", "neg_root_mean_squared_error",
                                     "neg_mean_absolute_error"])
        rmse = -cv["test_neg_root_mean_squared_error"]
        pred = model.fit(X_train, y_train).predict(X_test)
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

    # One-standard-error rule: the simplest model within one SE of the best CV score.
    best = results.iloc[0]
    close = results[results["CV_RMSE"] <= best["CV_RMSE"] + best["CV_RMSE_SE"]]
    chosen = close.sort_values(["Complexity", "CV_RMSE"]).iloc[0]["Model"]
    results["Selected"] = results["Model"] == chosen

    print(results.drop(columns=["Complexity"]).round(4).to_string(index=False))
    print(f"\nSelected: {chosen}")
    save_csv(results.replace({np.inf: "tree ensemble"}), "model_comparison.csv")
    return results, fitted[chosen]


def plot_model_comparison(results):
    data = results.sort_values("CV_RMSE", ascending=False)
    colors = [CHANNEL_COLORS["TV"] if selected else NEUTRAL for selected in data["Selected"]]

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
    save_chart(fig, "05_model_comparison.png")


def plot_test_diagnostics(y_test, pred):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))

    lims = [0, max(y_test.max(), pred.max()) * 1.05]
    left.plot(lims, lims, color=NEUTRAL, linestyle="--", linewidth=1.2,
              label="Perfect prediction")
    left.scatter(y_test, pred, s=40, color=CHANNEL_COLORS["TV"], edgecolor=SURFACE,
                 linewidth=1, label="Test markets")
    left.set(xlim=lims, ylim=lims, xlabel="Actual sales (thousand units)",
             ylabel="Predicted sales (thousand units)",
             title=f"Hold-out test set: R\u00b2 = {r2_score(y_test, pred):.3f}")
    left.legend(loc="upper left")

    right.axhline(0, color=NEUTRAL, linestyle="--", linewidth=1.2)
    right.scatter(pred, y_test - pred, s=40, color=CHANNEL_COLORS["TV"], edgecolor=SURFACE,
                  linewidth=1)
    right.set(xlabel="Predicted sales (thousand units)", ylabel="Residual (actual - predicted)",
              title="Residuals: no pattern left for the model to learn")
    save_chart(fig, "06_actual_vs_predicted.png")


# ---------------------------------------------------------------------------
# Final model
# ---------------------------------------------------------------------------

class SalesModel:
    """sqrt(TV) x Radio regression fitted on all markets, via statsmodels for intervals."""

    def __init__(self, df):
        self.tv_range = (df["TV"].min(), df["TV"].max())
        self.radio_range = (df["Radio"].min(), df["Radio"].max())
        self.ols = sm.OLS(df[TARGET], sm.add_constant(make_features(df))).fit()
        self.b = self.ols.params

    def predict(self, tv, radio):
        tv, radio = np.asarray(tv, float), np.asarray(radio, float)
        s = np.sqrt(tv)
        return (self.b["const"] + self.b["sqrt_TV"] * s + self.b["Radio"] * radio
                + self.b["sqrt_TV_x_Radio"] * s * radio)

    def forecast(self, plans):
        """Point forecasts with 95% prediction intervals."""
        X = sm.add_constant(make_features(plans), has_constant="add")
        frame = self.ols.get_prediction(X).summary_frame(alpha=0.05)
        out = plans.copy()
        out["Predicted_Sales"] = frame["mean"].values
        out["PI95_low"] = frame["obs_ci_lower"].values
        out["PI95_high"] = frame["obs_ci_upper"].values
        out["In_observed_range"] = (plans["TV"].between(*self.tv_range)
                                    & plans["Radio"].between(*self.radio_range))
        return out

    # Gain from the next $1k, as a difference rather than a derivative:
    # the slope of sqrt(TV) is infinite at zero spend.
    def marginal_tv(self, tv, radio):
        tv, radio = np.asarray(tv, float), np.asarray(radio, float)
        return self.predict(tv + 1, radio) - self.predict(tv, radio)

    def marginal_radio(self, tv, radio=0.0):
        tv, radio = np.asarray(tv, float), np.asarray(radio, float)
        return self.predict(tv, radio + 1) - self.predict(tv, radio)

    def optimal_split(self, budget, step=0.1):
        """Best TV/Radio split of a budget, searched only within the observed spend ranges."""
        radio = np.arange(self.radio_range[0], min(self.radio_range[1], budget) + 1e-9, step)
        tv = np.minimum(budget - radio, self.tv_range[1])
        valid = tv >= self.tv_range[0]
        if not valid.any():
            return np.nan, np.nan, np.nan
        radio, tv = radio[valid], tv[valid]
        sales = self.predict(tv, radio)
        i = int(np.argmax(sales))
        return round(float(tv[i]), 2), round(float(radio[i]), 2), float(sales[i])


def print_final_model(model):
    ols = model.ols
    ci = ols.conf_int()
    coefs = pd.DataFrame({
        "Coefficient": ols.params, "Std_Error": ols.bse,
        "CI95_low": ci[0], "CI95_high": ci[1], "P_value": ols.pvalues,
    })
    print(coefs.round(5).to_string())
    print(f"\nR2 = {ols.rsquared:.4f}, adj R2 = {ols.rsquared_adj:.4f}, "
          f"residual std = {np.sqrt(ols.scale):.3f}")
    b = model.b
    print(f"Sales = {b['const']:.3f} + {b['sqrt_TV']:.4f}*sqrt(TV) "
          f"{b['Radio']:+.4f}*Radio + {b['sqrt_TV_x_Radio']:.5f}*sqrt(TV)*Radio")
    save_csv(coefs.reset_index(names="Term"), "final_model_coefficients.csv")


def newspaper_effect(df):
    """Newspaper coefficient and 95% CI when added to the final model."""
    fit = sm.OLS(df[TARGET], sm.add_constant(make_features_with_newspaper(df))).fit()
    low, high = fit.conf_int().loc["Newspaper"]
    print(f"Newspaper: {fit.params['Newspaper'] * 1000:+.1f} units per $1k "
          f"(95% CI {low * 1000:+.1f} to {high * 1000:+.1f}, "
          f"p = {fit.pvalues['Newspaper']:.2f})")
    return fit.params["Newspaper"], (low * 1000, high * 1000)


# ---------------------------------------------------------------------------
# Advertising impact
# ---------------------------------------------------------------------------

def marginal_returns(df, model, news_coef):
    tv_gain = model.marginal_tv(df["TV"], df["Radio"])
    radio_gain = model.marginal_radio(df["TV"])
    median_tv, median_radio = df["TV"].median(), df["Radio"].median()

    summary = pd.DataFrame({
        "Channel": CHANNELS,
        "Units_per_extra_1k_typical_market": [
            float(model.marginal_tv(median_tv, median_radio)) * 1000,
            float(model.marginal_radio(median_tv)) * 1000,
            news_coef * 1000,
        ],
        # Median, because TV's return is very steep in the few near-zero-TV markets.
        "Units_per_extra_1k_median_over_markets": [
            np.median(tv_gain) * 1000, np.median(radio_gain) * 1000, news_coef * 1000,
        ],
        "Share_of_markets_where_best_channel_%": [
            (tv_gain > radio_gain).mean() * 100, (radio_gain >= tv_gain).mean() * 100, 0.0,
        ],
    })
    print(summary.round(1).to_string(index=False))
    save_csv(summary, "marginal_returns.csv")
    return summary


def plot_response_curves(df, model):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(df["TV"], df[TARGET], s=22, color=GRIDLINE, edgecolor=AXIS_LINE, linewidth=0.5,
               label="Actual markets", zorder=1)
    tv = np.linspace(df["TV"].min(), df["TV"].max(), 300)
    for color, radio in zip(ORDINAL_BLUES, [0, 25, round(df["Radio"].max(), 1)]):
        sales = model.predict(tv, radio)
        ax.plot(tv, sales, color=color, linewidth=2.2, zorder=2)
        ax.text(tv[-1] + 4, sales[-1], f"Radio ${radio:g}k", va="center", fontsize=9.5,
                color=INK)
    ax.set_xlim(0, df["TV"].max() * 1.13)
    ax.set_xlabel("TV spend ($ thousands)")
    ax.set_ylabel("Predicted sales (thousand units)")
    ax.set_title("Each TV dollar works harder when Radio spend is higher")
    ax.legend(loc="upper left")
    save_chart(fig, "07_response_curves.png")


def plot_marginal_returns(df, summary, news_ci):
    values = summary["Units_per_extra_1k_typical_market"]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bars = ax.bar(summary["Channel"], values, width=0.55,
                  color=[CHANNEL_COLORS[c] for c in summary["Channel"]])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, max(value, 0) + 4, f"{value:,.0f} units",
                ha="center", fontsize=10, color=INK, fontweight="bold")
    ax.axhline(0, color=AXIS_LINE, linewidth=1)
    ax.set_ylabel("Extra units sold per extra $1,000")
    ax.set_title("Return on the next $1,000, in a typical market")
    ax.set_ylim(min(0, values.min()) - 10, values.max() * 1.18)
    ax.grid(axis="x", visible=False)
    fig.text(0.01, -0.03, f"Typical market = median spend (TV ${df['TV'].median():.0f}k, "
             f"Radio ${df['Radio'].median():.0f}k). Newspaper's "
             f"95% CI is {news_ci[0]:+.1f} to {news_ci[1]:+.1f} units: not distinguishable "
             "from zero.", fontsize=8.5, color=INK_SECONDARY)
    save_chart(fig, "08_marginal_return_by_channel.png")


def segment_insights(tiers, model):
    seg = (tiers.groupby(["TV_Tier", "Radio_Tier"], observed=True)
           .agg(Markets=(TARGET, "size"), Avg_TV=("TV", "mean"), Avg_Radio=("Radio", "mean"),
                Avg_Newspaper=("Newspaper", "mean"), Avg_Sales=(TARGET, "mean"))
           .reset_index())
    seg["TV_units_per_1k"] = model.marginal_tv(seg["Avg_TV"], seg["Avg_Radio"]) * 1000
    seg["Radio_units_per_1k"] = model.marginal_radio(seg["Avg_TV"]) * 1000
    seg["Next_dollar_to"] = np.where(seg["Radio_units_per_1k"] > seg["TV_units_per_1k"],
                                     "Radio", "TV")
    total_spend = seg[["Avg_TV", "Avg_Radio", "Avg_Newspaper"]].sum(axis=1)
    seg["Sales_per_1k_spend"] = seg["Avg_Sales"] / total_spend * 1000
    seg.insert(0, "Segment", seg["TV_Tier"].astype(str) + " TV / "
               + seg["Radio_Tier"].astype(str) + " Radio")
    seg = seg.drop(columns=["TV_Tier", "Radio_Tier"])

    print(seg.round(1).to_string(index=False))
    save_csv(seg, "segment_insights.csv")


# ---------------------------------------------------------------------------
# Budget optimization and forecasts
# ---------------------------------------------------------------------------

def reallocate_budgets(df, model):
    """Re-split each market's existing budget and compare predicted sales."""
    rows = []
    for _, market in df.iterrows():
        budget = market["TV"] + market["Radio"] + market["Newspaper"]
        tv, radio, best = model.optimal_split(budget)
        current = float(model.predict(market["TV"], market["Radio"]))
        rows.append({
            "TV": market["TV"], "Radio": market["Radio"], "Newspaper": market["Newspaper"],
            "Total_Budget": budget, "Current_Predicted": current,
            "Opt_TV": tv, "Opt_Radio": radio,
            "Opt_Newspaper": round(max(budget - tv - radio, 0.0), 2),
            "Optimized_Predicted": best,
            "Lift_units": (best - current) * 1000,
            "Lift_%": (best - current) / current * 100,
        })
    out = pd.DataFrame(rows)

    before, after = out["Current_Predicted"].sum(), out["Optimized_Predicted"].sum()
    print(f"Predicted sales with the same budgets: {before:,.0f}k -> {after:,.0f}k units "
          f"(+{(after / before - 1) * 100:.1f}%), median market +{out['Lift_%'].median():.1f}%")
    save_csv(out, "budget_reallocation_by_market.csv")
    return out


def reallocation_robustness(df, realloc):
    """Score the same re-mix with tree models, which assume no curve or synergy."""
    current = realloc[CHANNELS]
    remixed = realloc[["Opt_TV", "Opt_Radio", "Opt_Newspaper"]].set_axis(CHANNELS, axis=1)
    rows = [{
        "Model": "Engineered sqrt(TV) x Radio (selected)",
        "Total_lift_%": (realloc["Optimized_Predicted"].sum()
                         / realloc["Current_Predicted"].sum() - 1) * 100,
        "Median_market_lift_%": realloc["Lift_%"].median(),
    }]
    models = candidate_models()
    for name in ["Random Forest", "Gradient Boosting"]:
        model = models[name][0].fit(df[CHANNELS], df[TARGET])
        now, new = model.predict(current), model.predict(remixed)
        rows.append({"Model": name, "Total_lift_%": (new.sum() / now.sum() - 1) * 100,
                     "Median_market_lift_%": np.median(new / now - 1) * 100})
    out = pd.DataFrame(rows)
    print(out.round(1).to_string(index=False))
    save_csv(out, "reallocation_robustness.csv")


def plot_budget_split(df, model):
    budget = df[CHANNELS].sum(axis=1).mean()
    radio = np.linspace(0, min(model.radio_range[1], budget), 300)
    sales = model.predict(budget - radio, radio)
    opt_tv, opt_radio, opt_sales = model.optimal_split(budget)
    cur_tv, cur_radio, cur_news = df["TV"].mean(), df["Radio"].mean(), df["Newspaper"].mean()
    cur_sales = float(model.predict(cur_tv, cur_radio))
    arrow = {"arrowstyle": "-", "color": INK_SECONDARY}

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
                ha="center", arrowprops=arrow)
    ax.annotate(f"Best: TV ${opt_tv:.0f}k, Radio ${opt_radio:.0f}k\n-> {opt_sales:.1f}k units "
                f"(+{(opt_sales / cur_sales - 1) * 100:.0f}%)",
                (opt_radio, opt_sales), xytext=(opt_radio - 9, opt_sales - 3.6), fontsize=9,
                ha="center", arrowprops=arrow)
    ax.set_xlabel(f"Radio spend ($ thousands); TV gets the rest of the ${budget:.0f}k budget")
    ax.set_ylabel("Predicted sales (thousand units)")
    ax.set_title("Same budget, better mix: move Newspaper money into Radio")
    ax.legend(loc="upper left")
    save_chart(fig, "09_budget_allocation.png")


def optimal_budget_table(model):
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


def sample_forecasts(df, model):
    avg = df[CHANNELS].mean().round(1)
    radio_cap = model.radio_range[1]
    plans = pd.DataFrame({
        "Plan": ["Current average mix", "Same budget, Newspaper -> Radio", "TV-heavy",
                 "Radio-heavy", "Low budget, radio-first", "High budget"],
        "TV": [avg["TV"], avg["TV"], 250.0, 100.0, 40.0, 280.0],
        "Radio": [avg["Radio"], min(avg["Radio"] + avg["Newspaper"], radio_cap),
                  10.0, 49.0, 30.0, 49.0],
        "Newspaper": [avg["Newspaper"], max(avg["Radio"] + avg["Newspaper"] - radio_cap, 0.0),
                      10.0, 10.0, 0.0, 0.0],
    })
    out = model.forecast(plans)
    out["Total_Spend"] = out[CHANNELS].sum(axis=1)
    print(out.round(2).to_string(index=False))
    save_csv(out, "sample_forecasts.csv")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def run_analysis():
    os.makedirs(CHART_DIR, exist_ok=True)

    section("DATA")
    df = load_data()
    save_csv(df, "cleaned_advertising.csv")
    tiers = add_spend_tiers(df)
    plot_distributions(df)
    plot_spend_vs_sales(df)
    plot_correlation(df)
    plot_synergy_heatmap(tiers)

    X_train, X_test, y_train, y_test = train_test_split(
        df[CHANNELS], df[TARGET], test_size=0.2, random_state=RANDOM_STATE)

    section("FEATURE SELECTION")
    feature_selection(pd.concat([X_train, y_train], axis=1))

    section("MODEL COMPARISON")
    results, best_model = compare_models(X_train, y_train, X_test, y_test)
    plot_model_comparison(results)
    plot_test_diagnostics(y_test, best_model.predict(X_test))

    section("FINAL MODEL (all 200 markets)")
    model = SalesModel(df)
    print_final_model(model)

    section("ADVERTISING IMPACT")
    news_coef, news_ci = newspaper_effect(df)
    summary = marginal_returns(df, model, news_coef)
    plot_response_curves(df, model)
    plot_marginal_returns(df, summary, news_ci)

    section("SEGMENTS")
    segment_insights(tiers, model)

    section("BUDGET OPTIMIZATION")
    realloc = reallocate_budgets(df, model)
    reallocation_robustness(df, realloc)
    optimal_budget_table(model)
    plot_budget_split(df, model)

    section("SAMPLE FORECASTS")
    sample_forecasts(df, model)

    print(f"\nDone. Outputs written to {OUT_DIR}")


def predict_plan(values):
    if len(values) not in (2, 3):
        raise SystemExit("--predict needs TV RADIO [NEWSPAPER] in $ thousands")
    if any(v < 0 for v in values):
        raise SystemExit("Spend cannot be negative")

    tv, radio = values[0], values[1]
    news = values[2] if len(values) == 3 else 0.0
    model = SalesModel(load_data(verbose=False))
    plan = pd.DataFrame({"TV": [tv], "Radio": [radio], "Newspaper": [news]})
    row = model.forecast(plan).iloc[0]

    print(f"Plan: TV ${tv:g}k, Radio ${radio:g}k, Newspaper ${news:g}k")
    print(f"Forecast sales: {row['Predicted_Sales']:.2f} thousand units "
          f"(95% prediction interval {row['PI95_low']:.2f} - {row['PI95_high']:.2f})")
    print(f"Next $1k -> TV: {float(model.marginal_tv(tv, radio)) * 1000:,.0f} units, "
          f"Radio: {float(model.marginal_radio(tv)) * 1000:,.0f} units, Newspaper: ~0 units")
    if news > 0:
        print("Note: Newspaper spend has no measurable effect, so it doesn't change the forecast.")
    if not row["In_observed_range"]:
        print(f"Warning: outside the spend range in the data (TV {model.tv_range[0]:g}-"
              f"{model.tv_range[1]:g}, Radio {model.radio_range[0]:g}-{model.radio_range[1]:g}), "
              "so treat this as an extrapolation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sales prediction from advertising spend")
    parser.add_argument("--predict", nargs="+", type=float, metavar="SPEND",
                        help="forecast one plan: TV RADIO [NEWSPAPER] in $ thousands")
    args = parser.parse_args()
    if args.predict:
        predict_plan(args.predict)
    else:
        run_analysis()
