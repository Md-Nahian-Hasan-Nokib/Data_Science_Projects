"""
Iris flower classification (CodeAlpha Task 1).

Classifies iris species from sepal and petal measurements with an RBF-kernel
Support Vector Machine.

    python iris_classification.py
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Iris.csv")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CHART_DIR = os.path.join(OUT_DIR, "charts")

RANDOM_STATE = 42
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
CLASS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def save_chart(filename):
    plt.savefig(os.path.join(CHART_DIR, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved outputs/charts/{filename}")


def load_data(path):
    df = pd.read_csv(path).drop(columns=["Id"], errors="ignore")
    if df.isnull().values.any():
        raise ValueError("Dataset has missing values")
    if (df[FEATURES] <= 0).values.any():
        raise ValueError("Measurements must be positive")

    rows = len(df)
    df = df.drop_duplicates()
    print(f"Loaded {rows} rows, removed {rows - len(df)} duplicates -> {len(df)} rows")
    print(df["Species"].value_counts().to_string())
    return df


def build_model():
    # The scaler sits inside the pipeline, so during cross-validation each fold
    # is scaled using only its own training data.
    return make_pipeline(StandardScaler(),
                         SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))


def plot_eda(df):
    sns.pairplot(df, hue="Species", diag_kind="hist")
    save_chart("pairplot.png")

    plt.figure(figsize=(6, 5))
    sns.heatmap(df[FEATURES].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    save_chart("correlation_heatmap.png")


def plot_confusion_matrix(y_test, y_pred, class_names):
    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Support Vector Machine")
    save_chart("confusion_matrix.png")


def plot_roc_curves(y_test, y_proba, class_names):
    y_bin = label_binarize(y_test, classes=range(len(class_names)))

    plt.figure(figsize=(7, 6))
    for i, (name, color) in enumerate(zip(class_names, CLASS_COLORS)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")

    fpr, tpr, _ = roc_curve(y_bin.ravel(), y_proba.ravel())
    plt.plot(fpr, tpr, color="deeppink", linestyle=":", lw=2,
             label=f"micro-average (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Support Vector Machine (One-vs-Rest)")
    plt.legend(loc="lower right")
    save_chart("roc_curve.png")


def main():
    os.makedirs(CHART_DIR, exist_ok=True)

    df = load_data(DATA_PATH)
    plot_eda(df)

    encoder = LabelEncoder()
    X = df[FEATURES].values
    y = encoder.fit_transform(df["Species"].values)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    model = build_model()
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=5)
    cv_roc_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc_ovr")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    test_roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")

    plot_confusion_matrix(y_test, y_pred, encoder.classes_)
    plot_roc_curves(y_test, y_proba, encoder.classes_)

    pd.DataFrame([{
        "Model": "Support Vector Machine (RBF)",
        "Test Accuracy": test_accuracy,
        "CV Mean Accuracy": cv_accuracy.mean(),
        "CV Std": cv_accuracy.std(),
        "Test ROC-AUC (macro)": test_roc_auc,
        "CV ROC-AUC (macro)": cv_roc_auc.mean(),
    }]).to_csv(os.path.join(OUT_DIR, "model_results.csv"), index=False)

    print(f"\nTest accuracy: {test_accuracy:.4f}")
    print(f"CV accuracy:   {cv_accuracy.mean():.4f} (+/- {cv_accuracy.std():.4f})")
    print(f"Test ROC-AUC:  {test_roc_auc:.4f}")
    print(f"CV ROC-AUC:    {cv_roc_auc.mean():.4f} (+/- {cv_roc_auc.std():.4f})")
    print()
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))


if __name__ == "__main__":
    main()
