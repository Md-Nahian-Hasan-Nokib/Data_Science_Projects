
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    auc,
)

RANDOM_STATE = 42
DATA_PATH = "Iris.csv"
FEATURE_COLUMNS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]


def load_dataset(path):
    """Read the Iris CSV file into a DataFrame."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from '{path}'")
    return df


def clean_dataset(df):
    """Drop the row-index column, remove duplicates, and validate the data."""
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        raise ValueError(f"Dataset has {missing_count} missing values - please investigate.")

    rows_before = len(df)
    df = df.drop_duplicates()
    duplicates_removed = rows_before - len(df)
    print(f"Removed {duplicates_removed} duplicate row(s) -> {len(df)} rows remain")

    if (df[FEATURE_COLUMNS] <= 0).any().any():
        raise ValueError("Dataset has non-positive measurements - please investigate.")

    print("Class distribution:")
    print(df["Species"].value_counts().to_string())
    return df


def save_exploratory_plots(df):
    """Save a pairplot and a feature-correlation heatmap to disk."""
    sns.pairplot(df, hue="Species", diag_kind="hist")
    plt.savefig("pairplot.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(df[FEATURE_COLUMNS].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.savefig("correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Saved pairplot.png and correlation_heatmap.png")


def encode_and_split(df, label_encoder):
    """
    Encode the species labels and split off a final test set (20%).
    The test set is held out here and must not be touched again until
    the very end - not for training, not for cross-validation.
    """
    X = df[FEATURE_COLUMNS].values
    y = label_encoder.fit_transform(df["Species"].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Held out {len(X_test)} test samples; {len(X_train)} remain for training/cross-validation")
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """Fit a StandardScaler on the training data only, then apply it to both sets."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def train_svm(X_train_scaled, y_train):
    """Train a Support Vector Machine with an RBF kernel."""
    model = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)
    return model


def cross_validate_svm(X_train, y_train):
    """
    Run 5-fold cross-validation on the training portion only (never the
    held-out test set), for both accuracy and ROC-AUC. Scaling happens
    inside the pipeline so each fold is scaled using only that fold's
    own training data (prevents data leakage).
    """
    pipeline = make_pipeline(
        StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
    )
    accuracy_scores = cross_val_score(pipeline, X_train, y_train, cv=5)
    roc_auc_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc_ovr")
    return accuracy_scores, roc_auc_scores


def save_confusion_matrix(y_test, y_pred, class_names):
    """Save a confusion matrix heatmap comparing predicted vs actual species."""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Support Vector Machine")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved confusion_matrix.png")


def save_roc_curves(y_test, y_proba, model_classes, class_names):
    """
    Save one-vs-rest ROC curves (one per species + a micro-average),
    and return the overall macro-average ROC-AUC score.
    """
    y_test_binarized = label_binarize(y_test, classes=model_classes)
    n_classes = y_test_binarized.shape[1]

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    fpr["micro"], tpr["micro"], _ = roc_curve(y_test_binarized.ravel(), y_proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    plt.figure(figsize=(7, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2, label=f"{class_names[i]} (AUC = {roc_auc[i]:.3f})")
    plt.plot(
        fpr["micro"], tpr["micro"], color="deeppink", linestyle=":", lw=2,
        label=f"micro-average (AUC = {roc_auc['micro']:.3f})",
    )
    plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Support Vector Machine (One-vs-Rest)")
    plt.legend(loc="lower right")
    plt.savefig("roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved roc_curve.png")

    return roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")


def save_results_summary(test_accuracy, accuracy_scores, test_roc_auc, roc_auc_scores):
    """Save a one-row CSV summarizing every metric computed for this model."""
    pd.DataFrame({
        "Model": ["Support Vector Machine (RBF)"],
        "Test Accuracy": [test_accuracy],
        "CV Mean Accuracy": [accuracy_scores.mean()],
        "CV Std": [accuracy_scores.std()],
        "Test ROC-AUC (macro)": [test_roc_auc],
        "CV ROC-AUC (macro)": [roc_auc_scores.mean()],
    }).to_csv("model_results.csv", index=False)
    print("Saved model_results.csv")


def main():
    # Always run relative to this script's own folder, regardless of caller's cwd
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("STEP 1: Load & clean the dataset")
    df = load_dataset(DATA_PATH)
    df = clean_dataset(df)

    print("\nSTEP 2: Exploratory data analysis")
    save_exploratory_plots(df)

    print("\nSTEP 3: Encode labels, split, and scale features")
    label_encoder = LabelEncoder()
    X_train, X_test, y_train, y_test = encode_and_split(df, label_encoder)
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

    print("\nSTEP 4: Cross-validate on the training set, then fit the final model")
    accuracy_scores, roc_auc_scores = cross_validate_svm(X_train, y_train)
    model = train_svm(X_train_scaled, y_train)

    print("\nSTEP 5: Evaluate once on the held-out test set")
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)
    test_accuracy = accuracy_score(y_test, y_pred)
    save_confusion_matrix(y_test, y_pred, label_encoder.classes_)
    test_roc_auc = save_roc_curves(y_test, y_proba, model.classes_, label_encoder.classes_)
    save_results_summary(test_accuracy, accuracy_scores, test_roc_auc, roc_auc_scores)

    print("\n=== Support Vector Machine (RBF kernel) - Final Results ===")
    print(f"Test Accuracy:      {test_accuracy:.4f}")
    print(f"5-Fold CV Accuracy: {accuracy_scores.mean():.4f} (+/- {accuracy_scores.std():.4f})")
    print(f"Test ROC-AUC:       {test_roc_auc:.4f}")
    print(f"5-Fold CV ROC-AUC:  {roc_auc_scores.mean():.4f} (+/- {roc_auc_scores.std():.4f})")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))


if __name__ == "__main__":
    main()
