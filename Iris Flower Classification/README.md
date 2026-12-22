# Iris Flower Classification

CodeAlpha Data Science Internship: classify iris flowers into three species (*setosa*, *versicolor*, *virginica*) from four measurements: sepal length, sepal width, petal length and petal width.

## Results

- **Model:** Support Vector Machine with an RBF kernel, on standardized features.
- **Hold-out test set (30 flowers):** accuracy = 96.7% (29 of 30 correct), macro ROC-AUC = 0.997.
- **5-fold cross-validation (training set):** mean accuracy = 95.7% (± 2.8%), mean ROC-AUC = 1.000.

## Approach

1. **Cleaning:** dropped the `Id` row counter and 3 duplicate rows, leaving 147 flowers. The script stops with an error if values are missing or any measurement is zero or negative.
2. **Exploration:** a pairplot shows the species separate most clearly on petal length and petal width, with *setosa* fully separable.
3. **Split:** 80% train / 20% test, stratified by species (`random_state=42`).
4. **Scaling:** `StandardScaler` is fit on the training data only. During cross-validation, scaling runs inside a pipeline so each fold is scaled with that fold's own training data, which prevents data leakage.
5. **Evaluation:** accuracy, confusion matrix, per-class report and one-vs-rest ROC curves.

## Run

```bash
pip install -r requirements.txt
python iris_classification.py
```

## Files

| Path | Contents |
|---|---|
| `data/Iris.csv` | Dataset: 150 flowers, 4 measurements (cm) plus species |
| `iris_classification.py` | Cleaning, exploration, training and evaluation |
| `requirements.txt` | Python packages needed |
| `outputs/model_results.csv` | Test and cross-validated accuracy and ROC-AUC |
| `outputs/charts/pairplot.png` | Every pair of measurements, colored by species |
| `outputs/charts/correlation_heatmap.png` | Correlation between the four measurements |
| `outputs/charts/confusion_matrix.png` | Predicted vs actual species on the test set |
| `outputs/charts/roc_curve.png` | One-vs-rest ROC curve for each species |
