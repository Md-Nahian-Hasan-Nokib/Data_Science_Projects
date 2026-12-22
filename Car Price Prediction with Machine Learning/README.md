# Car Price Prediction with Machine Learning

CodeAlpha Data Science Internship: predict the selling price of a used car from its original price, age, mileage, fuel type, seller type, transmission and number of previous owners.

## Results

- **Model:** Gradient Boosting Regressor (300 trees, depth 4, learning rate 0.05). It was benchmarked against Linear, Ridge and Random Forest regression and gave the best, most stable cross-validated R².
- **Hold-out test set (60 cars):** R² = 0.825, mean absolute error ≈ 1.03 lakhs, RMSE ≈ 2.12 lakhs.
- **5-fold cross-validation (training set):** mean R² = 0.865 (± 0.128).

## Approach

1. **Cleaning:** 301 rows; 2 duplicates removed, leaving 299. The script stops with an error if any values are missing.
2. **Feature engineering:** `Year` is replaced by `Car_Age`, since age is what drives depreciation. `Car_Name` is dropped: it has 98 distinct values across 299 rows, too sparse to encode reliably, and `Present_Price` already reflects the brand's price level.
3. **Encoding:** `Fuel_Type`, `Selling_type` and `Transmission` are one-hot encoded.
4. **Split:** 80% train / 20% test (`random_state=42`). Cross-validation uses the training set only, and the test set is scored once at the end.

## Run

```bash
pip install pandas scikit-learn matplotlib seaborn
python car_price_prediction.py
```

## Files

| File | Contents |
|---|---|
| `car data.csv` | Dataset: 301 used-car listings, prices in lakhs |
| `car_price_prediction.py` | Cleaning, feature engineering, training and evaluation |
| `model_results.csv` | Test R², MAE, RMSE and cross-validated R² |
| `correlation_heatmap.png` | Correlation between the numeric features and selling price |
| `actual_vs_predicted.png` | Predicted vs actual selling price on the test set |
| `feature_importance.png` | Which features drive the model's price predictions |
