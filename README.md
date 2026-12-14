# Used Audi Car Price Prediction

A regression project that predicts the price of a used Audi from its model, year, transmission, mileage, fuel type, tax, mpg and engine size.

**Personal project** built to practise an end-to-end machine learning workflow: data cleaning, leak-free preprocessing with scikit-learn pipelines, model comparison with cross-validation, hyperparameter tuning and model saving.

## Dataset

10,668 Audi used car listings with 9 columns (`audi.csv`), taken from the Kaggle "100,000 UK Used Car Data set". Prices are in the units given in the dataset.

## Data cleaning (10,668 rows to 10,513 rows)

| Step | Result |
|---|---|
| Removed exact duplicate rows | 103 rows removed |
| Removed rows with `engineSize` = 0 (no valid engine size, no electric cars in the data) | 52 rows removed |
| Stripped stray spaces from `model` names | applied to all rows |

The data was split 80/20 (8,410 training rows, 2,103 test rows) **before** any encoding or scaling, so the encoder and scaler learn only from the training rows.

## Method

- Preprocessing (inside a scikit-learn `Pipeline`): one-hot encoding for `model`, `transmission` and `fuelType`; standard scaling for `year`, `mileage`, `tax`, `mpg` and `engineSize`.
- Models compared with 5-fold cross-validation on the training data: Linear Regression, Random Forest, Extra Trees and CatBoost, against a baseline that always predicts the average price.
- The best model by cross-validation (CatBoost) was tuned with `RandomizedSearchCV` (12 candidates, 3-fold, scored on mean absolute error).
- The test set was used only to report final scores.

## Results

| Model | CV R² (train only) | CV MAE | Test R² | Test MAE |
|---|---|---|---|---|
| Baseline (average price) | n/a | n/a | -0.001 | 8,361.8 |
| Linear Regression | 0.899 | 2,553.6 | 0.893 | 2,518.3 |
| Random Forest | 0.959 | 1,572.5 | 0.954 | 1,507.7 |
| Extra Trees | 0.957 | 1,605.4 | 0.960 | 1,517.9 |
| CatBoost | 0.965 | 1,496.9 | 0.958 | 1,456.1 |
| **CatBoost (tuned)** | n/a | 1,466.3 (search CV) | **0.960** | **1,388.8** |

Best parameters: depth 8, learning rate 0.1, L2 leaf regularisation 5, 1000 iterations.

The tuned model's average error is about 83% lower than the baseline and about 45% lower than Linear Regression. Tuning improved the test error by about 5% over default CatBoost.

Most important features: engine size, year, mpg and mileage.

## Predict a price

The full pipeline (preprocessing and model) is saved as `car_price_model.joblib`.

```python
import joblib
import pandas as pd

model = joblib.load("car_price_model.joblib")
car = pd.DataFrame([{
    "model": "A3", "year": 2019, "transmission": "Manual",
    "mileage": 20000, "fuelType": "Petrol", "tax": 145.0,
    "mpg": 49.6, "engineSize": 1.0,
}])
print(model.predict(car)[0])
```

The saved file works with the same scikit-learn and CatBoost versions it was trained with.

## Limitations

- The model under-predicts very expensive cars: one test car priced around 135,000 was predicted at about 89,000.
- Rare car models have few listings, so their predictions are less reliable.
- Only 12 random-search candidates were tried; a larger search or a log transform of price may improve results.
- The data is a snapshot of listings, so it does not capture price changes over time.

## How to run

```
pip install pandas numpy matplotlib scikit-learn catboost joblib jupyter
jupyter notebook
```

Open `car_price_prediction.ipynb` and choose Kernel, then Restart and Run All.
