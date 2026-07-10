# House Price Prediction — Linear Regression

Intern task. Predict house sale price from living area, bedrooms, bathrooms using linear regression (scikit-learn).

## Dataset

Kaggle House Prices dataset (`train.csv`). If missing, script auto-generates 500-row dummy dataset for demo.

## Features used

- `GrLivArea` — living area sq ft
- `BedroomAbvGr` — bedrooms above grade
- `TotalBath` — computed: FullBath + 0.5 * HalfBath

Target: `SalePrice`

## Run

```bash
pip install pandas numpy scikit-learn matplotlib
python predict_prices.py
```

Place `train.csv` (from [Kaggle competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)) in same folder — else dummy data kicks in.

## What script does

1. Load data, drop rows missing target features
2. Split 80/20 train/test
3. Fit `LinearRegression`
4. Evaluate: RMSE, R²
5. Print model coefficients + intercept
6. Plot actual vs predicted, save as `actual_vs_predicted.png`

## Output

- Console: RMSE, R², per-feature coefficients, intercept
- File: `actual_vs_predicted.png` — scatter plot, actual vs predicted price with perfect-prediction line

## Files

```
├── predict_prices.py       # main script
├── train.csv                # Kaggle dataset
└── actual_vs_predicted.png  # output plot
```
