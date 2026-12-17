# Task 2: Real Estate Housing Price Prediction

Predicts median house value on the California Housing dataset (20,640 rows).

## Steps
- Median imputation of missing `total_bedrooms`
- Correlation heatmap; ratio features replace highly correlated totals
- Interaction features, standardization, one-hot encoding
- OLS, Ridge and Lasso tuned with 5-fold GridSearchCV

## Test results
| Model | Alpha | RMSE | MAE | R² |
|---|---|---|---|---|
| OLS | - | 71,085 | 51,066 | 0.614 |
| Ridge | 1 | 71,093 | 51,072 | 0.614 |
| Lasso | 10 | 71,102 | 51,074 | 0.614 |

The three models perform almost identically, so regularization adds little here. House values are capped at 500,001, which shows up in the residual plots.

## How to run
```
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook housing_price_prediction.ipynb
```
