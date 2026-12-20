# Used Car Price Prediction

## Problem
Predict used-car asking price (`AskPrice`, in ₹) from listing details.

## Dataset
- `Used_Car.csv` (Kaggle, chuchumon) 
- Cleaned: 13,785 rows (11,028 train / 2,757 test).

## Requirements
- Python 3.x; `pip install pandas numpy scikit-learn matplotlib`.

## How to run
1. Place `Used_Car.csv` in the notebook folder and open `Used_Car_Price_Prediction.ipynb`.
2. Restart kernel and run all cells.

## Approach
- Clean/dedupe, extract `State`, 80/20 split, `log1p`/`expm1` target, rare models (`<10`) → `Other`.
- Compare 5 fixed models via 5-fold CV against a median dummy; evaluate `ExtraTreesRegressor` on test.

## Results
- Baseline (median dummy): MAE ₹671,082.
- Final (`ExtraTreesRegressor`): CV MAE ₹218,416 ± ₹24,744; test MAE ₹190,406, RMSE ₹762,658, R² 0.74.

## Findings
- Top errors hit rare/high-end/anomalous listings (₹4.38M–₹27.19M; Land Rover `n = 10` avg ₹2.52M).
- See the Error analysis Section in the notebook.

## Assumptions and Limits
- See the notebook's "Assumptions and Limits" section.
- Main limit: missing condition/trim/locality plus high-end variance and anomalies keep estimates noisy.
