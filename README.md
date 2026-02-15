BigMart Sales Prediction

## Overview

End-to-end machine learning project predicting outlet sales using RandomForest, LightGBM, and XGBoost with automated feature engineering.

All code is consolidated in **`BigMart_Sales_Prediction.py`** for easy execution and reproducibility.

## Workspace Contents

- **Data files:** `train_v9rqX0R.csv`, `test_AbJTz2l.csv`
- **Main script:** `BigMart_Sales_Prediction.py` — Complete pipeline with EDA, FE, and model training
- **Models:** `model_rf_final.joblib`, `model_lgb_tuned.joblib`, `model_xgb_tuned.joblib`
- **Submissions:** `submission_rf_final.csv`, `submission_lgb_tuned.csv`, `submission_xgb_tuned.csv`
- **Results:** `results_summary.json` — CV RMSE scores and hyperparameters
- **Notebook:** `BigMart_Sales_Prediction.ipynb` — Interactive notebook (alternative)
- **Legacy script:** `train.py` — Original CLI version (superseded by main script)

## Quick Start

### Setup environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run the complete pipeline:
```powershell
python BigMart_Sales_Prediction.py
```

**Output:**
- Displays Item_Fat_Content validation (before/after)
- 3-fold CV RMSE for each model
- Saves 3 submission CSVs and `results_summary.json`

## Data Processing & Validation

### Item_Fat_Content Standardization
The script validates and standardizes inconsistent encoding:
- `'LF'` → `'Low Fat'`
- `'low fat'` → `'Low Fat'`
- `'reg'` → `'Regular'`

Example output:
```
Item_Fat_Content distinct values (before):
  'Low Fat': 5089, 'Regular': 2889, 'low fat': 112, 'LF': 316, 'reg': 117

After replacement:
  'Low Fat': 9185, 'Regular': 5019  ✓ Standardized
```

### Feature Engineering

Applied transformations:
- **Item_Weight:** Impute by item mean → global median
- **Item_Visibility:** Replace zeros → item mean → global mean
- **Outlet_Years:** 2013 − Outlet_Establishment_Year
- **Outlet_Size:** Mode by outlet → global mode
- **Price_per_UnitWeight:** Item_MRP / (Item_Weight + ε)
- **Is_Perishable:** Binary flag for ["Breads", "Fruits and Vegetables", "Meat", "Dairy"]
- **Item_Identifier_prefix:** First 2 chars (e.g., "FD" for FD001)
- **Encoding:** StandardScaler for numeric; OneHotEncoder for categorical

## Model Training & Results

| Model | CV RMSE | Method |
|-------|---------|--------|
| **RandomForest** (n=500) | 1130.53 | 3-fold CV baseline |
| **LightGBM** (tuned) | 1118.73 | RandomizedSearchCV (6 iters) |
| **XGBoost** (tuned) | **1089.19** | RandomizedSearchCV (6 iters) ✓ **Best** |

### Best Hyperparameters

**XGBoost (Best Model):**
```json
{
  "colsample_bytree": 0.9570,
  "learning_rate": 0.0102,
  "max_depth": 6,
  "n_estimators": 376,
  "subsample": 0.8087
}
```

Full details in `results_summary.json`.

## Usage Examples

### Run full pipeline:
```powershell
python BigMart_Sales_Prediction.py
```

### Load and use a trained model:
```python
import joblib
model = joblib.load('model_xgb_tuned.joblib')
predictions = model.predict(X_test)
```

### View results summary:
```powershell
cat results_summary.json
```

## Dependencies

See `requirements.txt` for pinned versions:
- pandas 2.2.0, numpy 1.26.4
- scikit-learn 1.8.0 (preprocessing, pipelines, cross-validation)
- lightgbm 4.6.0, xgboost 3.2.0 (gradient boosting)
- joblib 1.4.0 (model serialization)

## Notes

- All data is automatically validated and standardized before use
- OneHotEncoder compatibility is handled across scikit-learn versions (1.1–1.8+)
- Models are saved as serialized `.joblib` files for production use
- Submission CSVs follow Kaggle format: `[Item_Identifier, Outlet_Identifier, Item_Outlet_Sales]`
