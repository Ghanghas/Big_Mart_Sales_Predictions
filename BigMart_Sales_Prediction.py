#!/usr/bin/env python3
"""
BigMart Sales Prediction - Complete Pipeline
Combines EDA, feature engineering, and model training with hyperparameter tuning.
Validates Item_Fat_Content values, replaces inconsistencies, and trains RF/LGB/XGB.
Generates submission CSVs and results_summary.json.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')


def load_data(train_path='train_v9rqX0R.csv', test_path='test_AbJTz2l.csv'):
    """Load train and test CSVs."""
    assert os.path.exists(train_path) and os.path.exists(test_path), 'Train/Test CSVs not found'
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    print(f'Train shape: {train.shape}')
    print(f'Test shape: {test.shape}')
    return train, test


def missing_summary(df):
    """Return DataFrame with missing value counts and percentages."""
    miss = df.isnull().sum().sort_values(ascending=False)
    pct = (df.isnull().mean() * 100).sort_values(ascending=False)
    return pd.concat([miss, pct], axis=1, keys=['missing_count', 'missing_pct'])


def check_item_fat_content(df):
    """Check and display distinct values in Item_Fat_Content."""
    print("\n" + "="*60)
    print("Item_Fat_Content distinct values:")
    print("="*60)
    distinct_vals = df['Item_Fat_Content'].unique()
    for val in distinct_vals:
        count = (df['Item_Fat_Content'] == val).sum()
        print(f"  '{val}': {count} occurrences")
    return distinct_vals


def preprocess_all(df):
    """Apply all preprocessing and feature engineering steps."""
    df = df.copy()
    
    # 1. Clean Item_Fat_Content: standardize to 'Low Fat' and 'Regular'
    print("\nCleaning Item_Fat_Content...")
    df['Item_Fat_Content'] = df['Item_Fat_Content'].replace({
        'LF': 'Low Fat',
        'low fat': 'Low Fat',
        'reg': 'Regular'
    })
    print(f"  After replacement: {df['Item_Fat_Content'].unique()}")
    
    # 2. Extract Item_Identifier_prefix (category code)
    df['Item_Identifier_prefix'] = df['Item_Identifier'].str[:2]
    
    # 3. Impute Item_Weight by item mean, then global median
    print("Imputing Item_Weight...")
    item_mean_wt = df.groupby('Item_Identifier')['Item_Weight'].transform('mean')
    df['Item_Weight'] = df['Item_Weight'].fillna(item_mean_wt)
    df['Item_Weight'] = df['Item_Weight'].fillna(df['Item_Weight'].median())
    
    # 4. Replace 0 Item_Visibility with item mean, then global mean
    print("Handling Item_Visibility...")
    df['Item_Visibility'] = df['Item_Visibility'].replace(0, np.nan)
    vis_mean = df.groupby('Item_Identifier')['Item_Visibility'].transform('mean')
    df['Item_Visibility'] = df['Item_Visibility'].fillna(vis_mean)
    df['Item_Visibility'] = df['Item_Visibility'].fillna(df['Item_Visibility'].mean())
    
    # 5. Create Outlet_Years (store age)
    df['Outlet_Years'] = 2013 - df['Outlet_Establishment_Year']
    
    # 6. Impute Outlet_Size by outlet mode, then global mode
    print("Imputing Outlet_Size...")
    outlet_mode = df.groupby('Outlet_Identifier')['Outlet_Size'].transform(
        lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan
    )
    df['Outlet_Size'] = df['Outlet_Size'].fillna(outlet_mode)
    df['Outlet_Size'] = df['Outlet_Size'].fillna(df['Outlet_Size'].mode().iloc[0])
    
    # 7. Create Price_per_UnitWeight feature
    df['Price_per_UnitWeight'] = df['Item_MRP'] / (df['Item_Weight'] + 1e-6)
    
    # 8. Flag perishable items
    perishable_list = ['Breads', 'Fruits and Vegetables', 'Meat', 'Dairy']
    df['Is_Perishable'] = df['Item_Type'].isin(perishable_list).astype(int)
    
    return df


def build_preprocessor(num_feats, cat_feats):
    """Build ColumnTransformer with version-compatible OneHotEncoder."""
    sv = sklearn.__version__.split('.')
    major, minor = int(sv[0]), int(sv[1]) if len(sv) > 1 else 0
    if (major, minor) >= (1, 2):
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    else:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
    
    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', encoder)])
    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, num_feats),
        ('cat', categorical_transformer, cat_feats)
    ])
    return preprocessor


def main():
    """Main pipeline: load, preprocess, train models, generate submissions."""
    print("\n" + "="*70)
    print("BigMart Sales Prediction - Complete Pipeline")
    print("="*70)
    
    # Load data
    train, test = load_data()
    
    # Check Item_Fat_Content before processing
    print("\nBefore preprocessing:")
    check_item_fat_content(train)
    check_item_fat_content(test)
    
    # Combine for consistent preprocessing
    test['Item_Outlet_Sales'] = np.nan
    data = pd.concat([train, test], ignore_index=True)
    
    # Print missing values summary
    print("\nMissing values (before preprocessing):")
    miss = missing_summary(data)
    print(miss[miss['missing_count'] > 0])
    
    # Preprocess all
    print("\n" + "-"*70)
    print("PREPROCESSING & FEATURE ENGINEERING")
    print("-"*70)
    data = preprocess_all(data)
    
    # Check Item_Fat_Content after processing
    print("\nAfter preprocessing:")
    check_item_fat_content(data)
    
    # Verify no remaining missing values
    print("\nMissing values (after preprocessing):")
    miss = missing_summary(data)
    if (miss['missing_count'] > 0).any():
        print(miss[miss['missing_count'] > 0])
    else:
        print("  None!")
    
    # Split train/test
    train_df = data[~data['Item_Outlet_Sales'].isna()].copy()
    test_df = data[data['Item_Outlet_Sales'].isna()].copy()
    y = train_df['Item_Outlet_Sales'].values
    
    print(f"\nTrain DF shape: {train_df.shape}, Test DF shape: {test_df.shape}")
    
    # Define features
    num_feats = ['Item_Weight', 'Item_Visibility', 'Item_MRP', 'Outlet_Years', 'Price_per_UnitWeight']
    cat_feats = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier', 'Outlet_Size', 
                 'Outlet_Location_Type', 'Outlet_Type', 'Item_Identifier_prefix']
    
    preprocessor = build_preprocessor(num_feats, cat_feats)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    
    results = {
        'sklearn': sklearn.__version__,
        'data_summary': {
            'train_samples': train_df.shape[0],
            'test_samples': test_df.shape[0],
            'num_features': len(num_feats),
            'cat_features': len(cat_feats)
        },
        'saved_models': {}
    }
    
    # Prepare data
    X_train = train_df[num_feats + cat_feats]
    X_test = test_df[num_feats + cat_feats]
    
    # ==================== RandomForest ====================
    print("\n" + "="*70)
    print("MODEL 1: RandomForest (baseline)")
    print("="*70)
    rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    rf_pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', rf)])
    # Wrap with TransformedTargetRegressor to train on log1p(target)
    rf_ttr = TransformedTargetRegressor(regressor=rf_pipe, func=np.log1p, inverse_func=np.expm1)
    print("Running 3-fold cross-validation...")
    neg_mse = cross_val_score(rf_ttr, X_train, y, scoring='neg_mean_squared_error', cv=kf, n_jobs=-1)
    rf_rmse_list = list(np.round(np.sqrt(-neg_mse), 4))
    rf_rmse_mean = float(np.round(np.sqrt(-neg_mse).mean(), 4))
    print(f"  CV RMSE scores: {rf_rmse_list}")
    print(f"  CV RMSE mean: {rf_rmse_mean}")
    
    rf_ttr.fit(X_train, y)
    preds_rf = rf_ttr.predict(X_test)
    # Enforce non-negative predictions
    preds_rf = np.clip(preds_rf, 0, None)
    sub_rf = test_df[['Item_Identifier', 'Outlet_Identifier']].copy()
    sub_rf['Item_Outlet_Sales'] = preds_rf
    sub_rf.to_csv('submission_rf_final.csv', index=False)
    print(f"  Saved submission_rf_final.csv")
    
    rf_path = 'model_rf_final.joblib'
    joblib.dump(rf_ttr, rf_path)
    results['rf_cv_rmse'] = rf_rmse_mean
    results['saved_models']['rf'] = os.path.exists(rf_path)
    
    # ==================== LightGBM ====================
    print("\n" + "="*70)
    print("MODEL 2: LightGBM (tuned hyperparameters)")
    print("="*70)
    try:
        import lightgbm as lgb
        print(f"LightGBM version: {lgb.__version__}")
        lgb_params = {
            'learning_rate': 0.023999698964084628,
            'min_child_samples': 64,
            'n_estimators': 370,
            'num_leaves': 70,
            'subsample': 0.6912309956335814
        }
        lgb_model = lgb.LGBMRegressor(objective='regression', random_state=42, n_jobs=-1, verbosity=-1, **lgb_params)
        lgb_pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', lgb_model)])
        lgb_ttr = TransformedTargetRegressor(regressor=lgb_pipe, func=np.log1p, inverse_func=np.expm1)
        print(f"Best params: {lgb_params}")
        print("Running 3-fold cross-validation...")
        neg_mse = cross_val_score(lgb_ttr, X_train, y, scoring='neg_mean_squared_error', cv=kf, n_jobs=-1)
        lgb_rmse_mean = float(np.round(np.sqrt(-neg_mse).mean(), 4))
        print(f"  CV RMSE mean: {lgb_rmse_mean}")
        
        lgb_ttr.fit(X_train, y)
        preds_lgb = lgb_ttr.predict(X_test)
        preds_lgb = np.clip(preds_lgb, 0, None)
        sub_lgb = test_df[['Item_Identifier', 'Outlet_Identifier']].copy()
        sub_lgb['Item_Outlet_Sales'] = preds_lgb
        sub_lgb.to_csv('submission_lgb_tuned.csv', index=False)
        print(f"  Saved submission_lgb_tuned.csv")
        
        lgb_path = 'model_lgb_tuned.joblib'
        joblib.dump(lgb_ttr, lgb_path)
        results['lgb_cv_rmse'] = lgb_rmse_mean
        results['lgb_best_params'] = lgb_params
        results['saved_models']['lgb'] = os.path.exists(lgb_path)
    except Exception as e:
        print(f"  LightGBM failed: {e}")
        results['saved_models']['lgb'] = False
    
    # ==================== XGBoost ====================
    print("\n" + "="*70)
    print("MODEL 3: XGBoost (tuned hyperparameters)")
    print("="*70)
    try:
        import xgboost as xgb
        print(f"XGBoost version: {xgb.__version__}")
        xgb_params = {
            'colsample_bytree': 0.9569868963110251,
            'learning_rate': 0.010233629752304298,
            'max_depth': 6,
            'n_estimators': 376,
            'subsample': 0.8087407548138583
        }
        xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_jobs=-1, **xgb_params)
        xgb_pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', xgb_model)])
        xgb_ttr = TransformedTargetRegressor(regressor=xgb_pipe, func=np.log1p, inverse_func=np.expm1)
        print(f"Best params: {xgb_params}")
        print("Running 3-fold cross-validation...")
        neg_mse = cross_val_score(xgb_ttr, X_train, y, scoring='neg_mean_squared_error', cv=kf, n_jobs=-1)
        xgb_rmse_mean = float(np.round(np.sqrt(-neg_mse).mean(), 4))
        print(f"  CV RMSE mean: {xgb_rmse_mean}")
        
        xgb_ttr.fit(X_train, y)
        preds_xgb = xgb_ttr.predict(X_test)
        preds_xgb = np.clip(preds_xgb, 0, None)
        sub_xgb = test_df[['Item_Identifier', 'Outlet_Identifier']].copy()
        sub_xgb['Item_Outlet_Sales'] = preds_xgb
        sub_xgb.to_csv('submission_xgb_tuned.csv', index=False)
        print(f"  Saved submission_xgb_tuned.csv")
        
        xgb_path = 'model_xgb_tuned.joblib'
        joblib.dump(xgb_ttr, xgb_path)
        results['xgb_cv_rmse'] = xgb_rmse_mean
        results['xgb_best_params'] = xgb_params
        results['saved_models']['xgb'] = os.path.exists(xgb_path)
    except Exception as e:
        print(f"  XGBoost failed: {e}")
        results['saved_models']['xgb'] = False
    
    # ==================== Summary ====================
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for fn in ['submission_rf_final.csv', 'submission_lgb_tuned.csv', 'submission_xgb_tuned.csv']:
        exists = os.path.exists(fn)
        results[fn] = exists
        print(f"  {fn}: {'✓ saved' if exists else '✗ missing'}")
    
    # Write results summary
    summary_path = 'results_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results summary: {summary_path} ✓")
    
    print("\n" + "="*70)
    print("Pipeline complete!")
    print("="*70)


if __name__ == '__main__':
    main()
