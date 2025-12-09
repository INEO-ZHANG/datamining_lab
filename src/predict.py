import pandas as pd
import numpy as np
import pickle
import os
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier



def predict(weight_lgb=0.34, weight_xgb=0.33, weight_cat=0.33):
    print("Loading processed test data from CSV...")
    test = pd.read_csv('data/processed_test.csv')

    features = [f for f in test.columns if f not in ['id', 'isDefault']]

    print(f"Predicting with {len(features)} features.")

    # LightGBM
    print("Loading LGB models...")
    with open('data/lgb_models.pkl', 'rb') as f:
        lgb_models = pickle.load(f)

    lgb_preds = np.zeros(test.shape[0])
    for i, model in enumerate(lgb_models):
        print(f"Predicting with LGB model {i+1}/{len(lgb_models)}...")
        lgb_preds += model.predict_proba(test[features])[:, 1] / len(lgb_models)

    # XGBoost
    xgb_preds = None
    if os.path.exists('data/xgb_models.pkl'):
        print("Loading XGB models...")
        with open('data/xgb_models.pkl', 'rb') as f:
            xgb_models = pickle.load(f)
        xgb_preds = np.zeros(test.shape[0])
        for i, model in enumerate(xgb_models):
            print(f"Predicting with XGB model {i+1}/{len(xgb_models)}...")
            xgb_preds += model.predict_proba(test[features])[:, 1] / len(xgb_models)

    # CatBoost
    cat_preds = None
    if os.path.exists('data/cat_models.pkl'):
        print("Loading CatBoost models...")
        with open('data/cat_models.pkl', 'rb') as f:
            cat_models = pickle.load(f)
        cat_preds = np.zeros(test.shape[0])
        for i, model in enumerate(cat_models):
            print(f"Predicting with CatBoost model {i+1}/{len(cat_models)}...")
            cat_preds += model.predict_proba(test[features])[:, 1] / len(cat_models)

    # Fuse
    print(f"Fusing predictions...")
    final_preds = np.zeros(test.shape[0])
    total_weight = 0

    # Add LGB
    final_preds += lgb_preds * weight_lgb
    total_weight += weight_lgb

    # Add XGB
    if xgb_preds is not None:
        final_preds += xgb_preds * weight_xgb
        total_weight += weight_xgb
    
    # Add CatBoost
    if cat_preds is not None:
        final_preds += cat_preds * weight_cat
        total_weight += weight_cat
    
    final_preds /= total_weight


    print("Generating submission file...")
    submission = pd.DataFrame()
    submission['id'] = test['id'].astype(int)
    submission['isDefault'] = final_preds

    submission.to_csv('data/submission.csv', index=False)
    print("Submission file saved as data/submission.csv")
    print(submission.head())


if __name__ == "__main__":
    predict()
