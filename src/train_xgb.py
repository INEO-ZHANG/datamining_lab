import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import pickle
import os

def train_model():
    print("Loading processed data from CSV (XGB)...")
    train = pd.read_csv('data/processed_train.csv')

    features = [f for f in train.columns if f not in ['id', 'isDefault']]
    target = 'isDefault'

    print(f"Training XGBoost with {len(features)} features.")

    folds = 5
    kf = KFold(n_splits=folds, shuffle=True, random_state=2023)

    oof_preds = np.zeros(train.shape[0])
    models = []

    params = {
        'learning_rate': 0.02,
        'n_estimators': 3200,
        'max_depth': 6,
        'subsample': 0.85,
        'colsample_bytree': 0.85,
        'min_child_weight': 1.5,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'n_jobs': -1,
        'random_state': 2023,
    }

    for n_fold, (train_idx, valid_idx) in enumerate(kf.split(train[features], train[target])):
        print(f"XGB Fold {n_fold + 1}/{folds}")
        train_x, train_y = train[features].iloc[train_idx], train[target].iloc[train_idx]
        valid_x, valid_y = train[features].iloc[valid_idx], train[target].iloc[valid_idx]

        clf = xgb.XGBClassifier(**params)
        clf.fit(
            train_x, train_y,
            eval_set=[(valid_x, valid_y)],
            verbose=100
        )

        oof_preds[valid_idx] = clf.predict_proba(valid_x)[:, 1]
        models.append(clf)

        fold_auc = roc_auc_score(valid_y, oof_preds[valid_idx])
        print(f"XGB Fold {n_fold + 1} AUC: {fold_auc}")

    full_auc = roc_auc_score(train[target], oof_preds)
    print(f"XGB Full AUC: {full_auc}")

    print("Saving XGB models...")
    with open('data/xgb_models.pkl', 'wb') as f:
        pickle.dump(models, f)

    print("XGB training complete.")

if __name__ == "__main__":
    train_model()
