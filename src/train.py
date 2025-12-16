import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import pickle
import os

def train_model():
    print("Loading processed data from CSV...")
    train = pd.read_csv('data/processed_train.csv')
    
    features = [f for f in train.columns if f not in ['id', 'isDefault']]
    target = 'isDefault'
    
    print(f"Training with {len(features)} features.")
    
    folds = 5
    kf = KFold(n_splits=folds, shuffle=True, random_state=2023)
    
    oof_preds = np.zeros(train.shape[0])
    models = []
    
    for n_fold, (train_idx, valid_idx) in enumerate(kf.split(train[features], train[target])):
        print(f"Fold {n_fold + 1}/{folds}")
        train_x, train_y = train[features].iloc[train_idx], train[target].iloc[train_idx]
        valid_x, valid_y = train[features].iloc[valid_idx], train[target].iloc[valid_idx]
        
        clf = lgb.LGBMClassifier(
            n_estimators=3400,
            learning_rate=0.02,
            num_leaves=55,
            colsample_bytree=0.81,
            subsample=0.81,
            bagging_freq=1,
            max_depth=7,
            reg_alpha=0.3,
            reg_lambda=0.3,
            min_split_gain=0.015,
            min_child_samples=38,
            random_state=2023,
            n_jobs=-1,
            metric='auc',
            verbose=-1
        )
        
        clf.fit(
            train_x, train_y, 
            eval_set=[(valid_x, valid_y)], 
            eval_metric='auc',
            callbacks=[lgb.early_stopping(stopping_rounds=100), lgb.log_evaluation(100)]
        )
        
        oof_preds[valid_idx] = clf.predict_proba(valid_x)[:, 1]
        models.append(clf)
        
        fold_auc = roc_auc_score(valid_y, oof_preds[valid_idx])
        print(f"Fold {n_fold + 1} AUC: {fold_auc}")
        
    full_auc = roc_auc_score(train[target], oof_preds)
    print(f"Full AUC: {full_auc}")
    
    print("Saving models...")
    with open('data/lgb_models.pkl', 'wb') as f:
        pickle.dump(models, f)
        
    print("Training complete.")

if __name__ == "__main__":
    train_model()
