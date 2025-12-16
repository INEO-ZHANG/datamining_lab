import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
import pickle
import os

def train_model():
    print("Loading processed data from CSV (CatBoost)...")
    train = pd.read_csv('data/processed_train.csv')

    features = [f for f in train.columns if f not in ['id', 'isDefault']]
    target = 'isDefault'

    print(f"Training CatBoost with {len(features)} features.")

    folds = 5
    kf = KFold(n_splits=folds, shuffle=True, random_state=2023)

    oof_preds = np.zeros(train.shape[0])
    models = []

    params = {
        'iterations': 3200,
        'learning_rate': 0.03,
        'depth': 7,
        'l2_leaf_reg': 4,
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'random_seed': 2023,
        'verbose': 100,
        'early_stopping_rounds': 100,
        'task_type': 'CPU', # Use GPU if available, but CPU is safer for compatibility
        'thread_count': -1,
        'allow_writing_files': False,  # 禁止写入文件
    }

    for n_fold, (train_idx, valid_idx) in enumerate(kf.split(train[features], train[target])):
        print(f"CatBoost Fold {n_fold + 1}/{folds}")
        train_x, train_y = train[features].iloc[train_idx], train[target].iloc[train_idx]
        valid_x, valid_y = train[features].iloc[valid_idx], train[target].iloc[valid_idx]

        train_pool = Pool(train_x, train_y)
        valid_pool = Pool(valid_x, valid_y)

        clf = CatBoostClassifier(**params)
        clf.fit(
            train_pool,
            eval_set=valid_pool,
            use_best_model=True
        )

        oof_preds[valid_idx] = clf.predict_proba(valid_x)[:, 1]
        models.append(clf)

        fold_auc = roc_auc_score(valid_y, oof_preds[valid_idx])
        print(f"CatBoost Fold {n_fold + 1} AUC: {fold_auc}")

    full_auc = roc_auc_score(train[target], oof_preds)
    print(f"CatBoost Full AUC: {full_auc}")

    print("Saving CatBoost models...")
    with open('data/cat_models.pkl', 'wb') as f:
        pickle.dump(models, f)

    print("CatBoost training complete.")

if __name__ == "__main__":
    train_model()
