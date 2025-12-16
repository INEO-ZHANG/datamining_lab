"""
Strict OOF stacking for LGB, XGB, CatBoost.
- Trains 5-fold models for each base learner.
- Builds OOF predictions for train, averaged predictions for test.
- Trains regularized LogisticRegression meta-model on standardized meta-features.
- Saves submissions and artifacts under data/.
"""
import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

SEED = 2023
NFOLDS = 5


def load_data():
    train = pd.read_csv('data/processed_train.csv')
    test = pd.read_csv('data/processed_test.csv')
    features = [c for c in train.columns if c not in ['id', 'isDefault']]
    return train, test, features


def train_lgb(X, y, X_test):
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.02,
        'num_leaves': 55,
        'max_depth': 7,
        'colsample_bytree': 0.81,
        'subsample': 0.81,
        'bagging_freq': 1,
        'min_child_samples': 38,
        'min_split_gain': 0.015,
        'reg_alpha': 0.3,
        'reg_lambda': 0.3,
        'n_estimators': 3400,
        'random_state': SEED,
        'verbose': -1,
        'n_jobs': -1,
    }
    skf = StratifiedKFold(n_splits=NFOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    models = []
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric='auc')
        oof[va] = model.predict_proba(X_va)[:, 1]
        test_pred += model.predict_proba(X_test)[:, 1] / NFOLDS
        models.append(model)
        print(f"LGB fold {fold} AUC: {roc_auc_score(y_va, oof[va]):.6f}")
    oof_auc = roc_auc_score(y, oof)
    print(f"LGB OOF AUC: {oof_auc:.6f}")
    return oof, test_pred, models


def train_xgb(X, y, X_test):
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'learning_rate': 0.02,
        'max_depth': 6,
        'subsample': 0.85,
        'colsample_bytree': 0.85,
        'min_child_weight': 1.5,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'n_estimators': 3200,
        'random_state': SEED,
        'n_jobs': -1,
        'tree_method': 'hist',
    }
    skf = StratifiedKFold(n_splits=NFOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    models = []
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        model = xgb.XGBClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        oof[va] = model.predict_proba(X_va)[:, 1]
        test_pred += model.predict_proba(X_test)[:, 1] / NFOLDS
        models.append(model)
        print(f"XGB fold {fold} AUC: {roc_auc_score(y_va, oof[va]):.6f}")
    oof_auc = roc_auc_score(y, oof)
    print(f"XGB OOF AUC: {oof_auc:.6f}")
    return oof, test_pred, models


def train_cat(X, y, X_test):
    params = {
        'iterations': 3200,
        'learning_rate': 0.03,
        'depth': 7,
        'l2_leaf_reg': 4,
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'random_seed': SEED,
        'verbose': 0,
        'early_stopping_rounds': 100,
        'task_type': 'CPU',
        'thread_count': -1,
        'allow_writing_files': False,
    }
    skf = StratifiedKFold(n_splits=NFOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    models = []
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr], X.iloc[va]
        y_tr, y_va = y.iloc[tr], y.iloc[va]
        model = CatBoostClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
        oof[va] = model.predict_proba(X_va)[:, 1]
        test_pred += model.predict_proba(X_test)[:, 1] / NFOLDS
        models.append(model)
        print(f"CAT fold {fold} AUC: {roc_auc_score(y_va, oof[va]):.6f}")
    oof_auc = roc_auc_score(y, oof)
    print(f"CAT OOF AUC: {oof_auc:.6f}")
    return oof, test_pred, models


def main():
    train, test, features = load_data()
    X_train = train[features]
    y_train = train['isDefault']
    X_test = test[features]

    # Base models OOF
    print('Training LGB with strict OOF...')
    lgb_oof, lgb_test, lgb_models = train_lgb(X_train, y_train, X_test)

    print('\nTraining XGB with strict OOF...')
    xgb_oof, xgb_test, xgb_models = train_xgb(X_train, y_train, X_test)

    print('\nTraining CAT with strict OOF...')
    cat_oof, cat_test, cat_models = train_cat(X_train, y_train, X_test)

    # Meta features
    train_meta = pd.DataFrame({
        'lgb_pred': lgb_oof,
        'xgb_pred': xgb_oof,
        'cat_pred': cat_oof,
    })
    test_meta = pd.DataFrame({
        'lgb_pred': lgb_test,
        'xgb_pred': xgb_test,
        'cat_pred': cat_test,
    })

    # Standardize
    scaler = StandardScaler()
    meta_X = scaler.fit_transform(train_meta.values)
    meta_test = scaler.transform(test_meta.values)

    # Meta model
    meta_clf = LogisticRegression(max_iter=2000, C=0.2)
    skf = StratifiedKFold(n_splits=NFOLDS, shuffle=True, random_state=SEED)
    cv_scores = []
    for tr, va in skf.split(meta_X, y_train):
        meta_clf.fit(meta_X[tr], y_train.iloc[tr])
        preds = meta_clf.predict_proba(meta_X[va])[:, 1]
        cv_scores.append(roc_auc_score(y_train.iloc[va], preds))
    print(f"Meta 5-fold AUC: {np.mean(cv_scores):.6f}")

    meta_clf.fit(meta_X, y_train)
    final_preds = meta_clf.predict_proba(meta_test)[:, 1]

    # Save submissions
    sub = pd.DataFrame({'id': test['id'].astype(int), 'isDefault': final_preds})
    sub_path = 'data/submission_stack_oof.csv'
    sub.to_csv(sub_path, index=False)
    print(f"Saved stacked submission to {sub_path}")

    # Save artifacts
    with open('data/meta_model_oof.pkl', 'wb') as f:
        pickle.dump(meta_clf, f)
    with open('data/scaler_oof.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('data/lgb_models_oof.pkl', 'wb') as f:
        pickle.dump(lgb_models, f)
    with open('data/xgb_models_oof.pkl', 'wb') as f:
        pickle.dump(xgb_models, f)
    with open('data/cat_models_oof.pkl', 'wb') as f:
        pickle.dump(cat_models, f)

    # Also save OOF arrays for inspection
    np.save('data/oof_lgb.npy', lgb_oof)
    np.save('data/oof_xgb.npy', xgb_oof)
    np.save('data/oof_cat.npy', cat_oof)

if __name__ == '__main__':
    main()
