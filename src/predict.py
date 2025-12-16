import pandas as pd
import numpy as np
import pickle


def predict():
    print("Loading processed test data from CSV...")
    test = pd.read_csv('data/processed_test.csv')

    features = [f for f in test.columns if f not in ['id', 'isDefault']]

    print(f"Predicting with {len(features)} features.")

    print("Loading models...")
    with open('data/xgb_models.pkl', 'rb') as f:
        models = pickle.load(f)

    final_preds = np.zeros(test.shape[0])
    for i, model in enumerate(models):
        print(f"Predicting with LGB model {i+1}/{len(models)}...")
        final_preds += model.predict_proba(test[features])[:, 1] / len(models)


    print("Generating submission file...")
    submission = pd.DataFrame()
    submission['id'] = test['id'].astype(int)
    submission['isDefault'] = final_preds

    submission.to_csv('data/submission.csv', index=False)
    print("Submission file saved as data/submission.csv")
    print(submission.head())


if __name__ == "__main__":
    predict()
