import pandas as pd

train = pd.read_csv('data/processed_train.csv')
print('Processed train shape:', train.shape)
print('Feature count:', len(train.columns) - 2)

print('\nNew features added:')
new_features = ['income_is_zero', 'employmentLength_missing', 'revolUtil_missing', 'n_missing_count']
for f in new_features:
    if f in train.columns:
        print(f'  ✓ {f}: {train[f].sum()} non-zero values')
    else:
        print(f'  ✗ {f}: NOT FOUND')

print('\nMissing values after processing:', train.isnull().sum().sum())
print('\nSample of processed data:')
print(train.head())
