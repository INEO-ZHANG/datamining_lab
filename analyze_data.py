import pandas as pd
import numpy as np

train = pd.read_csv('data/train.csv')

print('=== Numerical Features Stats ===')
num_cols = train.select_dtypes(include=[np.number]).columns
print(train[num_cols].describe())

print('\n=== Categorical Features ===')
cat_cols = ['grade', 'subGrade', 'employmentLength', 'issueDate', 'earliesCreditLine']
for col in cat_cols:
    print(f'\n{col} unique values: {train[col].nunique()}')
    print(train[col].value_counts().head(10))

print('\n=== Correlation with Target (Top 20) ===')
num_only = train.select_dtypes(include=[np.number])
corr = num_only.corr()['isDefault'].abs().sort_values(ascending=False)
print(corr.head(20))

print('\n=== Feature Value Ranges ===')
print('loanAmnt range:', train['loanAmnt'].min(), '-', train['loanAmnt'].max())
print('interestRate range:', train['interestRate'].min(), '-', train['interestRate'].max())
print('annualIncome range:', train['annualIncome'].min(), '-', train['annualIncome'].max())
print('dti range:', train['dti'].min(), '-', train['dti'].max())
print('revolUtil range:', train['revolUtil'].min(), '-', train['revolUtil'].max())

print('\n=== Check for Zero/Negative Values ===')
print('annualIncome zeros:', (train['annualIncome'] == 0).sum())
print('annualIncome negatives:', (train['annualIncome'] < 0).sum())
print('dti negatives:', (train['dti'] < 0).sum())
print('revolBal negatives:', (train['revolBal'] < 0).sum())
