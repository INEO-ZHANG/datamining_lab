import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
import os
import warnings

warnings.filterwarnings('ignore')

# PCA retention settings
# Set N_PCA_VARIANCE=None to skip PCA for n-series
N_PCA_VARIANCE = None
FIN_PCA_VARIANCE = 0.98

def employmentLength_to_int(s):
    if pd.isnull(s):
        return np.nan
    s = str(s)
    if '<' in s:
        return 0
    elif '+' in s:
        return 10
    else:
        return int(s.split()[0])

def preprocess():
    print("Loading data...")
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/testA.csv')
    
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    
    # Combine for consistent encoding/processing
    train['is_train'] = 1
    test['is_train'] = 0
    test['isDefault'] = np.nan
    
    data = pd.concat([train, test], ignore_index=True)
    
    print("Processing employmentLength...")
    data['employmentLength'] = data['employmentLength'].apply(employmentLength_to_int)
    
    print("Processing dates...")
    # issueDate
    data['issueDate'] = pd.to_datetime(data['issueDate'])
    data['issueDate_year'] = data['issueDate'].dt.year
    data['issueDate_month'] = data['issueDate'].dt.month
    data['issueDate_quarter'] = data['issueDate'].dt.quarter
    
    # Cyclical encoding for month (seasonal patterns)
    data['issue_month_sin'] = np.sin(2 * np.pi * data['issueDate_month'] / 12)
    data['issue_month_cos'] = np.cos(2 * np.pi * data['issueDate_month'] / 12)
    
    # earliesCreditLine
    # Format seems to be Mon-Year, e.g., Aug-2001
    data['earliesCreditLine'] = pd.to_datetime(data['earliesCreditLine'], format='%b-%Y')
    data['earliesCreditLine_year'] = data['earliesCreditLine'].dt.year
    
    # Feature Engineering based on domain knowledge
    print("Constructing new features...")
    # Credit History Length (Time from earliest credit line to loan issue)
    data['credit_history_years'] = (data['issueDate'] - data['earliesCreditLine']).dt.days / 365.25
    
    # Credit history age groups (capture non-linear relationship)
    data['credit_age_group'] = pd.cut(data['credit_history_years'], 
                                       bins=[0, 5, 10, 15, 20, 100], 
                                       labels=[0, 1, 2, 3, 4]).astype(float)
    
    # FICO Average
    data['fico_average'] = (data['ficoRangeLow'] + data['ficoRangeHigh']) / 2

    # Handle data quality issues
    print("Handling data quality issues...")
    # 1. annualIncome: flag zeros and fill with median
    data['income_is_zero'] = (data['annualIncome'] == 0).astype(int)
    income_median = data.loc[data['annualIncome'] > 0, 'annualIncome'].median()
    data.loc[data['annualIncome'] == 0, 'annualIncome'] = income_median
    
    # 2. dti: fix negative values and clip extremes
    data.loc[data['dti'] < 0, 'dti'] = 0
    data['dti'] = data['dti'].clip(upper=100)  # DTI shouldn't exceed 100%
    
    # 3. revolUtil: clip to reasonable range (0-100%)
    data['revolUtil'] = data['revolUtil'].clip(lower=0, upper=100)

    # Feature Engineering: n0-n14 aggregations
    print("Creating n-series aggregate features...")
    n_cols = [f'n{i}' for i in range(15)]
    existing_n_cols = [c for c in n_cols if c in data.columns]
    if existing_n_cols:
        data['n_sum'] = data[existing_n_cols].sum(axis=1)
        data['n_mean'] = data[existing_n_cols].mean(axis=1)
        data['n_std'] = data[existing_n_cols].std(axis=1)
        data['n_max'] = data[existing_n_cols].max(axis=1)
        data['n_min'] = data[existing_n_cols].min(axis=1)
        data['n_median'] = data[existing_n_cols].median(axis=1)
        data['n_nonzero_count'] = (data[existing_n_cols] != 0).sum(axis=1)
        
        # Replace NaN std (when all values are same) with 0
        data['n_std'] = data['n_std'].fillna(0)
        
        # Coefficient of variation (CV = std/mean)
        data['n_cv'] = data['n_std'] / (data['n_mean'] + 1e-5)

    # Risk-based ratios to capture affordability
    income_safe = data['annualIncome'].replace(0, 1)  # Already handled zeros above
    data['installment_income_ratio'] = data['installment'] / income_safe
    data['loan_income_ratio'] = data['loanAmnt'] / income_safe
    data['revol_income_ratio'] = data['revolBal'] / income_safe
    
    # Clip ratio extremes at 0.5th/99.5th percentiles to reduce outlier noise (softer)
    ratio_cols = ['installment_income_ratio', 'loan_income_ratio', 'revol_income_ratio']
    for col in ratio_cols:
        if col in data.columns:
            lo, hi = data[col].quantile([0.005, 0.995])
            data[col] = data[col].clip(lower=lo, upper=hi)

    # Log transforms for long-tailed monetary features (add 1 for stability)
    money_cols = ['loanAmnt', 'installment', 'annualIncome', 'revolBal']
    for col in money_cols:
        if col in data.columns:
            data[f'log_{col}'] = np.log1p(data[col])

    # Basic financial ratios (before encoding)
    monthly_income = data['annualIncome'] / 12 + 1  # +1 to avoid division by zero
    data['monthly_debt_burden'] = data['installment'] / monthly_income
    data['total_debt_income'] = (data['revolBal'] + data['loanAmnt']) / (data['annualIncome'] + 1)
    data['account_diversity'] = data['openAcc'] / (data['totalAcc'] + 1)
    data['recent_account_ratio'] = data['openAcc'] / (data['credit_history_years'] + 1)
    data['credit_line_utilization'] = data['revolBal'] / (data['revolBal'] / (data['revolUtil'] + 0.01) + 1)

    # Risk identification flags (before encoding)
    print("Creating risk flags...")
    data['high_dti_flag'] = (data['dti'] > 40).astype(int)
    data['low_fico_flag'] = (data['fico_average'] < 650).astype(int)
    data['high_util_flag'] = (data['revolUtil'] > 80).astype(int)
    data['recent_delinquency'] = (data['delinquency_2years'] > 0).astype(int)
    data['has_public_record'] = (data['pubRec'] > 0).astype(int)
    data['has_bankruptcy'] = (data['pubRecBankruptcies'] > 0).astype(int)
    
    # Composite risk score
    data['risk_score'] = (
        data['high_dti_flag'] + 
        data['low_fico_flag'] + 
        data['high_util_flag'] + 
        data['recent_delinquency'] + 
        data['has_public_record'] + 
        data['has_bankruptcy']
    )
    
    # Account health score (0-1 scale)
    data['account_health_score'] = (
        (data['fico_average'] / 850) * 0.4 +
        np.maximum(0, 1 - data['dti'] / 100) * 0.3 +
        np.maximum(0, 1 - data['revolUtil'] / 100) * 0.3
    )

    # PCA dimensionality reduction for correlated features
    print("Applying PCA to reduce dimensionality...")
    
    # 1. PCA for n0-n14 series (15 features -> 8-10 components at 95% variance)
    n_cols = [f'n{i}' for i in range(15)]
    existing_n_cols = [c for c in n_cols if c in data.columns]
    if existing_n_cols:
        # Remove redundant aggregated features before PCA
        agg_cols_to_drop = ['n_sum', 'n_mean', 'n_std', 'n_max', 'n_min', 'n_median', 'n_nonzero_count', 'n_cv', 'n_missing_count']
        agg_cols_to_drop = [c for c in agg_cols_to_drop if c in data.columns]
        if agg_cols_to_drop:
            print(f"Dropping redundant n-aggregates: {agg_cols_to_drop}")
            data.drop(columns=agg_cols_to_drop, inplace=True)
        
        # Apply PCA to n-series if configured; else keep originals
        if N_PCA_VARIANCE is not None and N_PCA_VARIANCE < 1.0:
            print(f"Applying PCA to {len(existing_n_cols)} n-series features...")
            pca_n = PCA(n_components=N_PCA_VARIANCE, random_state=2023)
            n_data = data[existing_n_cols].fillna(0)
            n_pca_transformed = pca_n.fit_transform(n_data)
            print(f"n-series: {len(existing_n_cols)} -> {n_pca_transformed.shape[1]} components ({int(N_PCA_VARIANCE*100)}% variance)")
            data.drop(columns=existing_n_cols, inplace=True)
            for i in range(n_pca_transformed.shape[1]):
                data[f'n_pca_{i}'] = n_pca_transformed[:, i]
        else:
            print("Skipping PCA for n-series (keeping original n0-n14 features)")
    
    # 2. PCA for financial ratio features (8 features -> 4-5 components at 90% variance)
    financial_ratio_cols = [
        'installment_income_ratio', 'loan_income_ratio', 'revol_income_ratio',
        'monthly_debt_burden', 'total_debt_income', 'credit_line_utilization',
        'account_diversity', 'recent_account_ratio'
    ]
    financial_ratio_cols = [c for c in financial_ratio_cols if c in data.columns]
    if len(financial_ratio_cols) > 0:
        print(f"Applying PCA to {len(financial_ratio_cols)} financial ratio features...")
        pca_fin = PCA(n_components=FIN_PCA_VARIANCE, random_state=2023)
        fin_data = data[financial_ratio_cols].fillna(0)  # Fill any NaN with 0
        fin_pca_transformed = pca_fin.fit_transform(fin_data)
        
        print(f"Financial ratios: {len(financial_ratio_cols)} -> {fin_pca_transformed.shape[1]} components ({int(FIN_PCA_VARIANCE*100)}% variance)")
        
        # Replace original financial ratio features with PCA components
        data.drop(columns=financial_ratio_cols, inplace=True)
        for i in range(fin_pca_transformed.shape[1]):
            data[f'fin_pca_{i}'] = fin_pca_transformed[:, i]

    # Outlier removal on train only (IQR rule, 5.0x) - relaxed threshold to retain more data
    outlier_cols = [
        'installment_income_ratio', 'loan_income_ratio', 'revol_income_ratio', 'dti'
    ]
    train_mask = data['is_train'] == 1
    for col in outlier_cols:
        if col in data.columns:
            col_train = data.loc[train_mask, col]
            q1, q3 = col_train.quantile([0.25, 0.75])
            iqr = q3 - q1
            if pd.isna(iqr) or iqr == 0:
                continue
            lower = q1 - 5.0 * iqr
            upper = q3 + 5.0 * iqr
            keep_mask = (~train_mask) | (data[col].between(lower, upper))
            data = data[keep_mask]
            train_mask = data['is_train'] == 1

    # Frequency encoding for high-cardinality categoricals to reduce noise/overfitting
    high_card_cols = ['employmentTitle', 'postCode', 'title']
    for col in high_card_cols:
        if col in data.columns:
            vc = data[col].value_counts(dropna=False)
            data[f"{col}_freq"] = data[col].map(vc) / len(data)
            data.drop(columns=[col], inplace=True)
    
    # Drop policyCode (all values are the same, no predictive power)
    if 'policyCode' in data.columns:
        if data['policyCode'].nunique() <= 1:
            print("Dropping policyCode (no variance)...")
            data.drop(columns=['policyCode'], inplace=True)
    
    # Drop original date columns
    data.drop(['issueDate', 'earliesCreditLine'], axis=1, inplace=True)
    
    print("Encoding categorical variables...")
    # Ordinal encoding for grade and subGrade to preserve order
    if 'grade' in data.columns:
        print("Encoding grade with ordinal mapping...")
        grade_order = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
        data['grade'] = data['grade'].map(grade_order)
        # Fill any unmapped values with median
        data['grade'] = data['grade'].fillna(data['grade'].median())
    
    if 'subGrade' in data.columns:
        print("Encoding subGrade with ordinal mapping...")
        # Create mapping: A1=1, A2=2, ..., G5=35
        subgrade_map = {}
        idx = 1
        for grade in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
            for num in range(1, 6):
                subgrade_map[f'{grade}{num}'] = idx
                idx += 1
        data['subGrade'] = data['subGrade'].map(subgrade_map)
        # Fill any unmapped values with median
        data['subGrade'] = data['subGrade'].fillna(data['subGrade'].median())
    
    cat_cols = ['grade', 'subGrade', 'employmentTitle', 'homeOwnership', 'verificationStatus', 'purpose', 'postCode', 'regionCode', 'initialListStatus', 'applicationType', 'title', 'policyCode']
    
    # Interaction features removed to reduce noise
    
    # For high cardinality or numeric-like categoricals, we might just fill NA and keep as is or LabelEncode
    # Here we use LabelEncoder for object types and simple fill for others
    
    object_cols = data.select_dtypes(include=['object']).columns.tolist()
    # Remove grade and subGrade from object_cols as they are already encoded
    object_cols = [c for c in object_cols if c not in ['grade', 'subGrade']]
    
    for col in object_cols:
        if col in data.columns:
            print(f"Encoding {col}...")
            le = LabelEncoder()
            data[col] = data[col].astype(str)
            data[col] = le.fit_transform(data[col])
            
    print("Handling missing values...")
    # Strategy: median for most numerical features, special handling for certain features
    numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    numerical_cols = [c for c in numerical_cols if c not in ['isDefault', 'is_train', 'id']]
    
    # Special handling for specific features
    if 'employmentLength' in data.columns and data['employmentLength'].isnull().sum() > 0:
        # Missing employmentLength might indicate no employment history, fill with -1
        data['employmentLength_missing'] = data['employmentLength'].isnull().astype(int)
        data['employmentLength'] = data['employmentLength'].fillna(-1)
    
    if 'revolUtil' in data.columns and data['revolUtil'].isnull().sum() > 0:
        # Missing revolUtil might indicate no revolving credit, fill with 0
        data['revolUtil_missing'] = data['revolUtil'].isnull().astype(int)
        data['revolUtil'] = data['revolUtil'].fillna(0)
    
    # For n0-n14 series, create missing count indicator
    n_cols = [f'n{i}' for i in range(15)]
    existing_n_cols = [c for c in n_cols if c in data.columns]
    if existing_n_cols:
        data['n_missing_count'] = data[existing_n_cols].isnull().sum(axis=1)
    
    # Fill remaining numerical features with median
    for col in numerical_cols:
        if data[col].isnull().sum() > 0:
            median_val = data[col].median()
            data[col] = data[col].fillna(median_val)
            
    print("Splitting back to train and test...")
    train_processed = data[data['is_train'] == 1].drop(['is_train'], axis=1)
    test_processed = data[data['is_train'] == 0].drop(['is_train', 'isDefault'], axis=1)
    
    print("Saving processed data...")
    train_processed.to_csv('data/processed_train.csv', index=False)
    test_processed.to_csv('data/processed_test.csv', index=False)
    
    print("Preprocessing complete.")

if __name__ == "__main__":
    preprocess()
