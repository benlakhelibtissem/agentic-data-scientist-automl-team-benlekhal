import pandas as pd
import numpy as np

# Clean the DataFrame in place or reassign it
# Target: is_fraud

# 1. Convert 'is_fraud' from object to boolean/int
df['is_fraud'] = df['is_fraud'].map({'yes': 1, 'no': 0})

# 2. Handle other categorical columns that might need cleaning
# Convert 'foreign_country' and 'new_device' to boolean/int for consistency
df['foreign_country'] = df['foreign_country'].map({'yes': 1, 'no': 0})
df['new_device'] = df['new_device'].map({'yes': 1, 'no': 0})

# 3. Handle missing values - do not impute, but ensure proper dtypes
# For numeric columns, keep NaN as is (no imputation)
# For object columns, we could drop rows with NaN or leave as is

# 4. Ensure proper dtypes
# hour_of_day should be integer if it represents hours
df['hour_of_day'] = df['hour_of_day'].astype('Int64')

# account_age_months could be kept as float or converted to Int64
df['account_age_months'] = df['account_age_months'].astype('Int64')

# 5. Drop rows with missing values in critical columns if needed
# Since we're not imputing, we might want to drop rows with NaN in target
df = df.dropna(subset=['is_fraud'])

# 6. Reset index for cleanliness
df = df.reset_index(drop=True)
