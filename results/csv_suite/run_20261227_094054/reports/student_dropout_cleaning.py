import pandas as pd

# Clean the DataFrame in place or reassign it
# Keep column names, do not impute, no file access
# Target: dropout

# Drop rows where the target variable 'dropout' is missing
df = df.dropna(subset=['dropout'])

# Ensure the target column is properly formatted
# Convert 'dropout' to a binary indicator (1 for 'yes', 0 for 'no')
df['dropout'] = df['dropout'].map({'yes': 1, 'no': 0})

# Drop rows where the target is still NaN (in case of unexpected values)
df = df.dropna(subset=['dropout'])

# Reset index for cleanliness
df = df.reset_index(drop=True)
