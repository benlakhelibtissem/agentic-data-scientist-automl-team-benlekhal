import pandas as pd
import numpy as np

# Clean the DataFrame in place or reassign it
# Target: canceled column
# Keep column names, do not impute, no file access

# Convert 'canceled' column from object to boolean
df['canceled'] = df['canceled'].str.strip().str.lower().map({'yes': True, 'no': False})

# Drop rows where the target column is NaN (if any)
df = df.dropna(subset=['canceled'])

# Ensure the target column is boolean
df['canceled'] = df['canceled'].astype(bool)
