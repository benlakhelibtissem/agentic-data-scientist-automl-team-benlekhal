import pandas as pd
import numpy as np

# Clean the DataFrame in place
# 1. Drop rows where the target 'diabetes' is missing
df = df.dropna(subset=['diabetes'])

# 2. Ensure 'diabetes' column has consistent values (strip whitespace, lowercase)
df['diabetes'] = df['diabetes'].astype(str).str.strip().str.lower()

# 3. Drop rows where 'diabetes' is not 'yes' or 'no'
df = df[df['diabetes'].isin(['yes', 'no'])]

# 4. Drop duplicate rows based on patient_id (keep first occurrence)
df = df.drop_duplicates(subset=['patient_id'], keep='first')

# 5. Reset index
df = df.reset_index(drop=True)
