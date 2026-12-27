# Clean the 'left_company' column in place
# Convert to string, strip whitespace, and convert to lowercase for consistency
df['left_company'] = df['left_company'].astype(str).str.strip().str.lower()

# Map 'yes' to 1 and 'no' to 0, keeping other values as NaN (no imputation)
df['left_company'] = df['left_company'].map({'yes': 1, 'no': 0})
