# Clean the DataFrame in place or reassign it
# Keep column names, do not impute, no file access
# Target: default

# Drop rows where the target column 'default' is missing
df = df.dropna(subset=['default'])

# Ensure the target column has valid values
# Convert to string and strip whitespace
df['default'] = df['default'].astype(str).str.strip()

# Keep only rows where 'default' is either 'yes' or 'no'
df = df[df['default'].isin(['yes', 'no'])]

# Reset index for cleanliness
df = df.reset_index(drop=True)
