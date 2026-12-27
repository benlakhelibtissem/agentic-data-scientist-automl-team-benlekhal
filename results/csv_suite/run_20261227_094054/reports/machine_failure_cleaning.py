# Clean the DataFrame in place or reassign it
# Target: failure
# Do not impute, keep column names, no file access

# Drop rows where the target 'failure' is missing
df = df.dropna(subset=['failure'])

# Ensure 'failure' column has consistent values (e.g., 'yes'/'no')
# Convert to string and strip whitespace
df['failure'] = df['failure'].astype(str).str.strip()

# Optionally, normalize case if needed (e.g., 'Yes' -> 'yes')
df['failure'] = df['failure'].str.lower()

# Drop rows where 'failure' is not in expected values
df = df[df['failure'].isin(['yes', 'no'])]

# Reset index if needed
df = df.reset_index(drop=True)
