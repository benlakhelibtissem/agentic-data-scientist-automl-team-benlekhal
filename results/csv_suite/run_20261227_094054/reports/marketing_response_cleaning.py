# Clean the 'responded' column: convert to boolean
df['responded'] = df['responded'].str.strip().str.lower().map({'yes': True, 'no': False})
