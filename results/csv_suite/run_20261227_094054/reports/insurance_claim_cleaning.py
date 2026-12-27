# Clean the 'claim_filed' column: convert to boolean (True for 'yes', False for 'no')
# Handle potential case variations and strip whitespace
df['claim_filed'] = df['claim_filed'].str.strip().str.lower().map({'yes': True, 'no': False})
