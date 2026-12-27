
df = df.drop_duplicates()
for c in df.columns:
    if pd.api.types.is_numeric_dtype(df[c]): continue
    s = df[c].astype(str).str.strip()
    num = s.str.replace(r"[$,]", "", regex=True)
    mult = num.str[-1:].map({"K":1e3,"M":1e6}).fillna(1)
    num = pd.to_numeric(num.str.rstrip("KM"), errors="coerce") * mult
    if num.notna().mean() > 0.9: df[c] = num
    elif "date" in c.lower(): df[c] = pd.to_datetime(s, errors="coerce", format="mixed")
    else: df[c] = s.str.lower().where(df[c].notna(), np.nan)
