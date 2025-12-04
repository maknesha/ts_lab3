import pandas as pd
from .config import DATA_FILE, TARGET_CURRENCY

def load_usd_series():
    df = pd.read_excel(DATA_FILE)
    cols_lower = {c.lower(): c for c in df.columns}
    date_col = None
    for c in df.columns:
        if "date" in c.lower() or "дата" in c.lower():
            date_col = c
            break
    if date_col is None:
        date_col = list(df.columns)[0]
    usd_col = None
    for c in df.columns:
        if "usd" in c.lower():
            usd_col = c
            break
    if usd_col is None:
        usd_col = TARGET_CURRENCY
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True)
    df = df.sort_values(date_col)
    series = df[usd_col].astype(float).reset_index(drop=True)
    series.name = "usd_rate"
    return series
