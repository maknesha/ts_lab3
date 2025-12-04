import numpy as np
import pandas as pd

def detect_anomalies_zscore(series, threshold):
    s = series.astype(float)
    mu = s.mean()
    sigma = s.std(ddof=0)
    z = (s - mu) / sigma
    mask = z.abs() > threshold
    return mask, z

def compensate_anomalies(series, mask):
    s = series.astype(float).copy()
    s[mask] = np.nan
    s = s.interpolate(method="linear").bfill().ffill()
    return s

def save_anomalies_stats(series, mask, z_scores, path):
    if isinstance(mask, pd.Series):
        mask_values = mask.values
    else:
        mask_values = np.asarray(mask)
    idx = np.where(mask_values)[0]
    if len(idx) == 0:
        df = pd.DataFrame({"anomaly_index": [], "value": [], "z_score": []})
    else:
        values = series.iloc[idx].values
        if isinstance(z_scores, pd.Series):
            z_vals = z_scores.iloc[idx].values
        else:
            z_vals = np.asarray(z_scores)[idx]
        df = pd.DataFrame(
            {"anomaly_index": idx, "value": values, "z_score": z_vals}
        )
    df.to_csv(path, index=False)
