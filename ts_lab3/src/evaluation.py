import numpy as np
import pandas as pd

def compute_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def compute_bias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(y_true - y_pred))

def evaluate_filters(reference, x_ab, x_adapt):
    rmse_ab = compute_rmse(reference, x_ab)
    rmse_ad = compute_rmse(reference, x_adapt)

    bias_ab = compute_bias(reference, x_ab)
    bias_ad = compute_bias(reference, x_adapt)

    df = pd.DataFrame({
        "filter": ["alpha_beta", "adaptive_alpha_beta"],
        "rmse": [rmse_ab, rmse_ad],
        "bias": [bias_ab, bias_ad]
    })

    return df
