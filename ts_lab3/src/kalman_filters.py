import numpy as np

def alpha_beta_filter(z, dt, alpha, beta, x0=None, v0=0.0):
    z = np.asarray(z, dtype=float)
    n = len(z)
    x_hat = np.zeros(n)
    v_hat = np.zeros(n)
    if x0 is None:
        x_hat[0] = z[0]
    else:
        x_hat[0] = float(x0)
    v_hat[0] = float(v0)
    for k in range(1, n):
        x_pred = x_hat[k - 1] + v_hat[k - 1] * dt
        v_pred = v_hat[k - 1]
        r = z[k] - x_pred
        x_hat[k] = x_pred + alpha * r
        v_hat[k] = v_pred + beta * r / dt
    return x_hat, v_hat

def adaptive_alpha_beta_filter(z, dt, alpha0, beta0, lam, x0=None, v0=0.0):
    z = np.asarray(z, dtype=float)
    n = len(z)
    x_hat = np.zeros(n)
    v_hat = np.zeros(n)
    alpha_seq = np.zeros(n)
    beta_seq = np.zeros(n)
    if x0 is None:
        x_hat[0] = z[0]
    else:
        x_hat[0] = float(x0)
    v_hat[0] = float(v0)
    var_r = 1e-4
    for k in range(1, n):
        x_pred = x_hat[k - 1] + v_hat[k - 1] * dt
        v_pred = v_hat[k - 1]
        r = z[k] - x_pred
        var_r = lam * var_r + (1.0 - lam) * (r ** 2)
        norm_r = abs(r) / (np.sqrt(var_r) + 1e-8)
        factor = np.clip(norm_r / 3.0, 0.0, 1.0)
        alpha_k = alpha0 * (0.5 + 0.5 * factor)
        beta_k = beta0 * (0.5 + 0.5 * factor)
        alpha_k = float(np.clip(alpha_k, 0.05, 0.5))
        beta_k = float(np.clip(beta_k, 0.01, 0.3))
        x_hat[k] = x_pred + alpha_k * r
        v_hat[k] = v_pred + beta_k * r / dt
        alpha_seq[k] = alpha_k
        beta_seq[k] = beta_k
    return x_hat, v_hat, alpha_seq, beta_seq
