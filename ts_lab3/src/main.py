import numpy as np
import matplotlib.pyplot as plt

from .config import (
    PLOTS_DIR,
    TABLES_DIR,
    DT,
    ALPHA0,
    BETA0,
    LAMBDA,
    Z_THRESHOLD,
)
from .data_loader import load_usd_series
from .anomaly_detection import (
    detect_anomalies_zscore,
    compensate_anomalies,
    save_anomalies_stats,
)
from .kalman_filters import alpha_beta_filter, adaptive_alpha_beta_filter
from .evaluation import evaluate_filters

def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    series = load_usd_series()
    t = np.arange(len(series))

    mask_anom, z_scores = detect_anomalies_zscore(series, Z_THRESHOLD)
    series_clean = compensate_anomalies(series, mask_anom)

    save_anomalies_stats(
        series,
        mask_anom,
        z_scores,
        TABLES_DIR / "anomalies_stats.csv",
    )

    x_ab, v_ab = alpha_beta_filter(series_clean, DT, ALPHA0, BETA0)
    x_adapt, v_adapt, alpha_seq, beta_seq = adaptive_alpha_beta_filter(
        series_clean,
        DT,
        ALPHA0,
        BETA0,
        LAMBDA,
    )

    metrics_df = evaluate_filters(series_clean, x_ab, x_adapt)
    metrics_df.to_csv(TABLES_DIR / "filter_errors_stats.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(t, series.values, label="Реальні дані")
    plt.scatter(
        t[mask_anom.values],
        series.values[mask_anom.values],
        label="Аномалії",
        marker="o",
    )
    plt.legend()
    plt.title("Виявлення аномалій у ряді курсу USD")
    plt.xlabel("t")
    plt.ylabel("курс")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "raw_vs_anomalies.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(t, series.values, label="Початковий ряд")
    plt.plot(t, series_clean.values, label="Очищений ряд")
    plt.plot(t, x_ab, label="α–β фільтр")
    plt.plot(t, x_adapt, label="Адаптивний α–β фільтр")
    plt.legend()
    plt.title("Порівняння очищеного та згладжених рядів")
    plt.xlabel("t")
    plt.ylabel("курс")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cleaned_vs_filters.png")
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(t, alpha_seq, label="α_k")
    plt.plot(t, beta_seq, label="β_k")
    plt.legend()
    plt.title("Еволюція коефіцієнтів адаптивного α–β фільтра")
    plt.xlabel("t")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "alpha_beta_evolution.png")
    plt.close()

if __name__ == "__main__":
    main()
