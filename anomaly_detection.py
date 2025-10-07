import argparse
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, Optional, Dict
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support
import matplotlib.pyplot as plt


@dataclass
class RollingStatsConfig:
    window: int = 30
    z_threshold: float = 3.0
    min_periods: Optional[int] = None


def generate_synthetic_stock_data(n_points: int = 1000,
                                  anomaly_fraction: float = 0.02,
                                  seed: int = 42) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Generate synthetic stock-like price series with anomalies.

    - Base process: geometric random walk with small drift and volatility
    - Add seasonal component and noise
    - Inject anomalies: random large spikes/dips

    Returns DataFrame with columns ["price"], and binary labels array (1 for anomaly).
    """
    rng = np.random.default_rng(seed)

    # Geometric random walk parameters
    drift = 0.0002
    volatility = 0.01

    # Base log-returns
    log_returns = rng.normal(drift, volatility, size=n_points)
    log_price = np.cumsum(log_returns)

    # Add seasonality and noise
    t = np.arange(n_points)
    seasonal = 0.02 * np.sin(2 * np.pi * t / 100)
    noise = rng.normal(0, 0.003, size=n_points)

    log_price = log_price + seasonal + noise
    price = 100 * np.exp(log_price)  # start around 100

    # Inject anomalies
    num_anomalies = max(1, int(anomaly_fraction * n_points))
    anomaly_indices = rng.choice(n_points, size=num_anomalies, replace=False)

    # Create spikes/dips as multiplicative jumps
    jumps = rng.choice([-1, 1], size=num_anomalies) * rng.uniform(0.05, 0.15, size=num_anomalies)
    price_with_anoms = price.copy()
    price_with_anoms[anomaly_indices] = price_with_anoms[anomaly_indices] * (1.0 + jumps)

    labels = np.zeros(n_points, dtype=int)
    labels[anomaly_indices] = 1

    df = pd.DataFrame({"price": price_with_anoms})
    return df, labels


def rolling_zscore_anomalies(series: pd.Series, cfg: RollingStatsConfig) -> pd.Series:
    """
    Compute rolling mean/std and flag anomalies where |z| > threshold.
    Returns a boolean Series aligned with input.
    """
    window = cfg.window
    min_periods = cfg.min_periods if cfg.min_periods is not None else window

    rolling_mean = series.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = series.rolling(window=window, min_periods=min_periods).std(ddof=0)

    # Avoid division by zero
    rolling_std_safe = rolling_std.replace(0, np.nan)
    z_scores = (series - rolling_mean) / rolling_std_safe
    anomalies = z_scores.abs() > cfg.z_threshold

    # For initial periods without enough data, mark as False
    anomalies = anomalies.fillna(False)
    return anomalies


def isolation_forest_anomalies(series: pd.Series,
                               contamination: float = 0.02,
                               seed: int = 42) -> pd.Series:
    """
    Use IsolationForest on simple univariate features.
    Feature set includes: price, 1st difference, rolling stats (few windows).
    Returns boolean Series of anomalies.
    """
    values = series.values.reshape(-1, 1)
    diff = np.r_[0.0, np.diff(series.values)]

    df = pd.DataFrame({
        "price": series.values,
        "diff": diff,
    })
    # Add a couple rolling features to provide local context
    for w in (5, 20):
        df[f"roll_mean_{w}"] = series.rolling(w, min_periods=w).mean()
        df[f"roll_std_{w}"] = series.rolling(w, min_periods=w).std(ddof=0)

    df = df.fillna(method="bfill").fillna(method="ffill")

    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(df.values)
    preds = model.predict(df.values)  # -1 anomaly, 1 normal
    anomalies = (preds == -1)
    return pd.Series(anomalies, index=series.index)


def evaluate_predictions(y_true: np.ndarray, y_pred_bool: pd.Series) -> Dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred_bool.astype(int).values, average="binary", zero_division=0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def run_experiment(n_points: int,
                   anomaly_fraction: float,
                   roll_window: int,
                   z_threshold: float,
                   iforest_contamination: float,
                   seed: int,
                   plot: bool) -> None:
    df, labels = generate_synthetic_stock_data(
        n_points=n_points, anomaly_fraction=anomaly_fraction, seed=seed
    )

    series = df["price"]

    # Rolling z-score
    rolling_cfg = RollingStatsConfig(window=roll_window, z_threshold=z_threshold)
    roll_preds = rolling_zscore_anomalies(series, rolling_cfg)
    roll_metrics = evaluate_predictions(labels, roll_preds)

    # Isolation Forest
    if_preds = isolation_forest_anomalies(series, contamination=iforest_contamination, seed=seed)
    if_metrics = evaluate_predictions(labels, if_preds)

    print("Rolling Z-Score Metrics:", roll_metrics)
    print("Isolation Forest Metrics:", if_metrics)

    if plot:
        fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        ax[0].plot(series.index, series.values, label="Price")
        ax[0].scatter(np.where(labels == 1)[0], series.values[labels == 1],
                      color="red", marker="x", label="True Anomaly")
        ax[0].scatter(np.where(roll_preds.values)[0], series.values[roll_preds.values],
                      facecolors='none', edgecolors='orange', label="Rolling Flag")
        ax[0].set_title("Rolling Z-Score Detector")
        ax[0].legend(loc="best")

        ax[1].plot(series.index, series.values, label="Price")
        ax[1].scatter(np.where(labels == 1)[0], series.values[labels == 1],
                      color="red", marker="x", label="True Anomaly")
        ax[1].scatter(np.where(if_preds.values)[0], series.values[if_preds.values],
                      facecolors='none', edgecolors='purple', label="IForest Flag")
        ax[1].set_title("Isolation Forest Detector")
        ax[1].legend(loc="best")

        plt.tight_layout()
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Anomaly detection in time series: Rolling Z-Score and Isolation Forest")
    parser.add_argument("--n_points", type=int, default=1000, help="Number of time points")
    parser.add_argument("--anomaly_fraction", type=float, default=0.02, help="Fraction of anomalies to inject")
    parser.add_argument("--roll_window", type=int, default=30, help="Rolling window size")
    parser.add_argument("--z_threshold", type=float, default=3.0, help="> z-threshold for anomalies")
    parser.add_argument("--iforest_contamination", type=float, default=0.02, help="IsolationForest contamination")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--plot", action="store_true", help="Show plots")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(
        n_points=args.n_points,
        anomaly_fraction=args.anomaly_fraction,
        roll_window=args.roll_window,
        z_threshold=args.z_threshold,
        iforest_contamination=args.iforest_contamination,
        seed=args.seed,
        plot=args.plot,
    )
