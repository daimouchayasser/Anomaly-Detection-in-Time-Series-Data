Anomaly Detection in Time Series Data

This project implements two simple anomaly detection methods for stock-like price series:

- Rolling statistical detector using z-scores (> 3 standard deviations from rolling mean)
- Isolation Forest using scikit-learn with simple contextual features

Setup

1. Create a virtual environment (recommended) and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Usage

Run the main script to generate a synthetic dataset with injected anomalies and compare detectors:

```bash
python anomaly_detection.py --n_points 1000 --anomaly_fraction 0.02 --roll_window 30 --z_threshold 3.0 --iforest_contamination 0.02 --seed 42 --plot
```

Arguments

- `--n_points`: Number of time points to generate (default 1000)
- `--anomaly_fraction`: Fraction of anomalies to inject (default 0.02)
- `--roll_window`: Rolling window size for mean/std (default 30)
- `--z_threshold`: Z-score threshold to flag anomalies (default 3.0)
- `--iforest_contamination`: Expected anomaly proportion for IsolationForest (default 0.02)
- `--seed`: Random seed (default 42)
- `--plot`: Include to display plots comparing predictions vs true anomalies

What it does

- Generates a synthetic stock price series by compounding small random log-returns with seasonality and noise.
- Injects spikes/dips as multiplicative jumps at random indices to serve as ground-truth anomalies.
- Detects anomalies via:
  - Rolling z-score: flags points where |z| > threshold using rolling mean/std.
  - Isolation Forest: learns isolation-based outlier scores using features: price, first difference, and a few rolling stats.
- Reports precision, recall, and F1 for both detectors and optionally visualizes them.

Notes

- For real data, consider log-returns or robust statistics (median/MAD). You can adapt `rolling_zscore_anomalies` accordingly.
- Isolation Forest features are intentionally simple; richer context (multi-scale features, volume, indicators) may improve performance.
