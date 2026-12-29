# Gaussian HMM Sensor Anomaly Detector

A reproducible machine-sensor anomaly detection project using `hmmlearn`.

## Project files

- `src/generate_data.py`: creates sample normal and test sensor streams.
- `src/detector.py`: trains a Gaussian HMM, scores sliding windows, flags anomalies, evaluates results and saves a plot.
- `data/`: generated CSV data.
- `outputs/`: model, metrics, predictions and visualization.

## Install

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python src/generate_data.py
python src/detector.py
```

## Method

The model is trained only on normal sensor observations (`temperature`, `vibration`). A `StandardScaler` is fitted on normal training data and applied to the test stream.

Candidate Gaussian HMMs with 2, 3, 4 and 5 hidden states are compared using approximate Bayesian Information Criterion (BIC). The lowest-BIC model is selected. Hidden states represent latent machine operating regimes; BIC balances model fit and complexity.

The test stream is scored with overlapping windows of 50 samples, moving 10 samples at a time. Each score is the window log-likelihood divided by its length. A threshold is set at the 1st percentile of normal training-window scores. A window below this threshold is flagged, and all rows covered by flagged windows are marked anomalous.

## Outputs

- `outputs/hmm_detector.joblib`: trained HMM, scaler, threshold and window settings.
- `outputs/metrics.json`: selected state count, BIC comparison, threshold, precision, recall, F1 and confusion matrix.
- `outputs/detected_anomalies.csv`: test rows plus `anomaly_detected`.
- `outputs/anomaly_visualization.png`: sensor readings with detected anomalies (red) and known injected anomalies (green).

## Using your own data

Replace the generated CSV files in `data/`. Both files must contain numeric `temperature` and `vibration` columns. For evaluation, the test CSV should include `is_anomaly` (0 = normal, 1 = anomaly). This label is not used for HMM training. If your test data has no labels, remove the metric calculation or evaluate against manually reviewed events.

## Streaming note

The sliding-window scorer demonstrates stream-style processing over a continuous test file. For a live sensor feed, keep a rolling buffer of the latest 50 scaled readings, score it when full, then advance by 10 readings (or 1 for a decision on every new reading). Reuse the saved scaler, HMM and threshold. This project is a local simulation, not a network-connected streaming service.

The included dataset is simulated. Calibrate the threshold on a separate normal validation period and test with real machine data before production use. The 1st percentile does not guarantee a 1% real-world false alarm rate.
