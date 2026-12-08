# Sensor Anomaly Detection with Hidden Markov Models

This project builds a real-time anomaly detector for sequential machine sensor data using Gaussian Hidden Markov Models (`hmmlearn`). The model is trained on normal operating data, calibrated using the training log-likelihood distribution, and applied to a continuous test stream with a sliding window.

## Project Structure

```text
├── main.py                     # Runs data generation, model selection, detection, and plots
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Pytest configuration
├── src/
│   ├── data_generator.py       # Simulates 3-regime normal vibration data + 3 fault events
│   ├── hmm_detector.py         # GaussianHMM wrapper, BIC/AIC selection, and sliding window
│   └── visualize.py            # Plots model selection curves and detected anomaly regions
├── tests/
│   └── test_hmm_detector.py    # Unit tests for data generation, model selection, and detection
├── data/                       # Generated CSV files (train_normal, val_normal, test_stream)
└── outputs/                    # Saved plots and evaluation metrics (results.json)
```

## Setup & Usage

Create/activate a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline:

```bash
python main.py
```

Run unit tests:

```bash
pytest -v
```

## Model Selection & Rationale

The simulated vibration sensor (`vibration_rms`) switches between three normal operating states (idle, nominal production, and peak load). To select the number of hidden states `K` without assuming it ahead of time, `select_best_hmm` evaluates `GaussianHMM` models with `K = 2, 3, 4, 5, 6` using 3 random restarts per `K`:

| K | Free Params | Train Log-Likelihood | Val Log-Likelihood | AIC | BIC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 7 | -1853.71 | -621.08 | 3721.41 | 3763.46 |
| **3** | **14** | **839.75** | **219.65** | **-1651.50** | **-1567.42** |
| 4 | 23 | 841.63 | 218.73 | -1637.26 | -1499.11 |
| 5 | 34 | 849.30 | 204.25 | -1630.61 | -1426.39 |
| 6 | 47 | 850.52 | 224.22 | -1607.03 | -1324.73 |

`K = 3` achieves the lowest BIC (`-1567.42`) and AIC (`-1651.50`), with a large log-likelihood jump over `K = 2` and no meaningful gain from adding extra states (`K >= 4`). Therefore `K = 3` was chosen.

## Sliding Window & Thresholding

- Inputs are standardized with `StandardScaler` fit only on `train_normal`.
- A rolling buffer of `W = 25` samples slides across the test stream one sample at a time, scoring each window by its average log-likelihood per step.
- The anomaly threshold (`-1.3803`) is set to the **2nd percentile** of the normal training windows' log-likelihood distribution. Any window scoring below `-1.3803` is flagged as anomalous.

## Results

- **Window-level metrics:** Precision = `0.7359`, Recall = `0.7464`, F1 = `0.7411`, ROC-AUC = `0.8809`
- **Event-level detection:** 3 / 3 injected faults detected:
  - `Impact Spike Burst` (`280–330`): detected (2-sample delay)
  - `Erratic Oscillation` (`700–790`): detected (11-sample delay)
  - `Bearing Wear Drift` (`1120–1260`): detected (19-sample delay)

Generated visualizations are saved to `outputs/model_selection.png` and `outputs/anomaly_detection.png`.
