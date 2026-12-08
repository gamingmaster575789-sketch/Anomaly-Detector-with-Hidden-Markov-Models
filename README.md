# Real-Time Anomaly Detection with Hidden Markov Models (HMM)

A real-time anomaly detection pipeline designed to identify unusual patterns and operational faults in streaming machine sensor data using.
## 📌 Overview
Industrial sensors generate continuous, sequential data governed by underlying operational states (e.g., *Idle*, *Normal Load*, *Peak Load*). This project models normal system dynamics using a Gaussian HMM and monitors incoming test streams via a sliding window. Whenever the log-likelihood of a data window drops below a calibrated threshold, the system flags an anomaly in real time.

## 🚀 Key Features
* **Synthetic Sensor Simulation:** Generates realistic multi-regime time-series data with configurable noise and injected anomalies (e.g., sudden spikes, regime shifts, stuck sensors).
* **Probabilistic State Modeling:** Trains a Gaussian HMM to capture hidden state transitions and emission distributions.
* **Automated Threshold Calibration:** Establishes baseline log-likelihood distributions on clean validation data to minimize false positives.
* **Low-Latency Stream Processing:** Uses a fixed-size sliding buffer (`collections.deque`) for real-time sequence scoring.

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Core Libraries:** `hmmlearn`, `numpy`, `scipy`, `matplotlib`

## 📂 Project Structure
```text
├── data/               # Simulated training and test sensor streams
├── src/
│   ├── simulator.py    # Synthetic machine sensor data generator
│   ├── model.py        # HMM training and threshold calibration
│   └── detector.py     # Real-time sliding window inference loop
├── notebooks/          # Exploratory analysis and visualization
├── requirements.txt    # Project dependencies
└── README.md
```

## ⚙️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd hmm-anomaly-detection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the pipeline:**
   ```bash
   python src/detector.py
   ```

## 📊 How It Works
1. **Training:** A Gaussian HMM is fitted exclusively on normal operating sensor sequences using the Baum-Welch (EM) algorithm.
2. **Calibration:** Normal sequences are segmented into windows of length $T$, and log-likelihoods are computed using the Forward algorithm. The anomaly threshold is set at the 1st percentile (or $\mu - 3\sigma$).
3. **Streaming Inference:** As new sensor readings arrive, the sliding window updates and evaluates $\log P(O_{t-T+1:t} \mid \lambda)$. Readings below the threshold trigger an alert.

## ⚖️ Practical Considerations
