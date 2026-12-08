"""Plotting helpers for HMM model selection and anomaly detection results."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_generator import AnomalyEvent


def plot_model_selection(results_df: pd.DataFrame, out_path: Path) -> None:
    """Plot BIC, AIC, and validation log-likelihood across hidden state counts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    k_vals = results_df["n_states"]
    ax1.plot(k_vals, results_df["bic"], marker="o", label="BIC", color="#1f77b4")
    ax1.plot(k_vals, results_df["aic"], marker="s", linestyle="--", label="AIC", color="#ff7f0e")
    ax1.set_title("Model Selection: BIC & AIC")
    ax1.set_xlabel("Number of Hidden States (K)")
    ax1.set_ylabel("Information Criterion (lower is better)")
    ax1.set_xticks(k_vals)
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(k_vals, results_df["val_ll"], marker="o", color="#2ca02c")
    ax2.set_title("Validation Log-Likelihood")
    ax2.set_xlabel("Number of Hidden States (K)")
    ax2.set_ylabel("Log-Likelihood (higher is better)")
    ax2.set_xticks(k_vals)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_anomaly_detection(
    test_stream: np.ndarray,
    test_events: list[AnomalyEvent],
    window_indices: np.ndarray,
    window_scores: np.ndarray,
    threshold: float,
    anomaly_flags: np.ndarray,
    train_scores: np.ndarray,
    out_path: Path,
) -> None:
    """Overlay raw sensor readings with detected anomalies and likelihood scores."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9.5), gridspec_kw={"height_ratios": [2.2, 1.8, 1.4]})

    t = np.arange(len(test_stream))
    signal = test_stream[:, 0]

    # Panel 1: Raw sensor readings + true & detected anomaly regions
    ax1 = axes[0]
    ax1.plot(t, signal, color="#1f77b4", linewidth=0.9, label="Vibration RMS")

    for i, ev in enumerate(test_events):
        ax1.axvspan(
            ev.start_idx,
            ev.end_idx,
            color="#ff9999",
            alpha=0.35,
            label="Actual Anomaly Interval" if i == 0 else None,
        )
        mid = (ev.start_idx + ev.end_idx) / 2
        ax1.text(mid, signal.max() * 0.92, ev.name, ha="center", fontsize=8.5, color="#8b0000")

    flagged_idx = window_indices[anomaly_flags == 1]
    ax1.scatter(
        flagged_idx,
        signal[flagged_idx],
        color="#d62728",
        s=14,
        zorder=5,
        label="Detected Anomaly Windows",
    )
    ax1.set_title("Sensor Stream with HMM Anomaly Detections")
    ax1.set_ylabel("Vibration RMS")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Sliding-window log-likelihood vs threshold
    ax2 = axes[1]
    ax2.plot(window_indices, window_scores, color="#2b5c8f", linewidth=1.0, label="Window Log-Likelihood / step")
    ax2.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.3, label=f"Threshold ({threshold:.2f})")
    ax2.fill_between(
        window_indices,
        window_scores,
        threshold,
        where=(window_scores < threshold),
        color="#d62728",
        alpha=0.25,
    )
    ax2.set_title("Real-Time Sliding-Window Log-Likelihood")
    ax2.set_xlabel("Sample Index")
    ax2.set_ylabel("Avg Log-Likelihood")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8.5)

    # Panel 3: Training vs Test window log-likelihood distribution
    ax3 = axes[2]
    ax3.hist(train_scores, bins=40, density=True, alpha=0.65, color="#2ca02c", label="Normal Train Windows")
    ax3.hist(window_scores, bins=40, density=True, alpha=0.45, color="#1f77b4", label="Test Stream Windows")
    ax3.axvline(threshold, color="#d62728", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.2f})")
    ax3.set_title("Log-Likelihood Distribution & Threshold")
    ax3.set_xlabel("Avg Log-Likelihood per Step")
    ax3.set_ylabel("Density")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
