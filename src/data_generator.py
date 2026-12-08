"""Simulated machine sensor data generator for HMM anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AnomalyEvent:
    """Metadata describing an injected anomaly interval in the test stream."""

    name: str
    start_idx: int
    end_idx: int
    kind: str


@dataclass(frozen=True)
class SensorDataset:
    """Container for simulated normal and test sensor streams."""

    train_normal: np.ndarray
    val_normal: np.ndarray
    test_stream: np.ndarray
    test_labels: np.ndarray
    test_events: list[AnomalyEvent]
    true_train_states: np.ndarray


def _simulate_markov_sensor(
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a 1D machine vibration sensor driven by a 3-state Markov chain.

    Operating regimes:
        0: Idle / Standby (mean=1.5, std=0.22)
        1: Nominal Production (mean=4.2, std=0.35)
        2: Peak Load (mean=7.4, std=0.45)
    """
    transition_matrix = np.array(
        [
            [0.95, 0.045, 0.005],
            [0.03, 0.93, 0.04],
            [0.01, 0.06, 0.93],
        ]
    )
    means = np.array([1.5, 4.2, 7.4])
    stds = np.array([0.22, 0.35, 0.45])

    states = np.empty(n_samples, dtype=int)
    readings = np.empty(n_samples, dtype=float)

    state = int(rng.choice([0, 1, 2], p=[0.2, 0.6, 0.2]))
    for t in range(n_samples):
        states[t] = state
        readings[t] = rng.normal(loc=means[state], scale=stds[state])
        state = int(rng.choice(3, p=transition_matrix[state]))

    return readings.reshape(-1, 1), states


def generate_sensor_dataset(
    n_train: int = 3000,
    n_val: int = 1000,
    n_test: int = 1500,
    seed: int = 42,
    output_dir: Optional[Path] = None,
) -> SensorDataset:
    """Generate normal training/validation streams and an anomalous test stream.

    Three distinct real-world failure modes are injected into the test stream:
      1. Mechanical impact / sensor spike burst (sudden high-amplitude impulses)
      2. Erratic regime thrashing (unusual rapid switching & elevated variance)
      3. Bearing wear drift (progressive upward mean drift and noise growth)
    """
    rng = np.random.default_rng(seed)

    train_normal, true_train_states = _simulate_markov_sensor(n_train, rng)
    val_normal, _ = _simulate_markov_sensor(n_val, rng)
    test_stream, _ = _simulate_markov_sensor(n_test, rng)
    test_labels = np.zeros(n_test, dtype=int)

    events = [
        AnomalyEvent("Impact Spike Burst", 280, 330, "spike"),
        AnomalyEvent("Erratic Oscillation", 700, 790, "oscillation"),
        AnomalyEvent("Bearing Wear Drift", 1120, 1260, "drift"),
    ]

    # 1. Sudden impact spikes
    s1, e1 = events[0].start_idx, events[0].end_idx
    spike_offsets = rng.choice([-1.0, 1.0], size=e1 - s1) * rng.uniform(3.8, 6.2, size=e1 - s1)
    test_stream[s1:e1, 0] += spike_offsets
    test_labels[s1:e1] = 1

    # 2. Erratic high-frequency oscillation / regime thrashing
    s2, e2 = events[1].start_idx, events[1].end_idx
    t_osc = np.arange(e2 - s2)
    test_stream[s2:e2, 0] = 5.5 + 3.2 * np.sin(0.9 * t_osc) + rng.normal(0.0, 0.9, size=e2 - s2)
    test_labels[s2:e2] = 1

    # 3. Progressive drift + variance inflation
    s3, e3 = events[2].start_idx, events[2].end_idx
    drift_ramp = np.linspace(0.5, 5.8, e3 - s3)
    test_stream[s3:e3, 0] += drift_ramp + rng.normal(0.0, 0.85, size=e3 - s3)
    test_labels[s3:e3] = 1

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"timestamp": np.arange(n_train), "vibration_rms": train_normal[:, 0]}).to_csv(
            output_dir / "train_normal.csv", index=False
        )
        pd.DataFrame({"timestamp": np.arange(n_val), "vibration_rms": val_normal[:, 0]}).to_csv(
            output_dir / "val_normal.csv", index=False
        )
        pd.DataFrame(
            {
                "timestamp": np.arange(n_test),
                "vibration_rms": test_stream[:, 0],
                "is_anomaly": test_labels,
            }
        ).to_csv(output_dir / "test_stream.csv", index=False)

    return SensorDataset(
        train_normal=train_normal,
        val_normal=val_normal,
        test_stream=test_stream,
        test_labels=test_labels,
        test_events=events,
        true_train_states=true_train_states,
    )
