"""Unit tests for the HMM sensor anomaly detector."""

from __future__ import annotations

import numpy as np

from src.data_generator import generate_sensor_dataset
from src.hmm_detector import HMMAnomalyDetector, count_hmm_params, select_best_hmm


def test_data_generator_shapes() -> None:
    ds = generate_sensor_dataset(n_train=400, n_val=150, n_test=1500, seed=42)
    assert ds.train_normal.shape == (400, 1)
    assert ds.val_normal.shape == (150, 1)
    assert ds.test_stream.shape == (1500, 1)
    assert ds.test_labels.shape == (1500,)
    assert len(ds.test_events) == 3


def test_count_hmm_params() -> None:
    # For K=3, D=1, diag: init(2) + trans(6) + means(3) + covs(3) = 14
    assert count_hmm_params(3, 1, "diag") == 14
    assert count_hmm_params(3, 1, "full") == 14


def test_model_selection_runs() -> None:
    ds = generate_sensor_dataset(n_train=600, n_val=200, n_test=1500, seed=42)
    best_k, df = select_best_hmm(
        ds.train_normal,
        ds.val_normal,
        candidate_states=(2, 3, 4),
        n_restarts=1,
        n_iter=50,
    )
    assert best_k in (2, 3, 4)
    assert len(df) == 3
    assert {"n_states", "aic", "bic", "val_ll"}.issubset(df.columns)


def test_detector_fit_threshold_and_stream() -> None:
    ds = generate_sensor_dataset(n_train=600, n_val=200, n_test=1500, seed=42)
    detector = HMMAnomalyDetector(n_states=3, covariance_type="diag", n_iter=50, random_state=42)
    detector.fit(ds.train_normal)

    seq_ll = detector.score_sequence(ds.train_normal[:50])
    assert isinstance(seq_ll, float)
    assert not np.isnan(seq_ll)

    threshold = detector.fit_threshold(ds.train_normal, window_size=20, percentile=2.0)
    assert isinstance(threshold, float)

    indices, scores, flags = detector.detect_stream(ds.test_stream, window_size=20)
    assert len(indices) == len(ds.test_stream) - 20 + 1
    assert len(scores) == len(indices)
    assert set(np.unique(flags)).issubset({0, 1})
    assert flags.sum() > 0
