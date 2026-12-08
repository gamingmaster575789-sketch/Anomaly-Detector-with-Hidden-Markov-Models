"""Gaussian HMM training, model selection, and sliding-window anomaly detection."""

from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler


def count_hmm_params(
    n_states: int,
    n_features: int,
    covariance_type: str = "diag",
) -> int:
    """Return the number of free parameters in a GaussianHMM."""
    init_params = n_states - 1
    trans_params = n_states * (n_states - 1)
    mean_params = n_states * n_features

    if covariance_type == "full":
        cov_params = n_states * n_features * (n_features + 1) // 2
    elif covariance_type == "diag":
        cov_params = n_states * n_features
    elif covariance_type == "spherical":
        cov_params = n_states
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")

    return init_params + trans_params + mean_params + cov_params


def select_best_hmm(
    train_data: np.ndarray,
    val_data: np.ndarray,
    candidate_states: Iterable[int] = (2, 3, 4, 5, 6),
    covariance_type: str = "diag",
    n_restarts: int = 3,
    n_iter: int = 150,
    seed: int = 42,
) -> tuple[int, pd.DataFrame]:
    """Compare candidate state counts using BIC, AIC, and validation log-likelihood.

    Returns the state count with the lowest BIC and a summary DataFrame.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_data)
    X_val = scaler.transform(val_data)

    n_samples, n_features = X_train.shape
    rows = []

    for k in candidate_states:
        best_model = None
        best_train_ll = -np.inf

        # Run a few random restarts because EM can get stuck in local optima
        for r in range(n_restarts):
            model = GaussianHMM(
                n_components=k,
                covariance_type=covariance_type,
                n_iter=n_iter,
                tol=1e-4,
                random_state=seed + r * 17,
            )
            model.fit(X_train)
            train_ll = model.score(X_train)
            if train_ll > best_train_ll:
                best_train_ll = train_ll
                best_model = model

        val_ll = best_model.score(X_val)
        n_params = count_hmm_params(k, n_features, covariance_type)
        aic = -2.0 * best_train_ll + 2.0 * n_params
        bic = -2.0 * best_train_ll + n_params * np.log(n_samples)

        rows.append(
            {
                "n_states": k,
                "n_params": n_params,
                "train_ll": round(float(best_train_ll), 2),
                "val_ll": round(float(val_ll), 2),
                "aic": round(float(aic), 2),
                "bic": round(float(bic), 2),
            }
        )

    results_df = pd.DataFrame(rows)
    best_idx = int(results_df["bic"].idxmin())
    best_k = int(results_df.loc[best_idx, "n_states"])
    return best_k, results_df


class HMMAnomalyDetector:
    """Gaussian HMM detector that scores sequences and streaming windows."""

    def __init__(
        self,
        n_states: int = 3,
        covariance_type: str = "diag",
        n_iter: int = 150,
        random_state: int = 42,
    ) -> None:
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.model = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=n_iter,
            tol=1e-4,
            random_state=random_state,
        )
        self.threshold: float | None = None
        self.train_window_scores: np.ndarray | None = None

    def fit(self, train_data: np.ndarray) -> "HMMAnomalyDetector":
        """Fit the feature scaler and GaussianHMM on normal operating data."""
        X_scaled = self.scaler.fit_transform(train_data)
        self.model.fit(X_scaled)
        return self

    def score_sequence(self, sequence: np.ndarray) -> float:
        """Compute total log-likelihood of a single sequence."""
        X_scaled = self.scaler.transform(sequence)
        return float(self.model.score(X_scaled))

    def score_windows(
        self,
        data: np.ndarray,
        window_size: int = 25,
        step: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute length-normalized log-likelihood for sliding windows over data."""
        X_scaled = self.scaler.transform(data)
        n_samples = len(X_scaled)
        if n_samples < window_size:
            raise ValueError(f"Data length ({n_samples}) is smaller than window_size ({window_size}).")

        end_indices = []
        scores = []
        for start in range(0, n_samples - window_size + 1, step):
            end = start + window_size
            ll_per_step = self.model.score(X_scaled[start:end]) / window_size
            end_indices.append(end - 1)
            scores.append(ll_per_step)

        return np.array(end_indices, dtype=int), np.array(scores, dtype=float)

    def fit_threshold(
        self,
        train_data: np.ndarray,
        window_size: int = 25,
        percentile: float = 2.0,
    ) -> float:
        """Set the anomaly threshold from the lower tail of normal training windows."""
        _, scores = self.score_windows(train_data, window_size=window_size, step=1)
        self.train_window_scores = scores
        self.threshold = float(np.percentile(scores, percentile))
        return self.threshold

    def detect_stream(
        self,
        test_data: np.ndarray,
        window_size: int = 25,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Simulate real-time streaming detection with a rolling buffer.

        Returns (sample_indices, window_scores, is_anomaly_flags).
        """
        if self.threshold is None:
            raise RuntimeError("Threshold is not set. Call fit_threshold() first.")

        X_scaled = self.scaler.transform(test_data)
        buffer: deque[np.ndarray] = deque(maxlen=window_size)

        indices = []
        scores = []
        flags = []

        for idx, sample in enumerate(X_scaled):
            buffer.append(sample)
            if len(buffer) < window_size:
                continue

            window_arr = np.asarray(buffer)
            ll_per_step = self.model.score(window_arr) / window_size
            indices.append(idx)
            scores.append(ll_per_step)
            flags.append(int(ll_per_step < self.threshold))

        return (
            np.array(indices, dtype=int),
            np.array(scores, dtype=float),
            np.array(flags, dtype=int),
        )
