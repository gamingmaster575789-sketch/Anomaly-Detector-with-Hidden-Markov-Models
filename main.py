"""Run the HMM anomaly detection pipeline on simulated machine sensor data."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from src.data_generator import generate_sensor_dataset
from src.hmm_detector import HMMAnomalyDetector, select_best_hmm
from src.visualize import plot_anomaly_detection, plot_model_selection

# Suppress minor EM convergence messages from hmmlearn
warnings.filterwarnings("ignore")

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

WINDOW_SIZE = 25
THRESHOLD_PERCENTILE = 2.0
CANDIDATE_STATES = (2, 3, 4, 5, 6)


def main() -> None:
    print("1. Generating sensor datasets...")
    dataset = generate_sensor_dataset(output_dir=DATA_DIR)
    print(
        f"   Train: {len(dataset.train_normal)} samples | "
        f"Val: {len(dataset.val_normal)} samples | "
        f"Test: {len(dataset.test_stream)} samples"
    )

    print(f"\n2. Running model selection for K in {CANDIDATE_STATES}...")
    best_k, selection_df = select_best_hmm(
        dataset.train_normal,
        dataset.val_normal,
        candidate_states=CANDIDATE_STATES,
        covariance_type="diag",
    )
    print(selection_df.to_string(index=False))
    print(f"\n   Selected K = {best_k} hidden states (lowest BIC)")

    print(f"\n3. Training GaussianHMM (K={best_k}) on normal data...")
    detector = HMMAnomalyDetector(n_states=best_k, covariance_type="diag", random_state=42)
    detector.fit(dataset.train_normal)

    threshold = detector.fit_threshold(
        dataset.train_normal,
        window_size=WINDOW_SIZE,
        percentile=THRESHOLD_PERCENTILE,
    )
    print(
        f"   Threshold ({THRESHOLD_PERCENTILE}th percentile of normal windows): {threshold:.4f}"
    )

    print(f"\n4. Processing test stream with sliding window (W={WINDOW_SIZE})...")
    win_indices, win_scores, flags = detector.detect_stream(
        dataset.test_stream, window_size=WINDOW_SIZE
    )
    y_true = dataset.test_labels[win_indices]

    precision = float(precision_score(y_true, flags, zero_division=0))
    recall = float(recall_score(y_true, flags, zero_division=0))
    f1 = float(f1_score(y_true, flags, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, -win_scores))

    print(f"   Flagged windows: {int(flags.sum())} / {len(flags)}")
    print(
        f"   Precision: {precision:.4f} | Recall: {recall:.4f} | "
        f"F1: {f1:.4f} | ROC-AUC: {roc_auc:.4f}"
    )

    print("\n5. Event-level detection:")
    flagged_set = set(win_indices[flags == 1])
    event_results = []
    for ev in dataset.test_events:
        hits = [idx for idx in range(ev.start_idx, ev.end_idx) if idx in flagged_set]
        detected = len(hits) > 0
        delay = (min(hits) - ev.start_idx) if detected else None
        status = f"Detected (delay: {delay} samples)" if detected else "Missed"
        print(f"   - {ev.name} [{ev.start_idx}-{ev.end_idx}]: {status}")
        event_results.append(
            {
                "name": ev.name,
                "start_idx": ev.start_idx,
                "end_idx": ev.end_idx,
                "detected": detected,
                "detection_delay_samples": delay,
            }
        )

    print("\n6. Saving visualizations and results...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_model_selection(selection_df, OUTPUT_DIR / "model_selection.png")
    plot_anomaly_detection(
        test_stream=dataset.test_stream,
        test_events=dataset.test_events,
        window_indices=win_indices,
        window_scores=win_scores,
        threshold=threshold,
        anomaly_flags=flags,
        train_scores=detector.train_window_scores,
        out_path=OUTPUT_DIR / "anomaly_detection.png",
    )

    summary = {
        "selected_k": best_k,
        "window_size": WINDOW_SIZE,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold": round(threshold, 4),
        "metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
        },
        "events": event_results,
    }
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"   Saved plots and results to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
