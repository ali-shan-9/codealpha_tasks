"""
Predict disease likelihood for a single patient using a saved model.

Usage:
    python predict.py --dataset breast_cancer
    python predict.py --dataset heart_disease --features age=58,sex=1,cp=2,...
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd

from data_loader import DATASETS

ARTIFACTS_DIR = "artifacts"


def predict(dataset: str, features: dict | None = None):
    X, y, _ = DATASETS[dataset]()
    model_path = os.path.join(ARTIFACTS_DIR, f"{dataset}_best_model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No saved model for {dataset}. Run train.py first.")
    model = joblib.load(model_path)

    if features is None:
        # Use the median patient as a demo.
        sample = X.median().to_frame().T
        print(f"Demo: predicting for median patient in {dataset}")
    else:
        # Start from median, override with user-supplied features.
        sample = X.median().to_frame().T
        for k, v in features.items():
            if k not in sample.columns:
                raise ValueError(f"Unknown feature: {k}. Valid: {list(sample.columns)}")
            sample[k] = v
        print(f"Predicting for patient: {features}")

    proba = model.predict_proba(sample)[0, 1]
    pred = int(proba >= 0.5)
    label = "DISEASE LIKELY" if pred == 1 else "no disease"
    print(f"Probability of disease: {proba:.2%} -> {label}")
    return pred, proba


def _parse_features(s: str) -> dict:
    out = {}
    for token in s.split(","):
        if not token.strip():
            continue
        k, v = token.split("=")
        k, v = k.strip(), v.strip()
        try:
            v = float(v)
        except ValueError:
            pass
        out[k] = v
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(DATASETS.keys()))
    parser.add_argument("--features", default=None,
                        help='Comma-separated key=value pairs, e.g. "age=58,sex=1"')
    args = parser.parse_args()
    feats = _parse_features(args.features) if args.features else None
    predict(args.dataset, feats)
