"""Inference: predict emotion from a single .wav file."""

import argparse
import json
import os

import joblib
import numpy as np
from tensorflow.keras.models import load_model

from feature_extraction import extract_aggregated_features, extract_mfcc_sequence

ARTIFACTS_DIR = "artifacts"


def predict(audio_path: str):
    with open(os.path.join(ARTIFACTS_DIR, "summary.json")) as f:
        summary = json.load(f)
    feature_type = summary.get("feature_type", "aggregated")

    model = load_model(os.path.join(ARTIFACTS_DIR, "emotion_model.keras"))
    le = joblib.load(os.path.join(ARTIFACTS_DIR, "label_encoder.joblib"))

    if feature_type == "aggregated":
        scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.joblib"))
        x = extract_aggregated_features(audio_path)[np.newaxis, :]
        x = scaler.transform(x)
    else:
        mean = np.load(os.path.join(ARTIFACTS_DIR, "feature_mean.npy"))
        std = np.load(os.path.join(ARTIFACTS_DIR, "feature_std.npy"))
        mfcc = extract_mfcc_sequence(audio_path)
        x = mfcc[np.newaxis, ..., np.newaxis]
        x = (x - mean) / std

    proba = model.predict(x, verbose=0)[0]
    pred_idx = int(np.argmax(proba))
    pred_label = le.classes_[pred_idx]

    print(f"\nFile: {audio_path}")
    print(f"Predicted emotion: {pred_label} ({proba[pred_idx]:.1%} confidence)")
    print("\nFull distribution:")
    for cls, p in sorted(zip(le.classes_, proba), key=lambda kv: -kv[1]):
        print(f"  {cls:12s} {p:.3f}")
    return pred_label, proba


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_file", help="Path to a .wav file")
    args = parser.parse_args()
    predict(args.audio_file)
