"""
Train a speech-emotion classifier.

Supports two data sources:
  1. RAVDESS directory (filenames like 03-01-{emotion_id}-...wav).
  2. Folder-per-emotion structure: data_dir/<emotion>/*.wav  <-- default
     This is what synthetic_speech.py produces.

Two model variants (--model flag):
  - mlp   (default): aggregated 1-D features → Dense MLP.
                     Robust on small data.
  - crnn:            MFCC matrix → CNN + LSTM. Best on large real datasets.
  - cnn:             MFCC matrix → pure CNN.
"""

import argparse
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from feature_extraction import (
    MAX_FRAMES, N_MFCC,
    extract_aggregated_features, extract_mfcc_sequence,
)
from model import build_cnn, build_cnn_lstm, build_mlp
from synthetic_speech import EMOTIONS, build_dataset

ARTIFACTS_DIR = "artifacts"

RAVDESS_EMOTION_MAP = {
    "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised",
}


def collect_files(data_dir: str):
    items = []
    for root, _, files in os.walk(data_dir):
        for f in files:
            if not f.lower().endswith(".wav"):
                continue
            path = os.path.join(root, f)
            parts = f.split("-")
            if len(parts) >= 3 and parts[2] in RAVDESS_EMOTION_MAP:
                items.append((path, RAVDESS_EMOTION_MAP[parts[2]]))
            else:
                emotion = os.path.basename(os.path.dirname(path))
                if emotion in EMOTIONS + list(RAVDESS_EMOTION_MAP.values()):
                    items.append((path, emotion))
    return items


def load_dataset(data_dir: str, feature_type: str):
    items = collect_files(data_dir)
    if not items:
        raise FileNotFoundError(f"No labeled .wav files under {data_dir}")
    print(f"Found {len(items)} audio files. Extracting {feature_type} features...")

    if feature_type == "aggregated":
        sample = extract_aggregated_features(items[0][0])
        X = np.zeros((len(items), sample.shape[0]), dtype=np.float32)
        for i, (path, _) in enumerate(items):
            X[i] = extract_aggregated_features(path)
            if (i + 1) % 100 == 0:
                print(f"  extracted {i+1}/{len(items)}")
    else:  # mfcc matrix
        X = np.zeros((len(items), N_MFCC, MAX_FRAMES), dtype=np.float32)
        for i, (path, _) in enumerate(items):
            X[i] = extract_mfcc_sequence(path)
            if (i + 1) % 100 == 0:
                print(f"  extracted {i+1}/{len(items)}")
        X = X[..., np.newaxis]

    y_raw = [label for _, label in items]
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print(f"Classes: {list(le.classes_)}")
    counts = {c: int(n) for c, n in zip(*np.unique(y_raw, return_counts=True))}
    print(f"Class counts: {counts}")
    return X, y, le


def plot_history(history, out_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"], label="train")
    axes[0].plot(history.history["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(history.history["accuracy"], label="train")
    axes[1].plot(history.history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_confusion(y_true, y_pred, class_names, out_path: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="synthetic_audio")
    parser.add_argument("--model", default="mlp", choices=["mlp", "cnn", "crnn"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples-per-emotion", type=int, default=120,
                        help="If generating synthetic data, count per class.")
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    if not os.path.exists(args.data_dir) or not collect_files(args.data_dir):
        print(f"Generating synthetic dataset at {args.data_dir} (no real audio found)")
        build_dataset(args.data_dir, samples_per_emotion=args.samples_per_emotion)

    feature_type = "aggregated" if args.model == "mlp" else "mfcc"
    X, y, le = load_dataset(args.data_dir, feature_type)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15, random_state=42, stratify=y_trainval
    )
    print(f"Splits — train: {len(X_train)} | val: {len(X_val)} | test: {len(X_test)}")

    # Normalize
    scaler = None
    if feature_type == "aggregated":
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.joblib"))
        input_shape_or_dim = X_train.shape[1]
    else:
        mean = X_train.mean(axis=(0, 2, 3), keepdims=True)
        std = X_train.std(axis=(0, 2, 3), keepdims=True) + 1e-6
        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std
        X_test = (X_test - mean) / std
        np.save(os.path.join(ARTIFACTS_DIR, "feature_mean.npy"), mean)
        np.save(os.path.join(ARTIFACTS_DIR, "feature_std.npy"), std)
        input_shape_or_dim = X_train.shape[1:]

    n_classes = len(le.classes_)
    if args.model == "mlp":
        model = build_mlp(input_shape_or_dim, n_classes)
    elif args.model == "cnn":
        model = build_cnn(input_shape_or_dim, n_classes)
    else:
        model = build_cnn_lstm(input_shape_or_dim, n_classes)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f} | loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\n" + classification_report(y_test, y_pred,
                                       target_names=list(le.classes_),
                                       zero_division=0))

    plot_history(history, os.path.join(ARTIFACTS_DIR, "training_history.png"))
    plot_confusion(y_test, y_pred, list(le.classes_),
                   os.path.join(ARTIFACTS_DIR, "confusion_matrix.png"))

    model.save(os.path.join(ARTIFACTS_DIR, "emotion_model.keras"))
    joblib.dump(le, os.path.join(ARTIFACTS_DIR, "label_encoder.joblib"))
    with open(os.path.join(ARTIFACTS_DIR, "summary.json"), "w") as f:
        json.dump({
            "model": args.model,
            "feature_type": feature_type,
            "test_accuracy": float(test_acc),
            "test_loss": float(test_loss),
            "classes": list(le.classes_),
            "n_samples": int(len(y)),
        }, f, indent=2)
    print(f"Saved model + label encoder to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()
