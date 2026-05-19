"""
Train a CNN for handwritten digit recognition on MNIST.

Loads MNIST via keras.datasets (no manual download), normalizes,
augments lightly, trains, and saves the best model.
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.datasets import mnist
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import build_cnn, build_deep_cnn

ARTIFACTS_DIR = "artifacts"


def load_mnist():
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    X_train = X_train[..., np.newaxis]
    X_test = X_test[..., np.newaxis]
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")
    return X_train, y_train, X_test, y_test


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


def plot_confusion(y_true, y_pred, out_path: str):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=range(10), yticklabels=range(10))
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title("MNIST Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_sample_predictions(model, X_test, y_test, out_path: str, n: int = 24):
    idx = np.random.choice(len(X_test), n, replace=False)
    preds = np.argmax(model.predict(X_test[idx], verbose=0), axis=1)
    rows = 4; cols = n // rows
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.5))
    for i, ax in enumerate(axes.flat):
        img = X_test[idx[i]].squeeze()
        true_y = y_test[idx[i]]
        pred_y = preds[i]
        ax.imshow(img, cmap="gray")
        color = "green" if pred_y == true_y else "red"
        ax.set_title(f"P:{pred_y} T:{true_y}", color=color, fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_misclassifications(model, X_test, y_test, out_path: str, n: int = 24):
    preds = np.argmax(model.predict(X_test, verbose=0), axis=1)
    wrong = np.where(preds != y_test)[0]
    if len(wrong) == 0:
        print("No misclassifications to plot.")
        return
    idx = wrong[: min(n, len(wrong))]
    rows = 4; cols = max(1, len(idx) // rows)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.5))
    axes = np.array(axes).reshape(-1)
    for i in range(len(idx)):
        img = X_test[idx[i]].squeeze()
        axes[i].imshow(img, cmap="gray")
        axes[i].set_title(f"P:{preds[idx[i]]} T:{y_test[idx[i]]}",
                          color="red", fontsize=9)
        axes[i].axis("off")
    for j in range(len(idx), len(axes)):
        axes[j].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deep", choices=["cnn", "deep"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--augment", action="store_true",
                        help="Apply mild data augmentation (rotate/shift/zoom).")
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    X_train, y_train, X_test, y_test = load_mnist()

    build_fn = build_deep_cnn if args.model == "deep" else build_cnn
    model = build_fn(X_train.shape[1:], n_classes=10)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
    ]

    if args.augment:
        print("Using data augmentation.")
        datagen = ImageDataGenerator(
            rotation_range=10, width_shift_range=0.10,
            height_shift_range=0.10, zoom_range=0.10,
        )
        history = model.fit(
            datagen.flow(X_train, y_train, batch_size=args.batch_size),
            validation_data=(X_test, y_test),
            epochs=args.epochs, callbacks=callbacks, verbose=2,
        )
    else:
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=args.epochs, batch_size=args.batch_size,
            callbacks=callbacks, verbose=2,
        )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f} | loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print("\n" + classification_report(y_test, y_pred, digits=4))

    plot_history(history, os.path.join(ARTIFACTS_DIR, "training_history.png"))
    plot_confusion(y_test, y_pred, os.path.join(ARTIFACTS_DIR, "confusion_matrix.png"))
    plot_sample_predictions(model, X_test, y_test,
                            os.path.join(ARTIFACTS_DIR, "sample_predictions.png"))
    plot_misclassifications(model, X_test, y_test,
                            os.path.join(ARTIFACTS_DIR, "misclassifications.png"))

    model.save(os.path.join(ARTIFACTS_DIR, "mnist_model.keras"))
    with open(os.path.join(ARTIFACTS_DIR, "summary.json"), "w") as f:
        json.dump({
            "model": args.model,
            "augment": args.augment,
            "test_accuracy": float(test_acc),
            "test_loss": float(test_loss),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        }, f, indent=2)
    print(f"Saved model + plots to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()
