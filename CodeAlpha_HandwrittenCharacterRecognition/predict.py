"""
Predict the digit in a 28x28 grayscale image (or auto-preprocess any image).

Usage:
    python predict.py path/to/digit.png
    python predict.py --mnist-sample 7    # predict a random test sample of digit 7
"""

import argparse
import os

import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model

ARTIFACTS_DIR = "artifacts"


def preprocess_image(path: str) -> np.ndarray:
    """Load an image, convert to MNIST format (28x28 grayscale, white digit on black)."""
    img = Image.open(path).convert("L")
    # MNIST has white digit on black background. If image is dark digit on
    # light background, invert.
    arr = np.array(img)
    if arr.mean() > 127:
        img = ImageOps.invert(img)
    img = img.resize((28, 28), Image.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    return arr[np.newaxis, ..., np.newaxis]


def predict_image(path: str):
    model = load_model(os.path.join(ARTIFACTS_DIR, "mnist_model.keras"))
    x = preprocess_image(path)
    proba = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(proba))
    print(f"\nImage: {path}")
    print(f"Predicted digit: {pred} ({proba[pred]:.1%} confidence)")
    print("\nTop 3:")
    for d in np.argsort(proba)[::-1][:3]:
        print(f"  {d}: {proba[d]:.3f}")
    return pred, proba


def predict_mnist_sample(digit: int):
    """Pull a random test sample of `digit` from MNIST and predict it."""
    model = load_model(os.path.join(ARTIFACTS_DIR, "mnist_model.keras"))
    (_, _), (X_test, y_test) = mnist.load_data()
    candidates = np.where(y_test == digit)[0]
    if len(candidates) == 0:
        raise ValueError(f"No test sample of digit {digit}")
    idx = int(np.random.choice(candidates))
    x = X_test[idx].astype("float32") / 255.0
    x = x[np.newaxis, ..., np.newaxis]
    proba = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(proba))
    print(f"\nMNIST test idx {idx} (true digit: {digit})")
    print(f"Predicted: {pred} ({proba[pred]:.1%} confidence)")
    return pred, proba


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", help="Path to image file")
    parser.add_argument("--mnist-sample", type=int, default=None,
                        help="Predict a random MNIST test sample of this digit (0-9)")
    args = parser.parse_args()

    if args.mnist_sample is not None:
        predict_mnist_sample(args.mnist_sample)
    elif args.image:
        predict_image(args.image)
    else:
        parser.error("Provide an image path or --mnist-sample <digit>.")
