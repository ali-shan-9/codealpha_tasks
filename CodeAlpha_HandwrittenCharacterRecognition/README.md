# CodeAlpha — Task 3: Handwritten Character Recognition

Identifies handwritten digits using a **Convolutional Neural Network (CNN)** on the **MNIST** dataset. The same pipeline extends directly to EMNIST (letters) by swapping the data loader.

## Project Structure

```
CodeAlpha_HandwrittenCharacterRecognition/
├── model.py            # CNN architectures (simple + deep variant)
├── train.py            # MNIST loader + training pipeline
├── predict.py          # Inference on an image file or random MNIST sample
├── requirements.txt
├── README.md
└── artifacts/          # Trained model + plots (generated after training)
```

## Approach

1. **Dataset** — MNIST: 60,000 training + 10,000 test grayscale images (28×28), 10 digit classes. Loaded via `keras.datasets.mnist` (no manual download).
2. **Preprocessing** — Pixel values normalized to `[0, 1]`, channel dim added → shape `(28, 28, 1)`.
3. **Model** — Deep CNN: 2 Conv blocks (32→64 filters, with BatchNorm + MaxPool + Dropout) → Dense(256) + Dropout → softmax(10). ~330k parameters.
4. **Training** — Adam, sparse-categorical crossentropy, EarlyStopping + ReduceLROnPlateau. Optional augmentation (rotation, shift, zoom) for robustness.
5. **Evaluation** — Test accuracy + full per-digit precision/recall/F1, confusion matrix, sample predictions, misclassification gallery.

## Running

```bash
pip install -r requirements.txt

# Standard training (deep CNN, 15 epochs):
python train.py

# Lighter CNN baseline:
python train.py --model cnn --epochs 10

# With augmentation (more robust to skew/rotation):
python train.py --augment --epochs 25

# Predict on a random MNIST test sample of digit 7:
python predict.py --mnist-sample 7

# Predict on your own image (will auto-invert + resize):
python predict.py path/to/your_digit.png
```

## Outputs (`artifacts/`)

- `mnist_model.keras` — trained CNN
- `training_history.png` — loss + accuracy curves
- `confusion_matrix.png` — 10×10 confusion matrix
- `sample_predictions.png` — 24 random predictions (green=correct, red=wrong)
- `misclassifications.png` — gallery of failure cases (useful for error analysis)
- `summary.json` — final test accuracy + config

## Extending to EMNIST (letters / characters)

Swap the data loader in `train.py`:

```python
import tensorflow_datasets as tfds
ds_train, ds_test = tfds.load("emnist/letters", split=["train", "test"], ...)
```

Update `n_classes` (EMNIST/letters: 26, EMNIST/balanced: 47). Model architecture is unchanged.

## Extending to Words / Sentences (CRNN)

For full word or sentence recognition, replace the dense head with a CNN → BiLSTM → CTC loss stack:

```
CNN feature extractor (per-column features)
        ↓
BiLSTM (sequence model)
        ↓
CTC loss (no need to pre-segment characters)
```

Datasets: IAM Handwriting Database, RIMES.
