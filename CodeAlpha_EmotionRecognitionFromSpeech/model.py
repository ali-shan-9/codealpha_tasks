"""
Model architectures for speech emotion recognition.

- build_mlp:      Dense network over aggregated 1-D audio features
                  (MFCC means/stds + chroma + mel + ZCR + RMS).
                  Best for small datasets — used as default.
- build_cnn:      2D CNN over MFCC spectrograms.
- build_cnn_lstm: CRNN — CNN feature extractor followed by an LSTM
                  to model temporal dynamics of prosody.
                  Best for large real datasets (RAVDESS/TESS).
"""

from tensorflow.keras import layers, models, regularizers


def build_mlp(input_dim: int, n_classes: int):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(inp)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inp, out, name="emotion_mlp")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_cnn(input_shape, n_classes: int):
    """Pure CNN over MFCC matrix (treated as a 2D image)."""
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inp, out, name="emotion_cnn")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_cnn_lstm(input_shape, n_classes: int):
    """CRNN: CNN feature extractor + LSTM temporal model."""
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    # Collapse frequency axis, keep time axis for LSTM.
    # input_shape = (n_mfcc, max_frames, 1) -> after 2 pools: (n_mfcc/4, max_frames/4, 64)
    shape = x.shape
    x = layers.Reshape((shape[2], shape[1] * shape[3]))(x)
    x = layers.LSTM(64, return_sequences=False)(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    model = models.Model(inp, out, name="emotion_crnn")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model
