# CodeAlpha — Task 2: Emotion Recognition from Speech

Recognizes human emotions (happy, sad, angry, fearful, calm, neutral) from speech audio using **MFCC features** and a **CNN / CRNN (CNN+LSTM)** deep-learning model.

## Project Structure

```
CodeAlpha_EmotionRecognitionFromSpeech/
├── synthetic_speech.py     # Generates synthetic emotional audio (pipeline demo)
├── feature_extraction.py   # MFCC + delta + chroma + mel-spec extraction
├── model.py                # CNN and CRNN (CNN+LSTM) architectures
├── train.py                # Full training pipeline
├── predict.py              # Inference on a single .wav file
├── requirements.txt
├── README.md
├── synthetic_audio/        # Generated dataset (folder-per-emotion .wav files)
└── artifacts/              # Trained model, plots, label encoder
```

## Approach

1. **Audio loading** — librosa, mono, 22.05 kHz, 3-second clips.
2. **Feature extraction** — 40 MFCC coefficients per frame, padded/truncated to 130 frames. Shape: `(40, 130, 1)`.
3. **Normalization** — per-feature zero-mean / unit-variance from training set.
4. **Model** — CRNN (default): 3 Conv2D + BatchNorm + MaxPool blocks → LSTM(64) → Dense(64) → softmax. CNN-only variant also available.
5. **Training** — Adam, sparse-categorical crossentropy, EarlyStopping + ReduceLROnPlateau.
6. **Evaluation** — accuracy, full classification report (precision/recall/F1 per emotion), confusion matrix.

## Running

```bash
pip install -r requirements.txt

# Train on auto-generated synthetic data (first run creates ~480 clips):
python train.py

# Or train on RAVDESS / TESS / folder-per-emotion data:
python train.py --data-dir path/to/audio --model crnn --epochs 60

# Predict on a single clip:
python predict.py synthetic_audio/happy/happy_005.wav
```

## Using Real Datasets

### RAVDESS
Download from [zenodo.org/record/1188976](https://zenodo.org/record/1188976) (Audio_Speech_Actors_01-24.zip). Extract anywhere, then:

```bash
python train.py --data-dir Audio_Speech_Actors_01-24
```

`train.py` automatically parses RAVDESS filename codes (`03-01-EE-...wav` → emotion ID).

### TESS / Folder-per-emotion data
Any directory structured as `data/<emotion>/*.wav` works out of the box.

## Why a Synthetic Demo Dataset?

Real speech-emotion datasets (RAVDESS ~200 MB, TESS ~1 GB) require external downloads and licensing acknowledgements. The `synthetic_speech.py` module generates ~480 short clips with **distinct acoustic signatures per emotion** — different F0 ranges, formants, vibrato, energy modulation, and noise — so the pipeline can be demonstrated end-to-end. For real-world accuracy, swap in RAVDESS using the `--data-dir` flag.

## Outputs

After running `train.py`, check `artifacts/`:

- `emotion_model.keras` — trained model (load with `tf.keras.models.load_model`)
- `label_encoder.joblib` — emotion label encoder
- `feature_mean.npy`, `feature_std.npy` — normalization stats (needed for inference)
- `training_history.png` — loss + accuracy curves
- `confusion_matrix.png` — per-emotion confusion matrix
- `summary.json` — test accuracy + class list
