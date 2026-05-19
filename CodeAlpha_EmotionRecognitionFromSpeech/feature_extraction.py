"""
Audio feature extraction for speech emotion recognition.

Extracts MFCCs (Mel-Frequency Cepstral Coefficients) — the standard
front-end for speech tasks — plus delta MFCCs and a few complementary
features (chroma, mel-spectrogram statistics) to capture both
spectral envelope and prosodic information.
"""

import numpy as np
import librosa

SAMPLE_RATE = 22050
N_MFCC = 40
MAX_FRAMES = 130  # ~3 sec at default hop_length=512


def extract_mfcc_sequence(file_path: str,
                          sr: int = SAMPLE_RATE,
                          n_mfcc: int = N_MFCC,
                          max_frames: int = MAX_FRAMES) -> np.ndarray:
    """Return an MFCC matrix of shape (n_mfcc, max_frames) — padded/truncated."""
    y, _ = librosa.load(file_path, sr=sr, duration=3.0)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    # Pad or truncate time axis to fixed length.
    if mfcc.shape[1] < max_frames:
        pad = max_frames - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode="constant")
    else:
        mfcc = mfcc[:, :max_frames]
    return mfcc.astype(np.float32)


def extract_aggregated_features(file_path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Return a 1-D feature vector aggregating MFCC, chroma, mel, contrast statistics."""
    y, _ = librosa.load(file_path, sr=sr, duration=3.0)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    delta = librosa.feature.delta(mfcc)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr)
    mel_db = librosa.power_to_db(mel)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    features = np.hstack(
        [
            mfcc.mean(axis=1), mfcc.std(axis=1),
            delta.mean(axis=1), delta.std(axis=1),
            chroma.mean(axis=1), chroma.std(axis=1),
            mel_db.mean(axis=1)[:64], mel_db.std(axis=1)[:64],
            contrast.mean(axis=1), contrast.std(axis=1),
            [zcr.mean(), zcr.std(), rms.mean(), rms.std()],
        ]
    )
    return features.astype(np.float32)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python feature_extraction.py <audio_file>")
        sys.exit(1)
    mfcc = extract_mfcc_sequence(sys.argv[1])
    agg = extract_aggregated_features(sys.argv[1])
    print(f"MFCC matrix shape: {mfcc.shape}")
    print(f"Aggregated vector length: {agg.shape[0]}")
