"""
Synthetic emotional speech generator.

Generates short audio clips with distinct acoustic signatures per emotion class.
Each class has dramatically different spectral content (different harmonic
stacks, formant peaks, amplitude modulation, and noise mix) so that MFCC-based
classifiers can learn to separate them.

Real datasets are far richer — this is for pipeline validation only.
For real training, point train.py at a RAVDESS audio directory.

Emotion design (each emotion has a unique spectral fingerprint):
    neutral:  mid pitch + balanced formants, steady envelope, mild noise
    calm:     low pitch + dark formants, slow smooth envelope, very clean
    happy:    high pitch + bright formants, fast tremolo, modest noise
    sad:      very low pitch + dark formants, slow envelope, breathy
    angry:    mid-high pitch + harsh broad spectrum, sharp attack, loud noise
    fearful:  high pitch + strong vibrato, mid formants, moderate noise
"""

import os

import numpy as np
import soundfile as sf

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful"]
SAMPLE_RATE = 22050
DURATION = 2.5  # seconds per clip


# Each profile specifies a distinct acoustic signature.
PROFILES = {
    "neutral": {
        "f0_range": (130, 150),
        "harmonics": [(1.0, 1.0), (2.0, 0.5), (3.0, 0.3), (4.0, 0.2)],
        "formant_boosts": [(800, 1.0), (1400, 0.8), (2400, 0.5)],
        "vibrato_hz": 0.0, "vibrato_depth": 0.0,
        "tremolo_hz": 0.0, "tremolo_depth": 0.0,
        "attack": 0.08, "release": 0.15,
        "noise_level": 0.03, "gain": 0.6,
    },
    "calm": {
        "f0_range": (100, 120),
        "harmonics": [(1.0, 1.0), (2.0, 0.4), (3.0, 0.15)],  # darker
        "formant_boosts": [(500, 1.0), (1000, 0.6)],
        "vibrato_hz": 0.0, "vibrato_depth": 0.0,
        "tremolo_hz": 1.5, "tremolo_depth": 0.05,
        "attack": 0.20, "release": 0.30,
        "noise_level": 0.01, "gain": 0.4,
    },
    "happy": {
        "f0_range": (220, 260),
        # Lots of upper harmonics → bright spectrum.
        "harmonics": [(1.0, 0.8), (2.0, 1.0), (3.0, 0.8), (4.0, 0.7), (5.0, 0.5), (6.0, 0.4)],
        "formant_boosts": [(1800, 1.0), (3000, 0.8), (4000, 0.6)],
        "vibrato_hz": 0.0, "vibrato_depth": 0.0,
        "tremolo_hz": 7.0, "tremolo_depth": 0.30,
        "attack": 0.03, "release": 0.10,
        "noise_level": 0.04, "gain": 0.7,
    },
    "sad": {
        "f0_range": (80, 95),
        "harmonics": [(1.0, 1.0), (2.0, 0.25)],  # very dark
        "formant_boosts": [(400, 1.0), (700, 0.4)],
        "vibrato_hz": 0.0, "vibrato_depth": 0.0,
        "tremolo_hz": 0.8, "tremolo_depth": 0.10,
        "attack": 0.30, "release": 0.40,
        "noise_level": 0.05, "gain": 0.35,  # breathy
    },
    "angry": {
        "f0_range": (160, 190),
        # Harsh — odd harmonics dominant, broad spectrum.
        "harmonics": [(1.0, 1.0), (2.0, 0.7), (3.0, 1.0), (4.0, 0.6), (5.0, 0.9), (7.0, 0.7)],
        "formant_boosts": [(1200, 1.0), (2500, 1.0), (4500, 0.9)],
        "vibrato_hz": 0.0, "vibrato_depth": 0.0,
        "tremolo_hz": 10.0, "tremolo_depth": 0.40,
        "attack": 0.005, "release": 0.05,
        "noise_level": 0.18, "gain": 1.0,  # loud + noisy
    },
    "fearful": {
        "f0_range": (180, 210),
        "harmonics": [(1.0, 1.0), (2.0, 0.6), (3.0, 0.5), (4.0, 0.4)],
        "formant_boosts": [(1500, 1.0), (2200, 0.7)],
        "vibrato_hz": 8.0, "vibrato_depth": 0.12,  # strong vibrato
        "tremolo_hz": 5.0, "tremolo_depth": 0.20,
        "attack": 0.05, "release": 0.15,
        "noise_level": 0.08, "gain": 0.5,
    },
}


def _resonance(freq: float, peaks: list[tuple[float, float]]) -> float:
    """Multiply each peak resonance into a gain at this frequency."""
    gain = 0.15  # spectral floor
    for fc, peak_gain in peaks:
        bw = max(fc * 0.25, 150)  # wider bandwidth → broader peak
        gain += peak_gain / (1.0 + ((freq - fc) / bw) ** 2)
    return gain


def generate_clip(emotion: str, seed: int = None) -> np.ndarray:
    if seed is not None:
        np.random.seed(seed)
    p = PROFILES[emotion]
    n = int(DURATION * SAMPLE_RATE)
    t = np.linspace(0, DURATION, n, endpoint=False)

    f0 = np.random.uniform(*p["f0_range"])
    if p["vibrato_hz"] > 0:
        f0_t = f0 * (1 + p["vibrato_depth"] * np.sin(2 * np.pi * p["vibrato_hz"] * t))
    else:
        f0_t = np.full_like(t, f0)
    phase = 2 * np.pi * np.cumsum(f0_t) / SAMPLE_RATE

    # Build harmonic stack, weighted by formant resonance at each harmonic.
    signal = np.zeros_like(t)
    for h_mult, h_amp in p["harmonics"]:
        h_freq = h_mult * f0
        amp = h_amp * _resonance(h_freq, p["formant_boosts"])
        signal += amp * np.sin(h_mult * phase + np.random.uniform(0, 2 * np.pi))

    # Amplitude envelope (attack/sustain/release + optional tremolo).
    env = np.ones_like(t)
    atk = int(p["attack"] * SAMPLE_RATE)
    rel = int(p["release"] * SAMPLE_RATE)
    if atk > 0:
        env[:atk] = np.linspace(0, 1, atk)
    if rel > 0:
        env[-rel:] = np.linspace(1, 0, rel)
    if p["tremolo_hz"] > 0:
        env *= 1 + p["tremolo_depth"] * np.sin(2 * np.pi * p["tremolo_hz"] * t)
    signal = signal * env

    # Filtered noise — coloured by the same resonance profile as the voice.
    noise = np.random.randn(n)
    # Cheap spectral shaping: pre-emphasize by mixing two filtered copies.
    if p["noise_level"] > 0:
        # Add band-emphasized noise at the highest formant frequency.
        top_formant = max(fc for fc, _ in p["formant_boosts"])
        carrier = np.sin(2 * np.pi * top_formant * t)
        coloured = noise + 0.3 * noise * carrier
        signal = signal + p["noise_level"] * coloured

    # Apply class-specific gain BEFORE normalization so loudness varies.
    signal = signal * p["gain"]
    # Soft normalize to prevent clipping but preserve relative loudness via gain.
    peak = np.max(np.abs(signal))
    if peak > 0.95:
        signal = signal / peak * 0.95
    return signal.astype(np.float32)


def build_dataset(out_dir: str, samples_per_emotion: int = 120) -> None:
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for emotion in EMOTIONS:
        emo_dir = os.path.join(out_dir, emotion)
        os.makedirs(emo_dir, exist_ok=True)
        for i in range(samples_per_emotion):
            clip = generate_clip(emotion, seed=total * 7 + 13)
            fname = f"{emotion}_{i:03d}.wav"
            sf.write(os.path.join(emo_dir, fname), clip, SAMPLE_RATE)
            total += 1
    print(f"Wrote {total} clips ({samples_per_emotion} per emotion) to {out_dir}")


if __name__ == "__main__":
    build_dataset("synthetic_audio", samples_per_emotion=120)
