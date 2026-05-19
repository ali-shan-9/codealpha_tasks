"""
Disease dataset loaders.

Loaders for three classic medical-classification problems:
  - Breast Cancer Wisconsin (real, via sklearn)
  - Heart Disease (synthetic, Cleveland-style features)
  - Diabetes (synthetic, Pima-Indians-style features)

If a CSV at the conventional path is present (heart.csv / diabetes.csv from
UCI / Kaggle), it is loaded instead of the synthetic version.
"""

import os

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_breast_cancer_dataset() -> tuple[pd.DataFrame, pd.Series, str]:
    """Real Breast Cancer Wisconsin dataset (569 samples, 30 features)."""
    data = load_breast_cancer(as_frame=True)
    X = data.data
    # In sklearn this dataset: target=1 means BENIGN, 0 means MALIGNANT.
    # We flip so that target=1 means "has disease" (malignant), matching the
    # other two datasets where 1 means disease present.
    y = (data.target == 0).astype(int).rename("has_disease")
    return X, y, "breast_cancer"


def _synth_heart_disease(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Synthetic heart-disease data with Cleveland-style features:
    age, sex, cp (chest-pain type), trestbps, chol, fbs, restecg, thalach,
    exang, oldpeak, slope, ca, thal.
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(29, 78, size=n)
    sex = rng.binomial(1, 0.68, size=n)  # 1=male, more common in CHD
    cp = rng.choice([0, 1, 2, 3], size=n, p=[0.45, 0.20, 0.25, 0.10])
    trestbps = np.clip(rng.normal(130, 18, size=n), 90, 200).round(0)
    chol = np.clip(rng.normal(245, 50, size=n), 120, 564).round(0)
    fbs = rng.binomial(1, 0.15, size=n)
    restecg = rng.choice([0, 1, 2], size=n, p=[0.50, 0.45, 0.05])
    thalach = np.clip(rng.normal(150, 23, size=n), 70, 210).round(0)
    exang = rng.binomial(1, 0.33, size=n)
    oldpeak = np.clip(rng.exponential(1.0, size=n), 0, 6.2).round(1)
    slope = rng.choice([0, 1, 2], size=n, p=[0.20, 0.45, 0.35])
    ca = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.55, 0.20, 0.15, 0.08, 0.02])
    thal = rng.choice([0, 1, 2, 3], size=n, p=[0.02, 0.55, 0.05, 0.38])

    # Hidden risk function — combines features with realistic weights.
    risk = (
        0.04 * (age - 50)
        + 0.6 * sex
        + 0.45 * cp
        + 0.015 * (trestbps - 130)
        + 0.005 * (chol - 240)
        + 0.5 * fbs
        - 0.03 * (thalach - 150)
        + 0.9 * exang
        + 0.5 * oldpeak
        - 0.25 * (slope - 1)
        + 0.55 * ca
        + 0.35 * (thal == 3)
        + rng.normal(0, 0.8, size=n)
    )
    # Threshold tuned so positive class is ~50% (matches real Cleveland data).
    target = (risk > np.median(risk)).astype(int)

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        "target": target,
    })
    return df


def load_heart_disease_dataset(csv_path: str = "heart.csv") -> tuple[pd.DataFrame, pd.Series, str]:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded heart.csv ({len(df)} rows)")
    else:
        print("heart.csv not found — generating synthetic Cleveland-style data")
        df = _synth_heart_disease(n=1000)
        df.to_csv(csv_path, index=False)
    target_col = "target" if "target" in df.columns else df.columns[-1]
    y = df[target_col].astype(int).rename("has_disease")
    X = df.drop(columns=[target_col])
    return X, y, "heart_disease"


def _synth_diabetes(n: int = 1000, seed: int = 7) -> pd.DataFrame:
    """Synthetic diabetes data with Pima-Indians-style features."""
    rng = np.random.default_rng(seed)
    pregnancies = rng.poisson(3.0, size=n)
    glucose = np.clip(rng.normal(120, 32, size=n), 40, 220).round(0)
    blood_pressure = np.clip(rng.normal(70, 15, size=n), 30, 130).round(0)
    skin_thickness = np.clip(rng.normal(22, 12, size=n), 0, 100).round(0)
    insulin = np.clip(rng.exponential(80, size=n), 0, 850).round(0)
    bmi = np.clip(rng.normal(32, 7, size=n), 14, 70).round(1)
    pedigree = np.clip(rng.exponential(0.5, size=n), 0.05, 2.5).round(3)
    age = rng.integers(21, 81, size=n)

    risk = (
        0.035 * (glucose - 110)
        + 0.02 * pregnancies
        + 0.04 * (bmi - 28)
        + 0.7 * pedigree
        + 0.025 * (age - 35)
        + 0.005 * (blood_pressure - 70)
        + 0.005 * (insulin - 80) / 50
        + rng.normal(0, 0.7, size=n)
    )
    outcome = (risk > 0.6).astype(int)

    df = pd.DataFrame({
        "pregnancies": pregnancies, "glucose": glucose,
        "blood_pressure": blood_pressure, "skin_thickness": skin_thickness,
        "insulin": insulin, "bmi": bmi, "diabetes_pedigree": pedigree,
        "age": age, "outcome": outcome,
    })
    return df


def load_diabetes_dataset(csv_path: str = "diabetes.csv") -> tuple[pd.DataFrame, pd.Series, str]:
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded diabetes.csv ({len(df)} rows)")
    else:
        print("diabetes.csv not found — generating synthetic Pima-style data")
        df = _synth_diabetes(n=1000)
        df.to_csv(csv_path, index=False)
    target_col = "outcome" if "outcome" in df.columns else \
                 "Outcome" if "Outcome" in df.columns else df.columns[-1]
    y = df[target_col].astype(int).rename("has_disease")
    X = df.drop(columns=[target_col])
    return X, y, "diabetes"


DATASETS = {
    "breast_cancer": load_breast_cancer_dataset,
    "heart_disease": load_heart_disease_dataset,
    "diabetes": load_diabetes_dataset,
}
