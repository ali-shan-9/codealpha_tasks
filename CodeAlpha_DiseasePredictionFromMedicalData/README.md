# CodeAlpha — Task 4: Disease Prediction from Medical Data

Predicts the likelihood of disease from structured medical features using classification (SVM, Logistic Regression, Random Forest, XGBoost). Three diseases are covered side-by-side.

## Project Structure

```
CodeAlpha_DiseasePredictionFromMedicalData/
├── data_loader.py    # Loads Breast Cancer (real) + Heart + Diabetes (synth/CSV)
├── train.py          # Trains all 4 models on all 3 diseases, compares
├── predict.py        # Single-patient prediction
├── requirements.txt
├── README.md
└── artifacts/        # Per-disease metrics, plots, saved best models
```

## Datasets

| Disease | Source | Samples | Features | Notes |
|---|---|---|---|---|
| **Breast Cancer** | `sklearn.datasets.load_breast_cancer` (real, Wisconsin Diagnostic) | 569 | 30 | Target flipped so 1 = malignant (has disease) |
| **Heart Disease** | Synthetic Cleveland-style OR your `heart.csv` (UCI / Kaggle) | 1,000 | 13 | Features: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal |
| **Diabetes** | Synthetic Pima-Indians-style OR your `diabetes.csv` (Kaggle) | 1,000 | 8 | Features: pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age |

Drop `heart.csv` / `diabetes.csv` in this folder and the loader picks them up automatically; otherwise it generates a synthetic dataset on first run.

## Algorithms

- **Logistic Regression** — interpretable linear baseline (scaled features)
- **Random Forest** — non-linear ensemble, 300 trees
- **SVM (RBF kernel)** — non-linear with probability calibration
- **XGBoost** — gradient-boosted trees, robust on tabular medical data

All models trained with the same train/test split (80/20, stratified) per dataset.

## Metrics

For each (dataset × model) combination:
- **Precision** — Of patients flagged as having the disease, how many actually do
- **Recall (Sensitivity)** — Of patients with the disease, how many we caught (clinically most important)
- **F1-Score** — Harmonic mean
- **ROC-AUC** — Threshold-independent discrimination

## Running

```bash
pip install -r requirements.txt

# Train all 4 models on all 3 diseases (default):
python train.py

# Train on a subset:
python train.py --datasets breast_cancer heart_disease

# Predict for the median patient of a dataset:
python predict.py --dataset breast_cancer

# Predict for a custom patient (any subset of features; rest filled with medians):
python predict.py --dataset heart_disease --features "age=58,sex=1,cp=2,thalach=130,exang=1,oldpeak=2.5,ca=2"
```

## Outputs (`artifacts/`)

For each dataset `<name>`:
- `<name>_metrics.csv` — per-model precision/recall/F1/AUC
- `<name>_confusion.png` — confusion matrices for all 4 models
- `<name>_roc.png` — overlaid ROC curves
- `<name>_feature_importance.png` — top features driving the best model
- `<name>_best_model.joblib` — pickled pipeline ready for inference

Plus:
- `summary.csv` / `summary.json` — best model + AUC per disease

## Clinical Caveats

- The **heart** and **diabetes** synthetic datasets use plausible feature distributions and reasonable hidden risk functions, but they are **not real clinical data**. Synthetic results validate the pipeline; real-world deployment requires real datasets (UCI Heart Disease, Pima Indians Diabetes, etc.).
- High recall is typically prioritized for screening tools — missing a sick patient (false negative) is worse than over-testing a healthy one. Consider tuning the decision threshold below 0.5 for high-sensitivity screening.
