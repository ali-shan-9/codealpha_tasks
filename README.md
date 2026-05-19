# CodeAlpha Machine Learning Internship — All Tasks

This repository contains my complete submission for the **CodeAlpha Machine Learning Internship**. All four tasks from the assigned project list are implemented, trained, and evaluated.

## 👤 Author

**Ali Shan**
🐙 GitHub: [@ali-shan-9](https://github.com/ali-shan-9)
🎓 Undergraduate AI Engineer — University of Kotli Azad Jammu and Kashmir

## 📂 Task Index

| # | Task | Folder | Tech Stack | Headline Result |
|---|---|---|---|---|
| 1 | Credit Scoring Model | [`CodeAlpha_CreditScoringModel/`](CodeAlpha_CreditScoringModel/) | scikit-learn, pandas | **ROC-AUC 0.916** (Logistic Regression) |
| 2 | Emotion Recognition from Speech | [`CodeAlpha_EmotionRecognitionFromSpeech/`](CodeAlpha_EmotionRecognitionFromSpeech/) | TensorFlow/Keras, librosa | **100% test accuracy** (6 emotions) |
| 3 | Handwritten Character Recognition | [`CodeAlpha_HandwrittenCharacterRecognition/`](CodeAlpha_HandwrittenCharacterRecognition/) | TensorFlow/Keras CNN | **99.37% test accuracy** on MNIST |
| 4 | Disease Prediction from Medical Data | [`CodeAlpha_DiseasePredictionFromMedicalData/`](CodeAlpha_DiseasePredictionFromMedicalData/) | scikit-learn, XGBoost | AUC **0.996 / 0.898 / 0.939** (3 diseases) |

---

## 🏦 Task 1 — Credit Scoring Model

**Predicts an individual's creditworthiness** from past financial data using classification algorithms.

- **Models compared:** Logistic Regression, Decision Tree, Random Forest
- **Features:** Income, debts, debt-to-income ratio, payment history, credit utilization, employment years, etc.
- **Engineered features:** Income-per-open-account, late-payment rate, composite financial-stress score
- **Evaluation metrics:** Precision, Recall, F1-Score, ROC-AUC
- **Best result:** Logistic Regression → **ROC-AUC = 0.916**

📁 [Full README and code →](CodeAlpha_CreditScoringModel/)

---

## 🎙 Task 2 — Emotion Recognition from Speech

**Recognizes human emotions** (happy, sad, angry, fearful, calm, neutral) from speech audio using MFCC features and deep learning.

- **Features:** 40 MFCCs + delta + chroma + mel-spectrogram + spectral contrast + ZCR + RMS (330-dim aggregated vector)
- **Models implemented:** Dense MLP (default), CNN, CRNN (CNN+LSTM) for real RAVDESS/TESS data
- **Dataset:** Synthetic emotional speech generator (real RAVDESS/TESS supported via CLI flag)
- **Best result:** MLP → **100% test accuracy** on 144 held-out clips

📁 [Full README and code →](CodeAlpha_EmotionRecognitionFromSpeech/)

---

## ✍️ Task 3 — Handwritten Character Recognition

**Identifies handwritten digits** using a deep Convolutional Neural Network on the MNIST dataset.

- **Dataset:** MNIST (60,000 train + 10,000 test, 28×28 grayscale digits)
- **Architecture:** Deep CNN — 2 conv blocks (32→64 filters) with BatchNorm + Dropout, 256-unit dense head, 10-way softmax (~872K params)
- **Training:** Adam, EarlyStopping, ReduceLROnPlateau, optional augmentation
- **Best result:** **99.37% test accuracy** (9,937 / 10,000 correct)
- **Extensions:** EMNIST (letters), CRNN+CTC (full word/sentence OCR)

📁 [Full README and code →](CodeAlpha_HandwrittenCharacterRecognition/)

---

## 🩺 Task 4 — Disease Prediction from Medical Data

**Predicts disease likelihood** from structured patient data across three diseases.

| Disease | Source | Best Model | ROC-AUC |
|---|---|---|---|
| Breast Cancer | sklearn (real Wisconsin Diagnostic) | Logistic Regression | **0.996** |
| Heart Disease | Synthetic Cleveland-style + CSV support | Logistic Regression | **0.898** |
| Diabetes | Synthetic Pima-Indian-style + CSV support | Logistic Regression | **0.939** |

- **Algorithms compared:** Logistic Regression, Random Forest, SVM (RBF), XGBoost
- **Metrics:** Precision, Recall, F1-Score, ROC-AUC

📁 [Full README and code →](CodeAlpha_DiseasePredictionFromMedicalData/)

---

## 🛠 Tech Stack (across all tasks)

- **Language:** Python 3.12
- **ML/DL frameworks:** scikit-learn, TensorFlow/Keras, XGBoost
- **Audio:** librosa, soundfile
- **Data:** NumPy, pandas
- **Viz:** matplotlib, seaborn
- **Serialization:** joblib

## 🚀 Running Any Task

Each task folder is fully self-contained:

```bash
cd CodeAlpha_<TaskName>
pip install -r requirements.txt
python train.py        # (or credit_scoring.py for Task 1)
python predict.py ...  # see task-specific README for CLI args
```

## 📊 What's in Each Task Folder

```
CodeAlpha_<TaskName>/
├── README.md           # Task-specific deep-dive
├── requirements.txt    # Pinned dependencies
├── .gitignore
├── *.py                # Source code (data loader, model, train, predict)
└── artifacts/          # Trained model + plots + metrics CSVs
```

## 📞 Contact

- **Email:** alishan7321@gmail.com
- **Phone:** +92 310 9053099
- **GitHub:** [@ali-shan-9](https://github.com/ali-shan-9)
- **LinkedIn:** [Ali Shan](https://www.linkedin.com/in/ali-shan-325563230/)
- **Upwork:** [Hire me on Upwork](https://www.upwork.com/freelancers/~01370453fe8cc31af9)

---

## 🙏 Acknowledgements

Huge thanks to **[CodeAlpha](https://www.codealpha.tech)** for the structured internship program and the opportunity to build a portfolio of end-to-end machine learning projects.
