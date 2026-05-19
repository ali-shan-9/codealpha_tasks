"""
Train disease-prediction classifiers across three datasets and four algorithms.

Datasets:  breast_cancer (real, sklearn), heart_disease (synth/CSV),
           diabetes (synth/CSV).
Models:    Logistic Regression, Random Forest, SVM, XGBoost.

Metrics:   Precision, Recall, F1, ROC-AUC.

Saves:     - per-dataset best model
           - confusion matrix + ROC curves
           - feature-importance plots
           - aggregated comparison table
"""

import argparse
import json
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend; safe with multi-threaded fitters
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from data_loader import DATASETS

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
ARTIFACTS_DIR = "artifacts"


def build_models() -> dict:
    """Each value is a sklearn-compatible estimator. SVM/LogReg need scaling."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(C=1.0, kernel="rbf", probability=True,
                        random_state=RANDOM_STATE)),
        ]),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def evaluate(model, X_test, y_test, name: str) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def plot_confusion_grid(fitted, X_test, y_test, out_path: str):
    n = len(fitted)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, m) in zip(axes, fitted.items()):
        cm = confusion_matrix(y_test, m.predict(X_test))
        ConfusionMatrixDisplay(cm, display_labels=["No", "Yes"]).plot(
            ax=ax, cmap="Blues", colorbar=False
        )
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_roc_grid(fitted, X_test, y_test, out_path: str):
    plt.figure(figsize=(7, 6))
    for name, m in fitted.items():
        proba = m.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves"); plt.legend(loc="lower right"); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_feature_importance(model, feature_names, name: str, out_path: str):
    estimator = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    if hasattr(estimator, "feature_importances_"):
        imp = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        imp = np.abs(estimator.coef_[0])
    else:
        return
    top = pd.Series(imp, index=feature_names).sort_values(ascending=True).tail(15)
    plt.figure(figsize=(8, 6))
    top.plot(kind="barh", color="steelblue")
    plt.title(f"Top features — {name}")
    plt.xlabel("Importance"); plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def run_dataset(name: str, loader, out_dir: str) -> dict:
    print(f"\n{'='*60}\nDataset: {name}\n{'='*60}")
    X, y, _ = loader()
    print(f"Shape: {X.shape} | Class balance: {dict(y.value_counts(normalize=True).round(3))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    fitted = {}
    rows = []
    for model_name, model in build_models().items():
        model.fit(X_train, y_train)
        m = evaluate(model, X_test, y_test, model_name)
        rows.append(m)
        fitted[model_name] = model
        print(f"  {model_name:20s}  P={m['precision']:.3f}  R={m['recall']:.3f}  "
              f"F1={m['f1']:.3f}  AUC={m['roc_auc']:.3f}")

    df_results = pd.DataFrame(rows).set_index("model").round(4)
    df_results.to_csv(os.path.join(out_dir, f"{name}_metrics.csv"))

    # Show classification report from the best model.
    best_name = df_results["roc_auc"].idxmax()
    best_model = fitted[best_name]
    print(f"\n  Best: {best_name} (AUC={df_results.loc[best_name, 'roc_auc']:.4f})")
    print(classification_report(y_test, best_model.predict(X_test),
                                target_names=["No disease", "Has disease"],
                                zero_division=0))

    plot_confusion_grid(fitted, X_test, y_test,
                        os.path.join(out_dir, f"{name}_confusion.png"))
    plot_roc_grid(fitted, X_test, y_test,
                  os.path.join(out_dir, f"{name}_roc.png"))
    plot_feature_importance(best_model, X.columns.tolist(), best_name,
                            os.path.join(out_dir, f"{name}_feature_importance.png"))

    joblib.dump(best_model, os.path.join(out_dir, f"{name}_best_model.joblib"))
    return {
        "dataset": name,
        "best_model": best_name,
        "best_roc_auc": float(df_results.loc[best_name, "roc_auc"]),
        "best_f1": float(df_results.loc[best_name, "f1"]),
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()))
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    sns.set_style("whitegrid")

    summary = []
    for name in args.datasets:
        summary.append(run_dataset(name, DATASETS[name], ARTIFACTS_DIR))

    print(f"\n{'='*60}\nFinal Summary\n{'='*60}")
    df = pd.DataFrame(summary).set_index("dataset")
    print(df)
    df.to_csv(os.path.join(ARTIFACTS_DIR, "summary.csv"))
    with open(os.path.join(ARTIFACTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
