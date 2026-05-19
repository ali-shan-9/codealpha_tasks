"""
Credit Scoring Model — CodeAlpha Task 1.

Predicts an individual's creditworthiness using past financial data.
Compares Logistic Regression, Decision Tree, and Random Forest classifiers
using Precision, Recall, F1-Score, and ROC-AUC. Saves the best model.
"""

import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_generator import generate_credit_dataset

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
TARGET = "creditworthy"
ARTIFACTS_DIR = "artifacts"


def load_or_create_data(path: str = "credit_data.csv") -> pd.DataFrame:
    if os.path.exists(path):
        print(f"Loading existing dataset from {path}")
        return pd.read_csv(path)
    print(f"No dataset found - generating synthetic credit data -> {path}")
    df = generate_credit_dataset(n_samples=5000, random_state=RANDOM_STATE)
    df.to_csv(path, index=False)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Income-to-debt cushion: higher = healthier.
    df["income_per_open_account"] = df["annual_income"] / (df["num_open_accounts"] + 1)
    # Late-payment density relative to credit history.
    df["late_payment_rate"] = df["late_payments_24m"] / (df["credit_history_years"] + 1)
    # Composite stress indicator.
    df["financial_stress"] = (
        df["debt_to_income_ratio"] * 0.5
        + df["credit_utilization"] * 0.3
        + df["late_payment_rate"] * 0.2
    )
    return df


def build_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                categorical_features,
            ),
        ]
    )


def evaluate(model, X_test, y_test, name: str) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "model": name,
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["Not Creditworthy", "Creditworthy"]))
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    return metrics, y_pred, y_proba


def plot_confusion_matrices(results, X_test, y_test):
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, model) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        ConfusionMatrixDisplay(cm, display_labels=["Not CW", "CW"]).plot(
            ax=ax, cmap="Blues", colorbar=False
        )
        ax.set_title(name)
    plt.tight_layout()
    out = os.path.join(ARTIFACTS_DIR, "confusion_matrices.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_roc_curves(results, X_test, y_test):
    plt.figure(figsize=(7, 6))
    for name, model in results.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Credit Scoring Models")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    out = os.path.join(ARTIFACTS_DIR, "roc_curves.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_feature_importance(model, feature_names, name: str):
    if hasattr(model.named_steps["clf"], "feature_importances_"):
        importances = model.named_steps["clf"].feature_importances_
    elif hasattr(model.named_steps["clf"], "coef_"):
        importances = np.abs(model.named_steps["clf"].coef_[0])
    else:
        return
    top = pd.Series(importances, index=feature_names).sort_values(ascending=True).tail(15)
    plt.figure(figsize=(8, 6))
    top.plot(kind="barh", color="steelblue")
    plt.title(f"Top Features — {name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    out = os.path.join(ARTIFACTS_DIR, f"feature_importance_{name.lower().replace(' ', '_')}.png")
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    sns.set_style("whitegrid")

    df = load_or_create_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Class balance:\n{df[TARGET].value_counts(normalize=True)}")

    df = engineer_features(df)

    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    categorical_features = ["education", "home_ownership"]
    numeric_features = [c for c in X.columns if c not in categorical_features]

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }

    fitted = {}
    rows = []
    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        metrics, _, _ = evaluate(pipe, X_test, y_test, name)
        rows.append(metrics)
        fitted[name] = pipe

    results_df = pd.DataFrame(rows).set_index("model").round(4)
    print("\n=== Model Comparison ===")
    print(results_df)
    results_df.to_csv(os.path.join(ARTIFACTS_DIR, "model_comparison.csv"))

    plot_confusion_matrices(fitted, X_test, y_test)
    plot_roc_curves(fitted, X_test, y_test)

    # Feature names after preprocessing.
    feature_names = (
        numeric_features
        + list(
            fitted["Random Forest"]
            .named_steps["prep"]
            .named_transformers_["cat"]
            .get_feature_names_out(categorical_features)
        )
    )
    for name in fitted:
        plot_feature_importance(fitted[name], feature_names, name)

    best_name = results_df["roc_auc"].idxmax()
    best_model = fitted[best_name]
    model_path = os.path.join(ARTIFACTS_DIR, "best_credit_model.joblib")
    joblib.dump(best_model, model_path)
    print(f"\nBest model: {best_name} (ROC-AUC = {results_df.loc[best_name, 'roc_auc']:.4f})")
    print(f"Saved -> {model_path}")

    # Quick prediction demo on a fresh applicant.
    demo = pd.DataFrame([{
        "age": 35, "annual_income": 65000, "employment_years": 8.0,
        "monthly_debt": 1500, "debt_to_income_ratio": 0.277,
        "credit_history_years": 10.0, "num_open_accounts": 5,
        "num_credit_inquiries": 1, "late_payments_12m": 0,
        "late_payments_24m": 1, "credit_utilization": 0.25,
        "has_mortgage": 1, "has_bankruptcy": 0,
        "education": "Bachelor", "home_ownership": "Mortgage",
    }])
    demo = engineer_features(demo)
    proba = best_model.predict_proba(demo)[0, 1]
    print(f"\nDemo applicant probability of being creditworthy: {proba:.2%}")


if __name__ == "__main__":
    main()
