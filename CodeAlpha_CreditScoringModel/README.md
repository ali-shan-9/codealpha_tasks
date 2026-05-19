# CodeAlpha — Task 1: Credit Scoring Model

Predicts an individual's **creditworthiness** from past financial data using classification algorithms (Logistic Regression, Decision Tree, Random Forest) and evaluates them with **Precision, Recall, F1-Score, and ROC-AUC**.

## Project Structure

```
CodeAlpha_CreditScoringModel/
├── data_generator.py     # Generates a realistic synthetic credit dataset
├── credit_scoring.py     # Full ML pipeline: preprocessing → training → evaluation
├── requirements.txt      # Python dependencies
├── README.md
└── artifacts/            # Generated after running (plots, metrics, saved model)
```

## Features Used

Financial history features mirroring real credit-bureau data:

- **Income & employment:** `annual_income`, `employment_years`
- **Debt:** `monthly_debt`, `debt_to_income_ratio`
- **Payment history:** `late_payments_12m`, `late_payments_24m`
- **Credit profile:** `credit_history_years`, `num_open_accounts`, `num_credit_inquiries`, `credit_utilization`
- **Demographic / status:** `age`, `education`, `home_ownership`, `has_mortgage`, `has_bankruptcy`

### Engineered Features

- `income_per_open_account` — income cushion per credit line
- `late_payment_rate` — late payments per year of credit history
- `financial_stress` — weighted composite of DTI, utilization, and late-payment rate

## Running

```bash
pip install -r requirements.txt
python credit_scoring.py
```

The script will:

1. Generate `credit_data.csv` (5,000 synthetic applicants) on first run.
2. Preprocess (scale numeric, one-hot encode categorical).
3. Train and evaluate **Logistic Regression**, **Decision Tree**, **Random Forest**.
4. Print classification reports + ROC-AUC for each.
5. Save plots (confusion matrices, ROC curves, feature importance) and the best model to `artifacts/`.
6. Run a demo prediction on a sample applicant.

## Metrics Reported

| Metric    | What it tells us                                              |
|-----------|---------------------------------------------------------------|
| Precision | Of those predicted creditworthy, how many actually are        |
| Recall    | Of truly creditworthy applicants, how many we identified      |
| F1-Score  | Harmonic mean of precision and recall                         |
| ROC-AUC   | Discrimination across all classification thresholds           |

## Outputs

After running, check `artifacts/`:

- `model_comparison.csv` — side-by-side metrics
- `confusion_matrices.png` — per-model confusion matrices
- `roc_curves.png` — overlaid ROC curves
- `feature_importance_*.png` — top drivers per model
- `best_credit_model.joblib` — serialized best pipeline (ready for inference)
