"""
Synthetic credit-scoring dataset generator.

Creates a realistic financial dataset for predicting creditworthiness.
Features mirror real credit-bureau data: income, debts, payment history,
employment, credit history length, number of open accounts, etc.

The target `creditworthy` is generated from a hidden risk function plus noise,
so models must learn from interacting features rather than a trivial rule.
"""

import numpy as np
import pandas as pd


def generate_credit_dataset(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    age = rng.integers(21, 70, size=n_samples)
    annual_income = rng.lognormal(mean=10.8, sigma=0.55, size=n_samples).round(2)
    annual_income = np.clip(annual_income, 12_000, 350_000)

    employment_years = np.clip(
        (age - 21) * rng.beta(2, 2, size=n_samples), 0, 40
    ).round(1)

    monthly_debt = (annual_income / 12) * rng.beta(2, 5, size=n_samples)
    monthly_debt = monthly_debt.round(2)

    debt_to_income = (monthly_debt * 12) / annual_income

    credit_history_years = np.clip(
        (age - 18) * rng.beta(3, 2, size=n_samples), 0, 50
    ).round(1)

    num_open_accounts = rng.integers(1, 15, size=n_samples)
    num_credit_inquiries = rng.poisson(lam=2.0, size=n_samples)

    late_payments_12m = rng.poisson(lam=0.6, size=n_samples)
    late_payments_24m = late_payments_12m + rng.poisson(lam=0.8, size=n_samples)

    credit_utilization = np.clip(rng.beta(2, 3, size=n_samples), 0, 1).round(3)

    has_mortgage = rng.binomial(1, 0.35, size=n_samples)
    has_bankruptcy = rng.binomial(1, 0.05, size=n_samples)

    education_levels = ["High School", "Bachelor", "Master", "PhD"]
    education = rng.choice(education_levels, size=n_samples, p=[0.35, 0.45, 0.15, 0.05])

    home_ownership = rng.choice(
        ["Rent", "Mortgage", "Own"], size=n_samples, p=[0.45, 0.35, 0.20]
    )

    # Hidden risk score — combines features non-linearly.
    risk = (
        -0.000008 * annual_income
        + 2.0 * debt_to_income
        + 0.35 * late_payments_24m
        + 1.5 * credit_utilization
        + 0.20 * num_credit_inquiries
        - 0.04 * credit_history_years
        - 0.03 * employment_years
        + 1.8 * has_bankruptcy
        - 0.4 * (education == "Master").astype(int)
        - 0.6 * (education == "PhD").astype(int)
        + rng.normal(0, 0.6, size=n_samples)
    )

    # Convert risk to probability of being creditworthy (low risk = creditworthy).
    prob_creditworthy = 1 / (1 + np.exp(risk))
    creditworthy = (prob_creditworthy > 0.5).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "annual_income": annual_income,
            "employment_years": employment_years,
            "monthly_debt": monthly_debt,
            "debt_to_income_ratio": debt_to_income.round(4),
            "credit_history_years": credit_history_years,
            "num_open_accounts": num_open_accounts,
            "num_credit_inquiries": num_credit_inquiries,
            "late_payments_12m": late_payments_12m,
            "late_payments_24m": late_payments_24m,
            "credit_utilization": credit_utilization,
            "has_mortgage": has_mortgage,
            "has_bankruptcy": has_bankruptcy,
            "education": education,
            "home_ownership": home_ownership,
            "creditworthy": creditworthy,
        }
    )
    return df


if __name__ == "__main__":
    df = generate_credit_dataset(n_samples=5000)
    out_path = "credit_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(f"Class balance: {df['creditworthy'].value_counts(normalize=True).to_dict()}")
    print(df.head())
