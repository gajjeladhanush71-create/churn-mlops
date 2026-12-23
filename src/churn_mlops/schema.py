"""Data contract for the customer-churn dataset.

Keeping the schema in one place means data generation, validation, training and
inference all agree on column names, ranges and allowed categories.
"""

from __future__ import annotations

ID_COLUMN = "customer_id"
TARGET_COLUMN = "churned"

NUMERIC_FEATURES: list[str] = [
    "age",
    "tenure_months",
    "monthly_spend",
    "avg_monthly_usage_hours",
    "support_tickets",
    "late_payments",
    "num_products",
    "satisfaction_score",
    "last_login_days",
]

CATEGORICAL_FEATURES: list[str] = [
    "contract_type",
    "payment_method",
    "internet_service",
    "has_tech_support",
    "is_autopay",
]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS: list[str] = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]

# Inclusive valid ranges for numeric features.
NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "age": (18, 85),
    "tenure_months": (0, 72),
    "monthly_spend": (0, 1000),
    "avg_monthly_usage_hours": (0, 200),
    "support_tickets": (0, 20),
    "late_payments": (0, 20),
    "num_products": (1, 10),
    "satisfaction_score": (1, 5),
    "last_login_days": (0, 365),
}

# Features that may legitimately be missing and are imputed inside the model pipeline.
NULLABLE_NUMERIC: frozenset[str] = frozenset({"age", "monthly_spend", "satisfaction_score"})

# These numeric features must have whole-number values when present.
INTEGER_NUMERIC: frozenset[str] = frozenset(
    {
        "tenure_months",
        "support_tickets",
        "late_payments",
        "num_products",
        "last_login_days",
    }
)

CATEGORY_VALUES: dict[str, list[str]] = {
    "contract_type": ["month_to_month", "one_year", "two_year"],
    "payment_method": ["electronic_check", "credit_card", "bank_transfer", "mailed_check"],
    "internet_service": ["dsl", "fiber_optic", "none"],
    "has_tech_support": ["Yes", "No"],
    "is_autopay": ["Yes", "No"],
}
