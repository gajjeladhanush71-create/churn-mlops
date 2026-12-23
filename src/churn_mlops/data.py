"""Synthetic dataset generation and dataset helpers.

The dataset simulates a subscription business. Churn depends on contract type,
tenure, satisfaction, support experience, payment behaviour and engagement,
with realistic noise and a small amount of missing data. A configurable drift
weight creates shifted batches for monitoring and retraining demos.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    CATEGORY_VALUES,
    ID_COLUMN,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)
from .utils import utc_now_iso

_CONTRACT = CATEGORY_VALUES["contract_type"]
_PAYMENT = CATEGORY_VALUES["payment_method"]
_INTERNET = CATEGORY_VALUES["internet_service"]

_CONTRACT_EFFECT = {"month_to_month": 0.95, "one_year": 0.10, "two_year": -0.55}
_PAYMENT_EFFECT = {
    "electronic_check": 0.35,
    "credit_card": 0.0,
    "bank_transfer": -0.15,
    "mailed_check": 0.15,
}
_INTERNET_EFFECT = {"dsl": 0.0, "fiber_optic": 0.25, "none": -0.10}


def _interpolate_probs(base: list[float], target: list[float], weight: float) -> np.ndarray:
    probs = np.asarray(base, dtype=float) + (
        np.asarray(target, dtype=float) - np.asarray(base, dtype=float)
    ) * weight
    probs = np.clip(probs, 1e-6, None)
    return probs / probs.sum()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_churn_data(
    n_rows: int = 12_000,
    seed: int = 42,
    drift_weight: float = 0.0,
    id_prefix: str = "CUS",
) -> pd.DataFrame:
    """Generate a reproducible synthetic customer-churn dataset.

    ``drift_weight=0`` is the in-distribution reference, ``0.5`` is moderate
    drift and ``1.0`` is severe drift (shorter tenure, lower satisfaction,
    more month-to-month contracts, more support tickets, etc.).
    """
    if n_rows < 1:
        raise ValueError("n_rows must be a positive integer")
    w = float(np.clip(drift_weight, 0.0, 1.0))
    n = int(n_rows)
    rng = np.random.default_rng(seed)

    # --- Demographics and account attributes -------------------------------
    age = np.clip(np.rint(rng.normal(42.0, 14.0, n)), 18, 85).astype(float)
    tenure_base = rng.gamma(2.2, scale=16.0, size=n)
    tenure = np.clip(np.rint(tenure_base * (1.0 - 0.45 * w)), 0, 72).astype(int)

    contract = rng.choice(
        _CONTRACT,
        size=n,
        p=_interpolate_probs([0.55, 0.25, 0.20], [0.78, 0.15, 0.07], w),
    )
    payment_method = rng.choice(
        _PAYMENT,
        size=n,
        p=_interpolate_probs([0.35, 0.30, 0.20, 0.15], [0.50, 0.22, 0.16, 0.12], w),
    )
    internet_service = rng.choice(
        _INTERNET,
        size=n,
        p=_interpolate_probs([0.45, 0.30, 0.25], [0.65, 0.22, 0.13], w),
    )
    has_tech_support = rng.choice(
        CATEGORY_VALUES["has_tech_support"],
        size=n,
        p=[0.40 - 0.15 * w, 0.60 + 0.15 * w],
    )
    is_autopay = rng.choice(
        CATEGORY_VALUES["is_autopay"],
        size=n,
        p=[0.45 - 0.15 * w, 0.55 + 0.15 * w],
    )

    spend_factor = 1.0 + 0.30 * w
    monthly_spend = np.clip(
        rng.lognormal(mean=np.log(65.0), sigma=0.42, size=n) * spend_factor, 15.0, 500.0
    )
    usage = np.clip(
        (0.22 * monthly_spend + rng.normal(7.0, 5.0, n)) * (1.0 - 0.25 * w),
        0.0,
        150.0,
    )

    tickets_base = rng.poisson(0.9, n)
    support_tickets = np.clip(
        np.rint(tickets_base * (1.0 + 0.8 * w) + rng.poisson(0.35 * w, n)), 0, 20
    ).astype(int)

    late_base = rng.poisson(0.45, n)
    late_payments = np.clip(
        np.rint(late_base * (1.0 + 0.8 * w) + rng.poisson(0.25 * w, n)), 0, 20
    ).astype(int)

    num_products = rng.choice(
        np.array([1, 2, 3, 4]),
        size=n,
        p=_interpolate_probs([0.58, 0.28, 0.10, 0.04], [0.78, 0.18, 0.03, 0.01], w),
    ).astype(int)

    satisfaction_base = np.clip(np.rint(rng.normal(3.35, 0.95, n)), 1, 5)
    satisfaction = np.clip(np.rint(satisfaction_base - 1.25 * w), 1, 5).astype(float)

    last_login_days = np.clip(
        np.rint(rng.gamma(2.0, scale=9.0, size=n) * (1.0 + 0.55 * w)), 0, 365
    ).astype(int)

    age_effect = -0.018 * (age - 42.0)
    tenure_effect = -0.045 * (tenure - 36.0)
    spend_effect = 0.004 * (monthly_spend - 65.0)
    usage_effect = -0.008 * (usage - 23.0)
    contract_effect = np.array([_CONTRACT_EFFECT[c] for c in contract], dtype=float)
    payment_effect = np.array([_PAYMENT_EFFECT[p] for p in payment_method], dtype=float)
    internet_effect = np.array([_INTERNET_EFFECT[i] for i in internet_service], dtype=float)
    tech_effect = np.where(has_tech_support == "Yes", -0.35, 0.0)
    autopay_effect = np.where(is_autopay == "Yes", -0.55, 0.0)

    feature_logit = (
        age_effect
        + tenure_effect
        + spend_effect
        + usage_effect
        + 0.22 * support_tickets
        + 0.32 * late_payments
        + contract_effect
        + payment_effect
        + internet_effect
        + tech_effect
        + autopay_effect
        - 0.10 * (num_products - 1.0)
        - 0.55 * (satisfaction - 3.0)
        + 0.016 * (last_login_days - 24.0)
    )
    # The intercept keeps the base churn rate near 39%; the latent noise keeps
    # the Bayes error realistic while the stronger feature signal lets the
    # champion explain roughly half of the variance in churn outcomes (test R2 ~0.50).
    logit = -1.55 + 2.202 * feature_logit
    churn_probability = _sigmoid(logit + rng.normal(0.0, 0.22, n))
    churned = rng.binomial(1, churn_probability).astype(int)

    # Missing values are injected after labels are drawn so the label mechanism
    # is unaffected by missingness. The model pipeline imputes them.
    age[rng.random(n) < 0.015] = np.nan
    monthly_spend[rng.random(n) < 0.015] = np.nan
    satisfaction[rng.random(n) < 0.025] = np.nan

    frame = pd.DataFrame(
        {
            ID_COLUMN: [f"{id_prefix}-{i + 1:06d}" for i in range(n)],
            "age": age,
            "tenure_months": tenure,
            "monthly_spend": np.round(monthly_spend, 2),
            "avg_monthly_usage_hours": np.round(usage, 1),
            "support_tickets": support_tickets,
            "late_payments": late_payments,
            "contract_type": contract,
            "payment_method": payment_method,
            "internet_service": internet_service,
            "has_tech_support": has_tech_support,
            "is_autopay": is_autopay,
            "num_products": num_products,
            "satisfaction_score": satisfaction,
            "last_login_days": last_login_days,
            TARGET_COLUMN: churned,
        }
    )
    return frame.loc[:, REQUIRED_COLUMNS]


def write_synthetic_dataset(
    output_path: str | Path,
    n_rows: int = 12_000,
    seed: int = 42,
    drift_weight: float = 0.0,
    id_prefix: str = "CUS",
) -> pd.DataFrame:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame = generate_churn_data(
        n_rows=n_rows, seed=seed, drift_weight=drift_weight, id_prefix=id_prefix
    )
    frame.to_csv(target, index=False)
    return frame


def build_retrain_dataset(
    historical_path: str | Path,
    batch_path: str | Path,
    output_path: str | Path,
) -> dict:
    """Combine historical training data with a labeled feedback batch.

    Rows are de-duplicated on ``customer_id`` (latest row wins) so a newer label
    for an existing customer replaces the older one.
    """
    history = pd.read_csv(historical_path)
    batch = pd.read_csv(batch_path)
    missing_history = [c for c in REQUIRED_COLUMNS if c not in history.columns]
    if missing_history:
        raise ValueError(f"Historical data is missing columns: {missing_history}")
    missing_batch = [c for c in REQUIRED_COLUMNS if c not in batch.columns and c != ID_COLUMN]
    if missing_batch:
        raise ValueError(
            "Labeled batch cannot be used for retraining; missing columns: "
            f"{missing_batch}. Include '{TARGET_COLUMN}' labels."
        )
    batch = batch.copy()
    if ID_COLUMN not in batch.columns:
        batch.insert(0, ID_COLUMN, [f"RET-{i + 1:06d}" for i in range(len(batch))])
    overlap = set(history[ID_COLUMN].astype(str)) & set(batch[ID_COLUMN].astype(str))
    combined = pd.concat(
        [history.loc[:, REQUIRED_COLUMNS], batch.loc[:, REQUIRED_COLUMNS]], ignore_index=True
    )
    combined = combined.drop_duplicates(subset=[ID_COLUMN], keep="last").reset_index(drop=True)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(target, index=False)
    return {
        "path": str(target),
        "historical_rows": int(len(history)),
        "batch_rows": int(len(batch)),
        "rows_after_deduplication": int(len(combined)),
        "replaced_existing_customers": int(len(overlap)),
        "created_at": utc_now_iso(),
    }
