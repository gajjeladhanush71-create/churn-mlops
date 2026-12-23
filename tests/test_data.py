import numpy as np
import pandas as pd
import pytest

from churn_mlops.data import (
    build_retrain_dataset,
    generate_churn_data,
    write_synthetic_dataset,
)
from churn_mlops.schema import (
    CATEGORY_VALUES,
    NUMERIC_RANGES,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
)


def test_generate_churn_data_is_reproducible_and_respects_schema():
    first = generate_churn_data(n_rows=600, seed=123)
    second = generate_churn_data(n_rows=600, seed=123)

    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == REQUIRED_COLUMNS
    assert first["customer_id"].is_unique
    assert set(first[TARGET_COLUMN].unique()) <= {0, 1}
    assert 0.20 < first[TARGET_COLUMN].mean() < 0.45

    for column, (low, high) in NUMERIC_RANGES.items():
        values = first[column].dropna()
        assert values.between(low, high).all(), column
    for column, allowed in CATEGORY_VALUES.items():
        assert set(first[column].unique()) <= set(allowed), column

    # Optional numeric features include a realistic amount of missingness.
    assert first["age"].isna().mean() <= 0.05
    assert first["monthly_spend"].isna().mean() <= 0.05
    assert first["satisfaction_score"].isna().mean() <= 0.05


def test_different_seeds_produce_different_data():
    first = generate_churn_data(n_rows=300, seed=1)
    second = generate_churn_data(n_rows=300, seed=2)
    assert not first.equals(second)


def test_drift_weight_creates_expected_covariate_and_label_shift():
    base = generate_churn_data(n_rows=5000, seed=5, drift_weight=0.0)
    severe = generate_churn_data(n_rows=5000, seed=5, drift_weight=1.0)

    assert severe["churned"].mean() > base["churned"].mean() + 0.25
    assert severe["tenure_months"].mean() < base["tenure_months"].mean() - 8
    assert severe["satisfaction_score"].mean() < base["satisfaction_score"].mean() - 0.6
    assert (
        (severe["contract_type"] == "month_to_month").mean()
        > (base["contract_type"] == "month_to_month").mean() + 0.1
    )


def test_generate_rejects_invalid_row_count():
    with pytest.raises(ValueError):
        generate_churn_data(n_rows=0)


def test_write_synthetic_dataset_roundtrips(tmp_path):
    output = tmp_path / "nested" / "churn.csv"
    frame = write_synthetic_dataset(output, n_rows=150, seed=9)
    loaded = pd.read_csv(output)
    assert len(loaded) == 150
    assert list(loaded.columns) == list(frame.columns)
    assert loaded[TARGET_COLUMN].sum() == frame[TARGET_COLUMN].sum()


def test_build_retrain_dataset_deduplicates_on_customer_id(tmp_path):
    history = generate_churn_data(n_rows=30, seed=1, id_prefix="HIS")
    batch = generate_churn_data(n_rows=5, seed=2, id_prefix="DRF")
    replaced_id = history.loc[0, "customer_id"]
    batch.loc[0, "customer_id"] = replaced_id
    batch.loc[0, TARGET_COLUMN] = 1 - int(history.loc[0, TARGET_COLUMN])
    history_path = tmp_path / "history.csv"
    batch_path = tmp_path / "batch.csv"
    output_path = tmp_path / "combined.csv"
    history.to_csv(history_path, index=False)
    batch.to_csv(batch_path, index=False)

    info = build_retrain_dataset(history_path, batch_path, output_path)
    combined = pd.read_csv(output_path)

    assert info["historical_rows"] == 30
    assert info["batch_rows"] == 5
    assert info["replaced_existing_customers"] == 1
    assert info["rows_after_deduplication"] == 34
    assert len(combined) == 34
    assert combined["customer_id"].is_unique
    updated = combined.loc[combined["customer_id"] == replaced_id].iloc[0]
    assert int(updated[TARGET_COLUMN]) == int(batch.loc[0, TARGET_COLUMN])


def test_build_retrain_dataset_requires_labels(tmp_path):
    history_path = tmp_path / "history.csv"
    batch_path = tmp_path / "batch.csv"
    generate_churn_data(n_rows=20, seed=1).to_csv(history_path, index=False)
    generate_churn_data(n_rows=5, seed=2).drop(columns=[TARGET_COLUMN]).to_csv(
        batch_path, index=False
    )
    with pytest.raises(ValueError, match="missing columns"):
        build_retrain_dataset(history_path, batch_path, tmp_path / "combined.csv")
