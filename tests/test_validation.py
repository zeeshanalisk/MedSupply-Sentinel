import pandas as pd
import pytest

from medsupply.demo_data import create_demo_data
from medsupply.validation import (
    DataValidationError,
    safe_csv_bytes,
    validate_batches,
    validate_history,
    validate_inventory,
    validate_upload_size,
)


def test_demo_tables_pass_upload_validators():
    data = create_demo_data()
    assert len(validate_inventory(data["inventory"])) == 24
    assert len(validate_history(data["consumption"])) > 0
    assert len(validate_batches(data["batches"])) >= 24


def test_inventory_rejects_negative_stock():
    data = create_demo_data()
    bad = data["inventory"].copy()
    bad.loc[0, "on_hand"] = -1
    with pytest.raises(DataValidationError):
        validate_inventory(bad)


def test_inventory_rejects_duplicate_facility_medicine_pair():
    data = create_demo_data()
    bad = pd.concat([data["inventory"], data["inventory"].iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_inventory(bad)


def test_history_rejects_invalid_date():
    data = create_demo_data()
    bad = data["consumption"].head(2).copy()
    bad.loc[bad.index[0], "date"] = "not-a-date"
    with pytest.raises(DataValidationError, match="invalid dates"):
        validate_history(bad)


def test_batches_reject_duplicate_batch_id():
    data = create_demo_data()
    bad = pd.concat([data["batches"], data["batches"].iloc[[0]]], ignore_index=True)
    with pytest.raises(DataValidationError, match="duplicate"):
        validate_batches(bad)


def test_upload_size_limit():
    with pytest.raises(DataValidationError, match="2 MB"):
        validate_upload_size(b"x" * (2_000_001))


def test_csv_export_neutralises_spreadsheet_formulas():
    df = pd.DataFrame({"name": ["=HYPERLINK('bad')", "normal"]})
    content = safe_csv_bytes(df).decode("utf-8-sig")
    assert "'=HYPERLINK" in content
    assert "normal" in content
