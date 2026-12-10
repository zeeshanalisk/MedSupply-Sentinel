"""Input validation and safe CSV export helpers."""

from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
import pandas as pd


INVENTORY_REQUIRED = {
    "facility_id", "facility_name", "facility_type", "district",
    "medicine_id", "medicine_name", "strength", "category", "unit",
    "on_hand", "min_level", "max_level", "lead_time_days",
    "avg_daily_consumption", "unit_cost_inr",
}
HISTORY_REQUIRED = {"date", "facility_id", "medicine_id", "consumed_units"}
BATCH_REQUIRED = {"batch_id", "facility_id", "medicine_id", "quantity", "expiry_date", "unit_cost_inr"}


class DataValidationError(ValueError):
    """Raised when an uploaded CSV cannot safely be used."""


def _require_columns(df: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise DataValidationError(f"{label} is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise DataValidationError(f"{label} contains no rows.")


def _clean_text_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    result = df.copy()
    for col in columns:
        result[col] = result[col].astype("string").str.strip()
        if result[col].isna().any() or result[col].eq("").any():
            raise DataValidationError(f"{col} contains blank values.")
        if result[col].str.len().gt(120).any():
            raise DataValidationError(f"{col} contains values longer than 120 characters.")
    return result


def _numeric(df: pd.DataFrame, columns: Iterable[str], label: str) -> pd.DataFrame:
    result = df.copy()
    for col in columns:
        result[col] = pd.to_numeric(result[col], errors="coerce")
        if result[col].isna().any() or not np.isfinite(result[col].to_numpy(dtype=float)).all():
            raise DataValidationError(f"{label}: {col} must contain finite numeric values.")
        if (result[col] < 0).any():
            raise DataValidationError(f"{label}: {col} cannot contain negative values.")
    return result


def validate_inventory(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a stock snapshot; unknown columns are retained for traceability."""
    _require_columns(df, INVENTORY_REQUIRED, "Inventory CSV")
    text_cols = [
        "facility_id", "facility_name", "facility_type", "district",
        "medicine_id", "medicine_name", "strength", "category", "unit",
    ]
    result = _clean_text_columns(df, text_cols)
    result = _numeric(
        result,
        ["on_hand", "min_level", "max_level", "lead_time_days", "avg_daily_consumption", "unit_cost_inr"],
        "Inventory CSV",
    )
    if result.duplicated(["facility_id", "medicine_id"]).any():
        raise DataValidationError("Inventory CSV has duplicate facility_id + medicine_id rows.")
    if (result["max_level"] < result["min_level"]).any():
        raise DataValidationError("max_level must be greater than or equal to min_level.")
    if (result["avg_daily_consumption"] <= 0).any():
        raise DataValidationError("avg_daily_consumption must be greater than zero.")
    if (result["lead_time_days"] > 365).any():
        raise DataValidationError("lead_time_days cannot exceed 365 days.")
    return result.reset_index(drop=True)


def validate_history(df: pd.DataFrame) -> pd.DataFrame:
    _require_columns(df, HISTORY_REQUIRED, "Consumption history CSV")
    result = _clean_text_columns(df, ["facility_id", "medicine_id"])
    result = _numeric(result, ["consumed_units"], "Consumption history CSV")
    parsed = pd.to_datetime(result["date"], errors="coerce", utc=False, format="mixed")
    if parsed.isna().any():
        raise DataValidationError("Consumption history CSV has invalid dates.")
    result["date"] = parsed.dt.normalize()
    return result.reset_index(drop=True)


def validate_batches(df: pd.DataFrame) -> pd.DataFrame:
    _require_columns(df, BATCH_REQUIRED, "Batch CSV")
    result = _clean_text_columns(df, ["batch_id", "facility_id", "medicine_id"])
    result = _numeric(result, ["quantity", "unit_cost_inr"], "Batch CSV")
    if result.duplicated(["batch_id"]).any():
        raise DataValidationError("Batch CSV has duplicate batch_id values.")
    parsed = pd.to_datetime(result["expiry_date"], errors="coerce", utc=False)
    if parsed.isna().any():
        raise DataValidationError("Batch CSV has invalid expiry_date values.")
    result["expiry_date"] = parsed.dt.date
    return result.reset_index(drop=True)


def safe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export CSV while neutralising spreadsheet formula injection in text cells."""
    safe = df.copy()
    dangerous = re.compile(r"^[\s\u0000-\u001f]*[=+@-]")
    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].map(
            lambda value: "'" + str(value) if isinstance(value, str) and dangerous.match(value) else value
        )
    return safe.to_csv(index=False).encode("utf-8-sig")


def validate_upload_size(file_bytes: bytes, max_bytes: int = 2_000_000) -> None:
    if len(file_bytes) > max_bytes:
        raise DataValidationError("File is larger than the 2 MB demo upload limit.")
    if not file_bytes:
        raise DataValidationError("The uploaded file is empty.")
