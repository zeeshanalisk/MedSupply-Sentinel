from datetime import date

import pandas as pd

from medsupply.demo_data import create_demo_data
from medsupply.engine import (
    analyse_expiry,
    analyse_inventory,
    backtest_forecast,
    build_procurement_plan,
    forecast_demand,
    recommend_transfers,
)


def test_demo_data_has_24_facility_medicine_positions():
    data = create_demo_data(date(2026, 12, 8))
    assert len(data["inventory"]) == 24
    assert data["inventory"].facility_id.nunique() == 3
    assert data["inventory"].medicine_id.nunique() == 8


def test_forecast_is_positive_and_uses_history():
    data = create_demo_data(date(2026, 12, 8))
    row = data["inventory"].iloc[0]
    result = forecast_demand(data["consumption"], row.facility_id, row.medicine_id, row.avg_daily_consumption)
    assert result["forecast_daily"] > 0
    assert result["history_days"] == 90
    assert result["confidence"] in {"High", "Medium", "Low"}


def test_missing_history_uses_fallback_and_marks_low_confidence():
    history = pd.DataFrame(columns=["date", "facility_id", "medicine_id", "consumed_units"])
    result = forecast_demand(history, "F-1", "M-1", 2.5)
    assert result["forecast_daily"] == 2.5
    assert result["confidence"] == "Low — no history"


def test_demo_detects_three_high_or_critical_positions():
    data = create_demo_data(date(2026, 12, 8))
    result = analyse_inventory(data["inventory"], data["consumption"])
    at_risk = result.loc[result.risk_level.isin(["Critical", "High"])]
    assert len(at_risk) == 3
    assert set(at_risk.medicine_name) == {"Paracetamol", "ORS", "Amoxicillin"}


def test_demo_detects_two_near_expiry_batches():
    data = create_demo_data(date(2026, 12, 8))
    analysis = analyse_inventory(data["inventory"], data["consumption"])
    expiry = analyse_expiry(data["batches"], analysis, as_of=date(2026, 12, 8))
    assert len(expiry) == 2
    assert set(expiry.medicine_name) == {"Paracetamol", "Amoxicillin"}


def test_transfers_are_batch_aware_and_respect_donor_reserve():
    data = create_demo_data(date(2026, 12, 8))
    analysis = analyse_inventory(data["inventory"], data["consumption"])
    transfers = recommend_transfers(analysis, data["batches"], data["routes"], as_of=date(2026, 12, 8))
    assert len(transfers) == 2
    assert set(transfers.medicine_name) == {"Paracetamol", "Amoxicillin"}
    assert (transfers.quantity > 0).all()
    assert (transfers.distance_km <= 100).all()
    assert (transfers.donor_cover_after_days >= 21).all()
    assert (pd.to_datetime(transfers.batch_expiry).dt.date > date(2026, 12, 8)).all()


def test_procurement_nets_off_transfer_inbound():
    data = create_demo_data(date(2026, 12, 8))
    analysis = analyse_inventory(data["inventory"], data["consumption"])
    transfers = recommend_transfers(analysis, data["batches"], data["routes"], as_of=date(2026, 12, 8))
    procurement = build_procurement_plan(analysis, transfers)
    assert not procurement.empty
    paracetamol_a = procurement.loc[(procurement.facility_id == "FAC-A") & (procurement.medicine_id == "MED-001")]
    assert len(paracetamol_a) == 1
    assert int(paracetamol_a.iloc[0].planned_transfer_in) > 0


def test_backtest_returns_finite_metrics():
    data = create_demo_data(date(2026, 12, 8))
    result = backtest_forecast(data["consumption"])
    assert result["observations"] > 0
    assert result["mae"] >= 0
    assert result["wape_pct"] >= 0


def test_scenario_demand_surge_never_improves_cover():
    data = create_demo_data(date(2026, 12, 8))
    base = analyse_inventory(data["inventory"], data["consumption"])
    stress = analyse_inventory(data["inventory"], data["consumption"], demand_surge_pct=30, supplier_delay_days=4)
    merged = base.merge(stress, on=["facility_id", "medicine_id"], suffixes=("_base", "_stress"))
    assert (merged.days_of_cover_stress <= merged.days_of_cover_base + 1e-9).all()
    assert (merged.risk_horizon_days_stress >= merged.risk_horizon_days_base).all()


def test_sample_inventory_values_match_the_challenge_example():
    data = create_demo_data(date(2026, 12, 8))
    subset = data["inventory"].pivot(index="medicine_id", columns="facility_id", values="on_hand")
    assert [subset.loc[mid, fid] for mid in ["MED-001", "MED-002", "MED-003"] for fid in ["FAC-A", "FAC-B", "FAC-C"]] == [5, 100, 20, 80, 10, 15, 20, 15, 120]


def test_transfer_engine_blocks_routes_beyond_distance_limit():
    data = create_demo_data(date(2026, 12, 8))
    analysis = analyse_inventory(data["inventory"], data["consumption"])
    transfers = recommend_transfers(
        analysis, data["batches"], data["routes"], as_of=date(2026, 12, 8), max_distance_km=30
    )
    assert transfers.empty
