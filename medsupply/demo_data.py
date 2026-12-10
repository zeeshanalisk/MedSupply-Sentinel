"""Deterministic, synthetic demonstration data for MedSupply Sentinel.

All quantities and facilities are fictional. Dates are generated relative to
`as_of` so the demonstration remains useful when deployed later.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd


FACILITIES: list[dict[str, Any]] = [
    {
        "facility_id": "FAC-A",
        "facility_name": "Northstar District Hospital",
        "facility_type": "District Hospital",
        "district": "Nadia",
        "network_x": 0.16,
        "network_y": 0.52,
    },
    {
        "facility_id": "FAC-B",
        "facility_name": "Central Medical Store",
        "facility_type": "Medical Store",
        "district": "Nadia",
        "network_x": 0.52,
        "network_y": 0.82,
    },
    {
        "facility_id": "FAC-C",
        "facility_name": "Riverside Community Health Centre",
        "facility_type": "Community Health Centre",
        "district": "Nadia",
        "network_x": 0.84,
        "network_y": 0.36,
    },
]

MEDICINES: list[dict[str, Any]] = [
    {"medicine_id": "MED-001", "medicine_name": "Paracetamol", "strength": "500 mg", "category": "Analgesic", "unit": "tablets", "unit_cost_inr": 0.42},
    {"medicine_id": "MED-002", "medicine_name": "ORS", "strength": "21.8 g", "category": "Rehydration", "unit": "sachets", "unit_cost_inr": 2.80},
    {"medicine_id": "MED-003", "medicine_name": "Amoxicillin", "strength": "500 mg", "category": "Antibiotic", "unit": "capsules", "unit_cost_inr": 1.65},
    {"medicine_id": "MED-004", "medicine_name": "Metformin", "strength": "500 mg", "category": "Chronic care", "unit": "tablets", "unit_cost_inr": 0.68},
    {"medicine_id": "MED-005", "medicine_name": "Amlodipine", "strength": "5 mg", "category": "Chronic care", "unit": "tablets", "unit_cost_inr": 0.36},
    {"medicine_id": "MED-006", "medicine_name": "Iron + Folic Acid", "strength": "60 mg + 500 mcg", "category": "Maternal health", "unit": "tablets", "unit_cost_inr": 0.24},
    {"medicine_id": "MED-007", "medicine_name": "Salbutamol inhaler", "strength": "100 mcg", "category": "Respiratory", "unit": "inhalers", "unit_cost_inr": 18.50},
    {"medicine_id": "MED-008", "medicine_name": "Cefixime", "strength": "200 mg", "category": "Antibiotic", "unit": "tablets", "unit_cost_inr": 3.20},
]

# Expected daily consumption by facility and medicine. This is the synthetic
# data-generating rate; the app forecasts from the resulting daily history.
DAILY_RATES: dict[tuple[str, str], float] = {
    ("FAC-A", "MED-001"): 1.25,
    ("FAC-A", "MED-002"): 1.80,
    ("FAC-A", "MED-003"): 2.50,
    ("FAC-A", "MED-004"): 1.20,
    ("FAC-A", "MED-005"): 0.80,
    ("FAC-A", "MED-006"): 1.50,
    ("FAC-A", "MED-007"): 0.12,
    ("FAC-A", "MED-008"): 0.40,
    ("FAC-B", "MED-001"): 1.40,
    ("FAC-B", "MED-002"): 1.20,
    ("FAC-B", "MED-003"): 0.70,
    ("FAC-B", "MED-004"): 1.80,
    ("FAC-B", "MED-005"): 0.70,
    ("FAC-B", "MED-006"): 0.90,
    ("FAC-B", "MED-007"): 0.08,
    ("FAC-B", "MED-008"): 0.30,
    ("FAC-C", "MED-001"): 0.40,
    ("FAC-C", "MED-002"): 0.50,
    ("FAC-C", "MED-003"): 1.50,
    ("FAC-C", "MED-004"): 0.60,
    ("FAC-C", "MED-005"): 0.40,
    ("FAC-C", "MED-006"): 0.70,
    ("FAC-C", "MED-007"): 0.10,
    ("FAC-C", "MED-008"): 0.20,
}

# The first three products reproduce the challenge's illustrative X/Y/Z stock
# distribution: A=(5,80,20), B=(100,10,15), C=(20,15,120).
ON_HAND: dict[tuple[str, str], int] = {
    ("FAC-A", "MED-001"): 5, ("FAC-B", "MED-001"): 100, ("FAC-C", "MED-001"): 20,
    ("FAC-A", "MED-002"): 80, ("FAC-B", "MED-002"): 10, ("FAC-C", "MED-002"): 15,
    ("FAC-A", "MED-003"): 20, ("FAC-B", "MED-003"): 15, ("FAC-C", "MED-003"): 120,
    ("FAC-A", "MED-004"): 65, ("FAC-B", "MED-004"): 55, ("FAC-C", "MED-004"): 22,
    ("FAC-A", "MED-005"): 42, ("FAC-B", "MED-005"): 20, ("FAC-C", "MED-005"): 18,
    ("FAC-A", "MED-006"): 60, ("FAC-B", "MED-006"): 42, ("FAC-C", "MED-006"): 30,
    ("FAC-A", "MED-007"): 8, ("FAC-B", "MED-007"): 6, ("FAC-C", "MED-007"): 10,
    ("FAC-A", "MED-008"): 24, ("FAC-B", "MED-008"): 20, ("FAC-C", "MED-008"): 12,
}

# Symmetric, illustrative road-network estimates. They are not live navigation.
ROUTES: dict[frozenset[str], dict[str, float]] = {
    frozenset(("FAC-A", "FAC-B")): {"distance_km": 34.0, "transit_days": 1.0},
    frozenset(("FAC-A", "FAC-C")): {"distance_km": 52.0, "transit_days": 1.5},
    frozenset(("FAC-B", "FAC-C")): {"distance_km": 41.0, "transit_days": 1.0},
}


def create_demo_data(as_of: date | None = None) -> dict[str, pd.DataFrame]:
    """Create all demo tables with stable random noise and relative expiry dates."""
    as_of = as_of or date.today()
    facilities = pd.DataFrame(FACILITIES)
    medicines = pd.DataFrame(MEDICINES)
    inv_rows: list[dict[str, Any]] = []

    for facility in FACILITIES:
        for medicine in MEDICINES:
            key = (facility["facility_id"], medicine["medicine_id"])
            daily = DAILY_RATES[key]
            stock = ON_HAND[key]
            lead = 8 if medicine["medicine_id"] == "MED-002" else 7
            min_level = max(1, int(np.ceil(daily * (lead + 3))))
            max_level = max(min_level + 1, int(np.ceil(daily * 45)))
            inv_rows.append({
                **{k: facility[k] for k in ("facility_id", "facility_name", "facility_type", "district")},
                **{k: medicine[k] for k in ("medicine_id", "medicine_name", "strength", "category", "unit", "unit_cost_inr")},
                "on_hand": stock,
                "min_level": min_level,
                "max_level": max_level,
                "lead_time_days": lead,
                "avg_daily_consumption": daily,
            })

    inventory = pd.DataFrame(inv_rows)

    # Generate 90 days of facility-level consumption history. A small weekly
    # pattern and deterministic noise make the forecast/back-test non-trivial.
    rng = np.random.default_rng(2408)
    history_rows: list[dict[str, Any]] = []
    for key, mean_rate in DAILY_RATES.items():
        trend = 0.0008 if key[1] in {"MED-001", "MED-003"} else -0.0002
        phase = (ord(key[0][-1]) - ord("A")) + int(key[1][-1])
        for day_index in range(90):
            day = as_of - timedelta(days=89 - day_index)
            weekday_factor = 1.0 + 0.055 * np.sin((day.weekday() / 7.0) * 2 * np.pi + phase)
            trend_factor = 1.0 + trend * (day_index - 45)
            noise = rng.normal(0.0, max(0.015, mean_rate * 0.045))
            consumed = max(0.0, mean_rate * weekday_factor * trend_factor + noise)
            history_rows.append({
                "date": day.isoformat(),
                "facility_id": key[0],
                "medicine_id": key[1],
                "consumed_units": round(float(consumed), 3),
            })
    consumption = pd.DataFrame(history_rows)

    batch_rows: list[dict[str, Any]] = []
    batch_no = 1
    for row in inventory.itertuples(index=False):
        fid, mid, quantity = row.facility_id, row.medicine_id, int(row.on_hand)
        if fid == "FAC-B" and mid == "MED-001":
            lots = [(30, 18), (70, 240)]
        elif fid == "FAC-C" and mid == "MED-003":
            lots = [(36, 24), (84, 220)]
        else:
            lots = [(quantity, 120 + ((batch_no * 17) % 180))]
        for lot_qty, days_to_expiry in lots:
            batch_rows.append({
                "batch_id": f"BATCH-{batch_no:04d}",
                "facility_id": fid,
                "medicine_id": mid,
                "quantity": int(lot_qty),
                "expiry_date": (as_of + timedelta(days=days_to_expiry)).isoformat(),
                "unit_cost_inr": float(row.unit_cost_inr),
            })
            batch_no += 1

    batches = pd.DataFrame(batch_rows)
    routes = pd.DataFrame([
        {"from_facility_id": "FAC-A", "to_facility_id": "FAC-B", **ROUTES[frozenset(("FAC-A", "FAC-B"))]},
        {"from_facility_id": "FAC-B", "to_facility_id": "FAC-A", **ROUTES[frozenset(("FAC-A", "FAC-B"))]},
        {"from_facility_id": "FAC-A", "to_facility_id": "FAC-C", **ROUTES[frozenset(("FAC-A", "FAC-C"))]},
        {"from_facility_id": "FAC-C", "to_facility_id": "FAC-A", **ROUTES[frozenset(("FAC-A", "FAC-C"))]},
        {"from_facility_id": "FAC-B", "to_facility_id": "FAC-C", **ROUTES[frozenset(("FAC-B", "FAC-C"))]},
        {"from_facility_id": "FAC-C", "to_facility_id": "FAC-B", **ROUTES[frozenset(("FAC-B", "FAC-C"))]},
    ])
    return {
        "facilities": facilities,
        "medicines": medicines,
        "inventory": inventory,
        "consumption": consumption,
        "batches": batches,
        "routes": routes,
    }
