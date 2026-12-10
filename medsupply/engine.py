"""Explainable demand forecasting, stock risk, expiry, transfer and procurement logic."""

from __future__ import annotations

from datetime import date, timedelta
import math
from typing import Any

import numpy as np
import pandas as pd


SAFETY_STOCK_DAYS = 3
TARGET_COVER_DAYS = 21
DEFAULT_DONOR_RESERVE_DAYS = 21
MAX_TRANSFER_DISTANCE_KM = 100.0
MAX_TRANSFER_UNITS = 500


def _history_for(history: pd.DataFrame, facility_id: str, medicine_id: str) -> pd.DataFrame:
    subset = history.loc[
        (history["facility_id"].astype(str) == str(facility_id))
        & (history["medicine_id"].astype(str) == str(medicine_id))
    ].copy()
    if subset.empty:
        return subset
    subset["date"] = pd.to_datetime(subset["date"], errors="coerce")
    return subset.dropna(subset=["date"]).sort_values("date")


def forecast_demand(
    history: pd.DataFrame,
    facility_id: str,
    medicine_id: str,
    fallback_daily_rate: float,
) -> dict[str, float | str]:
    """Blend short/medium/long windows with a capped recent-trend adjustment.

    This is a transparent statistical baseline, not a claim of a trained
    foundation model. It is intentionally robust for sparse local histories.
    """
    hist = _history_for(history, facility_id, medicine_id)
    if hist.empty:
        rate = max(0.01, float(fallback_daily_rate))
        return {
            "forecast_daily": rate,
            "forecast_7d": rate * 7,
            "forecast_14d": rate * 14,
            "volatility": 0.0,
            "trend_pct": 0.0,
            "confidence": "Low — no history",
            "history_days": 0,
        }

    values = hist["consumed_units"].astype(float).clip(lower=0)
    last7 = float(values.tail(7).mean()) if len(values) else fallback_daily_rate
    last30 = float(values.tail(30).mean()) if len(values) else fallback_daily_rate
    last90 = float(values.tail(90).mean()) if len(values) else fallback_daily_rate
    blended = 0.50 * last7 + 0.35 * last30 + 0.15 * last90

    recent = float(values.tail(14).mean())
    previous = float(values.iloc[-28:-14].mean()) if len(values) >= 28 else last30
    raw_trend = (recent - previous) / max(previous, 0.05)
    trend_pct = float(np.clip(raw_trend, -0.25, 0.25))
    forecast = max(0.01, blended * (1.0 + 0.35 * trend_pct))

    std = float(values.tail(30).std(ddof=0)) if len(values) > 1 else 0.0
    cv = std / max(last30, 0.05)
    confidence = "High" if cv <= 0.30 and len(values) >= 30 else "Medium" if cv <= 0.65 and len(values) >= 14 else "Low"
    return {
        "forecast_daily": forecast,
        "forecast_7d": forecast * 7,
        "forecast_14d": forecast * 14,
        "volatility": cv,
        "trend_pct": trend_pct * 100,
        "confidence": confidence,
        "history_days": int(len(values)),
    }


def _risk_label(days_cover: float, horizon: float) -> tuple[str, float]:
    coverage_ratio = days_cover / max(horizon, 0.1)
    score = float(np.clip((1.0 - coverage_ratio) * 75.0 + max(0.0, 1.0 - coverage_ratio) * 15.0, 0, 100))
    if days_cover <= 3:
        return "Critical", max(85.0, score)
    if coverage_ratio < 1.0:
        return "High", max(60.0, score)
    if days_cover <= 21:
        return "Watch", max(25.0, score)
    return "Stable", min(24.0, score)


def analyse_inventory(
    inventory: pd.DataFrame,
    consumption: pd.DataFrame,
    demand_surge_pct: float = 0.0,
    supplier_delay_days: int = 0,
    safety_stock_days: int = SAFETY_STOCK_DAYS,
) -> pd.DataFrame:
    """Return one explainable risk row per facility–medicine combination."""
    rows: list[dict[str, Any]] = []
    for row in inventory.to_dict("records"):
        forecast = forecast_demand(
            consumption, row["facility_id"], row["medicine_id"], float(row["avg_daily_consumption"])
        )
        daily = float(forecast["forecast_daily"]) * (1 + max(0.0, demand_surge_pct) / 100.0)
        horizon = float(row["lead_time_days"]) + int(supplier_delay_days) + int(safety_stock_days)
        cover = float(row["on_hand"]) / max(daily, 0.01)
        label, score = _risk_label(cover, horizon)
        if float(forecast["trend_pct"]) > 8:
            score = min(100.0, score + min(10.0, float(forecast["trend_pct"]) * 0.15))
        stockout_days = max(0.0, cover)
        stockout_date = date.today() + timedelta(days=int(math.floor(stockout_days)))
        rows.append({
            **row,
            "forecast_daily": daily,
            "forecast_7d": daily * 7,
            "forecast_14d": daily * 14,
            "days_of_cover": cover,
            "risk_horizon_days": horizon,
            "risk_level": label,
            "risk_score": round(score, 1),
            "stockout_in_days": round(stockout_days, 1),
            "projected_stockout_date": stockout_date.isoformat(),
            "trend_pct": float(forecast["trend_pct"]),
            "volatility": float(forecast["volatility"]),
            "forecast_confidence": str(forecast["confidence"]),
            "history_days": int(forecast["history_days"]),
        })
    result = pd.DataFrame(rows)
    order = {"Critical": 0, "High": 1, "Watch": 2, "Stable": 3}
    return result.assign(_order=result["risk_level"].map(order)).sort_values(
        ["_order", "days_of_cover"], ascending=[True, True]
    ).drop(columns="_order").reset_index(drop=True)


def analyse_expiry(
    batches: pd.DataFrame,
    inventory_analysis: pd.DataFrame,
    as_of: date | None = None,
    window_days: int = 30,
) -> pd.DataFrame:
    """Identify near-expiry lots and estimate units that may remain unused."""
    as_of = as_of or date.today()
    if batches.empty:
        return pd.DataFrame(columns=["batch_id", "facility_id", "medicine_id", "quantity", "expiry_date", "days_to_expiry", "units_at_risk", "action"])
    lookup = inventory_analysis.set_index(["facility_id", "medicine_id"])
    rows: list[dict[str, Any]] = []
    for batch in batches.to_dict("records"):
        expiry = pd.to_datetime(batch["expiry_date"]).date()
        days = (expiry - as_of).days
        if 0 <= days <= window_days:
            key = (batch["facility_id"], batch["medicine_id"])
            if key in lookup.index:
                demand = float(lookup.loc[key, "forecast_daily"])
                facility_name = str(lookup.loc[key, "facility_name"])
                medicine_name = str(lookup.loc[key, "medicine_name"])
            else:
                demand, facility_name, medicine_name = 0.0, batch["facility_id"], batch["medicine_id"]
            usable_days = max(0, days - 2)
            units_at_risk = max(0.0, float(batch["quantity"]) - demand * usable_days)
            rows.append({
                **batch,
                "facility_name": facility_name,
                "medicine_name": medicine_name,
                "days_to_expiry": days,
                "units_at_risk": round(units_at_risk, 1),
                "action": "Review FEFO / transfer" if units_at_risk > 0 else "Prioritise FEFO dispensing",
            })
    return pd.DataFrame(rows).sort_values("days_to_expiry").reset_index(drop=True) if rows else pd.DataFrame(
        columns=["batch_id", "facility_id", "medicine_id", "quantity", "expiry_date", "days_to_expiry", "units_at_risk", "action"]
    )


def _route(routes: pd.DataFrame, origin: str, destination: str) -> dict[str, float] | None:
    match = routes.loc[
        (routes["from_facility_id"].astype(str) == str(origin))
        & (routes["to_facility_id"].astype(str) == str(destination))
    ]
    if match.empty:
        return None
    row = match.iloc[0]
    return {"distance_km": float(row["distance_km"]), "transit_days": float(row["transit_days"])}


def recommend_transfers(
    inventory_analysis: pd.DataFrame,
    batches: pd.DataFrame,
    routes: pd.DataFrame,
    as_of: date | None = None,
    target_cover_days: int = TARGET_COVER_DAYS,
    donor_reserve_days: int = DEFAULT_DONOR_RESERVE_DAYS,
    max_distance_km: float = MAX_TRANSFER_DISTANCE_KM,
) -> pd.DataFrame:
    """Greedy, batch-aware matching that protects donor reserve and expiry."""
    as_of = as_of or date.today()
    working_batches = batches.copy()
    working_batches["expiry_date"] = pd.to_datetime(working_batches["expiry_date"]).dt.date
    remaining_stock = {
        (str(r.facility_id), str(r.medicine_id)): float(r.on_hand)
        for r in inventory_analysis.itertuples(index=False)
    }
    proposals: list[dict[str, Any]] = []

    recipients = inventory_analysis.loc[inventory_analysis["risk_level"].isin(["Critical", "High", "Watch"])].copy()
    recipients = recipients.sort_values(["risk_score", "days_of_cover"], ascending=[False, True])

    for recipient in recipients.to_dict("records"):
        destination = str(recipient["facility_id"])
        medicine_id = str(recipient["medicine_id"])
        daily = float(recipient["forecast_daily"])
        desired_units = max(0.0, target_cover_days * daily - remaining_stock[(destination, medicine_id)])
        if desired_units < 1:
            continue

        donors = inventory_analysis.loc[
            (inventory_analysis["medicine_id"].astype(str) == medicine_id)
            & (inventory_analysis["facility_id"].astype(str) != destination)
        ].copy()
        donors = donors.sort_values("days_of_cover", ascending=False)

        for donor in donors.to_dict("records"):
            proposal_count_before_donor = len(proposals)
            origin = str(donor["facility_id"])
            route = _route(routes, origin, destination)
            if route is None or route["distance_km"] > max_distance_km:
                continue
            transit = route["transit_days"]
            reserve_days = 45 if str(donor["category"]).lower() == "rehydration" else donor_reserve_days
            reserve_units = float(donor["forecast_daily"]) * reserve_days
            donor_total = remaining_stock[(origin, medicine_id)]
            transferable_surplus = max(0.0, donor_total - reserve_units)
            if transferable_surplus < 1:
                continue

            candidates = working_batches.loc[
                (working_batches["facility_id"].astype(str) == origin)
                & (working_batches["medicine_id"].astype(str) == medicine_id)
                & (working_batches["quantity"].astype(float) > 0)
                & (working_batches["expiry_date"] > as_of + timedelta(days=transit + 1))
            ].sort_values("expiry_date")
            for batch_idx, batch in candidates.iterrows():
                if desired_units < 1 or transferable_surplus < 1:
                    break
                days_left = (batch["expiry_date"] - as_of).days
                safe_consumption_window = max(0.0, days_left - transit - 2)
                recipient_can_use = daily * safe_consumption_window
                batch_available = float(batch["quantity"])
                raw_qty = min(desired_units, transferable_surplus, batch_available, recipient_can_use, MAX_TRANSFER_UNITS)
                qty = int(math.floor(raw_qty))
                if qty <= 0:
                    continue
                working_batches.at[batch_idx, "quantity"] = batch_available - qty
                remaining_stock[(origin, medicine_id)] -= qty
                remaining_stock[(destination, medicine_id)] += qty
                transferable_surplus -= qty
                desired_units -= qty
                after_cover = remaining_stock[(destination, medicine_id)] / max(daily, 0.01)
                score = float(np.clip(
                    45 * (1 - min(1.0, float(recipient["days_of_cover"]) / max(float(recipient["risk_horizon_days"]), 1)))
                    + 25 * min(1.0, transferable_surplus / max(reserve_units, 1))
                    + 20 * min(1.0, 30 / max(days_left, 1))
                    - 0.08 * route["distance_km"], 0, 100
                ))
                proposals.append({
                    "proposal_id": f"TR-{len(proposals) + 1:03d}",
                    "medicine_id": medicine_id,
                    "medicine_name": recipient["medicine_name"],
                    "unit": recipient["unit"],
                    "from_facility_id": origin,
                    "from_facility": donor["facility_name"],
                    "to_facility_id": destination,
                    "to_facility": recipient["facility_name"],
                    "quantity": qty,
                    "batch_id": str(batch["batch_id"]),
                    "batch_expiry": batch["expiry_date"].isoformat(),
                    "distance_km": route["distance_km"],
                    "transit_days": transit,
                    "recipient_cover_after_days": round(after_cover, 1),
                    "donor_cover_after_days": round(remaining_stock[(origin, medicine_id)] / max(float(donor["forecast_daily"]), 0.01), 1),
                    "priority_score": round(score, 1),
                    "status": "Pending human approval",
                    "reason": (
                        f"{recipient['facility_name']} has {recipient['days_of_cover']:.1f} days of cover "
                        f"against a {recipient['risk_horizon_days']:.0f}-day replenishment horizon. "
                        f"The donor retains at least {reserve_days} days of forecast demand. "
                        f"Batch {batch['batch_id']} is due to expire in {days_left} days; the receiving "
                        f"facility is forecast to consume this quantity before expiry after {transit:g} day transit."
                    ),
                })
                if desired_units <= 0 or len(proposals) > proposal_count_before_donor:
                    break
            # Keep one consolidated proposal per recipient-medicine pair. A
            # residual gap is left for procurement rather than fragmenting the
            # recommendation across several lots or donors.
            if desired_units <= 0 or len(proposals) > proposal_count_before_donor:
                break

    return pd.DataFrame(proposals)


def build_procurement_plan(
    inventory_analysis: pd.DataFrame,
    transfers: pd.DataFrame,
    target_cover_days: int = TARGET_COVER_DAYS,
) -> pd.DataFrame:
    """Calculate residual replenishment after proposed transfers are accounted for."""
    planned_in = {}
    if not transfers.empty:
        planned_in = transfers.groupby(["to_facility_id", "medicine_id"])["quantity"].sum().to_dict()
    planned_out = {}
    if not transfers.empty:
        planned_out = transfers.groupby(["from_facility_id", "medicine_id"])["quantity"].sum().to_dict()

    rows: list[dict[str, Any]] = []
    for row in inventory_analysis.to_dict("records"):
        fid, mid = str(row["facility_id"]), str(row["medicine_id"])
        incoming = float(planned_in.get((fid, mid), 0))
        outgoing = float(planned_out.get((fid, mid), 0))
        projected = max(0.0, float(row["on_hand"]) + incoming - outgoing)
        target = float(row["forecast_daily"]) * target_cover_days
        reorder = max(0.0, target - projected)
        # Round up to whole stock units for an actionable request.
        qty = int(math.ceil(reorder))
        if qty <= 0:
            continue
        urgency = "Urgent" if row["risk_level"] in {"Critical", "High"} else "Planned"
        rows.append({
            "facility_id": fid,
            "facility": row["facility_name"],
            "medicine_id": mid,
            "medicine": row["medicine_name"],
            "unit": row["unit"],
            "current_stock": int(row["on_hand"]),
            "planned_transfer_in": int(incoming),
            "target_stock_21d": int(math.ceil(target)),
            "recommended_order_qty": qty,
            "lead_time_days": int(row["lead_time_days"]),
            "days_of_cover": round(float(row["days_of_cover"]), 1),
            "estimated_cost_inr": round(qty * float(row["unit_cost_inr"]), 2),
            "priority": urgency,
            "reason": f"Cover target is {target_cover_days} days; {row['risk_level'].lower()} stock risk with {row['days_of_cover']:.1f} days of cover.",
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["priority", "days_of_cover"], ascending=[True, True]).reset_index(drop=True)


def backtest_forecast(consumption: pd.DataFrame) -> dict[str, float | int]:
    """One-step walk-forward baseline assessment over the final 14 days."""
    errors: list[float] = []
    actuals: list[float] = []
    for (fid, mid), group in consumption.groupby(["facility_id", "medicine_id"]):
        group = group.sort_values("date").reset_index(drop=True)
        if len(group) < 45:
            continue
        for idx in range(len(group) - 14, len(group)):
            past = group.iloc[:idx]["consumed_units"].astype(float)
            prediction = 0.60 * past.tail(7).mean() + 0.40 * past.tail(30).mean()
            actual = float(group.iloc[idx]["consumed_units"])
            errors.append(abs(actual - prediction))
            actuals.append(actual)
    mae = float(np.mean(errors)) if errors else 0.0
    wape = float(np.sum(errors) / max(np.sum(actuals), 0.01) * 100) if errors else 0.0
    return {"mae": mae, "wape_pct": wape, "observations": len(errors)}


def facility_health(inventory_analysis: pd.DataFrame) -> pd.DataFrame:
    grouped = inventory_analysis.groupby(["facility_id", "facility_name"], as_index=False).agg(
        tracked_medicines=("medicine_id", "count"),
        critical=("risk_level", lambda x: int((x == "Critical").sum())),
        high=("risk_level", lambda x: int((x == "High").sum())),
        stable=("risk_level", lambda x: int((x == "Stable").sum())),
        average_cover_days=("days_of_cover", "mean"),
    )
    grouped["at_risk"] = grouped["critical"] + grouped["high"]
    return grouped.sort_values(["at_risk", "average_cover_days"], ascending=[False, True])
