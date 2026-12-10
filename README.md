# MedSupply Sentinel

**Predict shortages before patients feel them.**

MedSupply Sentinel is a demo-ready, explainable supply-intelligence prototype for the *Last-Mile Healthcare Crisis: Preventing Essential Medicine Stockouts Before They Happen* challenge. It demonstrates how facility-level stock, historical consumption, batch-expiry dates and a small simulated transport network can be combined into preventive decisions.

> **Prototype boundary:** all included facilities, inventory, consumption, expiry dates, unit costs and route distances are synthetic. This is not a clinical system, a live logistics service or an automatically executing procurement tool. Every recommendation requires review by authorised personnel.

## What it demonstrates

- **Predictive stockout intelligence:** blended 7/30/90-day demand forecast, capped recent-trend adjustment, days-of-cover analysis, supplier lead-time comparison, risk flags and a walk-forward forecast back-test.
- **Expiry intelligence:** batch-level review for lots expiring within 30 days, estimated unused quantity, FEFO-oriented actions and transfer feasibility checks.
- **Smart redistribution:** same-medicine matching, donor reserve protection, route-distance limits, transit-time checks, batch expiry feasibility, recipient cover-after-transfer and an explainable decision trace.
- **Procurement planning:** residual order quantity and estimated cost after feasible inbound transfers are accounted for.
- **Scenario lab:** simulate demand uplift and supplier delay to see how the risk picture changes.
- **Operational reporting:** downloadable inventory risk register, expiry review, transfer proposals, procurement plan and consumption history.
- **Human-in-the-loop workflow:** transfer approvals are simulated locally; no shipment, purchase order or external action is triggered.

## Challenge example represented in the demo data

The first three medicine positions reproduce the example stock distribution from the prompt:

| Medicine | Facility A | Facility B | Facility C |
|---|---:|---:|---:|
| Paracetamol (Medicine X) | 5 | 100 | 20 |
| ORS (Medicine Y) | 80 | 10 | 15 |
| Amoxicillin (Medicine Z) | 20 | 15 | 120 |

The synthetic demand history is designed to demonstrate three at-risk positions, two near-expiry batches and two feasible transfer proposals. Values are generated relative to the current date so expiry alerts remain demonstrable after deployment.

## Run locally

Python 3.10 or later is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, typically `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Create a **public GitHub repository** and upload the contents of this folder (the repository root must contain `app.py` and `requirements.txt`).
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect the repository.
3. Select branch `main` (or your chosen default branch) and main file path `app.py`.
4. Deploy. No API key, secret, database or external service is required.
5. Open the deployed app and check all six sections, including the CSV downloads and scenario sliders.

The app is designed to fit comfortably within the challenge's 10 MB repository limit; generated demo data is created at runtime rather than committed as bulky CSV files.

## Tests and quality checks

```bash
pytest -q
```

Tests cover deterministic demo-data shape, forecast fallback, risk and expiry detection, batch-aware transfer guardrails, procurement netting, stress-test behaviour, CSV validation, upload limits and spreadsheet formula-injection protection.

## Data contracts for CSV uploads

The Inventory page accepts an inventory snapshot CSV with these required columns:

```text
facility_id, facility_name, facility_type, district, medicine_id, medicine_name,
strength, category, unit, on_hand, min_level, max_level, lead_time_days,
avg_daily_consumption, unit_cost_inr
```

Additional tables used by the engine:

```text
Consumption history: date, facility_id, medicine_id, consumed_units
Batch register: batch_id, facility_id, medicine_id, quantity, expiry_date, unit_cost_inr
```

Uploads are limited to 2 MB, validated for required columns, duplicate identifiers, finite non-negative numeric values and valid dates. Uploads remain in Streamlit session memory for the current session. Do not upload patient-identifiable information.

## Decision logic (transparent by design)

- Demand is estimated from recent consumption windows: 50% 7-day mean + 35% 30-day mean + 15% 90-day mean, adjusted by 35% of a recent 14-day trend change capped at ±25%.
- Days of cover = current stock ÷ forecast daily demand.
- Risk horizon = supplier lead time + safety-stock buffer + scenario delay.
- Critical risk is flagged at 3 days of cover or less; High risk is flagged when cover is below the risk horizon.
- Transfer matching protects a donor stock reserve (21 days by default; 45 days for ORS in the demo), checks an available batch, transit/expiry feasibility, route availability and distance.
- The draft procurement quantity targets 21 days of cover after inbound proposals are considered.

The shaded forecast band is an illustrative ±20% sensitivity range, not a statistically calibrated prediction interval. The baseline and thresholds are starting points for a challenge prototype. Real deployment needs local validation, auditability, user permissions, stronger data governance and integration with approved inventory systems.

## Security and responsible-use notes

- No generative-AI API key or third-party API is needed.
- No patient data, diagnosis or prescription workflow is collected.
- CSV import uses strict schemas, file-size limits, duplicate checks and numeric/date validation.
- CSV export neutralises common spreadsheet formula-injection prefixes in text cells.
- `.streamlit/secrets.toml`, virtual environments and caches are excluded from Git.
- No real transfer, procurement, supplier contact or clinical decision is executed.

## References informing the operational framing

- [WHO — Routine health information system and health facility data: last-mile logistics indicators](https://iris.who.int/handle/10665/382159) — inventory reconciliation, stockout rate, forecast accuracy, expiry and redistribution indicators.
- [DHIS2 — Data quality and data use for logistics](https://docs.dhis2.org/en/implement/logistics/data-quality-and-data-use.html) — interpreting understock/overstock, checking remaining shelf life and handling redistribution records.
- [NHSRC, Government of India — Assessment of IT-enabled Supply Chain Management of Medicines](https://www.nhsrcindia.org/sites/default/files/2025-08/Assessment%20of%20IT-enabled%20Supply%20Chain%20Management%20of%20Medicines.pdf) — Indian public-health supply-chain KPIs, forecasting, procurement, stock availability and distribution considerations.

---

**Project:** MedSupply Sentinel  
**Track:** Education / Healthcare supply-chain intelligence (as framed in the challenge brief)  
**Demo data:** Synthetic and reproducible  
**License:** MIT
