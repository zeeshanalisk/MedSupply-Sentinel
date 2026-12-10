# MedSupply Sentinel Overview

## One-line pitch

**MedSupply Sentinel predicts medicine stockouts before they happen, finds safe surplus across nearby facilities, and turns the remaining gap into an explainable procurement plan.**

## Problem

Healthcare facilities can experience medicine shortages even when the same medicine is available elsewhere in the network. Disconnected inventory records, changing consumption, expiry risk and replenishment lead times make reactive procurement too late and redistribution difficult to coordinate.

## Solution

MedSupply Sentinel brings facility stock, historical consumption, batch-expiry information and simulated transport constraints into one decision-support workflow. It forecasts demand, detects stockout risk, identifies batches that need FEFO attention, matches safe surplus to at-risk facilities, and calculates residual procurement needs.

## What makes the workflow useful

1. **Predict before stockout:** calculate days of cover and compare it with lead time plus safety buffer; show the exact demand and stock inputs behind each flag.
2. **Reduce preventable expiry:** inspect batch dates and estimate how much inventory may remain unused before expiry.
3. **Redistribute responsibly:** only match the same medicine; protect the donor's reserve; check transport time, route distance and recipient consumption before expiry.
4. **Procure the residual gap:** subtract proposed inbound transfers before calculating the draft purchase quantity.
5. **Test resilience:** simulate demand surges and supplier delays to see which positions become high risk.
6. **Keep people in control:** all transfer actions are proposals; demo approvals are simulated and do not trigger physical operations.

## Demo data

The prototype has three fictional facilities, eight essential-medicine types, 24 facility–medicine positions, 90 days of daily consumption, batch expiry dates and an illustrative route network. The first three medicine stock values reproduce the challenge's illustrative A/B/C distribution. The demo data is regenerated relative to the current date so near-expiry scenarios remain visible.

## Technology

- Python for the forecast and decision engine
- Streamlit for the interactive web application
- Pandas and NumPy for data processing and deterministic simulation
- Plotly for forecast, stock trajectory and network visualisations
- Pytest and GitHub Actions for automated verification

No paid API, LLM credential, database, or external integration is required to run the demo.

## Validation snapshot

- 16 automated tests passing in the packaged project
- 24 synthetic facility–medicine positions
- 3 high-risk stock positions in the demonstration case
- 2 near-expiry batches in the demonstration case
- 2 feasible batch-aware transfer proposals in the demonstration case
- 336 held-out daily observations in the demo forecast back-test

These figures describe the synthetic demonstration only. They are not operational impact claims.

## Responsible-use statement

This is a prototype for supply-chain decision support. It does not diagnose, prescribe, dispense, purchase or dispatch medicines. All facilities, inventory, consumption, expiry and route data included in the demo are fictional. A real deployment must use approved and quality-checked facility records, validated lead times and transport data, authenticated roles, audit logs and authorised pharmacy/supply-chain review.
