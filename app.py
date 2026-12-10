from __future__ import annotations

from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from medsupply.demo_data import create_demo_data
from medsupply.engine import (
    SAFETY_STOCK_DAYS,
    TARGET_COVER_DAYS,
    analyse_expiry,
    analyse_inventory,
    backtest_forecast,
    build_procurement_plan,
    facility_health,
    forecast_demand,
    recommend_transfers,
)
from medsupply.validation import (
    DataValidationError,
    safe_csv_bytes,
    validate_batches,
    validate_history,
    validate_inventory,
    validate_upload_size,
)


st.set_page_config(
    page_title="MedSupply Sentinel | Last-Mile Intelligence",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      :root { --ink:#12233f; --muted:#65758d; --navy:#102b4e; --blue:#2463eb; --teal:#0d9488; --line:#e4eaf2; --panel:#ffffff; }
      html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
      .stApp { background:linear-gradient(180deg,#f5f8fc 0%,#f8fafc 42%,#f6f8fb 100%); }
      h1,h2,h3,h4 { font-family:'Manrope',sans-serif !important; letter-spacing:-.025em; color:var(--ink); }
      .block-container { padding-top:1.25rem; padding-bottom:2rem; max-width:1500px; }
      [data-testid="stSidebar"] { background:#102b4e; border-right:1px solid #1d4169; }
      [data-testid="stSidebar"] * { color:#e7f0fb !important; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 10px; border-radius:9px; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#1b416b; }
      [data-testid="stSidebar"] hr { border-color:#2b4d70; }
      .brand-wrap { padding:6px 2px 18px 2px; }
      .brand-mark { display:flex; gap:10px; align-items:center; }
      .brand-icon { width:42px;height:42px;border-radius:13px;background:linear-gradient(135deg,#2c83f6,#13b8a6);display:flex;align-items:center;justify-content:center;font-size:22px;box-shadow:0 8px 20px #071a3355; }
      .brand-title { font-family:'Manrope',sans-serif;font-size:18px;font-weight:800;line-height:1.1;color:#fff; }
      .brand-sub { font-size:10px;letter-spacing:.14em;text-transform:uppercase;color:#8fb4da;margin-top:4px; }
      .eyebrow { color:#52708f;font-size:11px;font-weight:700;letter-spacing:.12em;text-transform:uppercase; }
      .page-title { font-family:'Manrope',sans-serif;font-size:27px;font-weight:800;line-height:1.18;color:#12233f;margin:3px 0 5px; }
      .page-subtitle { color:#65758d;font-size:13px;margin-bottom:18px; }
      .top-strip { display:flex;align-items:center;justify-content:space-between;gap:10px;padding:12px 16px;background:#102b4e;border-radius:15px;color:#e7f0fb;margin:0 0 18px;box-shadow:0 8px 22px #102b4e12; }
      .top-strip strong { color:#fff; }
      .top-chip { padding:5px 9px;border-radius:20px;background:#24486d;color:#bfe6ff;font-size:10px;font-weight:700;letter-spacing:.06em;white-space:nowrap; }
      .metric-card { height:112px;background:#fff;border:1px solid var(--line);border-radius:14px;padding:15px 16px;box-shadow:0 4px 18px #17375e08; }
      .metric-label { color:#718198;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase; }
      .metric-value { color:#142a48;font-family:'Manrope',sans-serif;font-size:29px;font-weight:800;line-height:1.25;margin-top:8px; }
      .metric-note { color:#8290a3;font-size:11px;margin-top:3px; }
      .panel { background:#fff;border:1px solid var(--line);border-radius:15px;padding:16px 18px;box-shadow:0 4px 18px #17375e08; }
      .panel-title { font-family:'Manrope',sans-serif;font-size:15px;font-weight:800;color:#183454;margin:0 0 4px; }
      .panel-caption { color:#8190a4;font-size:11px;margin-bottom:12px; }
      .section-kicker { color:#56708d;font-size:10px;font-weight:800;letter-spacing:.12em;text-transform:uppercase;margin-bottom:5px; }
      .alert-row { display:flex;align-items:flex-start;gap:10px;padding:11px 0;border-bottom:1px solid #edf1f6; }
      .alert-row:last-child { border-bottom:0; }
      .alert-dot { width:9px;height:9px;border-radius:50%;margin-top:5px;flex:0 0 auto; }
      .alert-main { font-size:12px;font-weight:700;color:#1c3555; }
      .alert-meta { font-size:11px;color:#8190a4;margin-top:2px; }
      .status-pill { display:inline-block;border-radius:20px;padding:4px 8px;font-size:10px;font-weight:800;letter-spacing:.02em; }
      .pill-critical { background:#fee8e8;color:#b42318; }
      .pill-high { background:#fff1df;color:#a45108; }
      .pill-watch { background:#fff8d7;color:#8b6b00; }
      .pill-stable { background:#e5f7f1;color:#08785e; }
      .pill-info { background:#eaf2ff;color:#2458a6; }
      .reason-box { background:#f2f7ff;border:1px solid #dce9fb;border-left:3px solid #3478e5;border-radius:10px;padding:11px 13px;color:#395574;font-size:12px;line-height:1.55; }
      .footnote { color:#8b98a9;font-size:10px;line-height:1.5; }
      .stButton > button { border-radius:9px;font-weight:700;border:1px solid #dbe4ef; }
      .stDownloadButton > button { border-radius:9px;font-weight:700; }
      div[data-testid="stDataFrame"] { border:1px solid #e4eaf2;border-radius:10px;overflow:hidden; }
      div[data-testid="stMetric"] { background:#fff;border:1px solid var(--line);padding:12px 14px;border-radius:12px; }
      .stTabs [data-baseweb="tab-list"] { gap:8px; }
      .stTabs [data-baseweb="tab"] { background:#eef3f9;border-radius:8px 8px 0 0;padding:8px 14px; }
      .stTabs [aria-selected="true"] { background:#fff !important; }
      .stAlert { border-radius:10px; }
      @media (max-width: 800px) { .page-title{font-size:23px}.metric-card{height:100px}.metric-value{font-size:24px}.top-strip{align-items:flex-start;flex-direction:column} }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Session data ----------
if "demo_data" not in st.session_state:
    st.session_state.demo_data = create_demo_data(date.today())
if "inventory_override" not in st.session_state:
    st.session_state.inventory_override = None
if "consumption_override" not in st.session_state:
    st.session_state.consumption_override = None
if "batches_override" not in st.session_state:
    st.session_state.batches_override = None
if "transfer_status" not in st.session_state:
    st.session_state.transfer_status = {}

base = st.session_state.demo_data
inventory = st.session_state.inventory_override if st.session_state.inventory_override is not None else base["inventory"]
consumption = st.session_state.consumption_override if st.session_state.consumption_override is not None else base["consumption"]
batches = st.session_state.batches_override if st.session_state.batches_override is not None else base["batches"]
facilities = base["facilities"]
routes = base["routes"]
as_of = date.today()


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        """
        <div class="brand-wrap">
          <div class="brand-mark"><div class="brand-icon">✚</div><div><div class="brand-title">MedSupply</div><div class="brand-sub">Sentinel · Supply intelligence</div></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div class='section-kicker' style='color:#85a9cc'>WORKSPACE</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigate",
        ["Overview", "Inventory & batches", "Predictive intelligence", "Smart redistribution", "Procurement planner", "Reports & data"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("<div class='section-kicker' style='color:#85a9cc'>DEMO CONTEXT</div>", unsafe_allow_html=True)
    st.caption(f"As-of date · {as_of.strftime('%d %b %Y')}")
    st.caption(f"Facilities · {inventory['facility_id'].nunique()}")
    st.caption(f"Medicine-facility pairs · {len(inventory)}")
    st.markdown("---")
    st.markdown("<div style='font-size:11px;color:#a9c2dc;line-height:1.6'>Synthetic demonstration environment. Recommendations are decision support only and require authorised human review.</div>", unsafe_allow_html=True)


# ---------- Shared analytics ----------
analysis = analyse_inventory(inventory, consumption)
expiry = analyse_expiry(batches, analysis, as_of=as_of)
transfers = recommend_transfers(analysis, batches, routes, as_of=as_of)
procurement = build_procurement_plan(analysis, transfers)
health = facility_health(analysis)
backtest = backtest_forecast(consumption)

# Apply ephemeral approval status to the proposal table; this is not a dispatch action.
if not transfers.empty:
    transfers = transfers.copy()
    transfers["status"] = transfers["proposal_id"].map(
        lambda proposal_id: st.session_state.transfer_status.get(proposal_id, "Pending human approval")
    )

risk_count = int(analysis["risk_level"].isin(["Critical", "High"]).sum())
near_expiry_count = int(len(expiry))
pending_count = int((transfers["status"] == "Pending human approval").sum()) if not transfers.empty else 0


def page_header(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(f"<div class='eyebrow'>{kicker}</div><div class='page-title'>{title}</div><div class='page-subtitle'>{subtitle}</div>", unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str, accent: str = "#2463eb") -> None:
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value' style='color:{accent}'>{value}</div><div class='metric-note'>{note}</div></div>",
        unsafe_allow_html=True,
    )


def panel_heading(title: str, caption: str = "") -> None:
    st.markdown(f"<div class='panel-title'>{title}</div><div class='panel-caption'>{caption}</div>", unsafe_allow_html=True)


def risk_pill(level: str) -> str:
    css = {"Critical": "pill-critical", "High": "pill-high", "Watch": "pill-watch", "Stable": "pill-stable"}.get(level, "pill-info")
    return f"<span class='status-pill {css}'>{level}</span>"


def network_figure(transfer_df: pd.DataFrame) -> go.Figure:
    nodes = facilities.copy()
    fig = go.Figure()
    if not transfer_df.empty:
        for transfer in transfer_df.to_dict("records"):
            start = nodes.loc[nodes.facility_id == transfer["from_facility_id"]].iloc[0]
            end = nodes.loc[nodes.facility_id == transfer["to_facility_id"]].iloc[0]
            fig.add_trace(go.Scatter(
                x=[start.network_x, end.network_x], y=[start.network_y, end.network_y],
                mode="lines", line=dict(color="#2b83e8", width=2.5, dash="dot"),
                hovertemplate=f"{transfer['medicine_name']}: {transfer['from_facility']} → {transfer['to_facility']}<extra></extra>",
                showlegend=False,
            ))
    labels = nodes.apply(lambda r: f"{r.facility_name}<br><span style='font-size:10px'>{r.facility_type}</span>", axis=1)
    fig.add_trace(go.Scatter(
        x=nodes.network_x, y=nodes.network_y, mode="markers+text",
        marker=dict(size=22, color=["#ef6a68", "#17a78b", "#3278df"], line=dict(color="white", width=3)),
        text=nodes.facility_id, textposition="middle center", textfont=dict(color="white", size=9),
        customdata=np.stack([nodes.facility_name, nodes.facility_type], axis=-1),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(
        height=265, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[0.03, 0.98]), yaxis=dict(visible=False, range=[0.15, 0.98], scaleanchor="x", scaleratio=1),
    )
    return fig


def show_table(df: pd.DataFrame, columns: list[str] | None = None, height: int = 320) -> None:
    view = df[columns] if columns else df
    st.dataframe(view, use_container_width=True, hide_index=True, height=height)


st.markdown(
    "<div class='top-strip'><div><strong>LAST-MILE HEALTHCARE INTELLIGENCE</strong><div style='font-size:11px;color:#a9c5e2;margin-top:3px'>Predict shortages · Protect expiry windows · Coordinate surplus</div></div><div class='top-chip'>● SIMULATED DATA · HUMAN-IN-THE-LOOP</div></div>",
    unsafe_allow_html=True,
)


# ---------- Overview ----------
if page == "Overview":
    page_header("Command centre / 01", "Prevent the stockout before it happens.", "A single view of medicine availability, emerging shortages, expiry exposure and safe redistribution opportunities.")

    cols = st.columns(4, gap="medium")
    with cols[0]: metric_card("Tracked medicine positions", f"{len(analysis)}", f"{inventory['medicine_id'].nunique()} medicines · {inventory['facility_id'].nunique()} facilities")
    with cols[1]: metric_card("At risk of stockout", f"{risk_count}", "Critical or high risk before replenishment", "#d97706")
    with cols[2]: metric_card("Batches expiring ≤30 days", f"{near_expiry_count}", f"{expiry['units_at_risk'].sum():.0f} estimated units at risk" if not expiry.empty else "No near-expiry batches", "#d97706")
    with cols[3]: metric_card("Transfer proposals", f"{len(transfers)}", f"{pending_count} awaiting simulated review", "#0d9488")

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        panel_heading("Predictive stockout watchlist", "Facilities where forecast demand may exceed available stock before the replenishment window.")
        risk_rows = analysis.loc[analysis.risk_level.isin(["Critical", "High", "Watch"])].head(7)
        if risk_rows.empty:
            st.success("No current stockout risks detected in the selected data.")
        else:
            for row in risk_rows.to_dict("records"):
                dot = "#d92d20" if row["risk_level"] == "Critical" else "#e58a1b" if row["risk_level"] == "High" else "#c59a12"
                st.markdown(
                    f"<div class='alert-row'><div class='alert-dot' style='background:{dot}'></div><div style='flex:1'><div class='alert-main'>{row['medicine_name']} · {row['facility_name']}</div><div class='alert-meta'>{row['days_of_cover']:.1f} days of cover · replenishment horizon {row['risk_horizon_days']:.0f} days · {row['forecast_confidence']} forecast confidence</div></div><div>{risk_pill(row['risk_level'])}</div></div>",
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        panel_heading("Facility network", "Illustrative transfer links based on the synthetic route table.")
        st.plotly_chart(network_figure(transfers), use_container_width=True, config={"displayModeBar": False})
        st.markdown("<div class='footnote'>Schematic positions only — not a geographic map or live route estimate.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    below_left, below_right = st.columns([1.1, 1], gap="large")
    with below_left:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        panel_heading("Recommended next actions", "Ranked by the current risk and inventory picture.")
        if not transfers.empty:
            for transfer in transfers.head(3).to_dict("records"):
                st.markdown(
                    f"<div class='alert-row'><div class='alert-dot' style='background:#0d9488'></div><div style='flex:1'><div class='alert-main'>{transfer['quantity']} {transfer['unit']} {transfer['medicine_name']}: {transfer['from_facility']} → {transfer['to_facility']}</div><div class='alert-meta'>Batch {transfer['batch_id']} · {transfer['distance_km']:.0f} km · {transfer['transit_days']:g} transit days</div></div><span class='status-pill pill-info'>{transfer['priority_score']:.0f}/100</span></div>",
                    unsafe_allow_html=True,
                )
        if not procurement.empty:
            urgent = procurement.loc[procurement.priority == "Urgent"].head(2)
            for item in urgent.to_dict("records"):
                st.markdown(
                    f"<div class='alert-row'><div class='alert-dot' style='background:#d97706'></div><div style='flex:1'><div class='alert-main'>Procure {item['recommended_order_qty']} {item['unit']} {item['medicine']}</div><div class='alert-meta'>{item['facility']} · estimated ₹{item['estimated_cost_inr']:,.2f}</div></div><span class='status-pill pill-high'>Urgent</span></div>",
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)
    with below_right:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        panel_heading("Facility stock health", "Critical and high-risk medicine positions by facility.")
        health_view = health[["facility_name", "tracked_medicines", "critical", "high", "stable"]].rename(columns={
            "facility_name": "Facility", "tracked_medicines": "Tracked", "critical": "Critical", "high": "High", "stable": "Stable"
        })
        st.dataframe(health_view, use_container_width=True, hide_index=True, height=190)
        st.markdown(f"<div class='footnote'>Forecast back-test · MAE {backtest['mae']:.2f} units/day · WAPE {backtest['wape_pct']:.1f}% across {backtest['observations']} held-out observations. This is a simulated-data baseline, not a clinical validation.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='reason-box' style='margin-top:16px'><strong>Decision principle:</strong> stock cover is compared with the expected supplier lead time plus a configurable safety buffer. Redistribution is proposed only when a donor can retain its reserve, a batch can arrive and be consumed before expiry, and a known route is within the configured distance limit.</div>", unsafe_allow_html=True)


# ---------- Inventory ----------
elif page == "Inventory & batches":
    page_header("Inventory control / 02", "Know what is available — and what is about to be lost.", "Explore stock by facility and medicine, inspect batch-level expiry exposure, or load a validated inventory snapshot.")

    f1, f2, f3 = st.columns([1.2, 1, 1])
    facility_options = ["All facilities"] + sorted(inventory.facility_name.unique().tolist())
    selected_facility = f1.selectbox("Facility", facility_options)
    category_options = ["All categories"] + sorted(inventory.category.unique().tolist())
    selected_category = f2.selectbox("Medicine category", category_options)
    search = f3.text_input("Search medicine", placeholder="e.g. Paracetamol")
    inv_view = analysis.copy()
    if selected_facility != "All facilities": inv_view = inv_view.loc[inv_view.facility_name == selected_facility]
    if selected_category != "All categories": inv_view = inv_view.loc[inv_view.category == selected_category]
    if search.strip(): inv_view = inv_view.loc[inv_view.medicine_name.str.contains(search.strip(), case=False, na=False)]

    show_cols = ["facility_name", "medicine_name", "strength", "on_hand", "unit", "forecast_daily", "days_of_cover", "lead_time_days", "risk_level"]
    show_table(inv_view.rename(columns={
        "facility_name": "Facility", "medicine_name": "Medicine", "strength": "Strength", "on_hand": "On hand", "unit": "Unit",
        "forecast_daily": "Forecast/day", "days_of_cover": "Days cover", "lead_time_days": "Lead time (d)", "risk_level": "Risk"
    }), ["Facility", "Medicine", "Strength", "On hand", "Unit", "Forecast/day", "Days cover", "Lead time (d)", "Risk"], height=370)

    tab_batches, tab_upload = st.tabs(["Batch & expiry intelligence", "Upload data"])
    with tab_batches:
        if expiry.empty:
            st.success("No batches are due to expire within the next 30 days.")
        else:
            exp_view = expiry.copy().rename(columns={
                "facility_name": "Facility", "medicine_name": "Medicine", "batch_id": "Batch", "quantity": "Batch quantity",
                "expiry_date": "Expiry date", "days_to_expiry": "Days to expiry", "units_at_risk": "Estimated units at risk", "action": "Suggested action"
            })
            show_table(exp_view, ["Facility", "Medicine", "Batch", "Batch quantity", "Expiry date", "Days to expiry", "Estimated units at risk", "Suggested action"], height=240)
        st.markdown("<div class='reason-box'><strong>FEFO control:</strong> First-Expiry-First-Out prioritises batches with the earliest expiry. A near-expiry batch is not automatically a waste event: the engine estimates the quantity that may remain unused and checks whether a receiving facility can consume a transfer in time.</div>", unsafe_allow_html=True)
        if not expiry.empty:
            st.download_button("Download expiry review CSV", safe_csv_bytes(expiry), "expiry_review.csv", "text/csv")

    with tab_upload:
        st.markdown("<div class='panel-title'>Load a facility stock snapshot</div><div class='panel-caption'>Uploads are validated and held in this browser session only; they are not sent to an external API or persisted by this demo.</div>", unsafe_allow_html=True)
        st.download_button("Download inventory CSV template", safe_csv_bytes(inventory), "inventory_template.csv", "text/csv", key="inventory_template")
        uploaded_inventory = st.file_uploader("Inventory snapshot CSV", type=["csv"], key="inventory_upload", help="Required columns are documented in README.md. Maximum 2 MB.")
        if uploaded_inventory is not None:
            try:
                raw = uploaded_inventory.getvalue()
                validate_upload_size(raw)
                validated = validate_inventory(pd.read_csv(BytesIO(raw)))
                st.success(f"Validated {len(validated)} facility–medicine records. The new snapshot is active for this session.")
                if st.button("Use uploaded inventory", type="primary"):
                    st.session_state.inventory_override = validated
                    st.rerun()
            except (DataValidationError, UnicodeDecodeError, pd.errors.ParserError) as exc:
                st.error(f"Upload rejected: {exc}")
        if st.session_state.inventory_override is not None:
            if st.button("Restore synthetic demo inventory"):
                st.session_state.inventory_override = None
                st.rerun()
        st.markdown("<div class='footnote'>For a complete production workflow, also connect validated batch and consumption records from the facility’s approved inventory system. Do not upload patient-identifiable data.</div>", unsafe_allow_html=True)


# ---------- Prediction / scenario lab ----------
elif page == "Predictive intelligence":
    page_header("Predictive intelligence / 03", "See the shortage while there is still time to act.", "Transparent demand forecasting, stock-cover projections, confidence cues and a what-if stress test.")

    controls = st.container(border=True)
    with controls:
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 1])
        facility_name = c1.selectbox("Facility", sorted(inventory.facility_name.unique()), key="forecast_facility")
        facility_id = str(inventory.loc[inventory.facility_name == facility_name, "facility_id"].iloc[0])
        meds_for_facility = inventory.loc[inventory.facility_id == facility_id, ["medicine_id", "medicine_name"]].drop_duplicates()
        medicine_name = c2.selectbox("Medicine", meds_for_facility.medicine_name.tolist(), key="forecast_medicine")
        medicine_id = str(meds_for_facility.loc[meds_for_facility.medicine_name == medicine_name, "medicine_id"].iloc[0])
        horizon_days = c3.slider("Forecast horizon (days)", 7, 30, 14)
        safety_buffer = c4.slider("Safety buffer (days)", 1, 10, SAFETY_STOCK_DAYS)
        c5, c6 = st.columns(2)
        demand_surge = c5.slider("Demand surge scenario", 0, 100, 0, 5, help="Applies a temporary uplift to expected demand.")
        delay_days = c6.slider("Supplier delay scenario (days)", 0, 21, 0, help="Adds time to the procurement lead-time risk horizon.")

    selected_row = inventory.loc[(inventory.facility_id == facility_id) & (inventory.medicine_id == medicine_id)].iloc[0]
    forecast = forecast_demand(consumption, facility_id, medicine_id, float(selected_row.avg_daily_consumption))
    daily = float(forecast["forecast_daily"]) * (1 + demand_surge / 100.0)
    current_stock = float(selected_row.on_hand)
    projected_cover = current_stock / max(daily, 0.01)
    risk_horizon = float(selected_row.lead_time_days) + safety_buffer + delay_days
    projected_risk = "Critical" if projected_cover <= 3 else "High" if projected_cover < risk_horizon else "Watch" if projected_cover <= 21 else "Stable"

    m1, m2, m3, m4 = st.columns(4)
    with m1: st.metric("Forecast demand / day", f"{daily:.2f} {selected_row.unit}", f"{demand_surge:+d}% scenario")
    with m2: st.metric("Current stock cover", f"{projected_cover:.1f} days", f"{current_stock:.0f} units on hand")
    with m3: st.metric("Risk horizon", f"{risk_horizon:.0f} days", f"{selected_row.lead_time_days}d lead + {safety_buffer}d buffer + {delay_days}d delay")
    with m4: st.metric("Forecast confidence", str(forecast["confidence"]), f"{forecast['history_days']} history days · trend {forecast['trend_pct']:+.1f}%")

    left, right = st.columns([1.45, 1], gap="large")
    with left:
        hist = consumption.loc[(consumption.facility_id == facility_id) & (consumption.medicine_id == medicine_id)].copy()
        hist["date"] = pd.to_datetime(hist.date)
        hist = hist.sort_values("date").tail(30)
        future_dates = [pd.Timestamp(as_of + timedelta(days=i)) for i in range(1, horizon_days + 1)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.date, y=hist.consumed_units, name="Observed consumption", mode="lines", line=dict(color="#2869d8", width=2)))
        fig.add_trace(go.Scatter(x=future_dates, y=[daily] * horizon_days, name="Forecast", mode="lines", line=dict(color="#0d9488", width=3, dash="dash")))
        fig.add_trace(go.Scatter(x=future_dates + future_dates[::-1], y=[daily * 1.2] * horizon_days + [daily * 0.8] * horizon_days, fill="toself", fillcolor="rgba(13,148,136,.12)", line=dict(color="rgba(0,0,0,0)"), name="Illustrative ±20% band", hoverinfo="skip"))
        fig.update_layout(height=320, margin=dict(l=8, r=8, t=20, b=8), template="plotly_white", legend=dict(orientation="h", y=1.12), yaxis_title=f"Consumption ({selected_row.unit}/day)", xaxis_title="Date")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with right:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        panel_heading("Decision explanation", "Every risk flag is tied to visible inputs.")
        st.markdown(f"<div style='font-size:12px;color:#28415f;line-height:1.8'><b>1. Demand baseline</b><br>7-day, 30-day and 90-day consumption windows are blended; a capped recent trend adjustment is applied.<br><br><b>2. Stock cover</b><br>{current_stock:.0f} units ÷ {daily:.2f} units/day = <b>{projected_cover:.1f} days</b>.<br><br><b>3. Replenishment test</b><br>{projected_cover:.1f} days of cover vs {risk_horizon:.0f} days required (lead time + buffer + delay).<br><br><b>4. Outcome</b><br>{risk_pill(projected_risk)}<br><br><span style='color:#718198'>Trend: {forecast['trend_pct']:+.1f}% · volatility (CV): {forecast['volatility']:.2f} · held history: {forecast['history_days']} days.</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Project the stock trajectory under the selected scenario.
    proj_days = np.arange(0, horizon_days + 1)
    proj_stock = np.maximum(0, current_stock - proj_days * daily)
    proj_fig = go.Figure()
    proj_fig.add_trace(go.Scatter(x=proj_days, y=proj_stock, mode="lines+markers", name="Projected stock", line=dict(color="#2463eb", width=3), fill="tozeroy", fillcolor="rgba(36,99,235,.08)"))
    proj_fig.add_hline(y=float(selected_row.min_level), line_dash="dot", line_color="#d97706", annotation_text="Minimum stock level", annotation_position="top left")
    proj_fig.add_vline(x=risk_horizon, line_dash="dash", line_color="#d92d20", annotation_text="Replenishment horizon", annotation_position="top right")
    proj_fig.update_layout(height=270, template="plotly_white", margin=dict(l=8, r=8, t=24, b=8), xaxis_title="Days from today", yaxis_title="Projected units remaining")
    st.markdown("<div class='panel-title' style='margin-top:10px'>Projected stock trajectory</div><div class='panel-caption'>Assumes no replenishment or redistribution during this projection window.</div>", unsafe_allow_html=True)
    st.plotly_chart(proj_fig, use_container_width=True, config={"displayModeBar": False})

    stressed = analyse_inventory(inventory, consumption, demand_surge_pct=demand_surge, supplier_delay_days=delay_days, safety_stock_days=safety_buffer)
    stressed_risks = stressed.loc[stressed.risk_level.isin(["Critical", "High"])]
    st.info(f"Stress-test result: **{len(stressed_risks)} of {len(stressed)} positions** are now Critical or High risk under +{demand_surge}% demand and +{delay_days} supplier-delay days.")
    st.markdown("<div class='footnote'>Forecast model: explainable weighted moving-average baseline with a capped trend adjustment. The shaded forecast band is a visual sensitivity range, not a calibrated statistical prediction interval. Validate and retrain on local operational data before deployment.</div>", unsafe_allow_html=True)


# ---------- Redistribution ----------
elif page == "Smart redistribution":
    page_header("Network coordination / 04", "Move the stock that already exists.", "Match a facility's projected need with a neighbour's safe surplus, while respecting donor reserves, batch expiry and route constraints.")

    if transfers.empty:
        st.warning("No feasible transfer proposals were found under the current constraints. Procurement recommendations remain available.")
    else:
        t1, t2, t3, t4 = st.columns(4)
        with t1: st.metric("Transfer matches", len(transfers))
        with t2: st.metric("Units proposed", int(transfers.quantity.sum()))
        with t3: st.metric("Route distance", f"{transfers.distance_km.sum():.0f} km", "Sum of illustrative route estimates")
        with t4: st.metric("Median priority", f"{transfers.priority_score.median():.0f}/100")

        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        panel_heading("Transfer proposals", "Each proposal is a recommendation only. Approval changes the local demo status; it does not create a shipment.")
        for proposal in transfers.to_dict("records"):
            with st.container(border=True):
                col_main, col_status = st.columns([3.2, 1])
                with col_main:
                    st.markdown(f"**{proposal['medicine_name']} · {proposal['quantity']} {proposal['unit']}**")
                    st.markdown(f"{proposal['from_facility']}  →  **{proposal['to_facility']}**")
                    st.caption(f"Batch {proposal['batch_id']} · expires {proposal['batch_expiry']} · {proposal['distance_km']:.0f} km · {proposal['transit_days']:g} transit days")
                    st.write(proposal["reason"])
                    st.caption(f"Projected recipient cover after transfer: {proposal['recipient_cover_after_days']:.1f} days · donor cover after transfer: {proposal['donor_cover_after_days']:.1f} days · decision score {proposal['priority_score']:.0f}/100")
                with col_status:
                    status = proposal["status"]
                    st.markdown(f"**{status}**")
                    if status == "Pending human approval":
                        if st.button("Approve in demo", key=f"approve_{proposal['proposal_id']}", type="primary"):
                            st.session_state.transfer_status[proposal["proposal_id"]] = "Approved (simulation only)"
                            st.rerun()
                    else:
                        if st.button("Revoke demo approval", key=f"revoke_{proposal['proposal_id']}"):
                            st.session_state.transfer_status[proposal["proposal_id"]] = "Pending human approval"
                            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        st.download_button("Download transfer proposal CSV", safe_csv_bytes(transfers), "transfer_proposals.csv", "text/csv")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        panel_heading("Network connectivity", "Illustrative facility positions and proposed transfer links.")
        st.plotly_chart(network_figure(transfers), use_container_width=True, config={"displayModeBar": False})
        st.markdown("<div class='footnote'>Route distance and transit values are synthetic planning assumptions, not live travel data.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        panel_heading("Guardrails applied", "The matching engine blocks unsafe or unsupported transfers.")
        guards = [
            ("Medicine match", "Only the same medicine ID can satisfy a receiving facility's need."),
            ("Donor reserve", "Donor stock must remain above its reserve coverage target."),
            ("Expiry feasibility", "The batch must survive transit and leave time for expected consumption."),
            ("Transport constraint", f"A route must exist and be within {100} km."),
            ("Human approval", "No physical action or external transaction is triggered by this prototype."),
        ]
        for title, desc in guards:
            st.markdown(f"<div class='alert-row'><div class='alert-dot' style='background:#0d9488'></div><div><div class='alert-main'>{title}</div><div class='alert-meta'>{desc}</div></div></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ---------- Procurement ----------
elif page == "Procurement planner":
    page_header("Replenishment planning / 05", "Buy only what the network cannot safely cover.", "Estimate residual replenishment after feasible transfer proposals, using demand, on-hand stock and supplier lead times.")

    total_cost = float(procurement.estimated_cost_inr.sum()) if not procurement.empty else 0.0
    urgent_count = int((procurement.priority == "Urgent").sum()) if not procurement.empty else 0
    p1, p2, p3 = st.columns(3)
    with p1: st.metric("Purchase lines", len(procurement))
    with p2: st.metric("Urgent lines", urgent_count)
    with p3: st.metric("Estimated order value", f"₹{total_cost:,.2f}", "Synthetic unit costs")

    if procurement.empty:
        st.success("No procurement is required to reach the target cover under the current data and transfer plan.")
    else:
        proc_view = procurement.rename(columns={
            "facility": "Facility", "medicine": "Medicine", "current_stock": "Current stock", "planned_transfer_in": "Transfer in",
            "recommended_order_qty": "Order quantity", "unit": "Unit", "lead_time_days": "Lead time (d)",
            "days_of_cover": "Days cover", "estimated_cost_inr": "Estimated cost (₹)", "priority": "Priority", "reason": "Decision rationale"
        })
        show_table(proc_view, ["Facility", "Medicine", "Current stock", "Transfer in", "Order quantity", "Unit", "Lead time (d)", "Days cover", "Estimated cost (₹)", "Priority"], height=380)
        st.download_button("Download draft procurement plan", safe_csv_bytes(procurement), "draft_procurement_plan.csv", "text/csv")

        fig = go.Figure(go.Bar(
            x=procurement.estimated_cost_inr,
            y=procurement.apply(lambda r: f"{r['facility']} · {r['medicine']}", axis=1),
            orientation="h", marker_color="#2f78dc", text=procurement.estimated_cost_inr.map(lambda x: f"₹{x:,.0f}"), textposition="outside",
        ))
        fig.update_layout(height=max(300, len(procurement) * 30), margin=dict(l=8, r=60, t=15, b=8), template="plotly_white", xaxis_title="Estimated cost (INR)", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div class='reason-box'><strong>Procurement logic:</strong> target stock is calculated as forecast daily demand × 21 days. Feasible inbound transfers are deducted before calculating the remaining order quantity. Costs use illustrative unit prices and exclude taxes, supplier discounts, freight and contract terms. This is a draft planning estimate, not a purchase order.</div>", unsafe_allow_html=True)


# ---------- Reports and data ----------
elif page == "Reports & data":
    page_header("Performance & governance / 06", "Evidence for decisions. A clear trail for reviewers.", "Export risk, expiry, transfer and replenishment outputs; inspect the forecasting method and the data contracts behind the prototype.")

    report_tabs = st.tabs(["Operational KPIs", "Export centre", "Method & safeguards"])
    with report_tabs[0]:
        k1, k2, k3, k4 = st.columns(4)
        with k1: st.metric("Forecast MAE", f"{backtest['mae']:.3f}", "Units per day · holdout")
        with k2: st.metric("Forecast WAPE", f"{backtest['wape_pct']:.1f}%", "Lower is better")
        with k3: st.metric("Near-expiry lots", near_expiry_count, "Within 30 days")
        with k4: st.metric("At-risk positions", risk_count, "Critical + High")
        health_display = health.rename(columns={
            "facility_name": "Facility", "tracked_medicines": "Tracked medicines", "critical": "Critical", "high": "High",
            "stable": "Stable", "average_cover_days": "Average days cover", "at_risk": "At-risk positions"
        })
        show_table(health_display, ["Facility", "Tracked medicines", "Critical", "High", "Stable", "Average days cover", "At-risk positions"], 240)
        st.markdown("<div class='footnote'>WAPE = sum of absolute forecast errors ÷ sum of actual consumption, on the final 14 daily observations per series. It is a simulated-data back-test only; accuracy will vary with local data quality, reporting intervals, seasonality and demand shocks.</div>", unsafe_allow_html=True)

    with report_tabs[1]:
        exports = [
            ("Inventory risk register", analysis, "inventory_risk_register.csv"),
            ("Expiry review", expiry, "expiry_review.csv"),
            ("Transfer proposals", transfers, "transfer_proposals.csv"),
            ("Procurement plan", procurement, "draft_procurement_plan.csv"),
            ("Consumption history", consumption, "consumption_history.csv"),
            ("Batch register", batches, "batch_register.csv"),
        ]
        for title, df, filename in exports:
            with st.container(border=True):
                a, b = st.columns([3, 1])
                with a:
                    st.markdown(f"**{title}**")
                    st.caption(f"{len(df):,} rows · CSV export")
                with b:
                    st.download_button("Download CSV", safe_csv_bytes(df), filename, "text/csv", key=f"export_{filename}")
        st.markdown("<div class='footnote'>Exports use UTF-8 with BOM for spreadsheet compatibility. Text fields are neutralised against common spreadsheet formula-injection prefixes.</div>", unsafe_allow_html=True)

    with report_tabs[2]:
        st.markdown("### Forecast and decision method")
        st.markdown("**Demand forecast.** A weighted blend of the latest 7-day, 30-day and 90-day average consumption is adjusted by a capped recent trend. When history is missing, the supplied `avg_daily_consumption` baseline is used and confidence is marked Low.")
        st.markdown("**Stockout risk.** Days of cover = on-hand stock ÷ forecast daily consumption. The risk horizon = supplier lead time + safety buffer + scenario delay. Critical is flagged at three days of cover or less; High is flagged when cover is below the replenishment horizon.")
        st.markdown("**Expiry intelligence.** Batches within 30 days of expiry are reviewed using remaining shelf life, estimated consumption and a two-day handling allowance. The estimate is directional and should be checked against actual batch conditions and dispensing rules.")
        st.markdown("**Redistribution.** The engine matches identical medicines, protects the donor's minimum reserve, respects route limits, checks that goods can arrive before expiry, and estimates whether the recipient can consume the proposed quantity in time.")
        st.markdown("**Procurement.** A 21-day target is used for the demo. Proposed inbound transfers are netted off before draft order quantities are calculated.")
        st.markdown("### Security, safety and limitations")
        st.markdown("- Synthetic facility, inventory, demand, batch and route data; no real patient records are needed.")
        st.markdown("- CSV uploads are limited to 2 MB, validated for required columns, duplicate keys, finite non-negative quantities and valid dates, and kept in session memory.")
        st.markdown("- No external API, secret, account connection, automatic purchasing, stock dispatch or clinical recommendation is used.")
        st.markdown("- All transfer approvals are simulated. A production system requires authenticated roles, audit logs, verified route/transport data, data governance, cybersecurity review and authorised pharmacy/supply-chain approval.")
        st.markdown("- Forecast and risk thresholds are demonstration defaults. Validate against local historic stockout and consumption records before operational use.")
        st.markdown("### Data contracts")
        st.code(
            "Inventory: facility_id, facility_name, facility_type, district, medicine_id, medicine_name, strength, category, unit, on_hand, min_level, max_level, lead_time_days, avg_daily_consumption, unit_cost_inr\n"
            "History: date, facility_id, medicine_id, consumed_units\n"
            "Batches: batch_id, facility_id, medicine_id, quantity, expiry_date, unit_cost_inr",
            language="text",
        )


st.markdown("<div style='height:18px'></div><div class='footnote' style='text-align:center'>MEDSUPPLY SENTINEL · Prototype for the Last-Mile Healthcare Challenge · Synthetic data only · Decision support, not a clinical or operational system</div>", unsafe_allow_html=True)
