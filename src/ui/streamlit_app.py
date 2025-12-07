# src/ui/streamlit_app.py
import os, sys
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st

# Make project root importable as "src"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Service layer
from src.ui.service import ToolkitService

# Base Charts
from src.ui.charts import (
    scatter_moneyness_vs_score, bar_theta,
    iv_skew_chart, greeks_curve, risk_graph,
    heatmap_score, liquidity_map, edge_vs_spread,
    iv_term_structure, delta_vs_score, edge_after_costs_heatmap, pop_vs_dte,
    hist_pnl, cdf_pnl, ev_distribution, ev_vs_score, expected_move_cone,
    mc_prob_itm_vs_delta, mc_prob_itm_vs_dte, mc_expected_move_by_expiry,
    momentum_histogram, long_pnl_curve
)

# Enhanced Charts (MC/GBM what-ifs)
from src.ui.enhanced_charts import (
    time_to_profit_map, theta_burn_curve, liquidity_stress_single, expected_move_with_uncertainty
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Moneyzz Options Toolkit", layout="wide", initial_sidebar_state="expanded")

def render_altair(chart):
    """
    Streamlit version-safe Altair renderer:
    - Newer versions: width='stretch'
    - Older versions: use_container_width=True
    """
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)

@st.cache_resource
def get_service():
    return ToolkitService()

svc = get_service()

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _kelly_fraction(row: pd.Series) -> float:
    p = pd.to_numeric(row.get("mc_prob_itm"), errors="coerce")
    mid = pd.to_numeric(row.get("mid"), errors="coerce")
    theo = pd.to_numeric(row.get("theo"), errors="coerce")
    if not (np.isfinite(p) and np.isfinite(mid) and np.isfinite(theo)) or mid <= 0:
        return 0.0
    p = float(np.clip(p, 0.30, 0.80))
    b = float(np.clip((theo - mid) / max(mid, 1e-12), 0.0, 3.0))
    if b <= 1e-9:
        return 0.0
    f = (p * b - (1.0 - p)) / b
    return float(min(max(f, 0.0) * 0.25, 0.05))  # Kelly/4 with 5% hard cap

def _position_size_contracts(row: pd.Series, account_size: float) -> int:
    """Kelly-capped sizing with single-lot fallback if risk cap can fund one."""
    mid = pd.to_numeric(row.get("mid"), errors="coerce")
    if not np.isfinite(mid) or mid <= 0:
        return 0
    cost = 100.0 * float(mid)
    if cost <= 0:
        return 0
    f_kelly = _kelly_fraction(row)
    from src.config import RISK_PER_TRADE
    budget_kelly = f_kelly * float(account_size)
    budget_risk  = float(account_size) * float(RISK_PER_TRADE)
    max_afford_k = int(budget_kelly // cost)
    max_afford_r = int(budget_risk  // cost)
    n = min(max_afford_k, max_afford_r)
    if n == 0 and budget_risk >= cost:
        n = 1  # allow a 1-lot probe if the risk cap covers it
    return max(0, n)

def _apply_long_filters(df: pd.DataFrame, min_ev_long: float, require_liquidity: bool, max_ivhv_cap: float) -> pd.DataFrame:
    """BUY_OTM screen with user IV/HV cap and optional liquidity gate."""
    d = df.copy()
    if "mc_ev_long" in d.columns:
        d = d[pd.to_numeric(d["mc_ev_long"], errors="coerce") >= float(min_ev_long)]
    if "iv_hv" in d.columns:
        ivhv = pd.to_numeric(d["iv_hv"], errors="coerce")
        d = d[(ivhv > 0) & (ivhv <= float(max_ivhv_cap))]
    if "spot" in d.columns and "strike" in d.columns:
        m = np.abs(pd.to_numeric(d["strike"], errors="coerce") / pd.to_numeric(d["spot"], errors="coerce") - 1.0)
        d = d[m >= 0.05]  # OTM >= 5%
    if require_liquidity:
        oi = pd.to_numeric(d.get("open_interest", 0), errors="coerce").fillna(0)
        vol = pd.to_numeric(d.get("volume", 0), errors="coerce").fillna(0)
        d = d[(oi >= 100) & (vol >= 10)]
    return d

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.header("Controls")

preset = st.sidebar.selectbox(
    "Preset Strategy",
    [
        "Custom",
        "Weekly Theta (Short)",
        "Monthly Theta (Short)",
        "Directional OTM (Long)",
        "Long OTM Directional"  # default — your main use-case
    ],
    index=4
)

use_enh_pop = st.sidebar.checkbox("Enhanced POP (regime-aware)", value=True)
enable_mc = st.sidebar.checkbox("Enable Monte-Carlo (1,000 sims)", value=True)

symbols_input = st.sidebar.text_input("Symbols (comma-sep)", value="DNN")
symbols = [s.strip().upper() for s in symbols_input.split(",") if s.strip()]

# DTE & delta defaults by preset
if preset == "Weekly Theta (Short)":
    dte_default = (7, 14); delta_band = (0.15, 0.30)
elif preset == "Monthly Theta (Short)":
    dte_default = (25, 45); delta_band = (0.15, 0.30)
elif preset == "Directional OTM (Long)":
    dte_default = (21, 45); delta_band = (0.25, 0.35)
elif preset == "Long OTM Directional":
    dte_default = (21, 60); delta_band = (0.10, 0.30)
else:
    dte_default = (30, 60); delta_band = (0.20, 0.35)

dte_min, dte_max = st.sidebar.slider("DTE range (days)", 1, 365, dte_default, step=1)
delta_min, delta_max = st.sidebar.slider("Target |Δ| range", 0.05, 0.60, delta_band, step=0.01)

right_choice = st.sidebar.radio("Right", ["Both", "Calls", "Puts"], index=1)  # default Calls
right = None if right_choice == "Both" else right_choice[0].upper()

max_spread_pct = st.sidebar.slider("Max spread % of mid", 0.01, 0.60, 0.15, step=0.01)
min_oi = st.sidebar.number_input("Min Open Interest (table filter)", value=10, step=10)

# Long-OTM emphasis
st.sidebar.divider()
st.sidebar.caption("Long OTM: flip for profit")
min_ev_long = st.sidebar.slider("Min MC EV_long ($/share)", 0.00, 0.50, 0.05, step=0.01)
max_ivhv_cap = st.sidebar.slider("Max IV/HV (cheap vol cap)", 0.90, 2.00, 1.35, step=0.05)
liq_required = st.sidebar.checkbox("Require liquid OTM (OI>100 & Vol>10)", value=False)
account_size = st.sidebar.number_input("Account Size ($)", value=10_000, min_value=1_000, step=1_000)

top_n = st.sidebar.slider("Top N (ranker)", 5, 50, 15)
run_scan = st.sidebar.button("🔎 Run Scan", type="primary")

# Position capture
st.sidebar.divider()
st.sidebar.caption("Add Position")
ap_symbol = st.sidebar.text_input("Symbol", value="UEC")
ap_expiry = st.sidebar.text_input("Expiry (YYYY/MM/DD)", value=datetime.now().strftime("%Y/%m/%d"))
ap_strike = st.sidebar.number_input("Strike", value=15.0, step=0.5)
ap_right = st.sidebar.selectbox("Right", ["C","P"], index=0)
ap_qty = st.sidebar.number_input("Qty (+long / -short)", value=1, step=1)
ap_entry = st.sidebar.number_input("Entry Price", value=0.50, step=0.05, format="%.2f")
if st.sidebar.button("➕ Add"):
    try:
        pos_id = svc.add_position(ap_symbol, ap_expiry, ap_strike, ap_right, ap_entry, ap_qty)
        st.sidebar.success(f"Added position ID {pos_id}")
    except Exception as e:
        st.sidebar.error(f"Add failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# SCANNER TAB
# ─────────────────────────────────────────────────────────────────────────────
tab_scan, tab_positions, tab_reports = st.tabs(["🔬 Scanner", "📊 Positions", "📄 Reports"])

with tab_scan:
    st.header("Scanner")

    # Ranker overrides (mapped correctly to env)
    ranker_config = {
        "use_enhanced_pop": use_enh_pop,
        "sell_delta_min": delta_min,
        "sell_delta_max": delta_max,
        "spread_pct_max": max_spread_pct,
        "pop_weight": 0.20 if "Theta" in preset else 0.10,
        "enable_mc": enable_mc,
        "mc_paths": 1000,
        "mc_seed": 42,
        "momentum_weight": 0.15,  # μ/σ support for longs
    }

    if run_scan:
        with st.spinner("Running scan..."):
            try:
                run_id, ranked_df, csv_path = svc.scan(symbols, dte_min, dte_max, top_n, ranker_config)
                st.session_state["last_run_id"] = run_id
                st.session_state["last_ranked"] = ranked_df
                st.session_state["last_csv"] = csv_path
                st.success("Scan complete!")
            except Exception as e:
                import traceback
                st.error(f"Scan failed: {e}")
                st.code(traceback.format_exc())

    ranked_df: pd.DataFrame = st.session_state.get("last_ranked", pd.DataFrame())
    if ranked_df.empty:
        st.info("Run a scan to see results.")
    else:
        st.subheader("Ranked Results")

        # Base table view filters
        display_df = ranked_df.copy()
        display_df["abs_delta"] = pd.to_numeric(display_df.get("delta", 0), errors="coerce").abs()
        if right in ("C","P"):
            display_df = display_df[display_df["right"] == right]
        display_df = display_df[
            display_df["dte"].between(dte_min, dte_max)
            & display_df["abs_delta"].between(delta_min, delta_max)
        ]

        # Keep rows with any quotes OR (IV present & OI >= min_oi) to inspect thin chains
        has_quotes = (
            display_df.get("bid", 0).fillna(0) > 0
        ) | (
            display_df.get("ask", 0).fillna(0) > 0
        ) | (
            display_df.get("last", 0).fillna(0) > 0
        )
        fallback_ok = (
            pd.to_numeric(display_df.get("implied_vol", 0), errors="coerce").fillna(0) > 0
        ) & (
            pd.to_numeric(display_df.get("open_interest", 0), errors="coerce").fillna(0) >= min_oi
        )
        display_df = display_df[has_quotes | fallback_ok]

        # Long-OTM resale view (user-controlled IV/HV cap)
        long_otm_view = _apply_long_filters(
            display_df, min_ev_long=min_ev_long, require_liquidity=liq_required, max_ivhv_cap=max_ivhv_cap
        )

        # Results table
        st.markdown("### Results (filtered)")
        view_cols = [c for c in [
            "symbol","right","expiry","dte","strike","spot","bid","ask","mid",
            "spread_pct","edge","edge_after_costs","edge_pct","implied_vol","sigma","iv_hv",
            "delta","theta","pop","mc_prob_itm","mc_prob_expire_otm","mc_ev_short","mc_ev_long","mc_expected_move",
            "momentum_score","score","signal","exit_suggest","open_interest","volume"
        ] if c in display_df.columns]
        st.dataframe(display_df[view_cols], hide_index=True)

        # 🧭 Long-OTM ideas (buy→resell)
        st.markdown("### 🧭 Long-OTM Ideas (resale before expiry)")
        ideas_df = long_otm_view.copy()
        if ideas_df.empty:
            st.caption("No BUY_OTM candidates under current filters.")
        else:
            ideas_df["contracts"] = ideas_df.apply(lambda r: _position_size_contracts(r, account_size), axis=1)
            cols = [c for c in [
                "symbol","right","expiry","dte","strike","spot","mid",
                "mc_prob_itm","mc_ev_long","iv_hv","momentum_score",
                "open_interest","volume","exit_suggest","reason","contracts"
            ] if c in ideas_df.columns]
            st.dataframe(
                ideas_df.sort_values(["mc_ev_long","mc_prob_itm"], ascending=[False, False])[cols].head(8),
                hide_index=True
            )

            # Candidate inspector: always show the top CALL (even if contracts==0)
            pick = ideas_df[ideas_df["right"] == "C"].copy()
            if pick.empty:
                pick = ideas_df.copy()
            pick = pick.sort_values(["mc_ev_long","mc_prob_itm"], ascending=[False, False]).head(1)
            if not pick.empty:
                st.markdown("#### Candidate Inspector")
                r = pick.iloc[0].to_dict()
                c1, c2 = st.columns(2)
                with c1:
                    ch = time_to_profit_map(r, targets=(0.5, 1.0))
                    if ch: render_altair(ch)
                with c2:
                    ch = theta_burn_curve(r, iv_shocks=(-0.10, 0.0, +0.10))
                    if ch: render_altair(ch)

                contracts = int(pick.iloc[0].get("contracts", 0))
                ch_ls = liquidity_stress_single(r, contracts)
                if ch_ls: render_altair(ch_ls)

                ch_um = expected_move_with_uncertainty(r)
                if ch_um: render_altair(ch_um)

        # ----- Charts -----
        st.subheader("Charts")
        chart_type = st.selectbox(
            "Chart Type",
            [
                "All",
                "Moneyness vs Score", "Theta Bars",
                "IV Skew", "IV Term Structure", "Expected Move Cone",
                "Greeks Curve", "Score Heatmap",
                "Liquidity Map", "Edge vs Spread",
                "Δ vs Score", "Edge After Costs Heatmap",
                "POP vs DTE", "EV Distribution", "EV vs Score",
                "MC: P(ITM) vs |Δ|", "MC: P(ITM) vs DTE", "MC: Expected Move by Expiry",
                "Momentum Histogram", "Long PnL Curve"
            ],
            index=0
        )

        def _show(ch, expl: str):
            if ch is not None:
                render_altair(ch)
                st.caption(expl)
            else:
                st.info("Not enough data for this chart.")

        if chart_type == "All":
            _show(scatter_moneyness_vs_score(display_df), "Score vs |moneyness|; bubble size = |θ|.")
            _show(bar_theta(display_df), "|θ| by symbol.")
            _show(iv_skew_chart(display_df), "Call/put IV across moneyness.")
            _show(iv_term_structure(display_df), "Mean IV per expiry.")
            _show(expected_move_cone(display_df), "±1σ GBM band by expiry.")
            _show(greeks_curve(display_df, "delta"), "Delta vs strike.")
            _show(heatmap_score(display_df), "Score by DTE × |moneyness|.")
            _show(liquidity_map(display_df), "Volume × OI scatter.")
            _show(edge_vs_spread(display_df), "Edge feasibility vs spread%.")
            _show(delta_vs_score(display_df, (delta_min, delta_max)), "Use the highlighted Δ band.")
            _show(edge_after_costs_heatmap(display_df), "Realizable edge heatmap.")
            _show(pop_vs_dte(display_df), "POP across time.")
            _show(ev_distribution(display_df), "SELL EV distribution (sanity).")
            _show(ev_vs_score(display_df), "Score vs SELL EV.")
            _show(mc_prob_itm_vs_delta(display_df), "MC P(ITM) vs |Δ|.")
            _show(mc_prob_itm_vs_dte(display_df), "MC P(ITM) vs DTE.")
            _show(mc_expected_move_by_expiry(display_df), "Median MC expected move per expiry.")
            _show(momentum_histogram(display_df), "Momentum score ~ μ/σ supports direction.")
            _show(long_pnl_curve(display_df), "MC EV_long vs DTE trend.")
        elif chart_type == "Moneyness vs Score":
            _show(scatter_moneyness_vs_score(display_df), "Bubble size = |θ|.")
        elif chart_type == "Theta Bars":
            _show(bar_theta(display_df), "Absolute θ per symbol.")
        elif chart_type == "IV Skew":
            _show(iv_skew_chart(display_df), "Smile/smirk across strikes.")
        elif chart_type == "IV Term Structure":
            _show(iv_term_structure(display_df), "Mean IV per expiry.")
        elif chart_type == "Expected Move Cone":
            _show(expected_move_cone(display_df), "±1σ GBM band by expiry.")
        elif chart_type == "Greeks Curve":
            greek_sel = st.selectbox("Greek", ["delta","gamma","theta","vega"])
            _show(greeks_curve(display_df, greek_sel), f"{greek_sel.capitalize()} vs strike.")
        elif chart_type == "Score Heatmap":
            _show(heatmap_score(display_df), "Avg score by bucket.")
        elif chart_type == "Liquidity Map":
            _show(liquidity_map(display_df), "Volume × OI.")
        elif chart_type == "Edge vs Spread":
            _show(edge_vs_spread(display_df), "Edge feasibility.")
        elif chart_type == "Δ vs Score":
            _show(delta_vs_score(display_df, (delta_min, delta_max)), "Match Δ band to preset.")
        elif chart_type == "Edge After Costs Heatmap":
            _show(edge_after_costs_heatmap(display_df), "Realizable edge heatmap.")
        elif chart_type == "POP vs DTE":
            _show(pop_vs_dte(display_df), "POP across time.")
        elif chart_type == "EV Distribution":
            _show(ev_distribution(display_df), "SELL EV distribution.")
        elif chart_type == "EV vs Score":
            _show(ev_vs_score(display_df), "Score vs SELL EV.")
        elif chart_type == "MC: P(ITM) vs |Δ|":
            _show(mc_prob_itm_vs_delta(display_df), "For longs, avoid tiny P(ITM) unless IV is very cheap.")
        elif chart_type == "MC: P(ITM) vs DTE":
            _show(mc_prob_itm_vs_dte(display_df), "Pick time windows that fit your thesis.")
        elif chart_type == "MC: Expected Move by Expiry":
            _show(mc_expected_move_by_expiry(display_df), "Median expected move (MC).")
        elif chart_type == "Momentum Histogram":
            _show(momentum_histogram(display_df), "μ/σ distribution.")
        elif chart_type == "Long PnL Curve":
            _show(long_pnl_curve(display_df), "EV_long vs DTE trend (per-option).")

# ─────────────────────────────────────────────────────────────────────────────
# POSITIONS TAB
# ─────────────────────────────────────────────────────────────────────────────
with tab_positions:
    st.header("Positions")
    pos_df = svc.get_open_positions()
    if pos_df.empty:
        st.info("No open positions.")
    else:
        st.dataframe(pos_df, hide_index=True)
        if st.button("📸 Snapshot PnL now"):
            n = svc.snapshot(st.session_state.get("last_run_id", 0) or 0)
            st.success(f"Snapshot rows added: {n}")

        # Risk graph demo on first row
        try:
            pos_row = pos_df.iloc[0].to_dict()
            sim_df = svc.simulate_position_pnl(pos_row)
            if not sim_df.empty:
                ch = risk_graph(sim_df)
                if ch is not None:
                    render_altair(ch)
        except Exception:
            pass

# ─────────────────────────────────────────────────────────────────────────────
# REPORTS TAB
# ─────────────────────────────────────────────────────────────────────────────
with tab_reports:
    st.header("Reports")
    files = svc.list_reports()
    if not files:
        st.info("No reports yet. Run scans to generate.")
    else:
        for f in files:
            st.write(f"• {os.path.basename(f)} ({os.path.getsize(f)} bytes)")
            with open(f, "rb") as data:
                st.download_button("📥 Download", data, file_name=os.path.basename(f), key=f)
