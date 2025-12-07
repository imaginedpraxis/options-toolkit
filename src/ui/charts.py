# src/ui/charts.py
import altair as alt
import pandas as pd
import numpy as np

def _safe(df: pd.DataFrame, cols) -> bool:
    return isinstance(df, pd.DataFrame) and not df.empty and all(c in df.columns for c in cols)

def _tt(df: pd.DataFrame, cols):
    return [c for c in cols if c in df.columns]

def _pct_axis(title):
    return alt.Axis(title=title, format=".0%")

def _money_axis(title):
    return alt.Axis(title=title, format="$.2f")

def _title(t):
    return dict(text=t)

# ─────────────────────────────────────────────────────────────────────────────

def scatter_moneyness_vs_score(df: pd.DataFrame):
    need = ["strike","spot","score","theta","right","signal"]
    if not _safe(df, need): return None
    d = df.copy()
    d = d[(pd.to_numeric(d["spot"], errors="coerce") > 0)]
    if d.empty: return None
    # FIX: make it truly absolute to match label and banding
    d["abs_moneyness"] = (d["strike"] / d["spot"] - 1.0).abs()
    d["theta_abs"] = pd.to_numeric(d["theta"], errors="coerce").abs()

    ch = (
        alt.Chart(d)
        .mark_circle(opacity=0.8)
        .encode(
            x=alt.X("abs_moneyness:Q", axis=_pct_axis("|Moneyness|"), scale=alt.Scale(nice=True)),
            y=alt.Y("score:Q", title="Score (0–1)", scale=alt.Scale(domain=(0,1))),
            size=alt.Size("theta_abs:Q", title="|θ|", legend=None),
            color=alt.Color("signal:N", title="signal"),
            shape=alt.Shape("right:N", title="Right"),
            tooltip=_tt(d, ["symbol","right","expiry","dte","strike","spot","mid","score","theta","pop","edge_after_costs","spread_pct"])
        )
        .properties(height=320, title=_title("Score vs |Moneyness|  (bubble = |θ|)"))
        .interactive()
    )
    band = alt.Chart(pd.DataFrame({"xl":[0.05], "xh":[0.20]})).mark_rect(opacity=0.06).encode(
        x=alt.X("xl:Q"), x2="xh:Q"
    )
    return band + ch

def bar_theta(df: pd.DataFrame):
    if not _safe(df, ["theta","symbol","signal"]): return None
    d = df.copy()
    d["theta_abs"] = pd.to_numeric(d["theta"], errors="coerce").abs()
    return (
        alt.Chart(d).mark_bar().encode(
            x=alt.X("symbol:N", title="Symbol"),
            y=alt.Y("theta_abs:Q", title="|Theta| per day"),
            color=alt.Color("signal:N", title="signal"),
            tooltip=_tt(d, ["symbol","expiry","right","strike","theta","score","signal","signal_reason"])
        ).properties(height=300, title=_title("Theta Decay by Symbol")).interactive()
    )

def iv_skew_chart(df: pd.DataFrame):
    need = ["strike","spot","implied_vol","right","expiry"]
    if not _safe(df, need): return None
    d = df.copy()
    d = d[(pd.to_numeric(d["spot"], errors="coerce") > 0)]
    if d.empty: return None
    d["moneyness"] = d["strike"] / d["spot"] - 1.0
    d["expiry"] = d["expiry"].astype(str)
    return (
        alt.Chart(d).mark_line(point=True).encode(
            x=alt.X("moneyness:Q", axis=_pct_axis("Moneyness (strike/spot − 1)")),
            y=alt.Y("implied_vol:Q", axis=_pct_axis("Implied Vol")),
            color=alt.Color("right:N", title="Right"),
            tooltip=_tt(d, ["symbol","expiry","right","strike","moneyness","implied_vol"])
        ).properties(height=300, title=_title("IV Skew (Calls vs Puts)")).facet(column="expiry:N", columns=2, spacing=10).interactive()
    )

def greeks_curve(df: pd.DataFrame, greek: str = "delta"):
    need = ["strike","expiry",greek,"right"]
    if not _safe(df, need): return None
    d = df.copy(); d["expiry"] = d["expiry"].astype(str)
    axis = _pct_axis("Delta") if greek == "delta" else alt.Axis(title=greek.capitalize())
    return (
        alt.Chart(d).mark_line(point=True).encode(
            x=alt.X("strike:Q", axis=alt.Axis(title="Strike")),
            y=alt.Y(f"{greek}:Q", axis=axis),
            color=alt.Color("right:N", title="Right"),
            tooltip=_tt(d, ["symbol","expiry","right","strike",greek,"theta","vega"])
        ).properties(height=300, title=_title(f"{greek.capitalize()} vs Strike")).facet(column="expiry:N", columns=2, spacing=10).interactive()
    )

def risk_graph(df_sim: pd.DataFrame):
    if not _safe(df_sim, ["spot","pnl"]): return None
    base = (
        alt.Chart(df_sim).mark_line().encode(
            x=alt.X("spot:Q", axis=_money_axis("Underlying @ Expiry")),
            y=alt.Y("pnl:Q", axis=_money_axis("PnL ($)")),
            tooltip=_tt(df_sim, ["spot","pnl"])
        ).properties(height=300, title=_title("Risk Graph (PnL vs Spot)"))
    )
    if "breakeven" in df_sim.columns and pd.notna(df_sim["breakeven"].iloc[0]):
        be = alt.Chart(df_sim.iloc[:1]).mark_rule(strokeDash=[4,4]).encode(x="breakeven:Q")
        return (base + be).interactive()
    return base.interactive()

def heatmap_score(df: pd.DataFrame):
    need = ["score","strike","spot","dte","signal"]
    if not _safe(df, need): return None
    d = df.copy()
    d = d[(pd.to_numeric(d["spot"], errors="coerce") > 0)]
    d["abs_moneyness"] = (d["strike"] / d["spot"] - 1.0).abs()
    d["dte_bucket"] = pd.cut(d["dte"], bins=[0,7,14,21,30,45,60,90,120,180,365], right=True)
    d["mon_bucket"] = pd.cut(d["abs_moneyness"], bins=[0,0.05,0.10,0.15,0.20,0.30,0.50,1.0], right=True)
    g = d.groupby(["dte_bucket","mon_bucket"], as_index=False, observed=True)["score"].mean()
    g["score"] = g["score"].astype(float)
    return (
        alt.Chart(g).mark_rect().encode(
            x=alt.X("mon_bucket:N", title="|Moneyness|"),
            y=alt.Y("dte_bucket:N", title="DTE bucket"),
            color=alt.Color("score:Q", title="Avg Score", scale=alt.Scale(scheme="blues")),
            tooltip=["dte_bucket","mon_bucket",alt.Tooltip("score:Q", format=".3f")]
        ).properties(height=300, title=_title("Score Heatmap (DTE × |Moneyness|)")).interactive()
    )

def liquidity_map(df: pd.DataFrame):
    need = ["volume","open_interest","signal"]
    if not _safe(df, need): return None
    d = df.copy()
    d["volume"] = pd.to_numeric(d["volume"], errors="coerce").fillna(0)
    d["open_interest"] = pd.to_numeric(d["open_interest"], errors="coerce").fillna(0)
    return (
        alt.Chart(d).mark_circle(opacity=0.75).encode(
            x=alt.X("volume:Q", title="Volume"),
            y=alt.Y("open_interest:Q", title="Open Interest"),
            color=alt.Color("signal:N", title="signal"),
            tooltip=_tt(d, ["symbol","right","expiry","strike","volume","open_interest","spread_pct","mid"])
        ).properties(height=300, title=_title("Liquidity Map (Vol vs OI)")).interactive()
    )

def edge_vs_spread(df: pd.DataFrame):
    need = ["edge_after_costs","spread_pct","signal"]
    if not _safe(df, need): return None
    d = df.copy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["edge_after_costs","spread_pct"])
    return (
        alt.Chart(d).mark_circle(opacity=0.75).encode(
            x=alt.X("edge_after_costs:Q", axis=_money_axis("Edge After Costs ($/share)")),
            y=alt.Y("spread_pct:Q", axis=_pct_axis("Spread % of mid")),
            color=alt.Color("signal:N", title="signal"),
            tooltip=_tt(d, ["symbol","right","expiry","strike","mid","edge_after_costs","spread_pct","score"])
        ).properties(height=300, title=_title("Edge vs Spread (Feasibility)")).interactive()
    )

def delta_vs_score(df: pd.DataFrame, target_band=(0.20, 0.35)):
    need = ["delta","score","right","signal"]
    if not _safe(df, need): return None
    d = df.copy()
    d["abs_delta"] = pd.to_numeric(d["delta"], errors="coerce").abs()
    base = (
        alt.Chart(d).mark_circle(opacity=0.85).encode(
            x=alt.X("abs_delta:Q", axis=_pct_axis("|Delta|")),
            y=alt.Y("score:Q", title="Score (0–1)", scale=alt.Scale(domain=(0,1))),
            color=alt.Color("signal:N", title="signal"),
            shape=alt.Shape("right:N", title="Right"),
            tooltip=_tt(d, ["symbol","right","expiry","dte","strike","mid","score","theta","pop"])
        ).properties(height=300, title=_title("Score vs |Delta|")).interactive()
    )
    band = alt.Chart(pd.DataFrame({"l":[target_band[0]], "h":[target_band[1]]})).mark_rect(opacity=0.06).encode(
        x=alt.X("l:Q"), x2="h:Q"
    )
    return band + base

def edge_after_costs_heatmap(df: pd.DataFrame):
    need = ["edge_after_costs","strike","spot","dte"]
    if not _safe(df, need): return None
    d = df.copy()
    d = d[(pd.to_numeric(d["spot"], errors="coerce") > 0)]
    d["abs_moneyness"] = (d["strike"] / d["spot"] - 1.0).abs()
    d["dte_bucket"] = pd.cut(d["dte"], bins=[0,7,14,21,30,45,60,90,120,180,365], right=True)
    d["mon_bucket"] = pd.cut(d["abs_moneyness"], bins=[0,0.05,0.10,0.15,0.20,0.30,0.50,1.0], right=True)
    g = d.groupby(["dte_bucket","mon_bucket"], as_index=False, observed=True)["edge_after_costs"].mean()
    return (
        alt.Chart(g).mark_rect().encode(
            x=alt.X("mon_bucket:N", title="|Moneyness|"),
            y=alt.Y("dte_bucket:N", title="DTE bucket"),
            color=alt.Color("edge_after_costs:Q", title="Avg Edge ($/sh)", scale=alt.Scale(scheme="greenblue")),
            tooltip=["dte_bucket","mon_bucket",alt.Tooltip("edge_after_costs:Q", format="$.3f")]
        ).properties(height=300, title=_title("Edge After Costs Heatmap")).interactive()
    )

def iv_term_structure(df: pd.DataFrame):
    need = ["expiry","right","implied_vol"]
    if not _safe(df, need): return None
    d = df.copy()
    d["expiry"] = d["expiry"].astype(str)
    g = d.groupby(["expiry","right"], as_index=False)["implied_vol"].mean()
    return (
        alt.Chart(g).mark_line(point=True).encode(
            x=alt.X("expiry:N", title="Expiry", sort=None),
            y=alt.Y("implied_vol:Q", axis=_pct_axis("Mean IV"), scale=alt.Scale(zero=False)),
            color=alt.Color("right:N", title="Right"),
            tooltip=["expiry","right",alt.Tooltip("implied_vol:Q", format=".1%")]
        ).properties(height=300, title=_title("IV Term Structure (Mean per Expiry)")).interactive()
    )

def pop_vs_dte(df: pd.DataFrame):
    if not _safe(df, ["pop","dte","signal"]): return None
    d = df.copy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["pop","dte"])
    return (
        alt.Chart(d).mark_circle(opacity=0.8).encode(
            x=alt.X("dte:Q", title="DTE (days)"),
            y=alt.Y("pop:Q", axis=_pct_axis("POP")),
            color=alt.Color("signal:N", title="signal"),
            tooltip=_tt(d, ["symbol","right","expiry","strike","dte","pop","score"])
        ).properties(height=280, title=_title("POP vs DTE")).interactive()
    )

def hist_pnl(df: pd.DataFrame):
    if not _safe(df, ["pnl"]): return None
    return (
        alt.Chart(df).mark_bar().encode(
            x=alt.X("pnl:Q", axis=_money_axis("PnL at Expiry ($)"), bin=alt.Bin(maxbins=40)),
            y=alt.Y("count()", title="Frequency"),
            tooltip=[alt.Tooltip("pnl:Q", format="$.2f"), alt.Tooltip("count()", title="Freq")]
        ).properties(height=260, title=_title("PnL Histogram (Expiry)")).interactive()
    )

def cdf_pnl(df: pd.DataFrame):
    if not _safe(df, ["pnl"]): return None
    d = df.copy().sort_values("pnl").reset_index(drop=True)
    d["cdf"] = (d.index + 1) / len(d)
    return (
        alt.Chart(d).mark_line().encode(
            x=alt.X("pnl:Q", axis=_money_axis("PnL at Expiry ($)")),
            y=alt.Y("cdf:Q", title="Cumulative Probability"),
            tooltip=[alt.Tooltip("pnl:Q", format="$.2f"), alt.Tooltip("cdf:Q", format=".1%")]
        ).properties(height=260, title=_title("PnL CDF (Expiry)")).interactive()
    )

def ev_distribution(df: pd.DataFrame):
    if not _safe(df, ["ev"]): return None
    d = df.copy()
    d["ev"] = pd.to_numeric(d["ev"], errors="coerce")
    d = d.dropna(subset=["ev"])
    if d.empty: return None
    return (
        alt.Chart(d).mark_bar().encode(
            x=alt.X("ev:Q", axis=_money_axis("EV ($/share)"), bin=alt.Bin(maxbins=40)),
            y=alt.Y("count()", title="Frequency"),
            tooltip=[alt.Tooltip("ev:Q", format=".3f"), alt.Tooltip("count()", title="Freq")]
        ).properties(height=260, title=_title("EV Distribution")).interactive()
    )

def ev_vs_score(df: pd.DataFrame):
    need = ["ev","score","signal","right","strike","expiry","dte","pop","edge_after_costs","theta"]
    if not _safe(df, need): return None
    d = df.copy()
    d["ev"] = pd.to_numeric(d["ev"], errors="coerce")
    d = d.dropna(subset=["ev","score"])
    if d.empty: return None
    return (
        alt.Chart(d).mark_circle(size=60, opacity=0.65).encode(
            x=alt.X("score:Q", title="Score (0–1)"),
            y=alt.Y("ev:Q", axis=_money_axis("EV ($/share)")),
            color=alt.Color("signal:N", title="signal"),
            tooltip=["symbol","right","strike","expiry","dte","pop","ev","edge_after_costs","theta","score"]
        ).properties(height=260, title=_title("EV vs Score")).interactive()
    )

def expected_move_cone(df: pd.DataFrame):
    """±1σ GBM band for each expiry using spot & σ from the chain."""
    need = ["spot","sigma","expiry","dte"]
    if not _safe(df, need): return None
    d = df.copy()
    d = d[(pd.to_numeric(d["spot"], errors="coerce") > 0) & (pd.to_numeric(d["sigma"], errors="coerce") > 0)]
    if d.empty: return None
    d["expiry"] = d["expiry"].astype(str)

    rows = []
    for exp, g in d.groupby("expiry"):
        s0 = float(pd.to_numeric(g["spot"], errors="coerce").median())
        sig = float(pd.to_numeric(g["sigma"], errors="coerce").median())
        T = float(pd.to_numeric(g["dte"], errors="coerce").median())
        if not np.isfinite(s0) or not np.isfinite(sig) or not np.isfinite(T) or s0 <= 0 or sig <= 0 or T <= 0:
            continue
        tgrid = np.linspace(0.0, T, 30)
        # FIX: align with engine time basis — calendar days
        up = np.exp(sig * np.sqrt(tgrid / 365.25)) - 1.0
        dn = np.exp(-sig * np.sqrt(tgrid / 365.25)) - 1.0
        rows.append(pd.DataFrame({"expiry": exp, "day": tgrid, "upper": up, "lower": dn}))
    if not rows:
        return None
    cone = pd.concat(rows, ignore_index=True)

    base = alt.Chart(cone).properties(height=300).transform_fold(
        ["upper","lower"], as_=["band","move"]
    )
    area = base.mark_area(opacity=0.15).encode(
        x=alt.X("day:Q", title="Days from now"),
        y=alt.Y("move:Q", axis=_pct_axis("Expected ±1σ move")),
        color=alt.Color("expiry:N", legend=alt.Legend(title="Expiry"))
    )
    lines = base.mark_line().encode(
        x="day:Q", y="move:Q", color="expiry:N", detail="band:N",
        tooltip=["expiry","day",alt.Tooltip("move:Q", format=".1%")]
    )
    return (area + lines).properties(title=_title("Expected Move Cone (±1σ by Expiry)")).interactive()

# ─────────────────────────────────────────────────────────────────────────────
# NEW: MC & directional helpers
# ─────────────────────────────────────────────────────────────────────────────
def mc_prob_itm_vs_delta(df: pd.DataFrame):
    need = ["mc_prob_itm","delta","right","signal"]
    if not _safe(df, need): return None
    d = df.copy()
    d["abs_delta"] = pd.to_numeric(d["delta"], errors="coerce").abs()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["mc_prob_itm","abs_delta"])
    return (
        alt.Chart(d).mark_circle(opacity=0.85).encode(
            x=alt.X("abs_delta:Q", axis=_pct_axis("|Delta|")),
            y=alt.Y("mc_prob_itm:Q", axis=_pct_axis("MC P(ITM)")),
            color=alt.Color("signal:N", title="signal"),
            shape=alt.Shape("right:N", title="Right"),
            tooltip=_tt(d, ["symbol","right","expiry","strike","dte","mid","mc_prob_itm","mc_ev_long","mc_ev_short"])
        ).properties(height=300, title=_title("MC P(ITM) vs |Delta| (1,000 sims)")).interactive()
    )

def mc_prob_itm_vs_dte(df: pd.DataFrame):
    need = ["mc_prob_itm","dte","right","signal"]
    if not _safe(df, need): return None
    d = df.copy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["mc_prob_itm","dte"])
    return (
        alt.Chart(d).mark_circle(opacity=0.85).encode(
            x=alt.X("dte:Q", title="DTE (days)"),
            y=alt.Y("mc_prob_itm:Q", axis=_pct_axis("MC P(ITM)")),
            color=alt.Color("signal:N", title="signal"),
            shape=alt.Shape("right:N", title="Right"),
            tooltip=_tt(d, ["symbol","right","expiry","strike","dte","mid","mc_prob_itm","mc_ev_long","mc_ev_short"])
        ).properties(height=300, title=_title("MC P(ITM) vs DTE (1,000 sims)")).interactive()
    )

def mc_expected_move_by_expiry(df: pd.DataFrame):
    need = ["mc_expected_move","expiry"]
    if not _safe(df, need): return None
    d = df.copy()
    d["expiry"] = d["expiry"].astype(str)
    g = d.groupby("expiry", as_index=False)["mc_expected_move"].median()
    return (
        alt.Chart(g).mark_bar().encode(
            x=alt.X("expiry:N", title="Expiry", sort=None),
            y=alt.Y("mc_expected_move:Q", axis=_money_axis("MC Expected Move (median)")),
            tooltip=[alt.Tooltip("mc_expected_move:Q", title="Expected Move", format="$.2f"), "expiry:N"]
        ).properties(height=280, title=_title("MC Expected Move by Expiry (median, 1,000 sims)"))
    )

def momentum_histogram(df: pd.DataFrame):
    """
    Simple directional visual: distribution of momentum_score (μ/σ) if present.
    """
    if not _safe(df, ["momentum_score"]): return None
    d = df.copy()
    d["momentum_score"] = pd.to_numeric(d["momentum_score"], errors="coerce")
    d = d.dropna(subset=["momentum_score"])
    if d.empty: return None
    return (
        alt.Chart(d).mark_bar().encode(
            x=alt.X("momentum_score:Q", bin=alt.Bin(maxbins=30), title="Momentum Score (μ/σ)"),
            y=alt.Y("count()", title="Count"),
            tooltip=[alt.Tooltip("count()", title="Count")]
        ).properties(height=240, title=_title("Momentum Histogram (higher supports directional longs)")).interactive()
    )

def long_pnl_curve(df: pd.DataFrame):
    """
    Trend of MC EV_long vs DTE, per option row (scatter/line).
    """
    need = ["mc_ev_long","dte","signal"]
    if not _safe(df, need): return None
    d = df.copy()
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["mc_ev_long","dte"])
    if d.empty: return None
    return (
        alt.Chart(d).mark_circle(opacity=0.8).encode(
            x=alt.X("dte:Q", title="DTE (days)"),
            y=alt.Y("mc_ev_long:Q", axis=_money_axis("MC EV_long ($/share)")),
            color=alt.Color("signal:N", title="signal"),
            tooltip=_tt(d, ["symbol","right","expiry","strike","dte","mid","mc_prob_itm","mc_ev_long","iv_hv","momentum_score"])
        ).properties(height=260, title=_title("Long PnL Curve (EV_long vs DTE)")).interactive()
    )
