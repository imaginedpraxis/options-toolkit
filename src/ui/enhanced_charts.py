# src/ui/enhanced_charts.py
import altair as alt
import numpy as np
import pandas as pd

# Internal pricing
from src.models.black_scholes import BlackScholes

DAYS_PER_YEAR = 365.25

def _q_float(v, d=np.nan): 
    try:
        x = float(v); 
        return x if np.isfinite(x) else d
    except Exception:
        return d

def _as_iv(row):
    iv = _q_float(row.get("implied_vol"))
    if not np.isfinite(iv) or iv <= 0:
        iv = _q_float(row.get("sigma"))
    return float(iv) if np.isfinite(iv) and iv > 0 else np.nan

def _price_option(spot, strike, r, q, iv, tau, right):
    g = BlackScholes.price_and_greeks(spot, strike, r, q, iv, tau, right)
    p = float(np.asarray(g["price"]))
    return p

# ─────────────────────────────────────────────────────────────────────────────
# 1) Time-to-Profit Map (MC): chance to hit +50% or +100% premium before expiry
#    Approximates “can I flip this for a profit soon?”
# ─────────────────────────────────────────────────────────────────────────────
def time_to_profit_map(row: dict, targets=(0.50, 1.00), n_paths=1000, seed=42):
    s0   = _q_float(row.get("spot"))
    k    = _q_float(row.get("strike"))
    right= str(row.get("right","C")).upper()
    mid0 = _q_float(row.get("mid"))
    r    = 0.0  # keep neutral; if you carry R, wire it in
    q    = 0.0
    iv   = _as_iv(row)
    dte  = max(1, int(_q_float(row.get("dte"), 0)))

    if not all(np.isfinite([s0, k, mid0, iv])) or dte <= 1:
        return None

    rng = np.random.default_rng(seed)
    horizons = np.unique(np.clip(np.linspace(2, min(30, dte-1), 8).astype(int), 1, dte-1))
    out_rows = []
    for h in horizons:
        T_h   = h / DAYS_PER_YEAR
        T_rem = max(1.0 / DAYS_PER_YEAR, (dte - h) / DAYS_PER_YEAR)

        z = rng.standard_normal(n_paths)
        sigma = np.clip(iv, 1e-4, 5.0)
        mu = r  # risk-neutral
        ST = s0 * np.exp((mu - 0.5 * sigma**2) * T_h + sigma * np.sqrt(T_h) * z)

        # price option at horizon using remaining tau (flat IV)
        if right == "C":
            priced = np.array([_price_option(s, k, r, q, sigma, T_rem, "C") for s in ST])
        else:
            priced = np.array([_price_option(s, k, r, q, sigma, T_rem, "P") for s in ST])

        for tgt in targets:
            thr = mid0 * (1.0 + float(tgt))
            prob = float(np.mean(priced >= thr)) if thr > 0 else 0.0
            out_rows.append({"horizon_days": int(h), "target": f"+{int(tgt*100)}%", "prob": prob})

    df = pd.DataFrame(out_rows)
    if df.empty:
        return None
    return (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x=alt.X("horizon_days:Q", title="Holding Horizon (days)"),
            y=alt.Y("prob:Q", title="P(theo ≥ target)", axis=alt.Axis(format=".0%")),
            color=alt.Color("target:N", title="Premium Target"),
            tooltip=["horizon_days","target",alt.Tooltip("prob:Q", format=".1%")]
        )
        .properties(height=300, title="Time-to-Profit Map (Monte-Carlo)")
        .interactive()
    )

# ─────────────────────────────────────────────────────────────────────────────
# 2) Theta Burn Curve (what-if the spot stays flat; IV sensitivity ±10%)
# ─────────────────────────────────────────────────────────────────────────────
def theta_burn_curve(row: dict, iv_shocks=(-0.10, 0.0, +0.10)):
    s0   = _q_float(row.get("spot"))
    k    = _q_float(row.get("strike"))
    right= str(row.get("right","C")).upper()
    r    = 0.0; q = 0.0
    iv0  = _as_iv(row)
    dte  = int(_q_float(row.get("dte"), 0))
    if not all(np.isfinite([s0, k, iv0])) or dte <= 0:
        return None
    days = np.arange(0, min(30, dte)+1)
    rows = []
    for sh in iv_shocks:
        iv = max(1e-6, iv0 * (1.0 + sh))
        for d in days:
            T_rem = max(1.0 / DAYS_PER_YEAR, (dte - d) / DAYS_PER_YEAR)
            p = _price_option(s0, k, r, q, iv, T_rem, right)
            rows.append({"day": int(d), "price": float(p), "scenario": f"IV {int(sh*100):+d}%"})
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x=alt.X("day:Q", title="Days Held (spot flat)"),
            y=alt.Y("price:Q", title="Theoretical Price ($)"),
            color=alt.Color("scenario:N", title="Scenario"),
            tooltip=["day","scenario",alt.Tooltip("price:Q", format="$.2f")]
        )
        .properties(height=300, title="Theta Burn Curve (IV sensitivity)")
        .interactive()
    )

# ─────────────────────────────────────────────────────────────────────────────
# 3) Liquidity Stress (single idea): how heavy is your resale vs OI/Vol
# ─────────────────────────────────────────────────────────────────────────────
def liquidity_stress_single(row: dict, contracts: int):
    oi  = _q_float(row.get("open_interest"), 0.0)
    vol = _q_float(row.get("volume"), 0.0)
    if contracts <= 0:
        return None
    pct_oi = contracts / max(1.0, oi)
    vol_cushion = vol / max(1.0, contracts)  # how many prints vs your size
    data = pd.DataFrame({
        "metric": ["% of OI (lower is better)", "Volume cushion (× contracts, higher better)"],
        "value": [pct_oi, vol_cushion]
    })
    enc_y = alt.Y("value:Q", title="", axis=alt.Axis(labels=True))
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(x=alt.X("metric:N", title=""), y=enc_y, color="metric:N", tooltip=["metric","value"])
        .properties(height=220, title="Liquidity Stress (your size vs market)")
    )

# ─────────────────────────────────────────────────────────────────────────────
# 4) Expected Move (±1σ) with σ-uncertainty (±20%)
# ─────────────────────────────────────────────────────────────────────────────
def expected_move_with_uncertainty(row: dict):
    iv0  = _as_iv(row)
    dte  = int(_q_float(row.get("dte"), 0))
    if not (np.isfinite(iv0) and dte > 0):
        return None
    days = np.linspace(0, dte, 30)
    bands = []
    for label, mult in [("-20%", 0.8), ("Base", 1.0), ("+20%", 1.2)]:
        sig = max(1e-6, iv0 * mult)
        up  = np.exp(sig * np.sqrt(days / DAYS_PER_YEAR)) - 1.0
        dn  = np.exp(-sig * np.sqrt(days / DAYS_PER_YEAR)) - 1.0
        bands.append(pd.DataFrame({"day": days, "move": up, "bound":"upper", "case":label}))
        bands.append(pd.DataFrame({"day": days, "move": dn, "bound":"lower", "case":label}))
    df = pd.concat(bands, ignore_index=True)
    return (
        alt.Chart(df)
        .mark_line()
        .encode(
            x=alt.X("day:Q", title="Days from now"),
            y=alt.Y("move:Q", title="Expected ±1σ move", axis=alt.Axis(format=".0%")),
            color=alt.Color("case:N", title="σ scenario"),
            detail="bound:N"
        )
        .properties(height=300, title="Expected Move (±1σ) with σ-uncertainty")
        .interactive()
    )
