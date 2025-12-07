# src/logic/rank.py
from __future__ import annotations

import math
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# ENV HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name, str(default)).strip().lower()
    return v in ("1", "true", "yes", "y", "on")

def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default

# ─────────────────────────────────────────────────────────────────────────────
# RANKER KNOBS (overridable via environment; service._apply_ranker_overrides sets these)
# ─────────────────────────────────────────────────────────────────────────────
# SELL filters
SELL_REQUIRE_NONNEG_EDGE = _env_bool("SELL_REQUIRE_NONNEG_EDGE", True)
EDGE_MIN_DOLLARS         = _env_float("EDGE_MIN_DOLLARS", 0.00)
SELL_DELTA_MIN           = _env_float("SELL_DELTA_MIN", 0.10)  # absolute delta
SELL_DELTA_MAX           = _env_float("SELL_DELTA_MAX", 0.40)
SPREAD_PCT_MAX_RANK      = _env_float("SPREAD_PCT_MAX_RANK", _env_float("SPREAD_PCT_MAX", 0.80))
POP_MIN                  = _env_float("POP_MIN", 0.52)

# Long-side filters (BUY/BUY_OTM)
LONG_MAX_IVHV            = _env_float("LONG_MAX_IVHV", 1.10)   # “cheap vol” ceiling
MIN_EV_LONG              = _env_float("MIN_EV_LONG", 0.00)     # MC EV_long min ($/sh)
MIN_OI_RESALE            = int(_env_float("MIN_OI_RESALE", 100))  # liquid for resale
MIN_VOL_RESALE           = int(_env_float("MIN_VOL_RESALE", 10))
MIN_MONEYNESS_OTM        = _env_float("MIN_MONEYNESS_OTM", 0.05)  # 5% OTM+

# Transaction cost model
FEE_PER_CONTRACT = _env_float("FEE_PER_CONTRACT", 0.65)  # $ per contract, per side approx

# Feature weights for composite score (normalized to sum=1)
W_EDGE  = _env_float("W_EDGE", 0.35)
W_THETA = _env_float("W_THETA", 0.10)  # reduced (theta less relevant for longs)
W_LIQ   = _env_float("W_LIQ", 0.20)
W_IVHV  = _env_float("W_IVHV", 0.15)
W_POP   = _env_float("W_POP", 0.15)
W_MC    = _env_float("W_MC", 0.05)     # MC contribution (0→off)
W_MOM   = _env_float("W_MOM", 0.00)    # momentum contribution (0→off)

# Caps for stability
IVHV_CAP  = _env_float("IVHV_CAP", 5.0)
THETA_CAP = _env_float("THETA_CAP", 5.0)  # cap |theta| for normalization

# POP settings
USE_ENHANCED_POP = _env_bool("USE_ENHANCED_POP", True)

# EV proxy loss factors (per share) as fraction of strike for SELLs
EV_CALL_LOSS_FACTOR = _env_float("EV_CALL_LOSS_FACTOR", 0.10)
EV_PUT_LOSS_FACTOR  = _env_float("EV_PUT_LOSS_FACTOR", 0.05)

# Monte-Carlo settings (terminal only)
MC_ENABLE    = _env_bool("MC_ENABLE", True)
MC_PATHS     = int(_env_float("MC_PATHS", 1000.0))  # 1,000 sims per your request
MC_SEED      = int(_env_float("MC_SEED", 42.0))
MC_RISK_FREE = _env_float("MC_RISK_FREE", 0.0)      # annualized r; 0 by default

# ─────────────────────────────────────────────────────────────────────────────
# NUMERIC HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _safe_float(x, default=0.0) -> float:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
        return default
    except Exception:
        return default

def _compute_mid_and_spread(bid, ask, last) -> Tuple[float, float]:
    """Return (mid, spread_pct). spread_pct is (ask-bid)/mid if bid/ask valid; else NaN."""
    b = _safe_float(bid, 0.0)
    a = _safe_float(ask, 0.0)
    l = _safe_float(last, 0.0)
    if b > 0 and a > b:
        mid = 0.5 * (b + a)
        sp  = (a - b) / max(mid, 1e-12)
        return mid, sp
    mid = l if l > 0 else (b if b > 0 else (a if a > 0 else 0.0))
    return mid, float("nan")

def _minmax(arr: np.ndarray) -> np.ndarray:
    """Robust 0–1 normalization; returns zeros where values are non-finite or constant."""
    a = np.asarray(arr, dtype=float)
    finite = np.isfinite(a)
    if not finite.any():
        return np.zeros_like(a, dtype=float)
    mn = np.nanmin(a[finite])
    mx = np.nanmax(a[finite])
    out = np.zeros_like(a, dtype=float)
    if mx - mn >= 1e-12:
        out[finite] = (a[finite] - mn) / (mx - mn)
    return out

def _phi(x: float) -> float:
    """Standard normal CDF."""
    try:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    except Exception:
        return 0.5

# ─────────────────────────────────────────────────────────────────────────────
# POP / EV
# ─────────────────────────────────────────────────────────────────────────────
def _pop_base_row(row: pd.Series) -> float:
    """
    POP for SELL side at expiry.
    If p_itm present, use it (fast path). Otherwise approximate from BSM d2.
    For calls, POP ≈ P(OTM) = 1 - N(d2); for puts, POP ≈ N(-d2).
    """
    try:
        right = str(row.get("right", row.get("kind", ""))).upper()
        pitm  = row.get("p_itm", None)
        if pitm is not None:
            p = _safe_float(pitm, 0.5)
            base = (1.0 - p) if right.startswith("C") else p
            return float(np.clip(base, 0.0, 1.0))

        S = _safe_float(row.get("spot"), float("nan"))
        K = _safe_float(row.get("strike"), float("nan"))
        iv = _safe_float(row.get("implied_vol", row.get("iv", row.get("sigma", float("nan")))), float("nan"))
        dte = _safe_float(row.get("dte"), float("nan"))
        if not (math.isfinite(S) and math.isfinite(K) and math.isfinite(iv) and math.isfinite(dte)):
            return 0.5
        if S <= 0 or K <= 0 or iv <= 0 or dte <= 0:
            return 0.5

        r = _safe_float(row.get("r"), 0.0)
        q = _safe_float(row.get("q"), 0.0)
        T = dte / 365.25  # unified calendar-day basis
        d2 = (math.log(S / K) + (r - q - 0.5 * iv * iv) * T) / (iv * math.sqrt(T))
        base = (1.0 - _phi(d2)) if right.startswith("C") else _phi(-d2)
        return float(np.clip(base, 0.0, 1.0))
    except Exception:
        return 0.5

def _pop_enhance_row(row: pd.Series) -> float:
    """Bounded regime-aware tweak to POP."""
    try:
        pop = _safe_float(row.get("pop_base"), 0.5)
        S = _safe_float(row.get("spot"))
        K = _safe_float(row.get("strike"))
        if S <= 0 or K <= 0:
            return float(np.clip(pop, 0.30, 0.95))
        dte = _safe_float(row.get("dte"), 30.0)
        right = str(row.get("right", "")).upper()
        m = K / S
        regime = str(row.get("volatility_regime", "")).lower()

        if regime == "high":
            if (right == "C" and m > 1.02) or (right == "P" and m < 0.98):
                pop *= 0.92
        elif regime == "low":
            if 0.985 <= m <= 1.015:
                pop *= 1.04

        if dte < 7:
            pop *= 1.03
        elif dte > 90:
            pop *= 0.97

        return float(np.clip(pop, 0.30, 0.95))
    except Exception:
        return float(np.clip(row.get("pop_base", 0.5), 0.30, 0.95))

def _ev_sell_per_share(row: pd.Series) -> float:
    """Expected value (per share) for SELL ideas using POP and capped tail-loss proxy."""
    try:
        pop = _safe_float(row.get("pop"), 0.5)
        mid = _safe_float(row.get("mid"), 0.0)
        K   = _safe_float(row.get("strike"), 0.0)
        right = str(row.get("right", "")).upper()
        if mid <= 0 or K <= 0:
            return float("nan")
        loss = (EV_CALL_LOSS_FACTOR if right == "C" else EV_PUT_LOSS_FACTOR) * K
        return float(pop * mid - (1.0 - pop) * loss)
    except Exception:
        return float("nan")

# ─────────────────────────────────────────────────────────────────────────────
# Minimal Monte-Carlo (terminal, 1,000 sims)
# ─────────────────────────────────────────────────────────────────────────────
def _row_rng_seed(row: pd.Series) -> int:
    """Deterministic per-row seed so each option is reproducible but distinct."""
    base = MC_SEED
    sym = str(row.get("symbol", ""))
    exp = str(row.get("expiry", ""))
    k   = _safe_float(row.get("strike"), 0.0)
    r   = str(row.get("right", ""))
    mix = f"{sym}|{exp}|{k:.4f}|{r}|{base}"
    h = 2166136261
    for ch in mix.encode("utf-8"):
        h ^= ch
        h *= 16777619
        h &= 0xFFFFFFFF
    return int(h)

def _mc_terminal_metrics_row(row: pd.Series) -> Dict[str, float]:
    """Compute terminal MC metrics with tau based on calendar days / 365.25."""
    try:
        if not MC_ENABLE:
            return {k: float("nan") for k in (
                "mc_prob_itm","mc_ev_long","mc_ev_short","mc_fair_value",
                "mc_expected_move","mc_p16","mc_p84","mc_prob_expire_otm"
            )}

        S0 = _safe_float(row.get("spot"), float("nan"))
        iv = _safe_float(row.get("implied_vol", row.get("iv", row.get("sigma", float("nan")))), float("nan"))
        dte = _safe_float(row.get("dte"), float("nan"))
        K   = _safe_float(row.get("strike"), float("nan"))
        mid = _safe_float(row.get("mid"), float("nan"))
        right = str(row.get("right", "")).upper()
        r = _safe_float(row.get("r"), MC_RISK_FREE)

        if not (math.isfinite(S0) and math.isfinite(iv) and math.isfinite(dte) and math.isfinite(K) and S0 > 0 and iv > 0 and dte > 0):
            return {k: float("nan") for k in (
                "mc_prob_itm","mc_ev_long","mc_ev_short","mc_fair_value",
                "mc_expected_move","mc_p16","mc_p84","mc_prob_expire_otm"
            )}

        T = dte / 365.25  # unified calendar-day basis
        rng = np.random.default_rng(_row_rng_seed(row))
        z = rng.standard_normal(int(max(10, MC_PATHS)))
        sigma = float(np.clip(iv, 1e-4, 5.0))
        mu = r  # risk-neutral

        ST = S0 * np.exp((mu - 0.5 * sigma * sigma) * T + sigma * np.sqrt(T) * z)

        if right.startswith("C"):
            payoff = np.maximum(ST - K, 0.0)
            prob_itm = float(np.mean(ST > K))
            prob_expire_otm = 1.0 - prob_itm
        else:
            payoff = np.maximum(K - ST, 0.0)
            prob_itm = float(np.mean(ST < K))
            prob_expire_otm = 1.0 - prob_itm

        disc = math.exp(-r * T)
        fair = float(disc * np.mean(payoff))
        ev_long  = fair - mid if math.isfinite(mid) else float("nan")
        ev_short = mid - fair if math.isfinite(mid) else float("nan")
        p16, p84 = np.percentile(ST, [16, 84])
        emove    = (p84 - p16) / 2.0

        return {
            "mc_prob_itm": prob_itm,
            "mc_ev_long": float(ev_long),
            "mc_ev_short": float(ev_short),
            "mc_fair_value": float(fair),
            "mc_expected_move": float(emove),
            "mc_p16": float(p16),
            "mc_p84": float(p84),
            "mc_prob_expire_otm": float(prob_expire_otm),
        }
    except Exception:
        return {k: float("nan") for k in (
            "mc_prob_itm","mc_ev_long","mc_ev_short","mc_fair_value",
            "mc_expected_move","mc_p16","mc_p84","mc_prob_expire_otm"
        )}

# ─────────────────────────────────────────────────────────────────────────────
# MAIN RANKER
# ─────────────────────────────────────────────────────────────────────────────
class OptionRanker:
    """
    Score options and emit BUY / BUY_OTM / SELL / WATCH signals with reasons.
    Returns a list[dict] (top_n rows) ready for CSV/UI.
    """

    def score_and_signal(self, rows: List[Dict], top_n: int = 10) -> List[Dict]:
        if not rows:
            return []

        df = pd.DataFrame(rows).copy()

        # ---------- Pricing: mid & spread ----------
        mids_calc, spreads = [], []
        for b, a, l in zip(df.get("bid", []), df.get("ask", []), df.get("last", [])):
            m, sp = _compute_mid_and_spread(b, a, l)
            mids_calc.append(m); spreads.append(sp)
        df["mid_calc"] = np.array(mids_calc, dtype=float)
        if "mid" in df.columns:
            df["mid"] = pd.to_numeric(df["mid"], errors="coerce").fillna(df["mid_calc"])
        else:
            df["mid"] = df["mid_calc"]
        df["spread_pct"] = np.array(spreads, dtype=float)

        # ---------- Edge, costs, feasibility ----------
        df["theo"] = pd.to_numeric(df.get("theo"), errors="coerce")
        df["edge"] = df["mid"] - df["theo"]

        # tx_cost per share: fees + half spread (or fallback 10% of mid if unknown)
        half_spread = np.where(
            np.isfinite(df["spread_pct"]),
            df["mid"] * df["spread_pct"] * 0.5,
            df["mid"] * 0.10,  # conservative fallback
        )
        tx_cost_ps = (FEE_PER_CONTRACT / 100.0) + np.where(np.isfinite(half_spread), half_spread, 0.0)
        df["tx_cost_per_share"] = tx_cost_ps
        df["edge_after_costs"]  = df["edge"] - df["tx_cost_per_share"]
        df["edge_pct"]          = np.where(df["mid"] > 0, df["edge"] / df["mid"], np.nan)

        # ---------- Liquidity / moneyness ----------
        df["spot"]   = pd.to_numeric(df.get("spot"), errors="coerce")
        df["strike"] = pd.to_numeric(df.get("strike"), errors="coerce")
        df["moneyness"] = np.where(df["spot"] > 0, (df["strike"] / df["spot"] - 1.0).abs(), np.nan)

        df["volume"]        = pd.to_numeric(df.get("volume"), errors="coerce").fillna(0.0)
        df["open_interest"] = pd.to_numeric(df.get("open_interest"), errors="coerce").fillna(0.0)
        df["vol_oi_ratio"]  = np.where(df["open_interest"] > 0, df["volume"] / df["open_interest"], np.nan)

        # ---------- IV vs HV ----------
        df["implied_vol"] = pd.to_numeric(df.get("implied_vol"), errors="coerce")
        df["sigma"]       = pd.to_numeric(df.get("sigma"), errors="coerce")  # realized vol estimate
        ivhv = np.where(
            (df["implied_vol"] > 0) & (df["sigma"] > 0),
            df["implied_vol"] / df["sigma"],
            np.nan,
        )
        if math.isfinite(IVHV_CAP) and IVHV_CAP > 0:
            ivhv = np.minimum(ivhv, IVHV_CAP)
        df["iv_hv"]       = ivhv
        df["iv_hv_ratio"] = ivhv  # alias for UI

        # ---------- Greeks ----------
        df["theta"] = pd.to_numeric(df.get("theta"), errors="coerce")
        df["delta"] = pd.to_numeric(df.get("delta"), errors="coerce")
        df["theta_abs"]       = np.minimum(np.abs(df["theta"]), THETA_CAP)
        df["normalized_theta"] = np.where(THETA_CAP > 0, df["theta_abs"] / THETA_CAP, 0.0)

        # ---------- Momentum (simple drift/vol ratio) ----------
        # Uses GBM μ, σ carried in rows (service supplies them).
        mu = pd.to_numeric(df.get("mu"), errors="coerce")
        sig = pd.to_numeric(df.get("sigma"), errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            mom = np.where((sig > 0) & np.isfinite(mu), np.clip(mu / sig, -3.0, 3.0), 0.0)
        df["momentum_score"] = _minmax(mom)  # scaled 0..1 for weighting

        # ---------- POP + EV (SELL) ----------
        df["pop_base"] = df.apply(_pop_base_row, axis=1)
        if USE_ENHANCED_POP:
            df["pop"] = df.apply(_pop_enhance_row, axis=1); df["pop_method"] = "enhanced"
        else:
            df["pop"] = df["pop_base"]; df["pop_method"] = "bsm"

        df["ev"] = df.apply(_ev_sell_per_share, axis=1)

        # ---------- Monte-Carlo enrich (terminal only) ----------
        mc_df = df.apply(_mc_terminal_metrics_row, axis=1, result_type="expand")
        df = pd.concat([df, mc_df], axis=1)

        # ---------- Liquidity score (spread tightness + prints) ----------
        sp_comp  = 1.0 - _minmax(pd.Series(np.where(np.isfinite(df["spread_pct"]), df["spread_pct"], np.nan)).to_numpy())
        vol_comp = _minmax(df["volume"].replace([np.inf, -np.inf], np.nan).to_numpy())
        oi_comp  = _minmax(df["open_interest"].replace([np.inf, -np.inf], np.nan).to_numpy())
        df["liquidity_score"] = 0.6 * sp_comp + 0.2 * vol_comp + 0.2 * oi_comp

        # ---------- Composite score ----------
        wsum = max(1e-9, W_EDGE + W_THETA + W_LIQ + W_IVHV + W_POP + W_MC + W_MOM)
        w_edge, w_theta, w_liq, w_ivhv, w_pop, w_mc, w_mom = (
            W_EDGE / wsum, W_THETA / wsum, W_LIQ / wsum, W_IVHV / wsum, W_POP / wsum, W_MC / wsum, W_MOM / wsum
        )

        f_edge  = _minmax(df["edge_after_costs"].to_numpy())
        f_theta = _minmax(df["theta_abs"].to_numpy())
        f_liq   = df["liquidity_score"].to_numpy(dtype=float)
        f_ivhv  = _minmax(pd.Series(df["iv_hv"]).to_numpy())
        f_pop   = _minmax(df["pop"].to_numpy())

        # MC component: SELLs favor low P(ITM); BUYs benefit from positive EV_long (we blend via score only)
        f_mc_sell = _minmax((1.0 - pd.to_numeric(df.get("mc_prob_itm"), errors="coerce").fillna(np.nan)).to_numpy())
        f_mc = f_mc_sell  # neutral blend for now (keeps score stable for both sides)
        f_mom = df["momentum_score"].to_numpy(dtype=float)

        df["score"] = (
            w_edge * f_edge + w_theta * f_theta + w_liq * f_liq + w_ivhv * f_ivhv + w_pop * f_pop + w_mc * f_mc + w_mom * f_mom
        )

        # ---------- Signals & reasons ----------
        abs_delta = np.abs(df["delta"])
        in_band   = (abs_delta >= SELL_DELTA_MIN) & (abs_delta <= SELL_DELTA_MAX)
        spread_ok = (~np.isfinite(df["spread_pct"])) | (df["spread_pct"] <= SPREAD_PCT_MAX_RANK)
        edge_ok   = df["edge_after_costs"] >= (EDGE_MIN_DOLLARS if SELL_REQUIRE_NONNEG_EDGE else EDGE_MIN_DOLLARS - 0.10)
        pop_ok    = df["pop"] >= POP_MIN

        # SELL: short premium in target delta band, feasible spread, non-negative edge, POP ok
        sell_mask = in_band & spread_ok & edge_ok & pop_ok

        # BUY (debit “value”): theo >> mid (after costs), not too deep ITM, POP ok, IV/HV not crazy
        buy_mask = (
            (~sell_mask)
            & ((df["theo"] - df["mid"]) > max(2.0 * (FEE_PER_CONTRACT / 100.0), 0.02))
            & (abs_delta <= 0.60)
            & pop_ok
            & ((df["iv_hv"] <= LONG_MAX_IVHV) | (~np.isfinite(df["iv_hv"])))
        )

        # BUY_OTM specialization for your goal (resale):
        #   OTM (>=5%), cheap vol, positive MC EV_long, and liquid (OI/Vol thresholds)
        liquid_resale = (df["open_interest"] >= MIN_OI_RESALE) & (df["volume"] >= MIN_VOL_RESALE)
        otm_buy_mask = (
            buy_mask
            & (df["moneyness"] >= MIN_MONEYNESS_OTM)
            & (pd.to_numeric(df.get("mc_ev_long"), errors="coerce") > MIN_EV_LONG)
            & liquid_resale
        )

        # Reasons + exits
        reasons: List[str] = []
        exits:   List[str] = []
        for sm, bm, om, ok_e, ok_s, ok_p, ad, sp, ec, p, mc_p, mc_evs, mc_evl, ivhv in zip(
            sell_mask, buy_mask, otm_buy_mask,
            edge_ok, spread_ok, pop_ok,
            abs_delta, df["spread_pct"], df["edge_after_costs"], df["pop"],
            df.get("mc_prob_itm", np.nan), df.get("mc_ev_short", np.nan), df.get("mc_ev_long", np.nan),
            df.get("iv_hv", np.nan),
        ):
            bits = [
                f"{'edge ok' if ok_e else 'edge insufficient'} (${_safe_float(ec):.2f})",
                "spread ok" if ok_s else f"wide spread ({_safe_float(sp)*100:.1f}%)",
                f'POP {"≥" if ok_p else "<"}{POP_MIN:.2f} ({_safe_float(p):.2%})',
                f"|Δ|≈{_safe_float(ad):.2f}",
            ]
            if math.isfinite(_safe_float(mc_p, float("nan"))):
                bits.append(f"MC P(ITM)≈{_safe_float(mc_p):.0%}")
            if math.isfinite(_safe_float(mc_evs, float("nan"))):
                bits.append(f"MC EV_short≈${_safe_float(mc_evs):.2f}")
            if math.isfinite(_safe_float(mc_evl, float("nan"))):
                bits.append(f"MC EV_long≈${_safe_float(mc_evl):.2f}")
            if math.isfinite(_safe_float(ivhv, float("nan"))):
                bits.append(f"IV/HV≈{_safe_float(ivhv):.2f}")

            if om:
                reason = "; ".join(["BUY_OTM", "OTM>=5%", "cheap vol", "positive MC EV_long", "liquid", *bits])
                exit_suggest = "Take profit ≈100% or when DTE<7; time-stop if θ accelerates (|θ|>median)."
            elif sm:
                reason = "; ".join(["SELL", *bits])
                exit_suggest = "Manage at 50% of max profit or roll if Δ leaves band."
            elif bm:
                reason = "; ".join(["BUY", "theo >> mid; controlled delta", *bits])
                exit_suggest = "Take profit ≈50–100% or DTE<7; exit on IV crush."
            else:
                if not ok_p:
                    reason = "WATCH; POP below threshold; " + "; ".join(bits)
                elif not ok_e:
                    reason = "WATCH; insufficient edge; " + "; ".join(bits)
                elif not ok_s:
                    reason = "WATCH; wide spread; " + "; ".join(bits)
                else:
                    reason = "WATCH; outside delta band; " + "; ".join(bits)
                exit_suggest = ""
            reasons.append(reason)
            exits.append(exit_suggest)

        # Signal precedence: BUY_OTM overrides BUY
        signal = np.where(otm_buy_mask, "BUY_OTM", np.where(sell_mask, "SELL", np.where(buy_mask, "BUY", "WATCH")))
        df["signal"]        = signal
        df["reason"]        = reasons
        df["signal_reason"] = df["reason"]
        df["exit_suggest"]  = exits

        # ---------- Output ----------
        out_cols = [
            "symbol","right","expiry","dte","strike","spot",
            "bid","ask","last","mid","spread_pct",
            "theo","edge","edge_after_costs","edge_pct","tx_cost_per_share",
            "implied_vol","sigma","iv_hv","iv_hv_ratio",
            "delta","theta","theta_abs","normalized_theta","moneyness",
            "volume","open_interest","vol_oi_ratio","liquidity_score",
            "pop","pop_method","ev",
            # MC enrichments
            "mc_prob_itm","mc_prob_expire_otm","mc_fair_value",
            "mc_ev_long","mc_ev_short","mc_expected_move","mc_p16","mc_p84",
            # extras
            "momentum_score",
            "score","signal","reason","signal_reason","exit_suggest","p_itm",
        ]
        out_cols = [c for c in out_cols if c in df.columns]

        df = df.sort_values(["score"], ascending=False).reset_index(drop=True)
        if top_n and top_n > 0:
            df = df.head(int(top_n))

        return df[out_cols].to_dict(orient="records")
