# src/logic/actionable_engine.py
from typing import Dict, List
import os, math

def _safe_float(x, d: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isnan(v):
            return d
        return v
    except Exception:
        return d

def _as_float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default

# Loss factors used to approximate tail risk for SELL ideas (per-share, scaled by strike)
EV_CALL_LOSS_FACTOR = _as_float_env("EV_CALL_LOSS_FACTOR", 0.10)
EV_PUT_LOSS_FACTOR  = _as_float_env("EV_PUT_LOSS_FACTOR", 0.05)

class _KellySizer:
    @staticmethod
    def kelly_fraction(win_prob: float, win_loss_ratio: float) -> float:
        """
        Basic Kelly fraction with a conservative cap (25%).
        win_prob: probability of a 'win' (e.g., POP for SELL)
        win_loss_ratio: expected profit / expected loss per contract
        """
        if win_loss_ratio <= 0:
            return 0.0
        k = win_prob - (1.0 - win_prob) / max(1e-9, win_loss_ratio)
        return max(0.0, min(0.25, k))  # cap to 25%

    @staticmethod
    def suggest(row: Dict, account_size: float = 100_000) -> Dict:
        pop    = _safe_float(row.get("pop", 0.6), 0.6)
        mid    = _safe_float(row.get("mid", 0.0), 0.0)
        strike = _safe_float(row.get("strike", 0.0), 0.0)
        right  = str(row.get("right", "")).upper()
        edge   = _safe_float(row.get("edge_after_costs", 0.0), 0.0)

        if mid <= 0 or strike <= 0:
            return {
                "kelly_fraction": 0.0,
                "risk_per_contract": 0.0,
                "contracts": 0,
                "total_position_risk": 0.0,
                "win_loss_ratio": 0.0,
                "effective_pop": pop,
            }

        # Approximate SELL payoff profile:
        max_profit = mid * 100.0                                  # credit * 100 shares
        max_loss   = max(1.0, strike * 100.0 * (EV_CALL_LOSS_FACTOR if right == "C" else EV_PUT_LOSS_FACTOR))

        # Nudge POP slightly with realized edge so good quotes size a bit larger
        adj = (edge / mid) * 0.10 if mid > 0 else 0.0
        effective_pop = min(0.95, max(0.05, pop + adj))

        wl = max_profit / max_loss if max_loss > 0 else 0.0
        k  = _KellySizer.kelly_fraction(effective_pop, wl)
        risk_budget = account_size * k
        qty = int(risk_budget / max_loss) if max_loss > 0 else 0
        qty = max(1, min(qty, 20)) if qty > 0 else 0
        total_risk = qty * max_loss

        return {
            "kelly_fraction": k,
            "risk_per_contract": max_loss,
            "contracts": qty,
            "total_position_risk": total_risk,
            "win_loss_ratio": wl,
            "effective_pop": effective_pop,
        }

def _compute_ev_per_share(row: Dict) -> float:
    """EV per share for SELL ideas using POP and a capped tail-loss proxy."""
    ev = row.get("ev", None)
    if ev is not None:
        try:
            f = float(ev)
            return f if math.isfinite(f) else float("nan")
        except Exception:
            pass

    pop   = _safe_float(row.get("pop", 0.5), 0.5)
    mid   = _safe_float(row.get("mid", 0.0), 0.0)
    K     = _safe_float(row.get("strike", 0.0), 0.0)
    right = str(row.get("right", "")).upper()
    if mid <= 0 or K <= 0:
        return float("nan")
    loss = (EV_CALL_LOSS_FACTOR if right == "C" else EV_PUT_LOSS_FACTOR) * K
    return float(pop * mid - (1.0 - pop) * loss)

def _rationale_text(row: Dict, pop: float, edge: float, theta: float, dte: float) -> str:
    parts = []
    if pop > 0.65:
        parts.append(f"High POP ({pop:.1%})")
    if edge > 0.0:
        parts.append(f"Positive edge after costs (${edge:.2f})")
    # For option price theta: negative theta means the option decays over time (tailwind for SELL)
    if theta < -0.01:
        parts.append(f"Favorable time decay (${abs(theta):.3f}/day)")
    if dte < 45:
        parts.append("Near-term expiry (faster decay)")
    ev = _compute_ev_per_share(row)
    if math.isfinite(ev):
        parts.append(f"EV {ev:+.3f} $/share")
    return ". ".join(parts) + ("." if parts else "")

class ActionableIntelligence:
    @staticmethod
    def generate_trade_ideas(df, account_size: float = 100_000) -> List[Dict]:
        """
        From a ranked dataframe, produce position-sized SELL ideas with
        rationale, EV, and Kelly-based sizing suggestion.
        """
        ideas: List[Dict] = []
        if df is None or df.empty:
            return ideas

        for _, row in df.iterrows():
            if str(row.get("signal", "")).upper() != "SELL":
                continue

            r = row.to_dict()
            sizer = _KellySizer.suggest(r, account_size)

            pop    = _safe_float(r.get("pop", 0.5), 0.5)
            edge   = _safe_float(r.get("edge_after_costs", 0.0), 0.0)
            theta  = _safe_float(r.get("theta", 0.0), 0.0)
            dte    = _safe_float(r.get("dte", 0), 0.0)
            mid    = _safe_float(r.get("mid", 0.0), 0.0)
            strike = r.get("strike")
            right  = str(r.get("right", "")).upper()
            ev_ps  = _compute_ev_per_share(r)

            idea = {
                "symbol": r.get("symbol", "?"),
                "strategy": "Weekly Theta Harvest" if dte < 45 else "Income",
                "action": f"SELL {strike} {right} @ ${mid:.2f}",
                "entry_price": f"${mid:.2f}",
                "pop": f"{pop:.1%}",
                "edge": f"${edge:.2f}",
                "theta": f"${abs(theta):.3f}/day",
                "dte": int(dte),
                "ev": f"${ev_ps:.3f}" if math.isfinite(ev_ps) else "n/a",
                "position_size": f"{sizer['contracts']} contracts",
                "risk_per_contract": f"${sizer['risk_per_contract']:.2f}",
                "total_position_risk": f"${sizer['total_position_risk']:.2f}",
                "kelly_fraction": f"{sizer['kelly_fraction']:.2%}",
                "profit_target": f"${mid*0.5:.2f} (50%)",
                "stop_loss": f"${mid*2.0:.2f} (2x)",
                "rationale": _rationale_text(r, pop, edge, theta, dte),
                "confidence_score": max(0, min(100, 50 + (pop - 0.5) * 40 + min(20, edge * 100))),
            }
            ideas.append(idea)

        return sorted(ideas, key=lambda x: x["confidence_score"], reverse=True)
