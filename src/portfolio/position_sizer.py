# src/portfolio/position_sizer.py
from __future__ import annotations
from dataclasses import dataclass
import math

MULT = 100.0  # equity options multiplier

def _safe(x, d=0.0):
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return d
        return v
    except Exception:
        return d

@dataclass
class PositionSizer:
    account_size: float
    risk_per_trade: float = 0.01
    max_contracts: int = 50  # simple guardrail

    # ---------- fixed-dollar-risk sizing ----------
    def calc_contracts_by_risk(
        self,
        entry_price: float,
        stop_loss_price: float | None = None,
        **kwargs,
    ) -> int:
        """
        Risk per contract = |entry - stop| * MULT
        Contracts = floor( (account_size * risk_per_trade) / risk_per_contract )

        Backward-compatible alias:
          - accepts keyword 'stop_loss' as well as 'stop_loss_price'
        """
        if stop_loss_price is None and "stop_loss" in kwargs:
            stop_loss_price = kwargs.get("stop_loss")

        entry = _safe(entry_price)
        stop  = _safe(stop_loss_price)
        risk_per_contract = abs(entry - stop) * MULT
        if risk_per_contract <= 0:
            return 1
        qty = int((self.account_size * self.risk_per_trade) // max(1.0, risk_per_contract))
        return max(1, min(qty, self.max_contracts))

    # ---------- target dollar-delta sizing ----------
    def calc_contracts_by_delta(
        self,
        target_dollar_delta: float,
        spot: float,
        option_delta: float,
    ) -> int:
        """
        Contracts = round( |target_dollar_delta| / (|delta| * spot * MULT) )
        """
        denom = max(1e-9, abs(float(option_delta)) * float(spot) * MULT)
        qty = int(round(abs(float(target_dollar_delta)) / denom))
        return max(1, min(qty, self.max_contracts))

    # ---------- Kelly-like sizing for short single-legs ----------
    def calc_contracts_kelly(
        self,
        mid: float,
        strike: float,
        right: str,
        pop: float,
        edge_after_costs: float = 0.0,
        call_loss_factor: float = 0.10,
        put_loss_factor: float = 0.05,
    ) -> dict:
        """
        Kelly fraction: f* = p - (1-p)/b where b=win/loss ratio.
        Here, win ~ mid, loss ~ factor*strike (heuristic cap for short legs).
        Caps final Kelly at 25%.
        """
        p  = float(max(0.01, min(0.99, _safe(pop, 0.5))))
        m  = _safe(mid)
        K  = _safe(strike)
        r  = str(right).upper()
        if m <= 0 or K <= 0:
            return {"kelly_fraction": 0.0, "suggested_contracts": 1, "risk_per_contract": 0.0,
                    "total_position_risk": 0.0, "win_loss_ratio": 0.0, "effective_pop": p}

        max_loss = (call_loss_factor if r == "C" else put_loss_factor) * K
        b = m / max(1e-9, max_loss)

        # edge nudges effective prob a tiny bit
        eff_p = p
        if m > 0:
            eff_p = max(0.01, min(0.99, p + 0.10 * _safe(edge_after_costs) / m))

        kelly = eff_p - (1.0 - eff_p) / max(1e-9, b)
        kelly = max(0.0, min(0.25, kelly))  # cap 25%

        max_risk_dollars = self.account_size * kelly
        risk_per_contract = max_loss * MULT
        contracts = int(max_risk_dollars // max(1.0, risk_per_contract))
        contracts = max(1, min(contracts, self.max_contracts))

        return {
            "kelly_fraction": kelly,
            "suggested_contracts": contracts,
            "risk_per_contract": risk_per_contract,
            "total_position_risk": risk_per_contract * contracts,
            "win_loss_ratio": b,
            "effective_pop": eff_p,
        }
