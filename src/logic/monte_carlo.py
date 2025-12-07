# src/logic/monte_carlo.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple
import numpy as np

_DAYS_PER_YEAR = 365.25  # align with pricing tau

@dataclass(frozen=True)
class MCConfig:
    paths: int = 1000          # 1,000 sims per your requirement
    seed: int | None = 42      # set None for different draws each run
    risk_free: float = 0.0     # annualized, e.g. 0.04 = 4%
    drift: float | None = None # None => use risk-free (risk-neutral)

def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed) if seed is not None else np.random.default_rng()

def _sanitize_iv(iv: float) -> float:
    return float(np.clip(iv, 1e-4, 5.0))

def _T(dte_days: float) -> float:
    return max(float(dte_days), 0.0001) / _DAYS_PER_YEAR

def simulate_terminal_price(
    S0: float,
    iv: float,
    dte_days: float,
    cfg: MCConfig = MCConfig(),
) -> np.ndarray:
    """Lognormal GBM terminal price under risk-neutral dynamics."""
    T = _T(dte_days)
    sigma = _sanitize_iv(iv)
    mu = cfg.risk_free if cfg.drift is None else float(cfg.drift)
    z = _rng(cfg.seed).standard_normal(cfg.paths)
    ST = S0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    return ST

def expected_move_band(
    S0: float,
    iv: float,
    dte_days: float,
    cfg: MCConfig = MCConfig(),
) -> Dict[str, float]:
    """Return 16th–84th percentile band (≈ 1σ) and half-width as expected move."""
    ST = simulate_terminal_price(S0, iv, dte_days, cfg)
    low, high = np.percentile(ST, [16, 84])
    return {
        "p16": float(low),
        "p84": float(high),
        "expected_move": float((high - low) / 2.0),
        "median": float(np.median(ST)),
    }

def probabilities_for_strikes(
    S0: float,
    iv: float,
    dte_days: float,
    strikes: Iterable[float] | Tuple[float, ...],
    cfg: MCConfig = MCConfig(),
) -> Dict[str, float]:
    """Probabilities above/below each strike; between/outside for first 2 strikes."""
    ST = simulate_terminal_price(S0, iv, dte_days, cfg)
    out: Dict[str, float] = {}
    strikes = tuple(strikes)
    for k in strikes:
        out[f"p_above_{k}"] = float(np.mean(ST > k))
        out[f"p_below_{k}"] = 1.0 - out[f"p_above_{k}"]
    if len(strikes) >= 2:
        a, b = min(strikes[0], strikes[1]), max(strikes[0], strikes[1])
        p_between = float(np.mean((ST >= a) & (ST <= b)))
        out[f"p_between_{a}_{b}"] = p_between
        out[f"p_outside_{a}_{b}"] = 1.0 - p_between
    out["p_up"] = float(np.mean(ST > S0))
    out["p_down"] = 1.0 - out["p_up"]
    return out

def option_fair_value_and_ev(
    S0: float,
    iv: float,
    dte_days: float,
    strike: float,
    option_type: str,        # "C" or "P"
    mid_price: float,        # current mid
    cfg: MCConfig = MCConfig(),
) -> Dict[str, float]:
    """Monte-Carlo fair value and EV for long/short."""
    ST = simulate_terminal_price(S0, iv, dte_days, cfg)
    if option_type.upper().startswith("C"):
        payoff = np.maximum(ST - strike, 0.0)
    else:
        payoff = np.maximum(strike - ST, 0.0)
    disc = np.exp(-cfg.risk_free * _T(dte_days))
    fair = float(disc * np.mean(payoff))
    return {
        "fair_value_mc": fair,
        "ev_long": fair - mid_price,
        "ev_short": mid_price - fair,
        "prob_itm": float(np.mean(payoff > 0)),
    }
