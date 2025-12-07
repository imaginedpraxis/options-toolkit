# src/models/black_scholes.py
from typing import Dict, Optional
import numpy as np

# Vectorized pdf
def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)

# Vectorized CDF (Abramowitz–Stegun 7.1.26 style)
def _norm_cdf(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    t = 1.0 / (1.0 + 0.2316419 * np.abs(x))
    a1, a2, a3, a4, a5 = 0.319381530, -0.356563782, 1.781477937, -1.821255978, 1.330274429
    poly = (((a5 * t + a4) * t + a3) * t + a2) * t + a1
    cdf_approx = 1.0 - _norm_pdf(x) * poly * t
    return np.where(x >= 0.0, cdf_approx, 1.0 - cdf_approx)

_MIN_SIGMA = 1e-6
_MAX_SIGMA = 5.0
_MIN_TAU   = 1e-8

def _safe_tau(tau_years: np.ndarray) -> np.ndarray:
    return np.maximum(_MIN_TAU, tau_years)

def _safe_sigma(sigma: np.ndarray) -> np.ndarray:
    sigma = np.where(np.isfinite(sigma), sigma, 0.0)
    return np.clip(sigma, _MIN_SIGMA, _MAX_SIGMA)

def _pos(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 1e-12)

class BlackScholes:
    @staticmethod
    def price_and_greeks(
        s: np.ndarray,
        k: np.ndarray,
        r: np.ndarray,
        q: np.ndarray,
        sigma: np.ndarray,
        tau_years: np.ndarray,
        right,  # array-like of 'C'/'P' OR a single 'C'/'P'
        market_price: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        s = _pos(np.asarray(s, dtype=float))
        k = _pos(np.asarray(k, dtype=float))
        r = np.asarray(r, dtype=float)
        q = np.asarray(q, dtype=float)
        sigma = _safe_sigma(np.asarray(sigma, dtype=float))
        tau_years = _safe_tau(np.asarray(tau_years, dtype=float))
        sqrt_t = np.sqrt(tau_years)

        # Broadcast right into array of bools
        if isinstance(right, (list, tuple, np.ndarray)):
            is_call = np.char.upper(np.asarray(right).astype('U1')) == 'C'
        else:
            is_call = np.full_like(s, str(right).upper() == 'C', dtype=bool)

        F = s * np.exp((r - q) * tau_years)
        d1 = (np.log(F / k) + 0.5 * sigma ** 2 * tau_years) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t

        nd1 = np.where(is_call, _norm_cdf(d1), _norm_cdf(-d1))
        nd2 = np.where(is_call, _norm_cdf(d2), _norm_cdf(-d2))
        pdf_d1 = _norm_pdf(d1)

        exp_qt = np.exp(-q * tau_years)
        exp_rt = np.exp(-r * tau_years)

        sign = np.where(is_call, 1.0, -1.0)
        price = sign * (s * exp_qt * nd1 - k * exp_rt * nd2)
        delta = sign * exp_qt * nd1
        gamma = exp_qt * pdf_d1 / (s * sigma * sqrt_t)

        # vega_raw is dPrice/dsigma (per 1.0 change of sigma)
        vega_raw = s * exp_qt * pdf_d1 * sqrt_t
        # "vega" per 1% (backward compat with your pipeline)
        vega = vega_raw / 100.0

        # theta (per calendar day)
        theta = (
            - (s * exp_qt * pdf_d1 * sigma) / (2.0 * sqrt_t)
            - sign * (r * k * exp_rt * nd2)
            + sign * (q * s * exp_qt * nd1)
        ) / 365.25

        # rho per 1% (convention)
        rho = sign * k * tau_years * exp_rt * nd2 / 100.0

        p_itm = nd2

        out = {
            'price': price, 'delta': delta, 'gamma': gamma, 'theta': theta,
            'vega': vega, 'vega_raw': vega_raw, 'rho': rho, 'p_itm': p_itm
        }

        # Arbitrage sanity window
        intrinsic = np.where(is_call, np.maximum(s - k, 0.0), np.maximum(k - s, 0.0))
        upper = np.where(is_call, s * exp_qt, k * exp_rt)
        out['warning'] = np.where((price < intrinsic) | (price > upper + 1e-6), 'Price out of bounds', '')

        # ---- broadcast-safe IV calc for scalar or vector inputs ----
        if market_price is not None:
            s_b, k_b, r_b, q_b, m_b, t_b = np.broadcast_arrays(
                np.atleast_1d(s), np.atleast_1d(k), np.atleast_1d(r),
                np.atleast_1d(q), np.atleast_1d(market_price), np.atleast_1d(tau_years)
            )
            call_b = np.broadcast_to(np.atleast_1d(is_call), s_b.shape).astype(bool)

            iv = np.empty(s_b.size, dtype=float)
            for i, (sv, kv, rv, qv, mv, tv, cv) in enumerate(
                zip(s_b.ravel(), k_b.ravel(), r_b.ravel(), q_b.ravel(), m_b.ravel(), t_b.ravel(), call_b.ravel())
            ):
                iv[i] = BlackScholes.calculate_implied_vol(
                    float(sv), float(kv), float(rv), float(qv), float(mv), float(tv),
                    'C' if cv else 'P'
                )
            out['iv'] = iv.reshape(s_b.shape)
        # -----------------------------------------------------------------

        return out

    @staticmethod
    def calculate_implied_vol(
        s: float, k: float, r: float, q: float, market_price: float, tau_years: float, right: str,
        max_iterations: int = 100, precision: float = 1e-6, min_vol: float = 1e-6, max_vol: float = 5.0
    ) -> float:
        right = right.upper()
        if tau_years <= 0 or market_price <= 0 or s <= 0 or k <= 0:
            return float("nan")

        lo, hi = min_vol, max_vol

        def _price(sig: float) -> float:
            p = BlackScholes.price_and_greeks(s, k, r, q, sig, tau_years, right)['price']
            return float(np.asarray(p))

        plo, phi = _price(lo), _price(hi)
        if not (plo <= market_price <= phi):
            # try expand hi a bit to bracket
            for _ in range(6):
                hi = min(_MAX_SIGMA, hi * 1.5)
                phi = _price(hi)
                if plo <= market_price <= phi:
                    break

        sigma = 0.5 * (lo + hi)
        for _ in range(max_iterations):
            g = BlackScholes.price_and_greeks(s, k, r, q, sigma, tau_years, right)
            price = float(np.asarray(g['price']))
            diff = price - market_price
            if abs(diff) < precision:
                return float(sigma)
            vega_raw = float(np.asarray(g['vega_raw']))
            if vega_raw > 1e-10:
                cand = sigma - diff / vega_raw
                if lo < cand < hi:
                    sigma = cand
                    continue
            # bisection step
            if diff > 0:
                hi = sigma
            else:
                lo = sigma
            sigma = 0.5 * (lo + hi)
        return float(sigma)

    @staticmethod
    def check_parity(call_price: np.ndarray, put_price: np.ndarray,
                     s: np.ndarray, k: np.ndarray, r: np.ndarray, q: np.ndarray,
                     tau_years: np.ndarray, tol: float = 1e-4) -> np.ndarray:
        lhs = call_price - put_price
        rhs = s * np.exp(-q * tau_years) - k * np.exp(-r * tau_years)
        return np.abs(lhs - rhs) < tol * k
