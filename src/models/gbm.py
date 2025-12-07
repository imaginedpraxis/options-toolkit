# src/models/gbm.py
from typing import Tuple
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

DAYS_PER_YEAR = 365.25  # unify T-basis across BSM + MC

class GBMEstimator:
    @staticmethod
    def yang_zhang_sigma(df: pd.DataFrame) -> float:
        # expects ascending by date; columns open/high/low/close
        for col in ("open","high","low","close"):
            if col not in df.columns:
                return 0.0
        o, h, l, c = (df[c].astype(float).to_numpy() for c in ("open","high","low","close"))
        n = len(c)
        if n < 3:
            return 0.0
        c1 = c[:-1]
        r = np.log(c[1:] / c1)
        u = np.log(o[1:] / c1)
        d = np.log(c[1:] / o[1:])
        oc_var = np.var(r, ddof=1)
        rs_var = np.mean((np.log(h[1:] / l[1:])) ** 2) - (2 * np.log(2) - 1) * np.mean(r ** 2)
        o_var = np.var(u, ddof=1)
        c_var = np.var(d, ddof=1)
        k = 0.34 / (1.34 + (n - 1) / (n - 2)) if n > 2 else 0.34
        yz = oc_var + k * o_var + (1 - k) * c_var + rs_var
        # Annualize (historical vol typically uses 252; result is annual sigma)
        return float(np.sqrt(max(yz, 1e-12) * 252.0))

    @staticmethod
    def ewma_sigma(prices: pd.Series, lam: float = 0.94) -> float:
        rets = np.log(prices / prices.shift(1)).dropna().to_numpy()
        if len(rets) < 2:
            return 0.0
        v = 0.0
        for r in rets:
            v = lam * v + (1 - lam) * r * r
        # Annualize to sigma
        return float(np.sqrt(v * 252.0))

    @staticmethod
    def estimate_from_db(dao, symbol: str, lookback_days: int = 252,
                         use_rn_drift: bool = True, r: float = 0.0, q: float = 0.0) -> Tuple[float, float, str]:
        try:
            df = dao.read_historical(symbol, n_days=lookback_days)
            if df is None or df.empty or len(df) < 30:
                logger.warning("GBM: thin history for %s -> defaults", symbol)
                return (r - q) if use_rn_drift else 0.05, 0.20, "thin data"

            prices = df["close"].astype(float)
            rets = np.log(prices / prices.shift(1)).dropna()
            if len(rets) < 30:
                logger.warning("GBM: thin returns for %s -> defaults", symbol)
                return (r - q) if use_rn_drift else 0.05, 0.20, "thin returns"

            std_ret = rets.std(ddof=1)
            if std_ret > 0:
                rets = rets.clip(-5 * std_ret, 5 * std_ret)

            try:
                yz = GBMEstimator.yang_zhang_sigma(df)
                ew = GBMEstimator.ewma_sigma(prices)
                sigma = max(yz, ew, 1e-3)  # annual sigma
            except Exception as e:
                logger.warning("YZ/EWMA failed: %s", e)
                sigma = float(rets.std(ddof=1) * np.sqrt(252.0))

            mu = (r - q) if use_rn_drift else float(rets.mean() * 252.0 + 0.5 * sigma * sigma)
            regime = "high vol" if sigma > 0.5 else ""
            return float(mu), float(sigma), regime
        except Exception as e:
            logger.error("GBM estimate error for %s: %s", symbol, e)
            return (r - q) if use_rn_drift else 0.05, 0.20, "error"

    @staticmethod
    def simulate_path(s0: float, mu: float, sigma: float, days: int,
                      n_paths: int = 1000, seed: int = 42, antithetic: bool = True) -> np.ndarray:
        """
        Annual (mu, sigma) with dt based on DAYS_PER_YEAR (365.25) to align with pricing tau.
        """
        rng = np.random.default_rng(seed)
        dt = 1.0 / DAYS_PER_YEAR
        if antithetic:
            half = max(1, n_paths // 2)
            z = rng.standard_normal((half, days))
            z = np.vstack([z, -z])
        else:
            z = rng.standard_normal((n_paths, days))
        sigma = max(0.0, sigma)
        drift = (mu - 0.5 * sigma * sigma) * dt
        vol = sigma * np.sqrt(dt)
        exp_incr = np.exp(drift + vol * z)
        paths = np.empty((exp_incr.shape[0], days + 1))
        paths[:, 0] = s0
        paths[:, 1:] = s0 * np.cumprod(exp_incr, axis=1)
        return paths
