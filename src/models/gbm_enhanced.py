# src/models/gbm_enhanced.py
import numpy as np
import pandas as pd
from typing import Dict

class RegimeAwareGBM:
    """
    Optional, lightweight regime signal. No sklearn required here.
    Falls back to a smoothed vol blend and classifies 'low/medium/high'.
    """
    def __init__(self, lookback_days: int = 252):
        self.lookback = lookback_days

    def forecast_volatility(self, prices: pd.Series, horizon_days: int = 30) -> Dict:
        prices = prices.dropna()
        if prices.empty or len(prices) < 40:
            return {"volatility_forecast": np.nan, "regime": 1, "regime_confidence": 0.5, "volatility_regime": "medium"}
        rets = np.log(prices / prices.shift(1)).dropna()
        if rets.empty:
            return {"volatility_forecast": np.nan, "regime": 1, "regime_confidence": 0.5, "volatility_regime": "medium"}

        vol_30 = rets.rolling(30).std().iloc[-1]
        vol_90 = rets.rolling(90).std().iloc[-1]
        vol_10 = rets.tail(10).std()
        # mean-reverting blend (daily)
        vol_d = 0.7 * vol_30 + 0.2 * vol_90 + 0.1 * vol_10
        # to annual (√252) – this is a forecast helper, not used for tau dt
        vol_a = float(vol_d * np.sqrt(252))

        if vol_a >= 0.40:
            regime = "high"; idx = 2; conf = 0.65
        elif vol_a <= 0.20:
            regime = "low"; idx = 0; conf = 0.65
        else:
            regime = "medium"; idx = 1; conf = 0.55

        return {
            "volatility_forecast": vol_a,
            "regime": idx,
            "regime_confidence": conf,
            "volatility_regime": regime
        }
