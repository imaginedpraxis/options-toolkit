# src/compute/indicators.py
"""
Robust, dependency-free technical indicator toolbox for OHLCV DataFrames.

Design goals
------------
- Works on thin or messy history (missing values, mixed dtypes, short windows)
- Predictable columns & units
- Zero new dependencies (numpy + pandas only)
- Fast enough for ~1–5 years of daily data
- Safe defaults: NaNs where data is insufficient

Input
-----
DataFrame with columns (case-insensitive accepted):
    date (index or column), open, high, low, close, volume

Output
------
DataFrame indexed by date with at least these columns:
    close, open, high, low, volume
    ema20, ema50, ema200, sma20, sma50
    rsi14
    atr14, atr14_wilder, atr_pct
    obv, obv_z50
    macd, macd_signal, macd_hist
    bb_mid20, bb_upper20_2, bb_lower20_2, bb_width, bb_pctB
    keltn_ctr20, keltn_upper, keltn_lower, keltn_width, squeeze_on
    dc_high20, dc_low20, breakout_up, breakout_dn
    hv20, hv60         (annualized realized vol)
    mom_score         (−1..+1 composite)
    atr_expanding     (0/1)
    trend_up, trend_dn (bool)

Usage
-----
    feats = features_from_prices(df_ohlcv)  # df sorted ascending
"""

from __future__ import annotations
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd


# -------------------- helpers --------------------

def _coerce_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.copy()

    # Lowercase & standardize names
    d.columns = [str(c).lower() for c in d.columns]
    rename = {
        "adjclose": "close",
        "adj_close": "close",
        "last": "close",
    }
    d = d.rename(columns=rename)

    need = ["open", "high", "low", "close", "volume"]
    for c in need:
        if c not in d.columns:
            d[c] = np.nan

    # Choose index as date if present
    if "date" in d.columns:
        d["date"] = pd.to_datetime(d["date"], errors="coerce")
        d = d.set_index("date", drop=True)
    elif not isinstance(d.index, pd.DatetimeIndex):
        d.index = pd.to_datetime(d.index, errors="coerce")

    # Sort ascending, drop dups, coerce numerics
    d = d[~d.index.duplicated(keep="last")].sort_index()
    for c in need:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # Minimal forward-fill for volume=NaN -> 0 to avoid OBV explosions
    d["volume"] = d["volume"].fillna(0)

    return d


def _sma(s: pd.Series, n: int, minp: Optional[int] = None) -> pd.Series:
    return s.rolling(n, min_periods=minp or n).mean()


def _ema(s: pd.Series, n: int) -> pd.Series:
    # pandas EWM is numerically stable; alpha=2/(n+1)
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _rma(s: pd.Series, n: int) -> pd.Series:
    # Wilder's moving average (RMA)
    alpha = 1.0 / float(n)
    return s.ewm(alpha=alpha, adjust=False, min_periods=n).mean()


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    hl = (df["high"] - df["low"]).abs()
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    return tr


def _clip_safe(a: pd.Series | np.ndarray, lo: float, hi: float) -> pd.Series:
    x = pd.to_numeric(a, errors="coerce")
    return x.clip(lower=lo, upper=hi)


def _percent_rank_last(window: pd.Series) -> float:
    # Percentile rank of the last value within the window
    s = pd.Series(window, copy=False)
    r = s.rank(pct=True)
    return float(r.iat[-1]) if len(r) else np.nan


# -------------------- indicators --------------------

def rsi_wilder(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    avg_gain = _rma(up, n)
    avg_loss = _rma(down, n)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def atr(df: pd.DataFrame, n: int = 14, method: str = "wilder") -> pd.Series:
    tr = _true_range(df)
    if method == "sma":
        return _sma(tr, n)
    return _rma(tr, n)  # Wilder default


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0.0))
    return (direction * volume.fillna(0.0)).cumsum()


def macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.DataFrame:
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    macd_line = ema_fast - ema_slow
    macd_signal = _ema(macd_line, sig)
    macd_hist = macd_line - macd_signal
    return pd.DataFrame(
        {"macd": macd_line, "macd_signal": macd_signal, "macd_hist": macd_hist},
        index=close.index,
    )


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = _sma(close, n)
    std = close.rolling(n, min_periods=n).std(ddof=0)
    upper = mid + k * std
    lower = mid - k * std
    width = (upper - lower) / mid.replace(0.0, np.nan)
    pctB = (close - lower) / (upper - lower)
    return pd.DataFrame(
        {"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_width": width, "bb_pctB": pctB},
        index=close.index,
    )


def keltner(df: pd.DataFrame, n: int = 20, m: float = 2.0, atr_n: int = 14) -> pd.DataFrame:
    ctr = _ema(df["close"], n)
    rng = atr(df, atr_n, method="wilder")
    upper = ctr + m * rng
    lower = ctr - m * rng
    width = (upper - lower) / ctr.replace(0.0, np.nan)
    return pd.DataFrame(
        {"keltn_ctr": ctr, "keltn_upper": upper, "keltn_lower": lower, "keltn_width": width},
        index=df.index,
    )


def donchian(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    high = df["high"].rolling(n, min_periods=n).max()
    low = df["low"].rolling(n, min_periods=n).min()
    breakout_up = (df["close"] > high.shift(1)).astype(int)
    breakout_dn = (df["close"] < low.shift(1)).astype(int)
    return pd.DataFrame(
        {"dc_high": high, "dc_low": low, "breakout_up": breakout_up, "breakout_dn": breakout_dn},
        index=df.index,
    )


def realized_vol(close: pd.Series, n: int = 20) -> pd.Series:
    """Annualized close-to-close volatility (log returns)."""
    rets = np.log(close / close.shift(1))
    vol = rets.rolling(n, min_periods=n).std(ddof=1) * np.sqrt(252.0)
    return vol


# -------------------- feature union --------------------

def features_from_prices(
    df_ohlcv: pd.DataFrame,
    windows: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """
    Build a rich, NaN-safe feature frame for ranking/visuals & signals.
    """
    d = _coerce_ohlcv(df_ohlcv)
    if d.empty:
        return d

    w = {
        "ema_fast": 20, "ema_slow": 50, "ema_trend": 200,
        "sma_fast": 20, "sma_slow": 50,
        "rsi": 14,
        "atr": 14,
        "bb": 20, "bb_k": 2.0,
        "keltn": 20, "keltn_mult": 2.0,
        "donch": 20,
        "hv_fast": 20, "hv_slow": 60,
        "obv_z": 50,
        "atr_trend": 20,
    }
    if windows:
        w.update(windows)

    # Core trend
    ema20 = _ema(d["close"], w["ema_fast"])
    ema50 = _ema(d["close"], w["ema_slow"])
    ema200 = _ema(d["close"], w["ema_trend"])
    sma20 = _sma(d["close"], w["sma_fast"])
    sma50 = _sma(d["close"], w["sma_slow"])

    # Momentum & range
    rsi14 = rsi_wilder(d["close"], w["rsi"])
    atr14_w = atr(d, w["atr"], method="wilder")
    atr14_sma = atr(d, w["atr"], method="sma")
    atr_pct = atr14_w / d["close"].replace(0.0, np.nan)

    # OBV + zscore
    obv_raw = obv(d["close"], d["volume"])
    obv_mean = obv_raw.rolling(w["obv_z"], min_periods=w["obv_z"]).mean()
    obv_std = obv_raw.rolling(w["obv_z"], min_periods=w["obv_z"]).std(ddof=0).replace(0.0, np.nan)
    obv_z = (obv_raw - obv_mean) / obv_std

    # MACD
    macd_df = macd(d["close"])

    # Bands
    bb = bollinger(d["close"], n=w["bb"], k=w["bb_k"])
    kel = keltner(d, n=w["keltn"], m=w["keltn_mult"], atr_n=w["atr"])

    # Squeeze (BB inside Keltner)
    squeeze_on = ((bb["bb_upper"] < kel["keltn_upper"]) & (bb["bb_lower"] > kel["keltn_lower"])).astype(int)

    # Donchian
    dc = donchian(d, n=w["donch"])

    # Realized vol
    hv20 = realized_vol(d["close"], w["hv_fast"])
    hv60 = realized_vol(d["close"], w["hv_slow"])

    # Composite momentum score (−1..+1):
    #   +1 if ema20>ema50, +1 if close>ema20, +1 if RSI>55, +1 if OBV z>0
    #   −1 for the inverse of each; scale to −1..+1
    mom = (
        (ema20 > ema50).astype(int)
        + (d["close"] > ema20).astype(int)
        + (rsi14 > 55).astype(int)
        + (obv_z > 0).astype(int)
        - (ema20 < ema50).astype(int)
        - (d["close"] < ema20).astype(int)
        - (rsi14 < 45).astype(int)
        - (obv_z < 0).astype(int)
    ) / 4.0
    mom = _clip_safe(mom, -1.0, 1.0)

    # ATR expansion flag
    atr_ma = atr14_w.rolling(w["atr_trend"], min_periods=w["atr_trend"]).mean()
    atr_expanding = (atr14_w > atr_ma).astype(int)

    # Trend booleans
    trend_up = ((ema20 > ema50) & (d["close"] > ema20)).astype(bool)
    trend_dn = ((ema20 < ema50) & (d["close"] < ema20)).astype(bool)

    out = pd.DataFrame(
        {
            # keep raw ohlcv
            "open": d["open"], "high": d["high"], "low": d["low"], "close": d["close"], "volume": d["volume"],

            # trend
            "ema20": ema20, "ema50": ema50, "ema200": ema200, "sma20": sma20, "sma50": sma50,

            # momentum/range
            "rsi14": rsi14,
            "atr14": atr14_sma,
            "atr14_wilder": atr14_w,
            "atr_pct": atr_pct,

            # obv
            "obv": obv_raw,
            "obv_z50": obv_z,

            # macd
            "macd": macd_df["macd"],
            "macd_signal": macd_df["macd_signal"],
            "macd_hist": macd_df["macd_hist"],

            # bollinger
            "bb_mid20": bb["bb_mid"],
            "bb_upper20_2": bb["bb_upper"],
            "bb_lower20_2": bb["bb_lower"],
            "bb_width": bb["bb_width"],
            "bb_pctB": bb["bb_pctB"],

            # keltner
            "keltn_ctr20": kel["keltn_ctr"],
            "keltn_upper": kel["keltn_upper"],
            "keltn_lower": kel["keltn_lower"],
            "keltn_width": kel["keltn_width"],
            "squeeze_on": squeeze_on,

            # donchian
            "dc_high20": dc["dc_high"],
            "dc_low20": dc["dc_low"],
            "breakout_up": dc["breakout_up"],
            "breakout_dn": dc["breakout_dn"],

            # realized vol
            "hv20": hv20,
            "hv60": hv60,

            # composites/flags
            "mom_score": mom,
            "atr_expanding": atr_expanding,
            "trend_up": trend_up,
            "trend_dn": trend_dn,
        },
        index=d.index,
    )

    return out


# Convenience bundlers for last row summaries (safe on empty)

def last_snapshot(feats: pd.DataFrame) -> Dict[str, float]:
    if feats is None or feats.empty:
        return {}
    x = feats.iloc[-1]
    keys = [
        "close", "ema20", "ema50", "ema200", "rsi14", "atr_pct",
        "obv_z50", "macd", "macd_signal", "bb_width", "bb_pctB",
        "keltn_width", "squeeze_on", "hv20", "hv60",
        "mom_score", "atr_expanding", "trend_up", "trend_dn",
    ]
    return {k: (float(x[k]) if k in x and pd.notna(x[k]) else np.nan) for k in keys}
