# src/fetch/free_api.py
import os
import csv
import logging
import random
import time
import math
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from src.config import FREE_API_KEY

logger = logging.getLogger(__name__)

try:
    import yfinance as yf
except Exception:
    yf = None

RETRY_ATTEMPTS = int(os.getenv("RETRY_ATTEMPTS", "3"))
RETRY_SLEEP    = float(os.getenv("RETRY_SLEEP", "0.7"))
RETRY_JITTER   = float(os.getenv("RETRY_JITTER", "0.4"))

def _retry(fn, *a, **kw):
    last = None
    for _ in range(RETRY_ATTEMPTS):
        try:
            return fn(*a, **kw)
        except Exception as e:
            last = e
            time.sleep(RETRY_SLEEP + random.random() * RETRY_JITTER)
    raise last

def _num(x) -> Optional[float]:
    try:
        v = float(x)
        if not math.isfinite(v): return None
        return v
    except Exception:
        return None

def _as_decimal(x: Optional[float]) -> Optional[float]:
    if x is None: return None
    try:
        v = float(x)
        # Heuristic: interpret >1.0 as percent (e.g., 41 -> 0.41)
        return v / 100.0 if v > 1.0 else v
    except Exception:
        return None

class FreeApiFetcher:
    """
    Minimal free-data fetcher:
      - Spot: Alpha Vantage (GLOBAL_QUOTE) -> yfinance fallback -> mock
      - Options chain: yfinance -> CSV fallback -> mock
      - Historical OHLCV: yfinance -> CSV fallback -> mock
    """
    def __init__(self, api_key: str = FREE_API_KEY):
        self.api_key = api_key
        self.base_url = "https://www.alphavantage.co/query"
        self._session = requests.Session()

    # ---------- spot ----------
    def get_spot(self, symbols: List[str]) -> Dict[str, float]:
        prices: Dict[str, float] = {}
        for sym in symbols:
            px = None
            if self.api_key and self.api_key.lower() != "demo":
                px = self._try_alpha_vantage_spot(sym)
                time.sleep(0.25)
            if px is None:
                px = self._try_yahoo_spot(sym)
            if px is None:
                logger.warning("Spot fetch failed for %s. Using mock.", sym)
                px = self._mock_spot(sym)
            prices[sym] = px
            logger.info("%s spot: $%.4f", sym, px)
        return prices

    def _try_alpha_vantage_spot(self, symbol: str) -> Optional[float]:
        try:
            params = {"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": self.api_key}
            r = self._session.get(self.base_url, params=params, timeout=15)
            r.raise_for_status()
            data = r.json() or {}
            px_str = (data.get("Global Quote") or {}).get("05. price", "")
            px = float(px_str)
            if not (px > 0):
                raise ValueError("non-positive price")
            return px
        except Exception as e:
            logger.warning("Alpha Vantage spot failed for %s: %s", symbol, e)
            return None

    def _try_yahoo_spot(self, symbol: str) -> Optional[float]:
        if yf is None:
            return None
        try:
            tk = yf.Ticker(symbol)
            def _pull():
                fast = getattr(tk, "fast_info", None)
                if fast:
                    px = float(getattr(fast, "last_price", 0.0) or 0.0)
                    if px > 0: return px
                hist = tk.history(period="1d", auto_adjust=False)
                if hist is not None and not hist.empty:
                    px = float(hist["Close"].iloc[-1])
                    if px > 0: return px
                return None
            return _retry(_pull)
        except Exception as e:
            logger.warning("Yahoo spot failed for %s: %s", symbol, e)
            return None

    # ---------- historical ----------
    def get_historical(self, symbol: str, lookback_days: int = 400) -> List[Tuple[date, float, float, float, float, int]]:
        """
        Returns list of (date, open, high, low, close, volume), ascending by date.
        Tries yfinance, then CSV fallback (data/{symbol}_historical.csv), then mock.
        """
        rows = self._try_yahoo_history(symbol, lookback_days)
        if rows:
            return rows
        rows = self._try_csv_history(symbol)
        if rows:
            return rows
        logger.info("Using mock historical for %s", symbol)
        return self._mock_history(symbol, lookback_days)

    def _try_yahoo_history(self, symbol: str, lookback_days: int) -> List[Tuple[date, float, float, float, float, int]]:
        if yf is None:
            return []
        try:
            # Map days to the nearest supported yfinance period
            period = "1y" if lookback_days <= 365 else "2y" if lookback_days <= 730 else "5y"
            tk = yf.Ticker(symbol)
            def _pull():
                hist = tk.history(period=period, auto_adjust=False)
                if hist is None or hist.empty:
                    return []
                out = []
                for idx, row in hist.iterrows():
                    d = getattr(idx, "date", lambda: None)()
                    if d is None:
                        d = pd.to_datetime(idx).date()
                    out.append((
                        d,
                        float(row["Open"]),
                        float(row["High"]),
                        float(row["Low"]),
                        float(row["Close"]),
                        int(row.get("Volume", 0) or 0),
                    ))
                return out
            rows = _retry(_pull)
            if rows:
                rows.sort(key=lambda t: t[0])
                logger.info("Loaded %d historical rows from Yahoo for %s", len(rows), symbol)
            return rows
        except Exception as e:
            logger.warning("Yahoo history failed for %s: %s", symbol, e)
            return []

    def _try_csv_history(self, symbol: str) -> List[Tuple[date, float, float, float, float, int]]:
        candidates = [Path(f"data/{symbol}_historical.csv"), Path(f"{symbol}_historical.csv")]
        for p in candidates:
            if not p.exists():
                continue
            try:
                df = pd.read_csv(p)
                req = {"date","open","high","low","close","volume"}
                if not req.issubset(set(map(str.lower, df.columns))):
                    # try to standardize names
                    df.columns = [c.lower() for c in df.columns]
                df = df[list(sorted(req))]
                df["date"] = pd.to_datetime(df["date"]).dt.date
                rows = [
                    (row["date"], float(row["open"]), float(row["high"]),
                     float(row["low"]), float(row["close"]), int(row["volume"]))
                    for _, row in df.sort_values("date").iterrows()
                ]
                logger.info("Loaded %d historical rows from %s", len(rows), p)
                return rows
            except Exception as e:
                logger.warning("Failed reading %s: %s", p, e)
        return []

    def _mock_history(self, symbol: str, lookback_days: int) -> List[Tuple[date, float, float, float, float, int]]:
        base = self._mock_spot(symbol)
        dt0 = datetime.now().date() - timedelta(days=lookback_days)
        rows = []
        price = base
        for i in range(lookback_days):
            # simple random walk
            drift = 0.0002
            vol = 0.02
            price = max(0.5, price * (1 + drift + random.uniform(-vol, vol)))
            o = price * (1 + random.uniform(-0.01, 0.01))
            c = price * (1 + random.uniform(-0.01, 0.01))
            h = max(o, c) * (1 + random.uniform(0.0, 0.02))
            l = min(o, c) * (1 - random.uniform(0.0, 0.02))
            rows.append((dt0 + timedelta(days=i), float(o), float(h), float(l), float(c), random.randint(1_000, 2_000_000)))
        return rows

    # ---------- options ----------
    def get_option_chain(self, symbol: str, min_dte: int = 0, max_dte: int = 365) -> List[Dict]:
        rows = self._try_yahoo_chain(symbol)
        if rows:
            return self._filter_by_dte(rows, min_dte, max_dte)

        csv_rows = self._try_csv(symbol)
        if csv_rows:
            return self._filter_by_dte(csv_rows, min_dte, max_dte)

        logger.info("Using mock option chain for %s", symbol)
        return self._mock_chain(symbol, min_dte, max_dte)

    def _try_yahoo_chain(self, symbol: str) -> List[Dict]:
        if yf is None:
            return []
        try:
            tk = yf.Ticker(symbol)
            expiries = tk.options or []
            if not expiries:
                return []
            out: List[Dict] = []
            seen = set()

            def _pull(exp):
                return tk.option_chain(exp)

            for exp in expiries:
                try:
                    ch = _retry(_pull, exp)
                except Exception as e:
                    logger.warning("Yahoo option_chain failed for %s @ %s: %s", symbol, exp, e)
                    continue

                for df, right in ((ch.calls, "C"), (ch.puts, "P")):
                    if df is None or df.empty:
                        continue
                    cols = {c.lower(): c for c in df.columns}
                    for _, r in df.iterrows():
                        strike = _num(r.get(cols.get("strike", "strike")))
                        if not strike or strike <= 0:
                            continue
                        bid  = _num(r.get(cols.get("bid", "bid")))
                        ask  = _num(r.get(cols.get("ask", "ask")))
                        last = _num(r.get(cols.get("lastprice", "lastPrice")))
                        iv   = _num(r.get(cols.get("impliedvolatility", "impliedVolatility")))
                        vol  = _num(r.get(cols.get("volume", "volume"))) or 0.0
                        oi   = _num(r.get(cols.get("openinterest", "openInterest"))) or 0.0

                        key = (exp, strike, right)
                        if key in seen:
                            continue
                        seen.add(key)

                        out.append({
                            "symbol": symbol,
                            "expiry": exp,
                            "strike": float(strike),
                            "right": right,
                            "bid": bid if (bid and bid > 0) else None,
                            "ask": ask if (ask and ask > 0) else None,
                            "last": last if (last and last > 0) else None,
                            "volume": int(vol),
                            "open_interest": int(oi),
                            "implied_vol": _as_decimal(iv) if (iv and iv > 0) else None,
                        })
            if out:
                logger.info("Loaded %d chain rows from Yahoo for %s", len(out), symbol)
            return out
        except Exception as e:
            logger.warning("Yahoo chain failed for %s: %s", symbol, e)
            return []

    def _try_csv(self, symbol: str) -> List[Dict]:
        candidates = [Path(f"data/{symbol}_options.csv"), Path(f"{symbol}_options.csv")]
        for p in candidates:
            if p.exists():
                try:
                    rows = list(csv.DictReader(p.open("r", newline="", encoding="utf-8")))
                    out: List[Dict] = []
                    lower = {k.lower(): k for k in rows[0].keys()} if rows else {}
                    def key(name): return lower.get(name, name)
                    for r in rows:
                        def f(k):
                            v = r.get(key(k))
                            try: return float(v) if v not in (None,"") else None
                            except: return None
                        def i(k):
                            v = r.get(key(k))
                            try: return int(float(v)) if v not in (None,"") else 0
                            except: return 0
                        iv = _as_decimal(f("implied_vol"))
                        out.append({
                            "symbol": r.get(key("symbol")) or symbol,
                            "expiry": r.get(key("expiry")),
                            "strike": f("strike"),
                            "right": (r.get(key("right")) or "").upper(),
                            "bid": f("bid"),
                            "ask": f("ask"),
                            "last": f("last"),
                            "volume": i("volume"),
                            "open_interest": i("open_interest"),
                            "implied_vol": iv,
                        })
                    logger.info("Loaded %d chain rows from %s", len(out), p)
                    return out
                except Exception as e:
                    logger.warning("Failed reading %s: %s", p, e)
        return []

    def _filter_by_dte(self, chain: List[Dict], min_dte: int, max_dte: int) -> List[Dict]:
        out: List[Dict] = []
        today = datetime.now().date()
        for c in chain:
            try:
                expiry = pd.to_datetime(c["expiry"]).date()
                dte = (expiry - today).days
                if min_dte <= dte <= max_dte:
                    cc = dict(c)
                    cc["dte"] = dte
                    out.append(cc)
            except Exception:
                continue
        return out

    def _mock_spot(self, symbol: str) -> float:
        base = {"SPY": 450.0, "QQQ": 380.0, "IWM": 190.0}.get(symbol, 100.0)
        return base * (1 + random.uniform(-0.02, 0.02))

    def _mock_chain(self, symbol: str, min_dte: int, max_dte: int) -> List[Dict]:
        spot = self._mock_spot(symbol)
        out: List[Dict] = []
        today = datetime.now()
        expiries = []
        for d in range(min_dte, max_dte + 1, 7):
            if len(expiries) >= 6: break
            expiries.append((today + timedelta(days=d)).strftime("%Y-%m-%d"))
        strikes = [round(spot * (1 + x), 2) for x in (-0.3, -0.15, 0.0, 0.15, 0.3)]
        for exp in expiries:
            for k in strikes:
                for right in ("C","P"):
                    bid = max(0.01, abs(k/spot - 1) * spot * 0.05)
                    ask = bid * 1.08
                    out.append({
                        "symbol": symbol, "expiry": exp, "strike": k, "right": right,
                        "bid": round(bid, 2), "ask": round(ask, 2), "last": round((bid+ask)/2, 2),
                        "volume": random.randint(0, 2000), "open_interest": random.randint(0, 8000),
                        "implied_vol": 0.35 + abs(k/spot - 1) * 0.4,
                    })
        return self._filter_by_dte(out, min_dte, max_dte)
