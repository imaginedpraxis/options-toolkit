# src/ui/service.py
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import os
import numpy as np
import pandas as pd

from src.config import DB_PATH, RISK_FREE_RATE, ACCOUNT_SIZE, RISK_PER_TRADE
from src.persist.dao import Dao
from src.fetch.free_api import FreeApiFetcher
from src.models.gbm import GBMEstimator
from src.models.black_scholes import BlackScholes
from src.logic.rank import OptionRanker
from src.report.writer import ReportWriter
from src.portfolio.portfolio_tracker import PortfolioTracker

# --- optional indicators: safe fallback if module not present ---
try:
    from src.compute.indicators import features_from_prices  # type: ignore
except Exception:
    def features_from_prices(df: pd.DataFrame) -> pd.DataFrame:  # fallback noop
        return pd.DataFrame()

def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name, str(default)).strip().lower()
    return v in ("1", "true", "yes", "y", "on")

def _as_decimal(x: float) -> float:
    try:
        v = float(x)
        return v / 100.0 if v > 1.0 else v
    except Exception:
        return 0.0

def _safe_float(x, default=0.0) -> float:
    try:
        f = float(x)
        if np.isnan(f): return default
        return f
    except Exception:
        return default

def _safe_int(x, default=0) -> int:
    try:
        return int(x)
    except Exception:
        return int(default)

MIN_VOLUME_PREFILTER = int(os.getenv("MIN_VOLUME_PREFILTER", "0"))
MIN_OI_PREFILTER     = int(os.getenv("MIN_OI_PREFILTER", "0"))
MAX_MONEYNESS        = float(os.getenv("MAX_MONEYNESS", "0.60"))
SPREAD_PCT_MAX       = float(os.getenv("SPREAD_PCT_MAX", "0.80"))
REQUIRE_BIDASK       = _env_bool("REQUIRE_BIDASK", False)

class ToolkitService:
    def __init__(self):
        self.dao = Dao(DB_PATH)
        self.fetcher = FreeApiFetcher()
        self.ranker = OptionRanker()
        self.writer = ReportWriter()
        self.tracker = PortfolioTracker(self.dao, ACCOUNT_SIZE, RISK_PER_TRADE)
        self.risk_free = _as_decimal(RISK_FREE_RATE)
        self.dividend_yields = {'SPY': 0.013, 'QQQ': 0.006, 'IWM': 0.014, 'AAPL': 0.005}
        self._hist_features_cache: dict[tuple[str,int], pd.DataFrame] = {}

    # History features cache (optional)
    def get_hist_features(self, symbol: str, lookback: int = 400) -> pd.DataFrame:
        key = (symbol.upper(), int(lookback))
        if key in self._hist_features_cache:
            return self._hist_features_cache[key]
        df = self.dao.read_historical(symbol, n_days=lookback)
        need_bootstrap = df is None or df.empty or len(df) < 60
        if need_bootstrap:
            rows = self.fetcher.get_historical(symbol, lookback_days=lookback)
            if rows:
                self.dao.insert_historical_spot_bulk(symbol, rows)
                df = self.dao.read_historical(symbol, n_days=lookback)
        out = features_from_prices(df) if (df is not None and not df.empty) else pd.DataFrame()
        self._hist_features_cache[key] = out
        return out

    # SELL EV helper (backup in case ranker omitted)
    @staticmethod
    def _compute_ev_short_row(row: pd.Series) -> float:
        try:
            right = str(row.get("right", "")).upper()
            pop   = _safe_float(row.get("pop"), np.nan)
            mid   = _safe_float(row.get("mid"), np.nan)
            k     = _safe_float(row.get("strike"), np.nan)
            if not (np.isfinite(pop) and np.isfinite(mid) and np.isfinite(k)):
                return np.nan
            penalty = 0.10 * k if right == "C" else 0.05 * k
            return float(pop * mid - (1.0 - pop) * penalty)
        except Exception:
            return np.nan

    def _ensure_ev_column(self, ranked_df: pd.DataFrame) -> pd.DataFrame:
        if ranked_df is None or ranked_df.empty:
            return ranked_df
        if "ev" not in ranked_df.columns or ranked_df["ev"].isna().all():
            ranked_df = ranked_df.copy()
            ranked_df["ev"] = ranked_df.apply(self._compute_ev_short_row, axis=1)
        return ranked_df

    def _apply_ranker_overrides(self, ranker_config: Optional[Dict]):
        if not ranker_config: return
        # Map UI keys -> rank.py ENV
        mapping = {
            "edge_weight": "W_EDGE",
            "theta_weight": "W_THETA",
            "liquidity_weight": "W_LIQ",
            "ivhv_weight": "W_IVHV",
            "pop_weight": "W_POP",
            "mc_weight": "W_MC",
            "momentum_weight": "W_MOM",
            "pop_min": "POP_MIN",
            "use_enhanced_pop": "USE_ENHANCED_POP",
            "sell_delta_min": "SELL_DELTA_MIN",
            "sell_delta_max": "SELL_DELTA_MAX",
            "require_nonneg_edge": "SELL_REQUIRE_NONNEG_EDGE",
            "edge_min_dollars": "EDGE_MIN_DOLLARS",
            "spread_pct_max": "SPREAD_PCT_MAX_RANK",
            "fee_per_contract": "FEE_PER_CONTRACT",
            "long_max_ivhv": "LONG_MAX_IVHV",
            "min_ev_long": "MIN_EV_LONG",
            "min_oi_resale": "MIN_OI_RESALE",
            "min_vol_resale": "MIN_VOL_RESALE",
            "min_moneyness_otm": "MIN_MONEYNESS_OTM",
            "enable_mc": "MC_ENABLE",
            "mc_paths": "MC_PATHS",
            "mc_seed": "MC_SEED",
        }
        for k, v in ranker_config.items():
            env_name = mapping.get(k)
            if env_name is not None:
                os.environ[env_name] = str(v)
        # rebuild ranker so it reads env
        self.ranker = OptionRanker()

    # -------- public API --------
    def scan(self, symbols: List[str], min_dte: int, max_dte: int, top_n: int, ranker_config: Optional[Dict] = None) -> Tuple[int, pd.DataFrame, Optional[str]]:
        self.dao.init_db()
        run_id = self.dao.start_run()
        self._apply_ranker_overrides(ranker_config)

        spot = self.fetcher.get_spot(symbols)
        for sym, px in spot.items():
            self.dao.upsert_spot(sym, px, run_id)

        all_rows: List[Dict] = []
        for sym in symbols:
            px = spot.get(sym)
            if px is None or px <= 0:
                continue
            rows = self._process_symbol(sym, float(px), run_id, min_dte, max_dte)
            all_rows.extend(rows)

        if not all_rows:
            self.dao.finish_run(run_id)
            return run_id, pd.DataFrame(), None

        ranked = self.ranker.score_and_signal(all_rows, top_n=top_n)
        ranked_df = pd.DataFrame(ranked)
        ranked_df = self._ensure_ev_column(ranked_df)

        csv_path, _ = self.writer.write(run_id, ranked_df.to_dict(orient="records"))
        ranked_df_clean = self._clean_for_ui(ranked_df)

        self.dao.finish_run(run_id)
        return run_id, ranked_df_clean, csv_path

    def add_position(self, symbol: str, expiry: str, strike: float, right: str, entry_price: float, quantity: int, run_id: Optional[int] = None) -> int:
        return self.tracker.add_position_with_sizing(
            symbol=symbol, expiry=expiry, strike=float(strike), option_type=right.upper(),
            entry_price=float(entry_price), run_id=run_id, sizing_method="fixed", fixed_quantity=int(quantity)
        )

    def snapshot(self, run_id: int) -> int:
        before = len(self.get_snapshots_for_run(run_id))
        self.tracker.update_position_snapshots(run_id)
        after = len(self.get_snapshots_for_run(run_id))
        return after - before

    def get_open_positions(self) -> pd.DataFrame:
        rows = self.dao.execute_query("SELECT * FROM portfolio_positions WHERE closed = 0")
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def get_snapshots_for_run(self, run_id: int) -> pd.DataFrame:
        rows = self.dao.execute_query("SELECT * FROM position_snapshots WHERE run_id = ? ORDER BY snapshot_at", (run_id,))
        return pd.DataFrame(rows) if rows else pd.DataFrame()

    def list_reports(self) -> List[str]:
        if not os.path.isdir("reports"):
            return []
        files = [os.path.join("reports", f) for f in os.listdir("reports") if f.lower().endswith(".csv")]
        return sorted(files, reverse=True)

    # ----- simulation & internals -----
    def simulate_position_pnl(self, pos_row: Dict, n_points: int = 121, span_pct: float = 0.4) -> pd.DataFrame:
        try:
            k = float(pos_row["strike"]); q = int(pos_row["quantity"])
            entry = float(pos_row["entry_price"]); right = str(pos_row["option_type"]).upper()
        except Exception:
            return pd.DataFrame()
        try:
            spot_now = self.dao.latest_spot(str(pos_row.get("symbol")))
        except Exception:
            spot_now = None
        if not (isinstance(spot_now, (int,float)) and spot_now > 0):
            spot_now = k
        s_lo = max(0.01, spot_now * (1 - span_pct)); s_hi = spot_now * (1 + span_pct)
        grid = np.linspace(s_lo, s_hi, n_points)
        payoff = np.maximum(grid - k, 0.0) if right == "C" else np.maximum(k - grid, 0.0)
        pnl = (payoff - entry) * 100.0 * q
        df = pd.DataFrame({"spot": grid, "pnl": pnl})
        df["breakeven"] = (k + entry) if right == "C" else (k - entry)
        return df

    def _classify_vol_regime(self, sigma_annual: float) -> str:
        if sigma_annual >= 0.40: return "high"
        if sigma_annual <= 0.20: return "low"
        return "medium"

    def _process_symbol(self, symbol: str, spot_price: float, run_id: int, min_dte: int, max_dte: int) -> List[Dict]:
        chain = self.fetcher.get_option_chain(symbol, min_dte=min_dte, max_dte=max_dte)
        chain = self._apply_prefilters(chain, spot_price)
        if not chain:
            return []

        # ── persist raw chain (NULL-safe: allow None for quotes/IV/OI/Vol) ──
        tuples = []
        for c in chain:
            tuples.append((
                c.get('expiry'),
                float(c['strike']),
                c.get('right'),
                c.get('bid'),            # may be None
                c.get('ask'),            # may be None
                c.get('last'),           # may be None
                c.get('volume'),         # may be None
                c.get('open_interest'),  # may be None
                c.get('implied_vol'),    # may be None
            ))
        self.dao.insert_chain_bulk(run_id, symbol, tuples)

        # ── compute greeks/theo + MC inputs ──
        mu, sigma, *_ = GBMEstimator.estimate_from_db(self.dao, symbol)
        q = self.dividend_yields.get(symbol, 0.0)
        now = datetime.now()
        vol_regime = self._classify_vol_regime(float(sigma))

        greeks_tuples = []
        out_rows: List[Dict] = []
        for c in chain:
            expiry = pd.to_datetime(c['expiry'])
            tau = max(0.0, (expiry - now).days / 365.25)
            if tau <= 0: continue

            bid = _safe_float(c.get('bid')); ask = _safe_float(c.get('ask')); last = _safe_float(c.get('last'))
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > 0 and ask > bid) else (last if last > 0 else 0.0)

            g = BlackScholes.price_and_greeks(
                s=float(spot_price), k=float(c['strike']), r=_as_decimal(RISK_FREE_RATE), q=q,
                sigma=float(sigma), tau_years=float(tau), right=c['right'],
                market_price=mid if mid > 0 else None
            )

            def _scalar(x, default=np.nan):
                try:
                    arr = np.asarray(x)
                    if arr.size == 0: return float(default)
                    return float(arr.ravel()[0])
                except Exception:
                    try: return float(x)
                    except Exception: return float(default)

            iv_val = g.get("iv", None)
            used_iv = _scalar(iv_val, default=np.nan) if iv_val is not None else _safe_float(c.get('implied_vol'), default=np.nan)
            if not (used_iv > 0): used_iv = float(sigma)

            row = {
                'symbol': symbol, 'expiry': c['expiry'], 'strike': float(c['strike']), 'right': c['right'],
                'bid': bid, 'ask': ask, 'last': last, 'spot': float(spot_price),
                'volume': _safe_int(c.get('volume', 0)), 'open_interest': _safe_int(c.get('open_interest', 0)),
                'implied_vol': float(used_iv),
                'dte': int((expiry - now).days),
                'theo': _scalar(g['price'], default=np.nan),
                'delta': _scalar(g['delta'], default=np.nan),
                'gamma': _scalar(g['gamma'], default=np.nan),
                'theta': _scalar(g['theta'], default=np.nan),
                'vega':  _scalar(g['vega'],  default=np.nan),
                'rho':   _scalar(g['rho'],   default=np.nan),
                'p_itm': _scalar(g['p_itm'], default=np.nan),
                'sigma': float(sigma),
                'mu': float(mu),
                'mid': float(mid),
                'volatility_regime': vol_regime,
            }
            out_rows.append(row)
            greeks_tuples.append((symbol, c['expiry'], float(c['strike']), c['right'],
                                  row['theo'], row['delta'], row['gamma'], row['theta'], row['vega'], row['rho'], row['implied_vol']))

        if greeks_tuples:
            self.dao.insert_greeks_bulk(run_id, greeks_tuples)
        return out_rows

    def _apply_prefilters(self, chain: List[Dict], spot_price: float) -> List[Dict]:
        out: List[Dict] = []
        for c in chain:
            dte = int(c.get('dte', 0) or 0)
            if dte <= 1: continue
            strike = float(c['strike'])
            mny = abs(strike / float(spot_price) - 1.0)
            if mny > MAX_MONEYNESS: continue
            vol = int(c.get('volume', 0) or 0)
            oi  = int(c.get('open_interest', 0) or 0)
            if vol < MIN_VOLUME_PREFILTER or oi < MIN_OI_PREFILTER: continue

            bid = float(c.get('bid', 0.0) or 0.0); ask = float(c.get('ask', 0.0) or 0.0); last = float(c.get('last', 0.0) or 0.0)
            if REQUIRE_BIDASK:
                if not (bid > 0 and ask > bid): continue
                mid = 0.5 * (bid + ask)
                spread_ok = ((ask - bid) / mid) <= SPREAD_PCT_MAX if mid > 0 else False
                if not spread_ok: continue
            else:
                if bid > 0 and ask > 0 and ask > bid:
                    mid = 0.5 * (bid + ask)
                    if mid > 0 and ((ask - bid) / mid) > SPREAD_PCT_MAX:
                        continue
                elif last <= 0 and max(bid, ask) <= 0:
                    continue
            out.append(c)
        return out

    def _clean_for_ui(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return df
        clean = df.copy()
        for c in ("signal_reason","reason","mid","edge","edge_pct","moneyness","vol_oi_ratio","pop","ev","exit_suggest"):
            if c not in clean.columns:
                clean[c] = (np.nan if c not in ("signal_reason","reason","exit_suggest") else "")
        num_cols = [
            "score","moneyness","dte","strike","spot","bid","ask","last","mid",
            "volume","open_interest","implied_vol","delta","gamma","vega","theta","rho",
            "edge","edge_pct","vol_oi_ratio","p_itm","sigma","mu","edge_after_costs","iv_hv","spread_pct",
            "pop","ev","mc_prob_itm","mc_ev_long","mc_ev_short","mc_fair_value"
        ]
        for c in num_cols:
            if c in clean.columns:
                clean[c] = pd.to_numeric(clean[c], errors="coerce")
        for c in ("signal","signal_reason","reason","right","symbol","expiry","volatility_regime","pop_method","exit_suggest"):
            if c in clean.columns:
                clean[c] = clean[c].astype("string")
        return clean

    # -------- Actionable ideas for BUY/BUY_OTM (Kelly/4) --------
    def generate_actionable_ideas(self, df: pd.DataFrame, account_size: float = ACCOUNT_SIZE) -> List[Dict]:
        ideas = []
        if df is None or df.empty: return ideas
        subset = df[df["signal"].isin(["BUY_OTM","BUY"])].copy()
        if subset.empty: return ideas

        for _, row in subset.iterrows():
            try:
                mid = _safe_float(row.get("mid"))
                if mid <= 0: continue
                p = _safe_float(row.get("mc_prob_itm"), np.nan)
                fair = _safe_float(row.get("mc_fair_value"), np.nan)
                if not (np.isfinite(p) and np.isfinite(fair) and p > 0):
                    ev_long = _safe_float(row.get("mc_ev_long"), 0.0)
                    kelly = max(0.0, min(0.25, ev_long / max(mid, 1e-6)))
                else:
                    b = max(0.0, fair / max(p * mid, 1e-6) - 1.0)
                    kelly_raw = (p * (b + 1.0) - 1.0) / max(b, 1e-6) if b > 0 else 0.0
                    kelly = max(0.0, min(0.25, 0.25 * kelly_raw))  # quarter-Kelly
                risk_cap = float(account_size) * float(RISK_PER_TRADE)
                contract_cost = mid * 100.0
                contracts_by_kelly = int(max(0, (account_size * kelly) // contract_cost))
                contracts_by_risk  = int(max(0, risk_cap // contract_cost))
                contracts = int(max(1, min(contracts_by_kelly, contracts_by_risk)))
                ideas.append({
                    "symbol": str(row.get("symbol")),
                    "action": f"BUY {row.get('right')} {row.get('strike')} exp {row.get('expiry')} @ ${mid:.2f}",
                    "position_size": f"{contracts} contracts",
                    "rationale": str(row.get("reason")),
                    "exit_suggest": str(row.get("exit_suggest")),
                })
            except Exception:
                continue
        return ideas
