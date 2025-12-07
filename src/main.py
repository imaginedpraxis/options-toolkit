# src/main.py
import argparse
import logging
import os
import sys
from datetime import datetime
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import DB_PATH, RISK_FREE_RATE, ACCOUNT_SIZE, RISK_PER_TRADE
from src.persist.dao import Dao
from src.fetch.free_api import FreeApiFetcher
from src.models.gbm import GBMEstimator, DAYS_PER_YEAR
from src.models.black_scholes import BlackScholes
from src.logic.rank import OptionRanker
from src.report.writer import ReportWriter
from src.portfolio.portfolio_tracker import PortfolioTracker

def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name, str(default)).strip().lower()
    return v in ("1", "true", "yes", "y", "on")

def _as_decimal(x: float) -> float:
    try:
        v = float(x)
        return v / 100.0 if v > 1.0 else v
    except Exception:
        return 0.0

MIN_VOLUME_PREFILTER = int(os.getenv("MIN_VOLUME_PREFILTER", "0"))
MIN_OI_PREFILTER     = int(os.getenv("MIN_OI_PREFILTER", "0"))
MAX_MONEYNESS        = float(os.getenv("MAX_MONEYNESS", "0.60"))  # abs(strike/spot - 1) <= MAX_MONEYNESS
SPREAD_PCT_MAX       = float(os.getenv("SPREAD_PCT_MAX", "0.80"))
REQUIRE_BIDASK       = _env_bool("REQUIRE_BIDASK", False)
SKIP_SNAPSHOTS_ENV   = _env_bool("SKIP_SNAPSHOTS", False)
DEFAULT_TOP_N        = int(os.getenv("TOP_N", "10"))
USE_RN_DRIFT         = _env_bool("USE_RN_DRIFT", True)

logger = logging.getLogger(__name__)

def _ensure_dirs():
    os.makedirs("logs", exist_ok=True)
    os.makedirs("db", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("data", exist_ok=True)

def _setup_logging():
    _ensure_dirs()
    log_path = f'logs/run_{datetime.now().strftime("%Y%m%d_%H%M")}.log'
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)

def _safe_float(x, default=0.0) -> float:
    try:
        if x is None:
            return default
        f = float(x)
        if np.isnan(f):
            return default
        return f
    except Exception:
        return default

def _compute_mid(bid: np.ndarray, ask: np.ndarray, last: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    bid = np.vectorize(_safe_float)(bid, 0.0)
    ask = np.vectorize(_safe_float)(ask, 0.0)
    last = np.vectorize(_safe_float)(last, 0.0)
    has_ba = (bid > 0) & (ask > 0) & (ask > bid)
    mid = np.where(has_ba, 0.5 * (bid + ask),
                   np.where(last > 0, last,
                            np.where(bid > 0, bid,
                                     np.where(ask > 0, ask, 0.0))))
    sp = np.where(has_ba, (ask - bid) / np.maximum(mid, 1e-12), np.nan)
    return mid, has_ba, sp

def _classify_vol_regime(sigma_annual: float) -> str:
    if sigma_annual >= 0.40: return "high"
    if sigma_annual <= 0.20: return "low"
    return "medium"

def _enhanced_vol_regime(dao: Dao, symbol: str) -> str | None:
    try:
        from src.models.gbm_enhanced import RegimeAwareGBM
        df = dao.read_historical(symbol, n_days=300)
        if df is None or df.empty or "close" not in df.columns:
            return None
        info = RegimeAwareGBM().forecast_volatility(df["close"], horizon_days=30)
        return str(info.get("volatility_regime", "")).lower()
    except Exception:
        return None

class OptionsPipeline:
    def __init__(self):
        self.dao = Dao(DB_PATH)
        self.fetcher = FreeApiFetcher()
        self.ranker = OptionRanker()
        self.writer = ReportWriter()
        self.tracker = PortfolioTracker(self.dao, ACCOUNT_SIZE, RISK_PER_TRADE)
        self.risk_free_rate = _as_decimal(RISK_FREE_RATE)
        self.dividend_yields = {'SPY': 0.013, 'QQQ': 0.006, 'IWM': 0.014, 'AAPL': 0.005}

    def run(self, symbols: List[str], top_n: int, min_dte: int, max_dte: int,
            add_positions: List[str], skip_snapshots: bool | None = None):
        logger.info("Starting options analysis pipeline")
        logger.info("Time basis: DAYS_PER_YEAR=%s (tau uses calendar days); Display TZ=Europe/Athens", DAYS_PER_YEAR)
        self.dao.init_db()
        run_id = self.dao.start_run()
        try:
            for rec in add_positions or []:
                self._record_position_from_string(rec, run_id)

            spot_prices = self.fetcher.get_spot(symbols)
            for sym, px in spot_prices.items():
                self.dao.upsert_spot(sym, px, run_id)
                logger.info("%s spot: $%.2f", sym, px)

            all_rows = []
            for sym in symbols:
                px = spot_prices.get(sym)
                if px is None or px <= 0:
                    logger.warning("No spot for %s, skipping.", sym)
                    continue
                rows = self._process_symbol(sym, px, run_id, min_dte, max_dte)
                all_rows.extend(rows)

            if not all_rows:
                logger.error("No contracts processed. Exiting.")
                return

            logger.info("Ranking %d contracts", len(all_rows))
            ranked = self.ranker.score_and_signal(all_rows, top_n=top_n)
            if not ranked:
                print("No contracts passed filters.")
                return

            csv_path, console_table = self.writer.write(run_id, ranked)
            print(console_table)
            print(f"\nSaved CSV: {csv_path}")

            bt = self.simple_backtest(ranked)
            print(f"Backtest top SELL: Avg PnL ${bt['avg_pnl']:.2f}, Win% {bt['win_rate']*100:.1f}%")

            # snapshots opt-in: CLI flag overrides env
            do_snapshots = SKIP_SNAPSHOTS_ENV is False if (skip_snapshots is None) else (skip_snapshots is False)
            if do_snapshots:
                self.tracker.update_position_snapshots(run_id)
                self._print_position_review(run_id)

            logger.info("Pipeline completed. Run ID=%s, CSV=%s", run_id, csv_path)
        except Exception as e:
            logger.exception("Pipeline failed: %s", e)
            raise
        finally:
            self.dao.finish_run(run_id)

    def _process_symbol(self, symbol: str, spot_price: float, run_id: int, min_dte: int, max_dte: int) -> List[Dict]:
        logger.info("Processing %s", symbol)
        out: List[Dict] = []
        try:
            # --- 1) chains ---
            chain = self.fetcher.get_option_chain(symbol, min_dte=min_dte, max_dte=max_dte)
            if not chain:
                return out

            chain = self._apply_prefilters(chain, spot_price)
            if not chain:
                return out

            rows_tuples = [(c['expiry'], float(c['strike']), c['right'],
                            _safe_float(c.get('bid')), _safe_float(c.get('ask')), _safe_float(c.get('last')),
                            int(_safe_float(c.get('volume'))), int(_safe_float(c.get('open_interest'))),
                            _safe_float(c.get('implied_vol'))) for c in chain]
            self.dao.insert_chain_bulk(run_id, symbol, rows_tuples)

            # --- 2) historical (ensure GBM has fuel) ---
            need_hist = True
            try:
                df_hist = self.dao.read_historical(symbol, n_days=252)
                need_hist = (df_hist is None) or df_hist.empty or (len(df_hist) < 30)
            except Exception:
                need_hist = True

            if need_hist:
                logger.info("Loading historical OHLC for %s (bootstrap GBM)...", symbol)
                hist_rows = self.fetcher.get_historical(symbol, lookback_days=400)
                if hist_rows:
                    self.dao.insert_historical_spot_bulk(symbol, hist_rows)
                else:
                    logger.warning("No historical available for %s; GBM will use defaults.", symbol)

            # --- 3) GBM params ---
            q = self.dividend_yields.get(symbol, 0.0)
            mu, sigma, regime = GBMEstimator.estimate_from_db(self.dao, symbol, use_rn_drift=USE_RN_DRIFT,
                                                              r=self.risk_free_rate, q=q)
            logger.info("%s GBM: mu=%.4f, sigma=%.4f (%s)", symbol, mu, sigma, regime)

            # Determine a volatility regime for ranker (used by enhanced POP)
            vol_regime = _enhanced_vol_regime(self.dao, symbol) or _classify_vol_regime(float(sigma))

            # --- 4) Greeks & theo ---
            now = datetime.now()
            expiries = np.array([np.datetime64(pd.to_datetime(c['expiry'])) for c in chain])
            tau_years = np.maximum(0.0, (expiries - np.datetime64(now)).astype('timedelta64[s]').astype(float) / (DAYS_PER_YEAR*86400.0))
            mask = tau_years > 0
            if not np.any(mask):
                return out

            strikes = np.array([_safe_float(c.get('strike')) for c in chain])[mask]
            rights  = np.array([str(c.get('right','C')) for c in chain])[mask]
            bids    = np.array([_safe_float(c.get('bid')) for c in chain])[mask]
            asks    = np.array([_safe_float(c.get('ask')) for c in chain])[mask]
            lasts   = np.array([_safe_float(c.get('last')) for c in chain])[mask]
            vols    = np.array([int(_safe_float(c.get('volume'))) for c in chain])[mask]
            ois     = np.array([int(_safe_float(c.get('open_interest'))) for c in chain])[mask]
            expiries = expiries[mask]
            tau_years = tau_years[mask]
            mids, _, _ = _compute_mid(bids, asks, lasts)
            dtes = (tau_years * DAYS_PER_YEAR).astype(int)

            s_arr = np.full_like(strikes, float(spot_price), dtype=float)
            r_arr = np.full_like(strikes, float(self.risk_free_rate), dtype=float)
            q_arr = np.full_like(strikes, float(q), dtype=float)
            sigma_arr = np.full_like(strikes, float(sigma), dtype=float)

            theo = np.empty_like(strikes, dtype=float)
            delta = np.empty_like(strikes, dtype=float)
            gamma = np.empty_like(strikes, dtype=float)
            theta = np.empty_like(strikes, dtype=float)
            vega  = np.empty_like(strikes, dtype=float)
            rho   = np.empty_like(strikes, dtype=float)
            pitm  = np.empty_like(strikes, dtype=float)
            used_iv = np.empty_like(strikes, dtype=float)

            for typ in np.unique(rights):
                idx = rights == typ
                g = BlackScholes.price_and_greeks(
                    s_arr[idx], strikes[idx], r_arr[idx], q_arr[idx], sigma_arr[idx], tau_years[idx],
                    typ, market_price=mids[idx]
                )
                theo[idx]    = g["price"]
                delta[idx]   = g["delta"]
                gamma[idx]   = g["gamma"]
                theta[idx]   = g["theta"]
                vega[idx]    = g["vega"]
                rho[idx]     = g["rho"]
                pitm[idx]    = g["p_itm"]
                used_iv[idx] = g.get("iv", np.full(np.sum(idx), np.nan))

            greeks_tuples = [
                (symbol, pd.Timestamp(expiries[i]).strftime('%Y-%m-%d'), float(strikes[i]), str(rights[i]),
                 float(theo[i]), float(delta[i]), float(gamma[i]), float(theta[i]), float(vega[i]), float(rho[i]), float(used_iv[i]))
                for i in range(len(strikes))
            ]
            self.dao.insert_greeks_bulk(run_id, greeks_tuples)

            assign_flag = np.where((rights == 'C') & (dtes <= 5) & (delta > 0.9), "High assignment risk",
                            np.where((rights == 'P') & (dtes <= 3) & (np.abs(delta) > 0.9), "Exercise risk", ""))

            for i in range(len(strikes)):
                out.append({
                    'symbol': symbol,
                    'expiry': pd.Timestamp(expiries[i]).strftime('%Y-%m-%d'),
                    'strike': float(strikes[i]),
                    'right':  str(rights[i]),
                    'bid':    float(bids[i]),
                    'ask':    float(asks[i]),
                    'last':   float(lasts[i]),
                    'volume': int(vols[i]),
                    'open_interest': int(ois[i]),
                    'implied_vol': float(used_iv[i]),
                    'theo':   float(theo[i]),
                    'delta':  float(delta[i]),
                    'gamma':  float(gamma[i]),
                    'theta':  float(theta[i]),
                    'vega':   float(vega[i]),
                    'rho':    float(rho[i]),
                    'p_itm':  float(pitm[i]),
                    'dte':    int(dtes[i]),
                    'spot':   float(spot_price),
                    'sigma':  float(sigma),
                    'assignment_risk': str(assign_flag[i]),
                    'mid':    float(mids[i]),
                    'volatility_regime': vol_regime,
                })

        except Exception as e:
            logger.exception("Error processing %s: %s", symbol, e)
        return out

    def simple_backtest(self, ranked: List[Dict], hold_days: int = 30) -> Dict:
        sel = next((r for r in ranked if r.get('signal') == 'SELL'), None)
        if not sel:
            return {'avg_pnl': 0.0, 'win_rate': 0.0}
        s0 = float(sel['spot'])
        mu, sigma, *_ = GBMEstimator.estimate_from_db(self.dao, sel['symbol'])
        paths = GBMEstimator.simulate_path(s0, mu, sigma, hold_days, n_paths=1000)
        end_prices = paths[:, -1]
        is_call = str(sel['right']).upper() == 'C'
        payoff = np.where(is_call, np.maximum(end_prices - float(sel['strike']), 0.0),
                                   np.maximum(float(sel['strike']) - end_prices, 0.0))
        entry_cr = float(sel.get('mid', 0.0))
        pnl = (entry_cr - payoff) * 100.0
        return {'avg_pnl': float(np.nanmean(pnl)), 'win_rate': float(np.mean(pnl > 0.0))}

    def _apply_prefilters(self, chain: List[Dict], spot_price: float) -> List[Dict]:
        """
        Minimal, fast prefilters to reduce junk before Greeks/DB:
          - moneyness: abs(strike/spot - 1) <= MAX_MONEYNESS
          - liquidity: volume >= MIN_VOLUME_PREFILTER, oi >= MIN_OI_PREFILTER
          - require bid/ask if REQUIRE_BIDASK, else allow last
          - max spread% (when bid/ask present): (ask-bid)/mid <= SPREAD_PCT_MAX
        """
        if not chain:
            return chain

        out: List[Dict] = []
        for c in chain:
            try:
                k = _safe_float(c.get('strike'))
                if not (k and k > 0):
                    continue
                mny = abs(k / float(spot_price) - 1.0)
                if mny > MAX_MONEYNESS:
                    continue

                vol = int(_safe_float(c.get('volume')))
                oi  = int(_safe_float(c.get('open_interest')))
                if vol < MIN_VOLUME_PREFILTER or oi < MIN_OI_PREFILTER:
                    continue

                bid = _safe_float(c.get('bid'))
                ask = _safe_float(c.get('ask'))
                last = _safe_float(c.get('last'))

                if REQUIRE_BIDASK:
                    if not (bid > 0 and ask > 0 and ask > bid):
                        continue
                    mid = 0.5 * (bid + ask)
                    spread_pct = (ask - bid) / max(mid, 1e-12)
                    if spread_pct > SPREAD_PCT_MAX:
                        continue
                else:
                    # if no bid/ask, at least require a positive last
                    if not ((bid and ask and ask > bid) or (last and last > 0)):
                        continue
                    if (bid and ask and ask > bid):
                        mid = 0.5 * (bid + ask)
                        spread_pct = (ask - bid) / max(mid, 1e-12)
                        if spread_pct > SPREAD_PCT_MAX:
                            continue

                out.append(c)
            except Exception:
                continue
        return out

    def _record_position_from_string(self, rec: str, run_id: int):
        pass

    def _print_position_review(self, run_id: int):
        pass

def main():
    _setup_logging()
    parser = argparse.ArgumentParser(description="Options Scanner")
    parser.add_argument('--symbols', type=str, default='SPY,QQQ,IWM')
    parser.add_argument('--top-n', type=int, default=DEFAULT_TOP_N)
    parser.add_argument('--min-dte', type=int, default=30)
    parser.add_argument('--max-dte', type=int, default=60)
    parser.add_argument('--add-position', action='append', default=[])
    parser.add_argument('--skip-snapshots', action='store_true', help='Skip portfolio snapshots for this run')
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(',') if s.strip()]
    pipe = OptionsPipeline()
    pipe.run(symbols, args.top_n, args.min_dte, args.max_dte, args.add_position, skip_snapshots=args.skip_snapshots)

if __name__ == '__main__':
    main()
