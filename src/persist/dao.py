# src/persist/dao.py
import sqlite3
import pandas as pd
from datetime import date
from typing import List, Optional, Tuple, Dict, Any
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def _find_schema_file() -> Path:
    # Try several likely locations to avoid brittle parent-indexing
    here = Path(__file__).resolve()
    candidates = [
        here.parents[i] / "db" / "schema.sql" for i in range(0, min(5, len(here.parents)))
    ] + [Path.cwd() / "db" / "schema.sql"]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("db/schema.sql not found in expected locations")

def _norm_right(x: str) -> str:
    """
    Normalize option right to 'C'/'P' and hard-fail on anything else.
    This protects against NULLs sneaking past the CHECK constraint.
    """
    v = (x or "").strip().upper()
    if v not in ("C", "P"):
        raise ValueError(f"Invalid option_type: {x!r}")
    return v

def _iso_date(x) -> str:
    # Keep expiries as ISO strings consistently in code
    return str(x)

class Dao:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.init_db()

    # --- connection helper: ensure FKs + sane PRAGMAs every time ---
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _executescript(self, sql: str) -> None:
        with self._connect() as conn:
            conn.executescript(sql)

    def _table_has_column(self, table: str, column: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(f"PRAGMA table_info({table})")
            cols = [r[1] for r in cur.fetchall()]
        return column in cols

    def _ensure_column(self, table: str, column: str, decl: str) -> None:
        """Add a column if missing. decl is SQL snippet e.g. 'DATETIME DEFAULT CURRENT_TIMESTAMP'."""
        if not self._table_has_column(table, column):
            with self._connect() as conn:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl};")
            logger.info("Added missing column %s.%s", table, column)

    def init_db(self):
        """Create schema if needed and set robust journal mode, then run light migrations."""
        schema_path = _find_schema_file()
        with self._connect() as conn:
            # WAL & sync NORMAL: safe + fast
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.executescript(schema_path.read_text(encoding="utf-8"))
        # indexes that aren't in schema.sql
        self._ensure_indexes()
        # --- light migrations / compatibility guards ---
        try:
            self._ensure_column("spot_prices",     "timestamp",     "DATETIME DEFAULT CURRENT_TIMESTAMP")
            self._ensure_column("option_chains",   "timestamp",     "DATETIME DEFAULT CURRENT_TIMESTAMP")
            # schema may have calculated_at or timestamp; ensure at least one exists
            self._ensure_column("option_greeks",   "calculated_at", "DATETIME DEFAULT CURRENT_TIMESTAMP")
        except Exception as e:
            logger.warning("Light migration failed or not needed: %s", e)

    def _ensure_indexes(self) -> None:
        ix = """
        CREATE INDEX IF NOT EXISTS idx_chains_lookup
          ON option_chains (run_id, underlying, expiry, option_type, strike);
        CREATE INDEX IF NOT EXISTS idx_greeks_lookup
          ON option_greeks (run_id, underlying, expiry, option_type, strike);
        """
        self._executescript(ix)

    # --- Run lifecycle ---
    def start_run(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO analysis_runs (started_at) VALUES (CURRENT_TIMESTAMP)")
            run_id = cur.lastrowid
        logger.info("Started analysis run %s", run_id)
        return int(run_id)

    def finish_run(self, run_id: int):
        with self._connect() as conn:
            conn.execute("UPDATE analysis_runs SET completed_at = CURRENT_TIMESTAMP WHERE id = ?", (run_id,))

    # --- Spot ---
    def upsert_spot(self, symbol: str, price: float, run_id: Optional[int] = None):
        """
        Note: UNIQUE(symbol, timestamp) means you'll almost always insert a new row
        (SQLite CURRENT_TIMESTAMP second granularity). That's acceptable for a time series.
        """
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO spot_prices (symbol, price, run_id, timestamp)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(symbol, timestamp) DO UPDATE SET
                  price=excluded.price
                """,
                (symbol, price, run_id),
            )

    # --- Historical (for GBM) ---
    def insert_historical_spot_bulk(
        self,
        symbol: str,
        historical_data: List[Tuple[date, float, float, float, float, int]]
    ):
        if not historical_data:
            return
        records = [(symbol, d, o, h, l, c, v) for d, o, h, l, c, v in historical_data]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO historical_prices
                (symbol, date, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, date) DO UPDATE SET
                  open=excluded.open,
                  high=excluded.high,
                  low=excluded.low,
                  close=excluded.close,
                  volume=excluded.volume
                """,
                records,
            )
        logger.info("Inserted %d historical records for %s", len(records), symbol)

    # --- Chains (idempotent UPSERT) ---
    def insert_chain_bulk(self, run_id: int, underlying: str, chain_data: List[Tuple]):
        """
        NULL-safe bulk upsert for option chains. Yahoo may return None for bid/ask/last/iv.
        We pass those through as SQL NULLs instead of force-casting to float().
        """
        if not chain_data:
            return

        def f(v):
            # float-or-None
            try:
                return float(v) if v is not None and v != "" else None
            except Exception:
                return None

        def i(v):
            # int-or-None
            try:
                return int(v) if v is not None and v != "" else None
            except Exception:
                return None

        records = []
        for (expiry, strike, option_type, bid, ask, last_price, volume, open_interest, implied_vol) in chain_data:
            records.append((
                run_id,
                underlying,
                _iso_date(expiry),
                float(strike),                      # strike should be present
                _norm_right(option_type),           # validate 'C'/'P'
                f(bid), f(ask), f(last_price),     # allow NULL quotes
                i(volume), i(open_interest), f(implied_vol)  # allow NULL IV
            ))

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO option_chains
                (run_id, underlying, expiry, strike, option_type, bid, ask, last_price, volume, open_interest, implied_vol)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, underlying, expiry, strike, option_type) DO UPDATE SET
                  bid=excluded.bid,
                  ask=excluded.ask,
                  last_price=excluded.last_price,
                  volume=excluded.volume,
                  open_interest=excluded.open_interest,
                  implied_vol=excluded.implied_vol,
                  timestamp=CURRENT_TIMESTAMP
                """,
                records,
            )
        logger.info("Upserted %d option contracts for %s (run %s)", len(records), underlying, run_id)

    # --- Greeks (idempotent UPSERT) ---
    def insert_greeks_bulk(self, run_id: int, greeks_data: List[Tuple]):
        """
        greeks_data rows must be:
          (underlying, expiry, strike, option_type, theoretical_price, delta, gamma, theta, vega, rho, implied_vol)
        """
        if not greeks_data:
            return

        # Build the correct timestamp column reference dynamically
        ts_col = "calculated_at" if self._table_has_column("option_greeks", "calculated_at") \
                 else ("timestamp" if self._table_has_column("option_greeks", "timestamp") else None)

        records = [
            (run_id, underlying, _iso_date(expiry), float(strike), _norm_right(option_type),
             float(theoretical_price), float(delta), float(gamma), float(theta), float(vega), float(rho), float(implied_vol))
            for (underlying, expiry, strike, option_type, theoretical_price, delta, gamma, theta, vega, rho, implied_vol) in greeks_data
        ]

        set_ts = f", {ts_col}=CURRENT_TIMESTAMP" if ts_col else ""
        sql = f"""
            INSERT INTO option_greeks
            (run_id, underlying, expiry, strike, option_type,
             theoretical_price, delta, gamma, theta, vega, rho, implied_vol)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, underlying, expiry, strike, option_type) DO UPDATE SET
              theoretical_price=excluded.theoretical_price,
              delta=excluded.delta,
              gamma=excluded.gamma,
              theta=excluded.theta,
              vega=excluded.vega,
              rho=excluded.rho,
              implied_vol=excluded.implied_vol
              {set_ts}
        """
        with self._connect() as conn:
            conn.executemany(sql, records)
        logger.info("Upserted %d greeks rows (run %s)", len(records), run_id)

    # --- Readers ---
    def read_historical(self, symbol: str, n_days: int = 252) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql(
                """
                SELECT date, open, high, low, close, volume
                FROM historical_prices
                WHERE symbol = ?
                ORDER BY date DESC
                LIMIT ?
                """,
                conn,
                params=(symbol, n_days),
            )
        if df.empty:
            logger.warning("No historical for %s", symbol)
            return df
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").reset_index(drop=True)

    def latest_spot(self, symbol: str) -> Optional[float]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT price FROM spot_prices
                WHERE symbol = ?
                ORDER BY timestamp DESC
                LIMIT 1
                """,
                (symbol,),
            ).fetchone()
        return float(row[0]) if row else None

    def read_chain(self, run_id: int, symbol: str) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql(
                """
                SELECT expiry, strike, option_type, bid, ask, last_price, volume, open_interest, implied_vol
                FROM option_chains
                WHERE run_id = ? AND underlying = ?
                ORDER BY expiry, strike, option_type
                """,
                conn,
                params=(run_id, symbol),
            )
        return df

    def read_chain_with_greeks(self, run_id: int, symbol: str) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql(
                """
                SELECT
                    c.expiry, c.strike, c.option_type,
                    c.bid, c.ask, c.last_price, c.volume, c.open_interest,
                    c.implied_vol as market_iv,
                    g.theoretical_price, g.delta, g.gamma, g.theta, g.vega, g.rho,
                    g.implied_vol as calculated_iv
                FROM option_chains c
                LEFT JOIN option_greeks g ON
                    c.run_id = g.run_id AND
                    c.underlying = g.underlying AND
                    c.expiry = g.expiry AND
                    c.strike = g.strike AND
                    c.option_type = g.option_type
                WHERE c.run_id = ? AND c.underlying = ?
                ORDER BY c.expiry, c.strike, c.option_type
                """,
                conn,
                params=(run_id, symbol),
            )
        return df

    # --- generic helpers ---
    def execute_insert(self, sql: str, params: Tuple) -> int:
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            last = cur.lastrowid
        return int(last)

    def execute_update(self, sql: str, params: Tuple = ()):
        with self._connect() as conn:
            conn.execute(sql, params)

    def execute_query(self, sql: str, params: Tuple = (), one: bool = False) -> Any:
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            cols = [c[0] for c in cur.description] if cur.description else []
            rows = cur.fetchall()
        if one:
            if not rows:
                return None
            return dict(zip(cols, rows[0]))
        return [dict(zip(cols, r)) for r in rows]

    def executemany(self, sql: str, params: List[Tuple]):
        if not params:
            return
        with self._connect() as conn:
            conn.executemany(sql, params)

    def get_greeks(self, run_id: int, symbol: str, expiry: str, strike: float, option_type: str) -> Optional[Dict]:
        return self.execute_query(
            """
            SELECT theoretical_price, delta, gamma, theta, vega, rho, implied_vol
            FROM option_greeks
            WHERE run_id = ? AND underlying = ? AND expiry = ? AND strike = ? AND option_type = ?
            """,
            (run_id, symbol, expiry, strike, option_type),
            one=True,
        )

    def get_chain_bid_ask(self, run_id: int, symbol: str, expiry: str, strike: float, option_type: str) -> Optional[Dict]:
        return self.execute_query(
            """
            SELECT bid, ask
            FROM option_chains
            WHERE run_id = ? AND underlying = ? AND expiry = ? AND strike = ? AND option_type = ?
            """,
            (run_id, symbol, expiry, strike, option_type),
            one=True,
        )
