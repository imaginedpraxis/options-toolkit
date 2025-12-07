# src/portfolio/portfolio_tracker.py
from __future__ import annotations
from typing import Optional, List, Dict, Tuple
from datetime import datetime

from src.persist.dao import Dao
from src.portfolio.position_sizer import PositionSizer, MULT

class PortfolioTracker:
    def __init__(self, dao: Dao, account_size: float, risk_per_trade: float):
        self.dao = dao
        self.sizer = PositionSizer(account_size=account_size, risk_per_trade=risk_per_trade)

    # ---------- create / close ----------
    def add_position_with_sizing(
        self,
        symbol: str,
        expiry: str,
        strike: float,
        option_type: str,         # 'C' or 'P'
        entry_price: float,       # per-share premium
        run_id: Optional[int] = None,
        sizing_method: str = "fixed",  # "fixed" | "risk" | "delta"
        fixed_quantity: Optional[int] = None,
        stop_loss: Optional[float] = None,
        target_dollar_delta: Optional[float] = None,
    ) -> int:
        """
        NOTE: Use a NEGATIVE quantity to record a SHORT position (side-aware PnL).
        """
        option_type = option_type.upper()
        if sizing_method == "fixed":
            qty = int(fixed_quantity or 1)
        elif sizing_method == "risk":
            # accepts 'stop_loss' alias transparently
            qty = self.sizer.calc_contracts_by_risk(entry_price=float(entry_price), stop_loss=stop_loss)
        elif sizing_method == "delta":
            # crude delta guess; callers can refine later
            spot = float(self.dao.latest_spot(symbol) or 0.0)
            if spot <= 0:
                raise ValueError("No spot available for delta sizing.")
            opt_delta = 0.5
            qty = self.sizer.calc_contracts_by_delta(
                target_dollar_delta=float(target_dollar_delta or (0.1 * spot * MULT)),
                spot=spot,
                option_delta=opt_delta,
            )
        else:
            raise ValueError("Unknown sizing_method")

        qty = int(qty) if qty is not None else 1
        if qty == 0:
            qty = 1

        sql = """
        INSERT INTO portfolio_positions
          (symbol, expiry, strike, option_type, quantity, entry_price, opened_at, run_id, closed)
        VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, ?, 0)
        """
        params = (symbol, expiry, float(strike), option_type, qty, float(entry_price), run_id)
        pos_id = self.dao.execute_insert(sql, params)
        return int(pos_id)

    def close_position(self, position_id: int, exit_price: float) -> None:
        sql = """
        UPDATE portfolio_positions
        SET exit_price = ?, closed = 1, closed_at = CURRENT_TIMESTAMP
        WHERE position_id = ?
        """
        self.dao.execute_update(sql, (float(exit_price), int(position_id)))

    # ---------- snapshots ----------
    def update_position_snapshots(self, run_id: int) -> None:
        """
        For all OPEN positions, compute:
        - mid from current run's chain (fallback last/bid/ask)
        - greeks from current run
        - DTE
        - unrealized PnL = (mid - entry) * qty * MULT
          → side-aware via qty sign (use negative qty for shorts)
        """
        open_rows = self.dao.execute_query("SELECT * FROM portfolio_positions WHERE closed = 0", ())
        if not open_rows:
            return

        for r in open_rows:
            sym = r["symbol"]
            expiry = str(r["expiry"])
            strike = float(r["strike"])
            right = str(r["option_type"]).upper()
            qty = int(r["quantity"])
            entry = float(r["entry_price"])

            # fetch bid/ask/last for this run_id
            ba = self.dao.get_chain_bid_ask(run_id, sym, expiry, strike, right) or {}
            bid = float(ba.get("bid") or 0.0)
            ask = float(ba.get("ask") or 0.0)
            mid = (bid + ask) / 2.0 if (bid > 0 and ask > bid) else max(bid, ask)
            if mid <= 0:
                row = self.dao.execute_query(
                    """SELECT last_price FROM option_chains
                       WHERE run_id=? AND underlying=? AND expiry=? AND strike=? AND option_type=?
                       LIMIT 1""",
                    (run_id, sym, expiry, strike, right),
                    one=True,
                )
                mid = float((row or {}).get("last_price") or 0.0)

            g = self.dao.get_greeks(run_id, sym, expiry, strike, right) or {}
            delta = float(g.get("delta") or 0.0)
            gamma = float(g.get("gamma") or 0.0)
            theta = float(g.get("theta") or 0.0)
            vega  = float(g.get("vega") or 0.0)
            rho   = float(g.get("rho") or 0.0)

            # DTE (UTC basis; display-localize elsewhere)
            try:
                dte = (datetime.strptime(expiry, "%Y-%m-%d") - datetime.utcnow()).days
            except Exception:
                dte = None

            # Side-aware PnL via qty sign
            pnl = (mid - entry) * qty * MULT

            ins_sql = """
            INSERT INTO position_snapshots
              (position_id, run_id, snapshot_at, last_price, delta, gamma, theta, vega, rho, unrealized_pnl, days_to_expiry)
            VALUES (?, ?, CURRENT_TIMESTAMP, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            self.dao.execute_insert(
                ins_sql,
                (int(r["position_id"]), int(run_id), float(mid), delta, gamma, theta, vega, rho, float(pnl), dte),
            )

    # alias per spec
    def create_snapshot(self, run_id: int) -> None:
        self.update_position_snapshots(run_id)
