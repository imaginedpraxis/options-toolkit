# src/report/writer.py
import os
import logging
from datetime import datetime
from typing import Dict, List, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

class ReportWriter:
    def __init__(self, reports_dir: str = "reports"):
        self.reports_dir = reports_dir
        os.makedirs(reports_dir, exist_ok=True)

    def write(self, run_id: int, rows: List[Dict]) -> Tuple[str, str]:
        if not rows:
            return "", "No contracts to report."
        df = pd.DataFrame(rows)
        csv_path = self._write_csv(run_id, df)
        console = self._console(df)
        return csv_path, console

    def _write_csv(self, run_id: int, df: pd.DataFrame) -> str:
        # DoD: exact name 'reports/run_<id>.csv'
        fn = os.path.join(self.reports_dir, f"run_{run_id}.csv")
        cols = [
            "symbol","expiry","right","strike","dte","spot",
            "bid","ask","last","mid",
            "theo","edge","edge_pct","edge_after_costs",
            "delta","gamma","theta","vega","rho","p_itm",
            "volume","open_interest","spread_pct",
            "moneyness","vol_oi_ratio","normalized_theta",
            "implied_vol","iv_hv","iv_hv_ratio","sigma",
            "pop","pop_method","ev",
            "score","signal","signal_reason",
            "theta_score","p_itm_score","liquidity_score","edge_score"
        ]
        use = [c for c in cols if c in df.columns]
        extra = [c for c in df.columns if c not in use]
        out = df[use + extra].copy()
        out.to_csv(fn, index=False, float_format="%.6f")
        logger.info("CSV written: %s", fn)
        return fn

    def _console(self, df: pd.DataFrame) -> str:
        order_cols = [
            "symbol","expiry","right","strike","dte","spot",
            "mid","theo","edge","edge_pct","edge_after_costs",
            "theta","delta","p_itm","pop","ev",
            "volume","open_interest","spread_pct",
            "moneyness","vol_oi_ratio",
            "score","signal"
        ]
        cols = [c for c in order_cols if c in df.columns]
        show = df[cols].copy()

        def _fmt(col, fmt):
            if col in show.columns:
                show[col] = show[col].map(lambda x: (fmt % x) if pd.notna(x) else "")

        _fmt("strike", "%.2f"); _fmt("spot", "%.2f"); _fmt("mid", "%.2f"); _fmt("theo", "%.2f")
        _fmt("edge", "%.4f");   _fmt("edge_after_costs", "%.4f")
        if "edge_pct" in show.columns:
            show["edge_pct"] = show["edge_pct"].map(lambda x: f"{x*100:.2f}%" if pd.notna(x) else "")
        _fmt("theta", "%.3f");  _fmt("delta", "%.3f")
        if "p_itm" in show.columns:
            show["p_itm"] = show["p_itm"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "")
        if "pop" in show.columns:
            show["pop"] = show["pop"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "")
        if "ev" in show.columns:
            show["ev"] = show["ev"].map(lambda x: f"${x:.3f}" if pd.notna(x) else "")
        if "spread_pct" in show.columns:
            show["spread_pct"] = show["spread_pct"].map(lambda x: f"{x*100:.1f}%" if pd.notna(x) else "")

        header = (
            "\n" + "="*80 +
            f"\nOPTIONS REPORT — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (display tz: Europe/Athens)" +
            "\n" + "="*80 +
            f"\nTop {len(show)} contracts (ranked)"
        )

        try:
            from tabulate import tabulate
            table = tabulate(show, headers="keys", tablefmt="grid", showindex=False)
        except Exception:
            table = show.to_string(index=False)

        summary = self._summary(df)
        return header + "\n" + table + "\n" + summary

    def _summary(self, df: pd.DataFrame) -> str:
        out = "\n" + "-"*80 + "\nSUMMARY\n" + "-"*80
        sig_series = df["signal"] if "signal" in df.columns else pd.Series([], dtype=object)
        if not sig_series.empty:
            for sig, n in sig_series.value_counts().items():
                out += f"\n{sig}: {n}"

        if "score" in df.columns and not df["score"].empty:
            out += f"\nScore Range: {df['score'].min():.3f} – {df['score'].max():.3f}"
            out += f"\nScore Mean: {df['score'].mean():.3f}"

        if "theta" in df.columns:
            if "signal" in df.columns:
                sell_mask = df["signal"] == "SELL"
                sell_theta = df.loc[sell_mask, "theta"]
                if not sell_theta.empty:
                    out += f"\nAvg θ/day (SELL): {sell_theta.mean():.3f}"
            out += f"\nNet θ/day: {df['theta'].sum():.3f}"

        if "edge_pct" in df.columns:
            try:
                m = df.groupby("signal")["edge_pct"].mean()
                for sig, val in m.items():
                    out += f"\nAvg Edge% ({sig}): {val*100:.2f}%"
            except Exception:
                pass
        if "pop" in df.columns and not df["pop"].empty:
            out += f"\nAvg POP: {df['pop'].mean():.3f}"
        if "ev" in df.columns and not df["ev"].empty:
            out += f"\nAvg EV ($/sh): {df['ev'].mean():.4f}"
        out += "\n" + "-"*80
        return out
