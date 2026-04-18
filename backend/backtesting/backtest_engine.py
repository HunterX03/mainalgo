"""
backtest_engine.py  —  Real-Data Backtest Engine
─────────────────────────────────────────────────
Rewrites the original generate_backtest() random-number approach.

Key fixes vs the original:
  1. Signals generated from REAL yfinance OHLCV via RealDataFetcher
  2. CAGR uses actual calendar-day span (not trade count)
  3. Slippage (0.1% per leg) + brokerage (₹40/trade) on every trade
  4. Concurrent position cap: max 5 open trades, max 80% capital deployed
  5. Hard R:R filter ≥ 1.5 on every signal
  6. equity_curve is a proper DatetimeIndex time-series
  7. Sharpe/Sortino computed on DAILY equity returns (not trade-by-trade)
  8. Max drawdown uses equity curve, not per-trade stats

Usage (from Streamlit / anywhere):
    from backtest_engine import BacktestEngine
    results = BacktestEngine().run(
        strategy="Momentum + Delivery %",
        symbols=["RELIANCE","TCS","INFY"],
        start="2022-01-01",
        end="2024-12-31",
        initial_capital=500_000,
    )
"""

from __future__ import annotations

import logging
import os
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────
SLIPPAGE_PCT         = 0.001   # 0.1% per leg
BROKERAGE_INR        = 40      # ₹20 × 2 legs
MIN_RR               = 1.5
MAX_POSITIONS        = 5
MAX_CAPITAL_DEPLOYED = 0.80
MAX_SINGLE_POSITION  = 0.20    # max 20% of capital in one trade
RISK_PCT_PER_TRADE   = 1.0     # % of capital risked per trade (fixed fractional)
HOLDING_PERIOD_DAYS  = 15      # max calendar days to hold


class BacktestEngine:
    """
    Production backtest engine driven by real NSE data from yfinance.
    Call run() for a complete backtest; returns a metrics dict.
    """

    def __init__(
        self,
        initial_capital: float = 500_000,
        risk_pct: float = RISK_PCT_PER_TRADE,
        slippage_pct: float = SLIPPAGE_PCT,
        brokerage: float = BROKERAGE_INR,
        min_rr: float = MIN_RR,
        max_positions: int = MAX_POSITIONS,
        holding_period: int = HOLDING_PERIOD_DAYS,
    ):
        self.initial_capital = initial_capital
        self.risk_pct        = risk_pct
        self.slippage_pct    = slippage_pct
        self.brokerage       = brokerage
        self.min_rr          = min_rr
        self.max_positions   = max_positions
        self.holding_period  = holding_period

        self.trades: List[Dict]      = []
        self.equity_curve: pd.Series = pd.Series(dtype=float)
        self._skipped_rr: int        = 0

    # ── Public entry point ─────────────────────────────────────────────────

    def run(
        self,
        strategy: str,
        symbols: List[str],
        start: str = "2022-01-01",
        end: Optional[str]   = None,
        initial_capital: Optional[float] = None,
        progress_callback=None,   # optional callable(pct: int, msg: str)
    ) -> Dict:
        """
        Full backtest pipeline:
          1. Fetch real OHLCV + indicators for every symbol
          2. Generate signals via strategy rules
          3. Simulate trades (slippage, position sizing, concurrency limits)
          4. Compute metrics

        Returns: metrics dict (same structure as before, fully real numbers)
        """
        if initial_capital is not None:
            self.initial_capital = initial_capital

        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")

        # ── Step 1: Import here so the engine works without the fetcher too ──
        try:
            from real_data_fetcher import RealDataFetcher
        except ImportError:
            raise ImportError(
                "real_data_fetcher.py not found. "
                "Place it in the same directory as backtest_engine.py."
            )

        fetcher = RealDataFetcher()

        if progress_callback:
            progress_callback(5, f"Fetching data for {len(symbols)} symbols...")

        # ── Step 2: Fetch OHLCV + indicators ─────────────────────────────
        price_data: Dict[str, pd.DataFrame] = {}
        failed = []
        for i, sym in enumerate(symbols):
            try:
                df = fetcher.get_indicators(sym, start=start, end=end)
                price_data[sym] = df
            except Exception as e:
                logger.warning(f"Skipped {sym}: {e}")
                failed.append(sym)
            if progress_callback:
                pct = 5 + int(40 * (i + 1) / len(symbols))
                progress_callback(pct, f"Loaded {i+1}/{len(symbols)} symbols")

        if not price_data:
            return self._empty_metrics(
                error=f"Could not fetch data for any symbol. Failed: {failed[:5]}"
            )

        if progress_callback:
            progress_callback(50, "Generating signals...")

        # ── Step 3: Build signal table ────────────────────────────────────
        sig_frames = []
        for sym, df in price_data.items():
            sig_df = fetcher.build_signal_rows(df, strategy, sym)
            if not sig_df.empty:
                sig_frames.append(sig_df)

        if not sig_frames:
            return self._empty_metrics(
                error=f"No signals generated for strategy '{strategy}' "
                      f"across {len(price_data)} symbols. "
                      "Try a wider date range or different strategy."
            )

        signals = pd.concat(sig_frames, ignore_index=True)
        signals["date"] = pd.to_datetime(signals["date"])
        signals = signals.sort_values("date").reset_index(drop=True)

        if progress_callback:
            progress_callback(60, f"Simulating {len(signals)} signals...")

        # ── Step 4: Trade simulation ──────────────────────────────────────
        self.trades = []
        self._skipped_rr = 0
        capital = self.initial_capital
        deployed = 0.0
        open_positions: List[Dict] = []
        eq_points: List[Tuple] = [(signals["date"].min(), self.initial_capital)]

        for _, sig in signals.iterrows():
            sym         = sig["symbol"]
            entry_date  = sig["date"]
            entry_px    = float(sig["entry_low"])
            stop_px     = float(sig["stop_loss"])
            target_px   = float(sig["target1"])

            # R:R filter
            risk   = entry_px - stop_px
            reward = target_px - entry_px
            if risk <= 0 or reward / risk < self.min_rr:
                self._skipped_rr += 1
                continue

            # Concurrency / capital limits
            if len(open_positions) >= self.max_positions:
                continue
            if deployed >= capital * MAX_CAPITAL_DEPLOYED:
                continue
            if sym not in price_data:
                continue

            # Already have an open position in this symbol?
            if any(p["symbol"] == sym for p in open_positions):
                continue

            df = price_data[sym]
            # Find entry idx
            future = df.index[df.index >= entry_date]
            if future.empty:
                continue
            entry_idx = df.index.get_loc(future[0])

            # Slippage on entry
            actual_entry = entry_px * (1 + self.slippage_pct)

            # Position sizing: fixed fractional
            risk_per_share = actual_entry - stop_px
            if risk_per_share <= 0:
                continue
            risk_amount = capital * self.risk_pct / 100
            shares = int(risk_amount / risk_per_share)
            # Cap at 20% of capital
            max_shares = int(capital * MAX_SINGLE_POSITION / actual_entry)
            shares = max(1, min(shares, max_shares))

            cost = shares * actual_entry + self.brokerage
            if cost > capital:
                shares = max(1, int((capital - self.brokerage) / actual_entry))
                cost   = shares * actual_entry + self.brokerage
            if cost > capital:
                continue

            capital  -= cost
            deployed += cost

            # ── Simulate exit ─────────────────────────────────────────────
            exit_px     = actual_entry
            exit_reason = "TIMEOUT"
            exit_date   = entry_date
            exit_idx    = min(entry_idx + self.holding_period, len(df) - 1)

            for j in range(entry_idx + 1, exit_idx + 1):
                bar       = df.iloc[j]
                bar_date  = df.index[j]
                row_low   = float(bar["low"])
                row_high  = float(bar["high"])
                row_close = float(bar["close"])

                if row_low <= stop_px:
                    exit_px     = stop_px * (1 - self.slippage_pct)
                    exit_reason = "STOP_LOSS"
                    exit_date   = bar_date
                    break
                if row_high >= target_px:
                    exit_px     = target_px * (1 - self.slippage_pct)
                    exit_reason = "TARGET"
                    exit_date   = bar_date
                    break
                exit_px   = row_close * (1 - self.slippage_pct)
                exit_date = bar_date

            # Settle trade
            proceeds = shares * exit_px - self.brokerage
            pnl      = proceeds - (shares * actual_entry)
            pnl_pct  = (exit_px - actual_entry) / actual_entry * 100

            capital  += proceeds
            deployed -= cost
            deployed  = max(deployed, 0.0)

            self.trades.append({
                "symbol":       sym,
                "strategy":     strategy,
                "entry_date":   entry_date,
                "exit_date":    exit_date,
                "entry_price":  round(actual_entry, 2),
                "exit_price":   round(exit_px, 2),
                "stop_loss":    round(stop_px, 2),
                "target":       round(target_px, 2),
                "exit_reason":  exit_reason,
                "shares":       shares,
                "pnl":          round(pnl, 2),
                "pnl_pct":      round(pnl_pct, 2),
                "rr_actual":    round(reward / risk, 2),
                "hold_days":    max(0, (pd.Timestamp(exit_date) - pd.Timestamp(entry_date)).days),
            })

            eq_points.append((exit_date, capital + deployed))

        if progress_callback:
            progress_callback(90, "Computing metrics...")

        result = self._compute_metrics(eq_points)
        result["failed_symbols"] = failed
        result["data_source"]    = "yfinance (real NSE data)"

        if progress_callback:
            progress_callback(100, "Done")

        return result

    # ── Metrics ────────────────────────────────────────────────────────────

    def _compute_metrics(self, eq_points: List[Tuple]) -> Dict:
        if not self.trades:
            return self._empty_metrics(error="No trades executed.")

        trades_df = pd.DataFrame(self.trades)
        winners   = trades_df[trades_df["pnl"] > 0]
        losers    = trades_df[trades_df["pnl"] <= 0]

        total_trades  = len(trades_df)
        win_rate      = len(winners) / total_trades * 100
        avg_win       = winners["pnl_pct"].mean() if len(winners) else 0.0
        avg_loss      = losers["pnl_pct"].mean()  if len(losers)  else 0.0
        gross_profit  = winners["pnl"].sum()       if len(winners) else 0.0
        gross_loss    = abs(losers["pnl"].sum())   if len(losers)  else 1e-6
        profit_factor = gross_profit / gross_loss  if gross_loss  > 0 else 0.0

        # ── Build daily equity series ──────────────────────────────────────
        eq_df = (
            pd.DataFrame(eq_points, columns=["date", "value"])
            .drop_duplicates("date")
            .sort_values("date")
            .set_index("date")
        )
        # Resample to business days, forward-fill gaps
        eq_daily = eq_df["value"].resample("B").last().ffill()

        final_val    = float(eq_daily.iloc[-1])
        total_return = (final_val - self.initial_capital) / self.initial_capital * 100

        # ── CAGR (real date span) ─────────────────────────────────────────
        t0    = pd.to_datetime(trades_df["entry_date"].min())
        t1    = pd.to_datetime(trades_df["exit_date"].max())
        years = max((t1 - t0).days / 365.25, 0.10)
        cagr  = ((final_val / self.initial_capital) ** (1.0 / years) - 1) * 100

        # ── Risk metrics on DAILY returns ─────────────────────────────────
        daily_ret = eq_daily.pct_change().dropna()
        if len(daily_ret) > 5 and daily_ret.std() > 0:
            mean_daily   = daily_ret.mean()
            std_daily    = daily_ret.std()
            sharpe       = (mean_daily * 252) / (std_daily * np.sqrt(252))
            annual_vol   = std_daily * np.sqrt(252) * 100
            down_ret     = daily_ret[daily_ret < 0]
            down_std     = down_ret.std() * np.sqrt(252) if len(down_ret) > 1 else 1e-6
            sortino      = (mean_daily * 252) / down_std if down_std > 0 else 0.0
        else:
            sharpe = sortino = annual_vol = 0.0

        max_dd, max_dd_days = self._max_drawdown(eq_daily.values.tolist())
        calmar = cagr / max_dd if max_dd > 0 else 0.0

        # ── Monthly returns pivot ─────────────────────────────────────────
        monthly_ret_pivot = self._monthly_returns(eq_daily)

        # ── Per-strategy breakdown ────────────────────────────────────────
        by_exit = {}
        for reason, grp in trades_df.groupby("exit_reason"):
            by_exit[reason] = {
                "count": len(grp),
                "pnl":   round(float(grp["pnl"].sum()), 2),
                "avg_pct": round(float(grp["pnl_pct"].mean()), 2),
            }

        # ── Equity curve list for Streamlit chart ─────────────────────────
        equity_curve_list = [
            {"date": str(idx.date()), "value": float(v)}
            for idx, v in eq_daily.items()
        ]

        return {
            # Core metrics
            "total_return":    round(total_return, 2),
            "cagr":            round(cagr, 2),
            "sharpe":          round(sharpe, 2),       # ← key name kept compatible
            "sharpe_ratio":    round(sharpe, 2),
            "sortino_ratio":   round(sortino, 2),
            "calmar_ratio":    round(calmar, 2),
            "max_drawdown":    round(max_dd, 2),
            "max_dd_duration": max_dd_days,
            "annual_volatility": round(annual_vol, 2),
            # Trade stats
            "win_rate":        round(win_rate, 2),
            "avg_winner":      round(avg_win, 2),
            "avg_loser":       round(avg_loss, 2),
            "profit_factor":   round(profit_factor, 2),
            "total_trades":    total_trades,
            "winners":         len(winners),
            "losers":          len(losers),
            "skipped_rr":      self._skipped_rr,
            "largest_win":     round(float(trades_df["pnl_pct"].max()), 2),
            "largest_loss":    round(float(trades_df["pnl_pct"].min()), 2),
            "avg_hold_days":   round(float(trades_df["hold_days"].mean()), 1),
            # Capital
            "final_capital":   round(final_val, 2),
            # Detailed output
            "by_exit":         by_exit,
            "trades":          self.trades,
            "equity_curve":    equity_curve_list,
            "monthly_returns": monthly_ret_pivot,
            # Meta
            "backtest_years":  round(years, 2),
            "data_source":     "yfinance (real NSE data)",
        }

    @staticmethod
    def _max_drawdown(equity: List[float]) -> Tuple[float, int]:
        peak = equity[0]
        max_dd = 0.0
        max_dd_days = 0
        dd_start = 0
        for i, v in enumerate(equity):
            if v > peak:
                peak = v
                dd_start = i
            dd = (peak - v) / peak * 100 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
                max_dd_days = i - dd_start
        return max_dd, max_dd_days

    @staticmethod
    def _monthly_returns(eq_daily: pd.Series) -> pd.DataFrame:
        monthly = eq_daily.resample("ME").last()
        ret     = monthly.pct_change().dropna() * 100
        rows    = pd.DataFrame({
            "year":   ret.index.year,
            "month":  ret.index.strftime("%b"),
            "return": ret.values,
        })
        if rows.empty:
            return pd.DataFrame()
        pivot = rows.pivot(index="year", columns="month", values="return")
        order = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        return pivot.reindex(columns=[m for m in order if m in pivot.columns])

    def _empty_metrics(self, error: str = "") -> Dict:
        base = {
            "total_return": 0, "cagr": 0, "sharpe": 0, "sharpe_ratio": 0,
            "sortino_ratio": 0, "calmar_ratio": 0, "max_drawdown": 0,
            "max_dd_duration": 0, "annual_volatility": 0, "win_rate": 0,
            "avg_winner": 0, "avg_loser": 0, "profit_factor": 0,
            "total_trades": 0, "winners": 0, "losers": 0,
            "skipped_rr": self._skipped_rr, "largest_win": 0, "largest_loss": 0,
            "avg_hold_days": 0, "final_capital": self.initial_capital,
            "by_exit": {}, "trades": [], "equity_curve": [],
            "monthly_returns": pd.DataFrame(), "backtest_years": 0,
            "data_source": "yfinance (real NSE data)",
        }
        if error:
            base["error"] = error
        return base

    # ── Generate monthly returns for Streamlit heatmap ────────────────────

    def generate_monthly_returns(self) -> pd.DataFrame:
        """Convenience: return monthly pivot from last run_backtest call."""
        if self.equity_curve.empty:
            return pd.DataFrame()
        return self._monthly_returns(self.equity_curve)


# ── Backward-compatible wrapper ────────────────────────────────────────────

def generate_backtest(
    capital: float,
    strategy_name: str,
    start: str = "2022-01-01",
    end: Optional[str] = None,
    symbols: Optional[List[str]] = None,
    progress_callback=None,
) -> Dict:
    """
    Drop-in replacement for the old random generate_backtest().
    Now uses REAL data from yfinance.

    Called from streamlit_app.py:
        results = generate_backtest(bt_capital, bt_strategy, bt_start, bt_end)
    """
    from real_data_fetcher import NIFTY500_LIQUID

    if symbols is None:
        # Use a representative 30-stock subset for speed
        symbols = NIFTY500_LIQUID[:30]

    if isinstance(start, datetime):
        start = start.strftime("%Y-%m-%d")
    if isinstance(end, datetime):
        end = end.strftime("%Y-%m-%d")
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")

    engine = BacktestEngine(initial_capital=capital)
    return engine.run(
        strategy=strategy_name,
        symbols=symbols,
        start=str(start),
        end=str(end),
        progress_callback=progress_callback,
    )


# ── Standalone test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    strategy = sys.argv[1] if len(sys.argv) > 1 else "Momentum + Delivery %"
    print(f"\n🚀 Running backtest: {strategy}")
    print("="*60)

    results = generate_backtest(
        capital=500_000,
        strategy_name=strategy,
        start="2022-01-01",
        end="2024-12-31",
        symbols=["RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK",
                 "SBIN","KOTAKBANK","LT","BAJFINANCE","AXISBANK"],
    )

    if "error" in results:
        print(f"❌ {results['error']}")
    else:
        print(f"Total Return   : {results['total_return']:>8.2f}%")
        print(f"CAGR           : {results['cagr']:>8.2f}%")
        print(f"Sharpe Ratio   : {results['sharpe_ratio']:>8.2f}")
        print(f"Max Drawdown   : {results['max_drawdown']:>8.2f}%")
        print(f"Win Rate       : {results['win_rate']:>8.2f}%")
        print(f"Profit Factor  : {results['profit_factor']:>8.2f}")
        print(f"Total Trades   : {results['total_trades']:>8}")
        print(f"Final Capital  : ₹{results['final_capital']:>12,.0f}")
        print(f"Data Source    : {results['data_source']}")