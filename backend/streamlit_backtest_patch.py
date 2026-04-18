"""
streamlit_backtest_patch.py
────────────────────────────
Drop-in replacement for the fake generate_backtest() in streamlit_app.py.

HOW TO APPLY:
  In streamlit_app.py, find this line (~line 735):
      def generate_backtest(capital, strategy_name):

  Replace the entire function (until the next def/class) with:
      from streamlit_backtest_patch import generate_backtest

  OR add this import at the top of streamlit_app.py:
      from streamlit_backtest_patch import generate_backtest, run_backtest_with_progress

Also update the backtest tab section (~line 1567) to pass start/end dates:
    if st.button("🚀 Run Backtest", use_container_width=True, key="run_bt_btn"):
        st.session_state['bt_results'] = generate_backtest(
            bt_capital, bt_strategy,
            start=bt_start.strftime("%Y-%m-%d"),
            end=bt_end.strftime("%Y-%m-%d"),
        )
"""
from __future__ import annotations
import streamlit as st
from datetime import datetime
from typing import Optional, List

from backtesting.backtest_engine import generate_backtest as _real_generate_backtest
from real_data_fetcher import NIFTY500_LIQUID


# ── Default symbol universe for backtesting (top 30 liquid names) ──────────
DEFAULT_SYMBOLS = NIFTY500_LIQUID[:30]


def generate_backtest(
    capital: float,
    strategy_name: str,
    start: str = "2022-01-01",
    end: Optional[str] = None,
    symbols: Optional[List[str]] = None,
) -> dict:
    """
    Real-data backtest. Drop-in for the old random generate_backtest().

    Returns the same keys as before PLUS extras (sharpe_ratio, sortino_ratio, etc.).
    The 'sharpe' key is kept for backward compat with existing metric displays.
    """
    if symbols is None:
        symbols = DEFAULT_SYMBOLS

    if isinstance(start, datetime):
        start = start.strftime("%Y-%m-%d")
    if isinstance(end, datetime):
        end = end.strftime("%Y-%m-%d")

    return _real_generate_backtest(
        capital       = capital,
        strategy_name = strategy_name,
        start         = start,
        end           = end,
        symbols       = symbols,
    )


def run_backtest_with_progress(
    capital: float,
    strategy_name: str,
    start: str,
    end: str,
    symbols: Optional[List[str]] = None,
) -> dict:
    """
    Same as generate_backtest() but shows a Streamlit progress bar.
    Use this version in the Backtest Suite tab for better UX.

    Example usage in streamlit_app.py:
        from streamlit_backtest_patch import run_backtest_with_progress

        if st.button("🚀 Run Backtest", ...):
            results = run_backtest_with_progress(
                capital, bt_strategy,
                start=bt_start.strftime("%Y-%m-%d"),
                end=bt_end.strftime("%Y-%m-%d"),
            )
            st.session_state['bt_results'] = results
    """
    if symbols is None:
        symbols = DEFAULT_SYMBOLS

    progress_bar = st.progress(0, text="Starting backtest...")
    status_text  = st.empty()

    def _cb(pct: int, msg: str):
        progress_bar.progress(pct, text=msg)
        status_text.text(msg)

    results = _real_generate_backtest(
        capital          = capital,
        strategy_name    = strategy_name,
        start            = start,
        end              = end,
        symbols          = symbols,
        progress_callback= _cb,
    )

    progress_bar.empty()
    status_text.empty()

    if "error" in results:
        st.warning(f"⚠️ Backtest note: {results['error']}")

    return results
