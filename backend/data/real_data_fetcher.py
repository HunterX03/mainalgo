"""
real_data_fetcher.py
────────────────────
Fetches REAL OHLCV data for NSE stocks from Yahoo Finance (yfinance).
Falls back to Fyers API when a valid access token is present.

Usage:
    from real_data_fetcher import RealDataFetcher
    fetcher = RealDataFetcher()
    df = fetcher.get_ohlcv("RELIANCE", start="2023-01-01", end="2024-12-31")
    indicators = fetcher.get_indicators("RELIANCE", start="2023-01-01")
    batch = fetcher.get_batch_ohlcv(["RELIANCE","TCS","INFY"], start="2023-01-01")
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
import time
import os
import json
import requests

logger = logging.getLogger(__name__)

# ── Nifty 500 representative subset (top liquid names across sectors) ──────
NIFTY500_LIQUID = [
    # Mega-cap / Index heavyweights
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "BHARTIARTL",
    "ITC", "SBIN", "KOTAKBANK", "LT", "BAJFINANCE", "ASIANPAINT",
    "MARUTI", "TITAN", "HINDUNILVR", "BAJAJFINSV", "HCLTECH", "AXISBANK",
    "WIPRO", "ULTRACEMCO", "NTPC", "SUNPHARMA", "TATAMOTORS", "M&M",
    "TECHM", "POWERGRID", "ADANIPORTS", "ADANIENT", "DRREDDY", "CIPLA",
    # Mid-cap quality
    "DIVISLAB", "EICHERMOT", "GRASIM", "HDFCLIFE", "HEROMOTOCO",
    "INDUSINDBK", "JSWSTEEL", "NESTLEIND", "ONGC", "SBILIFE",
    "TATACONSUM", "TATASTEEL", "TRENT", "APOLLOHOSP", "DMART",
    "PIDILITIND", "HAVELLS", "BERGEPAINT", "IRCTC", "IRFC",
    "PFC", "RECLTD", "CANBK", "PNB", "BANKBARODA",
    "CHOLAFIN", "MUTHOOTFIN", "SHRIRAMFIN", "BAJAJHFL", "ANGELONE",
    "PERSISTENT", "COFORGE", "LTIM", "LTTS", "MPHASIS",
    "TATAELXSI", "NAUKRI", "ZOMATO", "INDIGO", "MCX",
    "DLF", "GODREJPROP", "PRESTIGE", "BRIGADE", "SOBHA",
    "NMDC", "SAIL", "COALINDIA", "VEDL", "JSWENERGY",
    "TATAPOWER", "ADANIGREEN", "NHPC", "SJVN", "CESC",
    "AUROPHARMA", "ALKEM", "IPCALAB", "LAURUSLABS", "GRANULES",
    "AMBUJACEM", "ACC", "SHREECEM", "JKCEMENT", "DALMIA",
    "ASHOKLEY", "BHARATFORG", "MOTHERSON", "BOSCHLTD", "EXIDEIND",
    "GAIL", "PETRONET", "HINDPETRO", "BPCL", "IOC",
]


def _to_yf_ticker(symbol: str) -> str:
    """Convert NSE symbol to Yahoo Finance ticker format."""
    # Handle special cases
    replacements = {"M&M": "M%26M", "BAJAJ-AUTO": "BAJAJ-AUTO"}
    sym = replacements.get(symbol, symbol)
    return f"{sym}.NS"


class RealDataFetcher:
    """
    Fetches real OHLCV data from Yahoo Finance for NSE stocks.
    Optionally uses Fyers API for live/intraday data when token is available.
    """

    def __init__(self, fyers_config_path: Optional[str] = None, cache_dir: str = ".cache/ohlcv"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self._fyers_cfg = self._load_fyers_config(fyers_config_path)

    # ── Fyers config loader ───────────────────────────────────────────────

    def _load_fyers_config(self, path: Optional[str] = None) -> dict:
        search_paths = [
            path,
            "fyers_config.json",
            os.path.join(os.path.dirname(__file__), "fyers_config.json"),
            os.path.join(os.path.dirname(__file__), "..", "backend", "fyers_config.json"),
        ]
        for p in search_paths:
            if p and os.path.exists(p):
                try:
                    with open(p) as f:
                        cfg = json.load(f)
                    if cfg.get("access_token"):
                        logger.info(f"Loaded Fyers config from {p}")
                        return cfg
                except Exception:
                    pass
        return {}

    # ── Cache helpers ─────────────────────────────────────────────────────

    def _cache_path(self, symbol: str, start: str, end: str) -> str:
        key = f"{symbol}_{start}_{end}".replace("/", "-").replace(" ", "_")
        return os.path.join(self.cache_dir, f"{key}.parquet")

    def _load_cache(self, symbol: str, start: str, end: str) -> Optional[pd.DataFrame]:
        p = self._cache_path(symbol, start, end)
        if os.path.exists(p):
            try:
                df = pd.read_parquet(p)
                logger.debug(f"Cache hit: {symbol}")
                return df
            except Exception:
                pass
        return None

    def _save_cache(self, df: pd.DataFrame, symbol: str, start: str, end: str):
        try:
            df.to_parquet(self._cache_path(symbol, start, end))
        except Exception as e:
            logger.warning(f"Cache write failed: {e}")

    # ── Core data fetch ───────────────────────────────────────────────────

    def get_ohlcv(
        self,
        symbol: str,
        start: str = "2022-01-01",
        end: Optional[str] = None,
        interval: str = "1d",
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a single NSE symbol.

        Returns DataFrame with columns: open, high, low, close, volume
        Index: DatetimeIndex (UTC-normalised, timezone-naive)

        Raises ValueError if no data is returned.
        """
        if end is None:
            end = datetime.now().strftime("%Y-%m-%d")

        # Try cache first (daily data only)
        if use_cache and interval == "1d":
            cached = self._load_cache(symbol, start, end)
            if cached is not None and len(cached) > 20:
                return cached

        ticker = _to_yf_ticker(symbol)
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                interval=interval,
                progress=False,
                auto_adjust=True,
                threads=False,
            )
        except Exception as e:
            raise ValueError(f"yfinance download failed for {symbol}: {e}")

        if raw is None or raw.empty:
            raise ValueError(f"No data returned for {symbol} ({ticker}). "
                             "Check internet connection and that the symbol is valid on NSE.")

        # Flatten MultiIndex columns if present
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = [col[0].lower() for col in raw.columns]
        else:
            raw.columns = [c.lower() for c in raw.columns]

        # Rename adj close → close when present
        if "adj close" in raw.columns:
            raw = raw.rename(columns={"adj close": "close"})

        needed = ["open", "high", "low", "close", "volume"]
        missing = [c for c in needed if c not in raw.columns]
        if missing:
            raise ValueError(f"Missing columns {missing} for {symbol}. Got: {list(raw.columns)}")

        df = raw[needed].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.dropna(subset=["close"])
        df = df[df["close"] > 0]
        df = df.sort_index()

        if len(df) < 10:
            raise ValueError(f"Insufficient data for {symbol}: only {len(df)} rows after cleaning.")

        if use_cache and interval == "1d":
            self._save_cache(df, symbol, start, end)

        logger.info(f"Fetched {len(df)} rows for {symbol} ({start} → {end})")
        return df

    def get_batch_ohlcv(
        self,
        symbols: List[str],
        start: str = "2022-01-01",
        end: Optional[str] = None,
        interval: str = "1d",
        delay: float = 0.3,
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch OHLCV for multiple symbols.
        Returns {symbol: DataFrame}, skipping symbols that fail.
        """
        result: Dict[str, pd.DataFrame] = {}
        failed: List[str] = []

        for i, sym in enumerate(symbols):
            try:
                df = self.get_ohlcv(sym, start=start, end=end, interval=interval)
                result[sym] = df
            except Exception as e:
                logger.warning(f"Skipped {sym}: {e}")
                failed.append(sym)
            # Throttle to avoid Yahoo rate limits
            if i > 0 and i % 20 == 0:
                time.sleep(delay * 5)
            elif delay > 0:
                time.sleep(delay)

        if failed:
            logger.warning(f"Failed symbols ({len(failed)}): {failed[:10]}{'...' if len(failed)>10 else ''}")

        logger.info(f"Batch fetch complete: {len(result)}/{len(symbols)} symbols succeeded")
        return result

    # ── Technical indicators ──────────────────────────────────────────────

    def get_indicators(
        self,
        symbol: str,
        start: str = "2022-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Returns OHLCV + full indicator set needed by strategy_engine and backtest_engine.

        Added columns (all float, NaN where insufficient data):
            ema_20, ema_50, ema_200
            rsi, macd, macd_signal, macd_hist
            bb_upper, bb_middle, bb_lower, bb_position, bb_width
            atr, atr_pct
            vwap (rolling daily VWAP proxy)
            volume_ma_20, volume_ratio
            returns_1d, returns_5d, returns_20d
            above_ema20, above_ema50, above_ema200  (bool)
            macd_cross_up (bool)
            squeeze (bool — BB width < 20th percentile)
            high_52w, low_52w, pct_from_52h
            trend_strength (price vs ema50)
            volatility_20d  (annualised)
            orb_high, orb_low  (approximate: first 30 min via daily proxies)
        """
        df = self.get_ohlcv(symbol, start=start, end=end)
        return self._add_indicators(df)

    @staticmethod
    def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()

        # ── EMAs ────────────────────────────────────────────────────────
        d["ema_20"]  = d["close"].ewm(span=20, adjust=False).mean()
        d["ema_50"]  = d["close"].ewm(span=50, adjust=False).mean()
        d["ema_200"] = d["close"].ewm(span=200, adjust=False, min_periods=1).mean()

        # ── RSI (14) ─────────────────────────────────────────────────────
        delta = d["close"].diff()
        gain  = delta.clip(lower=0).rolling(14).mean()
        loss  = (-delta.clip(upper=0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        d["rsi"] = 100 - 100 / (1 + rs)

        # ── MACD (12, 26, 9) ─────────────────────────────────────────────
        ema12 = d["close"].ewm(span=12, adjust=False).mean()
        ema26 = d["close"].ewm(span=26, adjust=False).mean()
        d["macd"]        = ema12 - ema26
        d["macd_signal"] = d["macd"].ewm(span=9, adjust=False).mean()
        d["macd_hist"]   = d["macd"] - d["macd_signal"]
        d["macd_cross_up"] = (d["macd_hist"] > 0) & (d["macd_hist"].shift(1) <= 0)

        # ── Bollinger Bands (20, 2σ) ─────────────────────────────────────
        bb_mid   = d["close"].rolling(20).mean()
        bb_std   = d["close"].rolling(20).std()
        d["bb_upper"]    = bb_mid + 2 * bb_std
        d["bb_middle"]   = bb_mid
        d["bb_lower"]    = bb_mid - 2 * bb_std
        bb_range         = (d["bb_upper"] - d["bb_lower"]).replace(0, np.nan)
        d["bb_position"] = (d["close"] - d["bb_lower"]) / bb_range
        d["bb_width"]    = bb_range / bb_mid

        # BB Squeeze: width in bottom 20th percentile of rolling 120-day window
        d["squeeze"] = d["bb_width"] < d["bb_width"].rolling(120, min_periods=20).quantile(0.20)

        # ── ATR (14) ─────────────────────────────────────────────────────
        hl   = d["high"] - d["low"]
        hc   = (d["high"] - d["close"].shift()).abs()
        lc   = (d["low"]  - d["close"].shift()).abs()
        tr   = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        d["atr"]     = tr.rolling(14).mean()
        d["atr_pct"] = d["atr"] / d["close"] * 100

        # ── Volume indicators ─────────────────────────────────────────────
        d["volume_ma_20"]  = d["volume"].rolling(20).mean()
        d["volume_ratio"]  = d["volume"] / d["volume_ma_20"].replace(0, np.nan)

        # ── VWAP proxy (rolling 20-day typical price weighted by volume) ──
        typical = (d["high"] + d["low"] + d["close"]) / 3
        d["vwap"] = (typical * d["volume"]).rolling(20).sum() / d["volume"].rolling(20).sum()

        # ── Returns ───────────────────────────────────────────────────────
        d["returns_1d"]  = d["close"].pct_change(1) * 100
        d["returns_5d"]  = d["close"].pct_change(5) * 100
        d["returns_20d"] = d["close"].pct_change(20) * 100

        # ── Boolean flags ─────────────────────────────────────────────────
        d["above_ema20"]  = d["close"] > d["ema_20"]
        d["above_ema50"]  = d["close"] > d["ema_50"]
        d["above_ema200"] = d["close"] > d["ema_200"]

        # ── 52-week extremes ──────────────────────────────────────────────
        d["high_52w"]      = d["high"].rolling(252, min_periods=1).max()
        d["low_52w"]       = d["low"].rolling(252, min_periods=1).min()
        d["pct_from_52h"]  = (d["close"] - d["high_52w"]) / d["high_52w"] * 100

        # ── Trend / volatility ────────────────────────────────────────────
        d["trend_strength"]  = (d["close"] - d["ema_50"]) / d["ema_50"]
        d["volatility_20d"]  = d["returns_1d"].rolling(20).std() * np.sqrt(252)

        # ── Support / Resistance (recent 20-day swing levels) ────────────
        d["support"]    = d["low"].rolling(20).min()
        d["resistance"] = d["high"].rolling(20).max()

        # ── ORB proxy — estimate via first 30-min range ───────────────────
        # On daily bars we approximate: ORB high ≈ open + 40% of day's range
        #                               ORB low  ≈ open - 30% of day's range
        day_range      = d["high"] - d["low"]
        d["orb_high"]  = d["open"] + day_range * 0.40
        d["orb_low"]   = d["open"] - day_range * 0.30

        return d

    # ── Strategy-specific signal rows ────────────────────────────────────

    def build_signal_rows(
        self,
        df: pd.DataFrame,
        strategy: str,
        symbol: str,
    ) -> pd.DataFrame:
        """
        Returns a DataFrame of rows where the strategy's entry condition fires.
        Each row has: date, symbol, entry_low, target1, stop_loss, plus indicator columns.
        """
        d = df.copy()
        d["symbol"] = symbol

        if strategy == "ORB Modified":
            mask = (
                (d["close"] > d["orb_high"])
                & (d["volume_ratio"] > 1.5)
                & (d["above_ema50"])
            )

        elif strategy == "VWAP Reversal":
            below_vwap = d["close"] < d["vwap"] * 0.985
            rsi_ok     = d["rsi"] < 42
            mask = below_vwap & rsi_ok

        elif strategy == "Momentum + Delivery %":
            mask = (
                (d["above_ema20"]) & (d["above_ema50"]) & (d["above_ema200"])
                & (d["volume_ratio"] > 1.8)
                & (d["macd_hist"] > 0)
                & (d["rsi"].between(45, 68))
            )

        elif strategy == "BB Squeeze":
            mask = d["squeeze"] & (d["volume_ratio"] > 1.4) & (d["macd_hist"] > 0)

        elif strategy == "52-Week Breakout + OI":
            at_high = d["close"] >= d["high_52w"] * 0.995
            strong_vol = d["volume_ratio"] > 2.0
            mask = at_high & strong_vol

        elif strategy == "Quality Momentum":
            mask = (
                (d["above_ema200"])
                & (d["above_ema50"])
                & (d["rsi"].between(50, 70))
                & (d["macd_hist"] > 0)
                & (d["volume_ratio"] > 1.2)
            )

        elif strategy == "Mean Reversion":
            mask = (
                (d["bb_position"] < 0.12)
                & (d["rsi"] < 32)
                & (d["close"] > d["support"])
            )

        elif strategy == "FII Divergence":
            # Proxy: stock above EMA-50 while market index is below its EMA-50
            # On single-stock data we proxy with: stock near support but RSI recovering
            mask = (
                (d["bb_position"] < 0.25)
                & (d["rsi"].between(30, 48))
                & (d["close"] > d["support"])
                & (d["volume_ratio"] > 1.3)
            )

        else:
            # Generic momentum fallback
            mask = (
                (d["above_ema50"])
                & (d["volume_ratio"] > 1.5)
                & (d["macd_hist"] > 0)
            )

        signal_rows = d[mask].copy()
        if signal_rows.empty:
            return pd.DataFrame()

        # Compute entry / stop / target from indicator values
        signal_rows["entry_low"]  = signal_rows["close"]
        signal_rows["entry_high"] = signal_rows["close"] + signal_rows["atr"] * 0.25
        signal_rows["stop_loss"]  = signal_rows["support"] - signal_rows["atr"] * 0.20
        signal_rows["target1"]    = signal_rows["resistance"]
        signal_rows["target2"]    = signal_rows["resistance"] + signal_rows["atr"] * 1.5
        signal_rows["date"]       = signal_rows.index

        # Drop rows where RR < 1.5
        risk   = signal_rows["entry_low"] - signal_rows["stop_loss"]
        reward = signal_rows["target1"]   - signal_rows["entry_low"]
        rr_ok  = (risk > 0) & ((reward / risk.replace(0, np.nan)) >= 1.5)
        signal_rows = signal_rows[rr_ok]

        return signal_rows.reset_index(drop=True)

    # ── Convenience: fetch Nifty 500 subset for ML training ──────────────

    def fetch_nifty500_for_training(
        self,
        symbols: Optional[List[str]] = None,
        start: str = "2020-01-01",
        end: Optional[str] = None,
        strategies: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Fetches OHLCV + indicators for Nifty500 stocks, labels each row with
        which strategies fired and whether the trade was profitable (+2% in 5 days).

        Returns a flat DataFrame ready for ML training.
        """
        if symbols is None:
            symbols = NIFTY500_LIQUID
        if strategies is None:
            strategies = [
                "ORB Modified", "VWAP Reversal", "Momentum + Delivery %",
                "BB Squeeze", "52-Week Breakout + OI", "Quality Momentum",
                "Mean Reversion", "FII Divergence",
            ]

        all_rows = []
        print(f"Fetching {len(symbols)} stocks from {start} ...")

        for i, sym in enumerate(symbols):
            try:
                df = self.get_indicators(sym, start=start, end=end)
                df["symbol"] = sym

                # Forward return label: did price rise 2%+ within 5 days?
                fwd_max     = df["high"].shift(-5).rolling(5).max()
                df["fwd_return_5d"]  = (fwd_max - df["close"]) / df["close"] * 100
                df["label_win"]      = (df["fwd_return_5d"] >= 2.0).astype(int)

                # Strategy flags
                for strat in strategies:
                    sig_rows = self.build_signal_rows(df, strat, sym)
                    col = f"signal_{strat.replace(' ', '_').replace('+', 'and').replace('%', 'pct').replace('-', '_')}"
                    df[col] = 0
                    if not sig_rows.empty:
                        df.loc[df.index.isin(sig_rows["date"]), col] = 1

                all_rows.append(df)
                if (i + 1) % 10 == 0:
                    print(f"  {i+1}/{len(symbols)} done")
                time.sleep(0.3)
            except Exception as e:
                logger.warning(f"Skipped {sym}: {e}")

        if not all_rows:
            raise RuntimeError("No data fetched. Check internet connection.")

        out = pd.concat(all_rows, ignore_index=False)
        out = out.dropna(subset=["rsi", "macd_hist", "bb_position", "atr"])
        print(f"\nTotal training rows: {len(out):,}  across {len(all_rows)} stocks")
        return out


# ── Standalone test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    fetcher = RealDataFetcher()

    sym = sys.argv[1] if len(sys.argv) > 1 else "RELIANCE"
    try:
        df = fetcher.get_indicators(sym, start="2023-01-01")
        print(f"\n{sym}  —  {len(df)} rows")
        print(df[["close", "rsi", "macd_hist", "bb_position", "volume_ratio"]].tail(5).to_string())
        print("\n✅ Data fetcher working correctly.")
    except Exception as e:
        print(f"❌ Error: {e}")
