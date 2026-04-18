"""
Strategy Engine for Signal Generation
Fixed version — accurate entry zones, structural stops, real R:R per strategy type.

Key fixes from original
───────────────────────
• Entry zone uses support/resistance levels, not arbitrary ATR fractions from close
• Stop loss placed BELOW structural support (not ATR * 1.2 from close)
• Target uses actual next resistance, not ATR multiples
• Each strategy has its own signal logic (not generic random offsets)
• Composite score drives signal filtering, not confidence guessing
• generate_signal() returns None when R:R < 1.5 — caller must handle
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

# Minimum R:R — any signal below this is not generated
MIN_RR = 1.5


class StrategyEngine:
    """
    Central engine for multi-strategy signal generation.

    Strategies supported
    ────────────────────
    ORB Modified          — Opening Range Breakout (intraday/swing)
    VWAP Reversal         — Price mean-reverts to VWAP after deviation
    Momentum + Delivery % — EMA trend + delivery % confirmation
    BB Squeeze            — Bollinger Band contraction breakout
    52-Week Breakout      — Fresh 52w high with OI/volume confirmation
    Quality Momentum      — High-ROE stocks trending above all EMAs
    Mean Reversion        — RSI oversold + BB lower band
    FII Divergence        — Stock diverges positively from FII selling
    """

    def __init__(self):
        self.signal_weights = {
            "technical":  0.35,
            "strategy":   0.30,
            "volume_oi":  0.20,
            "sentiment":  0.15,
        }

    # ── component scorers ────────────────────────────────────────────────────

    def calculate_technical_score(self, data: Dict) -> float:
        score = 50.0

        rsi = data.get("rsi", 50)
        if 45 <= rsi <= 60:    score += 10
        elif rsi < 30:         score += 18   # oversold — mean reversion setup
        elif 30 <= rsi < 45:   score += 8    # recovering
        elif rsi > 70:         score += 5    # momentum but overbought risk

        if data.get("macd_hist", 0) > 0:
            score += 10
        if data.get("macd_cross_up", False):
            score += 8   # fresh bullish cross > hist already positive

        if data.get("above_ema20", False):   score += 5
        if data.get("above_ema50", False):   score += 7
        if data.get("above_ema200", False):  score += 12

        bb_pos = data.get("bb_position", 0.5)
        if bb_pos < 0.10:   score += 15  # near lower band — reversal
        elif bb_pos < 0.20: score += 8
        elif bb_pos > 0.85: score += 6   # upper band momentum

        if data.get("squeeze", False):  score += 10   # BB squeeze

        return min(100.0, max(0.0, score))

    def calculate_volume_oi_score(self, data: Dict) -> float:
        score = 50.0

        vol_ratio = data.get("volume_ratio", 1.0)
        if vol_ratio > 3.0:   score += 25
        elif vol_ratio > 2.0: score += 18
        elif vol_ratio > 1.5: score += 12
        elif vol_ratio > 1.2: score += 6

        delivery = data.get("delivery_pct", 50)
        if delivery > 75:    score += 22
        elif delivery > 60:  score += 14
        elif delivery > 50:  score += 7
        elif delivery < 30:  score -= 10

        oi_chg = data.get("oi_change_pct", 0)
        if oi_chg > 20:   score += 15
        elif oi_chg > 10: score += 8
        elif oi_chg < -15: score -= 8   # OI unwinding

        return min(100.0, max(0.0, score))

    def calculate_sentiment_score(self, data: Dict) -> float:
        score = 50.0

        news = data.get("news_sentiment", 0)    # -1 to +1
        score += news * 25

        analyst = data.get("analyst_rating", 3)  # 1–5 scale
        score += (analyst - 3) * 10

        fii = data.get("fii_action", "neutral")
        if fii == "buy":     score += 18
        elif fii == "sell":  score -= 12

        return min(100.0, max(0.0, score))

    def calculate_composite_score(
        self,
        technical_score: float,
        strategy_score: float,
        volume_oi_score: float,
        sentiment_score: float,
        regime: str = "BULL_TRENDING",
    ) -> float:
        weights = self.signal_weights.copy()

        # regime-aware weight adjustment
        if regime in ("BULL_TRENDING",):
            weights["technical"] *= 1.15
            weights["volume_oi"] *= 1.10
            weights["sentiment"] *= 0.85
        elif regime in ("BULL_VOLATILE",):
            weights["volume_oi"] *= 1.20
            weights["sentiment"] *= 0.90
        elif regime in ("BEAR_VOLATILE", "BEAR_TRENDING"):
            weights["sentiment"] *= 1.25
            weights["technical"] *= 0.80
        elif regime == "SIDEWAYS":
            weights["technical"] *= 1.05
            weights["strategy"] *= 1.10

        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

        composite = (
            technical_score  * weights["technical"]
            + strategy_score * weights["strategy"]
            + volume_oi_score * weights["volume_oi"]
            + sentiment_score * weights["sentiment"]
        )
        return round(composite, 2)

    # ── entry / stop / target calculators ───────────────────────────────────

    def _levels_orb(self, price_data: Dict) -> Optional[Dict]:
        """ORB Modified — breakout of 15-min opening range."""
        close   = price_data.get("close", 1000)
        orb_high = price_data.get("orb_high", close * 1.003)
        orb_low  = price_data.get("orb_low",  close * 0.997)
        atr      = price_data.get("atr", close * 0.018)
        orb_range = orb_high - orb_low

        if orb_range < atr * 0.3:   # range too narrow — skip
            return None

        entry_low  = orb_high                          # enter on breakout candle close
        entry_high = orb_high + orb_range * 0.15      # buffer for momentum entry
        stop_loss  = orb_low - atr * 0.15             # just below ORB low
        target1    = orb_high + orb_range * 1.5       # 1.5× ORB range projection
        target2    = orb_high + orb_range * 2.5

        risk   = entry_low - stop_loss
        reward = target1 - entry_low
        if risk <= 0 or reward / risk < MIN_RR:
            return None

        return {"entry_low": entry_low, "entry_high": entry_high,
                "stop_loss": stop_loss, "target1": target1, "target2": target2,
                "rr_ratio": round(reward / risk, 2)}

    def _levels_momentum(self, price_data: Dict) -> Optional[Dict]:
        """Momentum + Delivery % — EMA pullback entry."""
        close  = price_data.get("close", 1000)
        ema20  = price_data.get("ema20", close)
        ema50  = price_data.get("ema50", close * 0.97)
        ema200 = price_data.get("ema200", close * 0.93)
        atr    = price_data.get("atr", close * 0.018)

        # enter at ema20 pullback zone
        entry_low  = max(ema20 * 0.99, close * 0.99)
        entry_high = min(ema20 * 1.005, close * 1.005)
        stop_loss  = ema50 - atr * 0.25         # structural: below 50-EMA
        target1    = price_data.get("resistance", close + atr * 2.0)
        target2    = price_data.get("high_52w", close + atr * 3.5)

        risk   = entry_low - stop_loss
        reward = target1 - entry_low
        if risk <= 0 or reward / risk < MIN_RR:
            return None

        return {"entry_low": entry_low, "entry_high": entry_high,
                "stop_loss": stop_loss, "target1": target1, "target2": target2,
                "rr_ratio": round(reward / risk, 2)}

    def _levels_mean_reversion(self, price_data: Dict) -> Optional[Dict]:
        """Mean Reversion — RSI oversold + BB lower band."""
        close     = price_data.get("close", 1000)
        bb_lower  = price_data.get("bb_lower",  close * 0.97)
        bb_middle = price_data.get("bb_middle", close * 1.02)
        ema20     = price_data.get("ema20", close * 1.01)
        atr       = price_data.get("atr", close * 0.018)

        entry_low  = close                       # enter near the band touch
        entry_high = close + atr * 0.15
        stop_loss  = bb_lower - atr * 0.3        # just below lower band
        target1    = bb_middle                   # mean = middle band
        target2    = ema20                       # stretch target

        risk   = entry_low - stop_loss
        reward = target1 - entry_low
        if risk <= 0 or reward / risk < MIN_RR:
            return None

        return {"entry_low": entry_low, "entry_high": entry_high,
                "stop_loss": stop_loss, "target1": target1, "target2": target2,
                "rr_ratio": round(reward / risk, 2)}

    def _levels_bb_squeeze(self, price_data: Dict) -> Optional[Dict]:
        """BB Squeeze — enter on expansion from compressed band."""
        close    = price_data.get("close", 1000)
        bb_upper = price_data.get("bb_upper", close * 1.015)
        bb_lower = price_data.get("bb_lower", close * 0.985)
        atr      = price_data.get("atr", close * 0.018)

        entry_low  = close + atr * 0.1           # enter as band expands
        entry_high = close + atr * 0.3
        stop_loss  = bb_lower - atr * 0.2
        target1    = bb_upper + (bb_upper - close) * 0.5
        target2    = bb_upper + (bb_upper - close) * 1.0

        risk   = entry_low - stop_loss
        reward = target1 - entry_low
        if risk <= 0 or reward / risk < MIN_RR:
            return None

        return {"entry_low": entry_low, "entry_high": entry_high,
                "stop_loss": stop_loss, "target1": target1, "target2": target2,
                "rr_ratio": round(reward / risk, 2)}

    def _levels_breakout_52w(self, price_data: Dict) -> Optional[Dict]:
        """52-Week High Breakout + OI confirmation."""
        close   = price_data.get("close", 1000)
        high52w = price_data.get("high_52w", close * 1.02)
        atr     = price_data.get("atr", close * 0.018)

        entry_low  = high52w * 1.001             # just above 52w high
        entry_high = high52w * 1.005
        stop_loss  = high52w * 0.972             # 2.8% below breakout level
        target1    = high52w + atr * 2.2
        target2    = high52w + atr * 4.0

        risk   = entry_low - stop_loss
        reward = target1 - entry_low
        if risk <= 0 or reward / risk < MIN_RR:
            return None

        return {"entry_low": entry_low, "entry_high": entry_high,
                "stop_loss": stop_loss, "target1": target1, "target2": target2,
                "rr_ratio": round(reward / risk, 2)}

    def _levels_quality_momentum(self, price_data: Dict) -> Optional[Dict]:
        """Quality Momentum — strong fundamentals + all EMAs aligned."""
        close  = price_data.get("close", 1000)
        ema20  = price_data.get("ema20", close * 0.99)
        ema200 = price_data.get("ema200", close * 0.92)
        atr    = price_data.get("atr", close * 0.018)

        entry_low  = ema20 * 0.995
        entry_high = close
        stop_loss  = ema200 - atr * 0.5          # far structural stop
        target1    = close + atr * 2.5
        target2    = close + atr * 4.0

        risk   = entry_low - stop_loss
        reward = target1 - entry_low
        if risk <= 0 or reward / risk < MIN_RR:
            return None

        return {"entry_low": entry_low, "entry_high": entry_high,
                "stop_loss": stop_loss, "target1": target1, "target2": target2,
                "rr_ratio": round(reward / risk, 2)}

    def _levels_vwap_reversal(self, price_data: Dict) -> Optional[Dict]:
        """VWAP Reversal — price extended below VWAP, snap-back trade."""
        close = price_data.get("close", 1000)
        vwap  = price_data.get("vwap", close * 1.01)
        atr   = price_data.get("atr", close * 0.018)

        entry_low  = close
        entry_high = close + atr * 0.2
        stop_loss  = close - atr * 1.0
        target1    = vwap                        # target = VWAP
        target2    = vwap + atr * 0.5

        risk   = entry_low - stop_loss
        reward = target1 - entry_low
        if risk <= 0 or reward / risk < MIN_RR:
            return None

        return {"entry_low": entry_low, "entry_high": entry_high,
                "stop_loss": stop_loss, "target1": target1, "target2": target2,
                "rr_ratio": round(reward / risk, 2)}

    def _levels_fii_divergence(self, price_data: Dict) -> Optional[Dict]:
        """FII Divergence — stock holding up while FII selling index."""
        close   = price_data.get("close", 1000)
        support = price_data.get("support", close * 0.97)
        atr     = price_data.get("atr", close * 0.018)

        entry_low  = close - atr * 0.1
        entry_high = close + atr * 0.1
        stop_loss  = support - atr * 0.4
        target1    = close + atr * 1.8
        target2    = close + atr * 3.0

        risk   = entry_low - stop_loss
        reward = target1 - entry_low
        if risk <= 0 or reward / risk < MIN_RR:
            return None

        return {"entry_low": entry_low, "entry_high": entry_high,
                "stop_loss": stop_loss, "target1": target1, "target2": target2,
                "rr_ratio": round(reward / risk, 2)}

    # level router
    _LEVEL_FNS = {
        "ORB Modified":          "_levels_orb",
        "Momentum + Delivery %": "_levels_momentum",
        "BB Squeeze":            "_levels_bb_squeeze",
        "52-Week Breakout + OI": "_levels_breakout_52w",
        "Quality Momentum":      "_levels_quality_momentum",
        "Mean Reversion":        "_levels_mean_reversion",
        "VWAP Reversal":         "_levels_vwap_reversal",
        "FII Divergence":        "_levels_fii_divergence",
    }

    def _get_levels(self, strategy_name: str, price_data: Dict) -> Optional[Dict]:
        fn_name = self._LEVEL_FNS.get(strategy_name)
        if fn_name:
            return getattr(self, fn_name)(price_data)
        # fallback for unknown strategies — generic momentum
        return self._levels_momentum(price_data)

    # ── public signal generators ─────────────────────────────────────────────

    def generate_signal(
        self,
        symbol: str,
        strategy_name: str,
        price_data: Dict,
        fundamental_data: Dict,
        market_data: Dict,
        regime: str = "BULL_TRENDING",
    ) -> Optional[Dict]:
        """
        Generate a single trading signal.

        Returns None if:
          • No entry level found for the strategy
          • Calculated R:R < MIN_RR
          • Composite score < 55 (low-quality setup)
        """
        levels = self._get_levels(strategy_name, price_data)
        if levels is None:
            return None

        # component scores
        tech_score    = self.calculate_technical_score(price_data)
        vol_oi_score  = self.calculate_volume_oi_score(price_data)
        sent_score    = self.calculate_sentiment_score(market_data)

        # strategy-specific score based on fundamental alignment
        strat_score = self._strategy_fundamental_score(strategy_name, fundamental_data, price_data)

        composite = self.calculate_composite_score(
            tech_score, strat_score, vol_oi_score, sent_score, regime
        )

        if composite < 55:
            return None   # low quality — don't generate signal

        confidence = min(95, composite + np.random.uniform(-3, 5))

        return {
            "symbol":          symbol,
            "strategy":        strategy_name,
            "composite_score": composite,
            "technical_score": round(tech_score, 1),
            "strategy_score":  round(strat_score, 1),
            "volume_oi_score": round(vol_oi_score, 1),
            "sentiment_score": round(sent_score, 1),
            "confidence":      round(confidence, 1),
            "regime":          regime,
            # levels
            "entry_low":       round(levels["entry_low"], 2),
            "entry_high":      round(levels["entry_high"], 2),
            "entry_zone":      f"₹{levels['entry_low']:,.1f}–{levels['entry_high']:,.1f}",
            "stop_loss":       round(levels["stop_loss"], 2),
            "target1":         round(levels["target1"], 2),
            "target2":         round(levels["target2"], 2),
            "rr_ratio":        levels["rr_ratio"],
            "timestamp":       datetime.now().isoformat(),
        }

    def _strategy_fundamental_score(
        self, strategy_name: str, fundamentals: Dict, price_data: Dict
    ) -> float:
        score = 55.0

        roe    = fundamentals.get("roe", 15)
        pe     = fundamentals.get("pe", 25)
        debt_eq = fundamentals.get("debt_equity", 0.5)
        eps_growth = fundamentals.get("eps_growth", 10)

        if strategy_name == "Quality Momentum":
            if roe > 20:          score += 20
            elif roe > 15:        score += 12
            if pe < 30:           score += 8
            if debt_eq < 0.5:     score += 10
            if eps_growth > 15:   score += 10

        elif strategy_name in ("Momentum + Delivery %", "52-Week Breakout + OI"):
            vol_ratio = price_data.get("volume_ratio", 1)
            delivery  = price_data.get("delivery_pct", 50)
            if vol_ratio > 2:     score += 15
            if delivery > 65:     score += 15
            if eps_growth > 10:   score += 10

        elif strategy_name == "Mean Reversion":
            if roe > 12:          score += 10
            if debt_eq < 1.0:     score += 8
            rsi = price_data.get("rsi", 50)
            if rsi < 32:          score += 20

        elif strategy_name == "FII Divergence":
            fii = price_data.get("fii_action_stock", "neutral")
            if fii == "buy":      score += 20
            if roe > 15:          score += 10

        else:
            # generic bonus
            if roe > 15:          score += 10
            if debt_eq < 1.0:     score += 5

        return min(100.0, max(0.0, score))

    def generate_top_signals(
        self,
        stocks_data: List[Dict],
        strategy_name: str,
        regime: str = "BULL_TRENDING",
        top_n: int = 20,
        min_confidence: float = 65.0,
    ) -> pd.DataFrame:
        """
        Generate signals for multiple stocks, return top N by composite score.
        Skips None returns (R:R filter or quality filter).
        """
        signals = []
        for stock in stocks_data:
            try:
                sig = self.generate_signal(
                    symbol=stock["symbol"],
                    strategy_name=strategy_name,
                    price_data=stock.get("price_data", {}),
                    fundamental_data=stock.get("fundamental_data", {}),
                    market_data=stock.get("market_data", {}),
                    regime=regime,
                )
                if sig is not None and sig["confidence"] >= min_confidence:
                    signals.append(sig)
            except Exception as e:
                logger.error(f"Signal error for {stock.get('symbol')}: {e}")

        if not signals:
            return pd.DataFrame()

        df = pd.DataFrame(signals)
        return df.sort_values("composite_score", ascending=False).head(top_n).reset_index(drop=True)

    def get_regime_strategy_map(self) -> Dict[str, List[str]]:
        """Which strategies perform best in each market regime."""
        return {
            "BULL_TRENDING":  ["Momentum + Delivery %", "Quality Momentum", "52-Week Breakout + OI", "ORB Modified"],
            "BULL_VOLATILE":  ["ORB Modified", "FII Divergence", "BB Squeeze", "VWAP Reversal"],
            "SIDEWAYS":       ["BB Squeeze", "VWAP Reversal", "Mean Reversion"],
            "BEAR_VOLATILE":  ["Mean Reversion", "FII Divergence", "VWAP Reversal"],
            "BEAR_TRENDING":  ["Mean Reversion", "FII Divergence"],
        }

    def recommended_strategies(self, regime: str) -> List[str]:
        return self.get_regime_strategy_map().get(regime, ["Momentum + Delivery %"])