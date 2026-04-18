"""
Multi-Factor Model for NSE Stock Scoring
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class FactorModel:
    """
    Multi-Factor Model for NSE stocks
    
    Factors:
    1. Value: P/E, P/B relative to sector
    2. Momentum: 12-1 month returns (skip last month)
    3. Quality: ROE, debt levels, earnings stability
    4. Low Volatility: Lower beta/volatility stocks
    5. Size: Small cap premium
    
    Factor weights are regime-dependent
    """
    
    FACTORS = ['value', 'momentum', 'quality', 'low_vol', 'size']
    
    def __init__(self):
        self.factor_scores = {}
        self.combined_scores = {}
        self.regime_weights = {
            'BULL_TRENDING': {'value': 0.15, 'momentum': 0.30, 'quality': 0.25, 'low_vol': 0.10, 'size': 0.20},
            'BULL_VOLATILE': {'value': 0.20, 'momentum': 0.20, 'quality': 0.30, 'low_vol': 0.20, 'size': 0.10},
            'SIDEWAYS': {'value': 0.30, 'momentum': 0.15, 'quality': 0.25, 'low_vol': 0.20, 'size': 0.10},
            'BEAR_VOLATILE': {'value': 0.25, 'momentum': 0.10, 'quality': 0.35, 'low_vol': 0.25, 'size': 0.05},
            'BEAR_TRENDING': {'value': 0.30, 'momentum': 0.05, 'quality': 0.40, 'low_vol': 0.20, 'size': 0.05},
        }
    
    def calculate_value_factor(
        self, 
        pe_ratio: float, 
        pb_ratio: float,
        sector_pe: float,
        sector_pb: float,
        dividend_yield: float = 0,
        ev_ebitda: float = None
    ) -> float:
        """
        Calculate value factor score
        
        Lower P/E and P/B relative to sector = higher score
        """
        score = 50  # Base score
        
        # P/E relative to sector
        if pe_ratio and sector_pe and pe_ratio > 0:
            pe_discount = (sector_pe - pe_ratio) / sector_pe * 100
            score += pe_discount * 0.4
        
        # P/B relative to sector
        if pb_ratio and sector_pb and pb_ratio > 0:
            pb_discount = (sector_pb - pb_ratio) / sector_pb * 100
            score += pb_discount * 0.3
        
        # Dividend yield bonus
        if dividend_yield > 2:
            score += (dividend_yield - 2) * 5
        
        # EV/EBITDA
        if ev_ebitda:
            if ev_ebitda < 10:
                score += (10 - ev_ebitda) * 2
            elif ev_ebitda > 20:
                score -= (ev_ebitda - 20)
        
        return max(0, min(100, score))
    
    def calculate_momentum_factor(
        self,
        returns_12m: float,
        returns_1m: float,
        returns_6m: float = None,
        returns_3m: float = None
    ) -> float:
        """
        Calculate momentum factor using 12-1 month returns
        
        Standard momentum: 12-month return minus most recent month
        """
        score = 50
        
        # 12-1 month momentum (Carhart momentum factor)
        if returns_12m is not None and returns_1m is not None:
            momentum_12_1 = returns_12m - returns_1m
            score += momentum_12_1 * 2
        
        # 6-month momentum as additional signal
        if returns_6m is not None:
            score += returns_6m * 0.5
        
        # Recent 3-month trend
        if returns_3m is not None:
            score += returns_3m * 0.3
        
        return max(0, min(100, score))
    
    def calculate_quality_factor(
        self,
        roe: float,
        debt_to_equity: float,
        roce: float = None,
        profit_growth_3y: float = None,
        interest_coverage: float = None
    ) -> float:
        """
        Calculate quality factor
        
        Higher ROE, lower debt, stable earnings = higher score
        """
        score = 50
        
        # ROE contribution
        if roe:
            if roe > 20:
                score += (roe - 20) * 1.5
            elif roe < 10:
                score -= (10 - roe) * 2
        
        # ROCE contribution
        if roce:
            if roce > 18:
                score += (roce - 18) * 1
        
        # Debt penalty
        if debt_to_equity is not None:
            if debt_to_equity < 0.3:
                score += 15
            elif debt_to_equity > 1:
                score -= (debt_to_equity - 1) * 15
        
        # Earnings stability (profit growth)
        if profit_growth_3y is not None:
            if profit_growth_3y > 15:
                score += 10
            elif profit_growth_3y < 0:
                score -= 10
        
        # Interest coverage
        if interest_coverage:
            if interest_coverage > 10:
                score += 10
            elif interest_coverage < 2:
                score -= 15
        
        return max(0, min(100, score))
    
    def calculate_low_vol_factor(
        self,
        volatility_30d: float,
        beta: float = None,
        atr_pct: float = None,
        max_drawdown_90d: float = None
    ) -> float:
        """
        Calculate low volatility factor
        
        Lower volatility = higher score
        """
        score = 50
        
        # Volatility contribution (invert - lower is better)
        if volatility_30d:
            if volatility_30d < 20:
                score += (20 - volatility_30d) * 2
            elif volatility_30d > 35:
                score -= (volatility_30d - 35) * 1.5
        
        # Beta contribution
        if beta:
            if beta < 0.8:
                score += (0.8 - beta) * 30
            elif beta > 1.2:
                score -= (beta - 1.2) * 20
        
        # ATR contribution
        if atr_pct:
            if atr_pct < 2:
                score += 10
            elif atr_pct > 4:
                score -= 10
        
        # Max drawdown
        if max_drawdown_90d:
            if abs(max_drawdown_90d) < 10:
                score += 10
            elif abs(max_drawdown_90d) > 20:
                score -= abs(max_drawdown_90d) - 20
        
        return max(0, min(100, score))
    
    def calculate_size_factor(
        self,
        market_cap: float,  # In crores
        is_nifty50: bool = False,
        is_nifty500: bool = True
    ) -> float:
        """
        Calculate size factor
        
        Small cap premium: smaller market cap = higher score
        But with liquidity filter
        """
        score = 50
        
        # Market cap in crores
        if market_cap:
            if market_cap < 10000:  # Small cap (< 10k Cr)
                score += 25
            elif market_cap < 50000:  # Mid cap (10k - 50k Cr)
                score += 15
            elif market_cap > 200000:  # Large cap (> 2L Cr)
                score -= 10
        
        # Index membership adjustment (liquidity proxy)
        if is_nifty50:
            score -= 15  # Large caps penalized for size premium
        elif is_nifty500:
            score += 5
        
        return max(0, min(100, score))
    
    def calculate_combined_score(
        self,
        factor_scores: Dict[str, float],
        regime: str = 'BULL_TRENDING'
    ) -> float:
        """
        Calculate combined factor score with regime-dependent weights
        """
        weights = self.regime_weights.get(regime, self.regime_weights['BULL_TRENDING'])
        
        combined = 0
        for factor, score in factor_scores.items():
            weight = weights.get(factor, 0)
            combined += score * weight
        
        return round(combined, 2)
    
    def score_stock(
        self,
        symbol: str,
        price_data: Dict,
        fundamental_data: Dict,
        regime: str = 'BULL_TRENDING'
    ) -> Dict:
        """
        Calculate complete factor scores for a stock
        
        Args:
            symbol: Stock symbol
            price_data: Dictionary with price/technical data
            fundamental_data: Dictionary with fundamental data
            regime: Current market regime
            
        Returns:
            Dictionary with all factor scores and combined score
        """
        # Calculate individual factors
        value_score = self.calculate_value_factor(
            pe_ratio=fundamental_data.get('pe_ratio'),
            pb_ratio=fundamental_data.get('pb_ratio'),
            sector_pe=fundamental_data.get('industry_pe', 25),
            sector_pb=fundamental_data.get('industry_pb', 3),
            dividend_yield=fundamental_data.get('dividend_yield', 0),
            ev_ebitda=fundamental_data.get('ev_ebitda')
        )
        
        momentum_score = self.calculate_momentum_factor(
            returns_12m=price_data.get('returns_12m'),
            returns_1m=price_data.get('returns_1m'),
            returns_6m=price_data.get('returns_6m'),
            returns_3m=price_data.get('returns_3m')
        )
        
        quality_score = self.calculate_quality_factor(
            roe=fundamental_data.get('roe'),
            debt_to_equity=fundamental_data.get('debt_to_equity'),
            roce=fundamental_data.get('roce'),
            profit_growth_3y=fundamental_data.get('profit_growth_3yr'),
            interest_coverage=fundamental_data.get('interest_coverage')
        )
        
        low_vol_score = self.calculate_low_vol_factor(
            volatility_30d=price_data.get('volatility_30d'),
            beta=price_data.get('beta'),
            atr_pct=price_data.get('atr_pct'),
            max_drawdown_90d=price_data.get('max_drawdown_90d')
        )
        
        size_score = self.calculate_size_factor(
            market_cap=fundamental_data.get('market_cap'),
            is_nifty50=price_data.get('is_nifty50', False),
            is_nifty500=price_data.get('is_nifty500', True)
        )
        
        factor_scores = {
            'value': value_score,
            'momentum': momentum_score,
            'quality': quality_score,
            'low_vol': low_vol_score,
            'size': size_score
        }
        
        combined_score = self.calculate_combined_score(factor_scores, regime)
        
        return {
            'symbol': symbol,
            'factor_scores': factor_scores,
            'combined_score': combined_score,
            'regime': regime,
            'regime_weights': self.regime_weights.get(regime, {}),
            'timestamp': datetime.now().isoformat()
        }
    
    def rank_stocks(
        self,
        stocks_data: List[Dict],
        regime: str = 'BULL_TRENDING',
        top_n: int = 10
    ) -> pd.DataFrame:
        """
        Rank multiple stocks by combined factor score
        
        Args:
            stocks_data: List of dicts with symbol, price_data, fundamental_data
            regime: Current market regime
            top_n: Number of top stocks to return
            
        Returns:
            DataFrame with ranked stocks
        """
        results = []
        
        for stock in stocks_data:
            try:
                score = self.score_stock(
                    symbol=stock['symbol'],
                    price_data=stock.get('price_data', {}),
                    fundamental_data=stock.get('fundamental_data', {}),
                    regime=regime
                )
                results.append(score)
            except Exception as e:
                logger.error(f"Error scoring {stock.get('symbol')}: {e}")
        
        df = pd.DataFrame(results)
        df = df.sort_values('combined_score', ascending=False)
        
        # Expand factor scores
        if not df.empty:
            factor_df = pd.json_normalize(df['factor_scores'])
            factor_df.columns = [f'factor_{c}' for c in factor_df.columns]
            df = pd.concat([df.drop('factor_scores', axis=1), factor_df], axis=1)
        
        return df.head(top_n)
