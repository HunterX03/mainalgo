"""
Statistical Pairs Trading for NSE Cointegrated Stocks
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class PairsTrading:
    """
    Statistical Pairs Trading using cointegration
    
    Finds pairs that historically move together and mean revert when they diverge.
    Market neutral strategy - long one, short the other.
    """
    
    # Known cointegrated pairs on NSE
    KNOWN_PAIRS = [
        ('HDFCBANK', 'ICICIBANK'),
        ('RELIANCE', 'ONGC'),
        ('INFY', 'TCS'),
        ('TATASTEEL', 'JSWSTEEL'),
        ('SUNPHARMA', 'CIPLA'),
        ('MARUTI', 'M&M'),
        ('NTPC', 'POWERGRID'),
        ('SBIN', 'BANKBARODA'),
        ('HINDALCO', 'VEDL'),
        ('BHARTIARTL', 'IDEA'),
    ]
    
    def __init__(self, zscore_entry: float = 2.0, zscore_exit: float = 0.5):
        self.zscore_entry = zscore_entry
        self.zscore_exit = zscore_exit
        self.pairs = self.KNOWN_PAIRS
        self.hedge_ratios = {}
        self.spread_stats = {}
    
    def test_cointegration(
        self, 
        series1: pd.Series, 
        series2: pd.Series,
        significance: float = 0.05
    ) -> Tuple[bool, float, float]:
        """
        Test for cointegration between two price series
        
        Args:
            series1: Price series of first stock
            series2: Price series of second stock
            significance: p-value threshold
            
        Returns:
            Tuple of (is_cointegrated, p_value, hedge_ratio)
        """
        try:
            from statsmodels.tsa.stattools import coint
            
            # Run Engle-Granger cointegration test
            score, pvalue, _ = coint(series1, series2)
            
            # Calculate hedge ratio using OLS
            hedge_ratio = self._calculate_hedge_ratio(series1, series2)
            
            is_cointegrated = pvalue < significance
            
            return is_cointegrated, pvalue, hedge_ratio
            
        except ImportError:
            logger.warning("statsmodels not available, using simple correlation")
            correlation = series1.corr(series2)
            hedge_ratio = series1.std() / series2.std()
            return correlation > 0.8, 1 - correlation, hedge_ratio
        except Exception as e:
            logger.error(f"Cointegration test failed: {e}")
            return False, 1.0, 1.0
    
    def _calculate_hedge_ratio(self, series1: pd.Series, series2: pd.Series) -> float:
        """Calculate optimal hedge ratio using OLS"""
        try:
            from sklearn.linear_model import LinearRegression
            
            model = LinearRegression()
            model.fit(series2.values.reshape(-1, 1), series1.values)
            return model.coef_[0]
        except:
            # Simple ratio
            return series1.mean() / series2.mean()
    
    def calculate_spread(
        self,
        price1: pd.Series,
        price2: pd.Series,
        hedge_ratio: float = None
    ) -> pd.Series:
        """
        Calculate spread between two price series
        
        Spread = Stock1 - (hedge_ratio * Stock2)
        """
        if hedge_ratio is None:
            hedge_ratio = self._calculate_hedge_ratio(price1, price2)
        
        spread = price1 - (hedge_ratio * price2)
        return spread
    
    def calculate_zscore(self, spread: pd.Series, lookback: int = 20) -> pd.Series:
        """
        Calculate rolling z-score of spread
        
        Z-score = (spread - rolling_mean) / rolling_std
        """
        rolling_mean = spread.rolling(window=lookback).mean()
        rolling_std = spread.rolling(window=lookback).std()
        
        zscore = (spread - rolling_mean) / rolling_std
        return zscore
    
    def generate_signals(
        self,
        price1: pd.Series,
        price2: pd.Series,
        symbol1: str,
        symbol2: str,
        lookback: int = 20
    ) -> Dict:
        """
        Generate trading signals for a pair
        
        Args:
            price1, price2: Price series
            symbol1, symbol2: Stock symbols
            lookback: Rolling window for z-score
            
        Returns:
            Dictionary with signal information
        """
        # Calculate hedge ratio and spread
        is_coint, pvalue, hedge_ratio = self.test_cointegration(price1, price2)
        
        spread = self.calculate_spread(price1, price2, hedge_ratio)
        zscore = self.calculate_zscore(spread, lookback)
        
        current_zscore = zscore.iloc[-1]
        current_spread = spread.iloc[-1]
        
        # Store stats
        pair_key = f"{symbol1}_{symbol2}"
        self.hedge_ratios[pair_key] = hedge_ratio
        self.spread_stats[pair_key] = {
            'mean': spread.mean(),
            'std': spread.std(),
            'current': current_spread,
            'zscore': current_zscore
        }
        
        # Generate signal
        signal = {
            'pair': (symbol1, symbol2),
            'hedge_ratio': hedge_ratio,
            'current_zscore': current_zscore,
            'current_spread': current_spread,
            'spread_mean': spread.mean(),
            'spread_std': spread.std(),
            'is_cointegrated': is_coint,
            'coint_pvalue': pvalue,
            'signal': 'NONE',
            'action_stock1': None,
            'action_stock2': None,
            'confidence': 0
        }
        
        # Entry signals
        if current_zscore > self.zscore_entry:
            # Spread is too high - short stock1, long stock2
            signal['signal'] = 'SHORT_SPREAD'
            signal['action_stock1'] = 'SELL'
            signal['action_stock2'] = 'BUY'
            signal['confidence'] = min(0.95, 0.5 + abs(current_zscore - self.zscore_entry) * 0.1)
            
        elif current_zscore < -self.zscore_entry:
            # Spread is too low - long stock1, short stock2
            signal['signal'] = 'LONG_SPREAD'
            signal['action_stock1'] = 'BUY'
            signal['action_stock2'] = 'SELL'
            signal['confidence'] = min(0.95, 0.5 + abs(current_zscore + self.zscore_entry) * 0.1)
        
        # Exit signals
        elif abs(current_zscore) < self.zscore_exit:
            signal['signal'] = 'EXIT'
            signal['confidence'] = 0.8
        
        return signal
    
    def find_all_pairs_signals(
        self,
        price_data: Dict[str, pd.Series]
    ) -> List[Dict]:
        """
        Find trading signals for all known pairs
        
        Args:
            price_data: Dictionary mapping symbols to price series
            
        Returns:
            List of signal dictionaries sorted by opportunity
        """
        signals = []
        
        for symbol1, symbol2 in self.pairs:
            if symbol1 in price_data and symbol2 in price_data:
                try:
                    signal = self.generate_signals(
                        price_data[symbol1],
                        price_data[symbol2],
                        symbol1,
                        symbol2
                    )
                    signals.append(signal)
                except Exception as e:
                    logger.error(f"Error processing pair {symbol1}-{symbol2}: {e}")
        
        # Sort by absolute z-score (best opportunities first)
        signals.sort(key=lambda x: abs(x['current_zscore']), reverse=True)
        
        return signals
    
    def calculate_pair_position_sizes(
        self,
        capital: float,
        signal: Dict,
        price1: float,
        price2: float,
        risk_pct: float = 0.02
    ) -> Dict:
        """
        Calculate position sizes for a pair trade
        
        Market neutral: equal dollar value on each leg
        """
        # Capital per leg
        capital_per_leg = capital * risk_pct / 2
        
        hedge_ratio = signal['hedge_ratio']
        
        # Shares for each stock
        shares1 = int(capital_per_leg / price1)
        shares2 = int(capital_per_leg * hedge_ratio / price2)
        
        # Actual capital used
        actual_value1 = shares1 * price1
        actual_value2 = shares2 * price2
        
        return {
            'stock1_shares': shares1,
            'stock2_shares': shares2,
            'stock1_value': actual_value1,
            'stock2_value': actual_value2,
            'total_capital': actual_value1 + actual_value2,
            'hedge_ratio': hedge_ratio,
            'is_market_neutral': abs(actual_value1 - actual_value2) / capital_per_leg < 0.1
        }
    
    def backtest_pair(
        self,
        price1: pd.Series,
        price2: pd.Series,
        symbol1: str,
        symbol2: str,
        capital: float = 100000
    ) -> Dict:
        """
        Backtest pairs trading strategy on historical data
        """
        # Calculate spread and z-score
        _, _, hedge_ratio = self.test_cointegration(price1, price2)
        spread = self.calculate_spread(price1, price2, hedge_ratio)
        zscore = self.calculate_zscore(spread)
        
        # Trading logic
        position = 0  # 1 = long spread, -1 = short spread
        trades = []
        equity = [capital]
        
        for i in range(1, len(zscore)):
            if pd.isna(zscore.iloc[i]):
                equity.append(equity[-1])
                continue
            
            z = zscore.iloc[i]
            
            # Entry logic
            if position == 0:
                if z > self.zscore_entry:
                    position = -1  # Short spread
                    entry_spread = spread.iloc[i]
                    trades.append({'type': 'SHORT', 'entry': entry_spread, 'entry_idx': i})
                elif z < -self.zscore_entry:
                    position = 1  # Long spread
                    entry_spread = spread.iloc[i]
                    trades.append({'type': 'LONG', 'entry': entry_spread, 'entry_idx': i})
            
            # Exit logic
            elif position != 0:
                if abs(z) < self.zscore_exit:
                    exit_spread = spread.iloc[i]
                    pnl = (exit_spread - entry_spread) * position
                    trades[-1]['exit'] = exit_spread
                    trades[-1]['exit_idx'] = i
                    trades[-1]['pnl'] = pnl
                    trades[-1]['pnl_pct'] = pnl / entry_spread * 100
                    position = 0
            
            # Update equity (simplified)
            if trades and 'pnl_pct' in trades[-1]:
                equity.append(equity[-2] * (1 + trades[-1]['pnl_pct'] / 100))
            else:
                equity.append(equity[-1])
        
        # Calculate metrics
        completed_trades = [t for t in trades if 'pnl' in t]
        
        if completed_trades:
            wins = [t for t in completed_trades if t['pnl'] > 0]
            win_rate = len(wins) / len(completed_trades) * 100
            avg_win = np.mean([t['pnl_pct'] for t in wins]) if wins else 0
            avg_loss = np.mean([t['pnl_pct'] for t in completed_trades if t['pnl'] < 0]) or 0.01
            profit_factor = abs(sum([t['pnl'] for t in wins])) / abs(sum([t['pnl'] for t in completed_trades if t['pnl'] < 0])) if avg_loss else 0
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
        
        return {
            'pair': f"{symbol1}/{symbol2}",
            'total_trades': len(completed_trades),
            'win_rate': win_rate,
            'avg_win_pct': avg_win,
            'avg_loss_pct': avg_loss,
            'profit_factor': profit_factor,
            'final_equity': equity[-1],
            'total_return_pct': (equity[-1] - capital) / capital * 100,
            'max_drawdown': self._calculate_max_drawdown(equity),
            'trades': completed_trades
        }
    
    def _calculate_max_drawdown(self, equity: List[float]) -> float:
        """Calculate maximum drawdown from equity curve"""
        peak = equity[0]
        max_dd = 0
        
        for value in equity:
            if value > peak:
                peak = value
            dd = (peak - value) / peak * 100
            if dd > max_dd:
                max_dd = dd
        
        return max_dd
