"""
Position Sizing and Risk Management
"""

import numpy as np
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class PositionSizer:
    """
    Position sizing calculator supporting multiple risk models
    
    Models:
    1. Fixed Fractional - Risk fixed % of capital per trade
    2. Kelly Criterion - Optimal sizing based on edge
    """
    
    def __init__(self, capital: float = 500000):
        self.capital = capital
        self.max_position_pct = 20  # Max 20% in single position
        self.max_kelly_pct = 25     # Cap Kelly at 25%
    
    def fixed_fractional(
        self,
        entry_price: float,
        stop_loss: float,
        risk_pct: float = 1.0
    ) -> Dict:
        """
        Calculate position size using Fixed Fractional method
        
        Position Size = (Capital × Risk%) / (Entry - Stop Loss)
        """
        risk_per_share = abs(entry_price - stop_loss)
        risk_amount = self.capital * risk_pct / 100
        
        if risk_per_share <= 0:
            return self._empty_result()
        
        shares = int(risk_amount / risk_per_share)
        position_value = shares * entry_price
        
        # Apply max position cap
        max_value = self.capital * self.max_position_pct / 100
        if position_value > max_value:
            shares = int(max_value / entry_price)
            position_value = shares * entry_price
        
        return {
            'shares': shares,
            'position_value': round(position_value, 2),
            'risk_amount': round(risk_amount, 2),
            'risk_pct': risk_pct,
            'position_pct': round(position_value / self.capital * 100, 2),
            'method': 'Fixed Fractional'
        }
    
    def kelly_criterion(
        self,
        entry_price: float,
        stop_loss: float,
        win_rate: float,
        avg_win_loss_ratio: float,
        kelly_fraction: float = 0.5  # Default to half Kelly
    ) -> Dict:
        """
        Calculate position size using Kelly Criterion
        
        Kelly % = W - (1-W)/R
        where W = win rate, R = avg win / avg loss
        """
        # Calculate Kelly percentage
        W = win_rate
        R = avg_win_loss_ratio
        
        kelly_pct = W - (1 - W) / R
        
        # Apply fraction (full, half, quarter Kelly)
        adjusted_kelly = kelly_pct * kelly_fraction
        
        # Cap at maximum
        adjusted_kelly = max(0, min(adjusted_kelly, self.max_kelly_pct / 100))
        
        risk_per_share = abs(entry_price - stop_loss)
        
        if risk_per_share <= 0:
            return self._empty_result()
        
        risk_amount = self.capital * adjusted_kelly
        shares = int(risk_amount / risk_per_share)
        position_value = shares * entry_price
        
        # Apply max position cap
        max_value = self.capital * self.max_position_pct / 100
        if position_value > max_value:
            shares = int(max_value / entry_price)
            position_value = shares * entry_price
        
        # Calculate risk of ruin approximation
        risk_of_ruin = self._calculate_risk_of_ruin(win_rate, avg_win_loss_ratio, adjusted_kelly)
        
        return {
            'shares': shares,
            'position_value': round(position_value, 2),
            'risk_amount': round(risk_amount, 2),
            'full_kelly_pct': round(kelly_pct * 100, 2),
            'adjusted_kelly_pct': round(adjusted_kelly * 100, 2),
            'kelly_fraction': kelly_fraction,
            'position_pct': round(position_value / self.capital * 100, 2),
            'risk_of_ruin': round(risk_of_ruin, 2),
            'method': f'{kelly_fraction}x Kelly'
        }
    
    def _calculate_risk_of_ruin(
        self,
        win_rate: float,
        rr_ratio: float,
        risk_fraction: float
    ) -> float:
        """
        Approximate risk of ruin calculation
        
        Higher risk fraction = higher risk of ruin
        """
        if win_rate >= 1 or rr_ratio <= 0:
            return 0
        
        # Edge calculation
        edge = win_rate * rr_ratio - (1 - win_rate)
        
        if edge <= 0:
            return 100  # Negative edge = eventual ruin
        
        # Simplified risk of ruin approximation
        # Based on Kelly overbetting formula
        if risk_fraction <= 0:
            return 0
        
        kelly_optimal = win_rate - (1 - win_rate) / rr_ratio
        
        if risk_fraction > kelly_optimal * 2:
            # Overbetting significantly
            return min(100, 50 + (risk_fraction - kelly_optimal) * 100)
        elif risk_fraction > kelly_optimal:
            # Slight overbetting
            return 15 + (risk_fraction - kelly_optimal) * 50
        else:
            # Under Kelly - lower risk
            return max(0, 5 * (risk_fraction / kelly_optimal))
    
    def compare_methods(
        self,
        entry_price: float,
        stop_loss: float,
        win_rate: float = 0.65,
        avg_win_loss_ratio: float = 2.0,
        fixed_risk_pct: float = 1.0
    ) -> Dict:
        """
        Compare Fixed Fractional vs Kelly position sizing
        """
        ff_result = self.fixed_fractional(entry_price, stop_loss, fixed_risk_pct)
        
        full_kelly = self.kelly_criterion(entry_price, stop_loss, win_rate, avg_win_loss_ratio, 1.0)
        half_kelly = self.kelly_criterion(entry_price, stop_loss, win_rate, avg_win_loss_ratio, 0.5)
        quarter_kelly = self.kelly_criterion(entry_price, stop_loss, win_rate, avg_win_loss_ratio, 0.25)
        
        return {
            'fixed_fractional': ff_result,
            'full_kelly': full_kelly,
            'half_kelly': half_kelly,
            'quarter_kelly': quarter_kelly,
            'recommendation': self._recommend_method(ff_result, half_kelly, win_rate)
        }
    
    def _recommend_method(
        self,
        ff_result: Dict,
        half_kelly: Dict,
        win_rate: float
    ) -> str:
        """Generate recommendation based on results"""
        
        if win_rate < 0.55:
            return "Fixed Fractional recommended due to lower win rate"
        
        kelly_ror = half_kelly.get('risk_of_ruin', 100)
        
        if kelly_ror > 10:
            return "Fixed Fractional recommended to limit risk of ruin"
        elif kelly_ror < 5 and win_rate > 0.65:
            return "Half Kelly recommended for optimal growth"
        else:
            return "Either method suitable - consider market regime"
    
    def simulate_equity_growth(
        self,
        win_rate: float,
        avg_win_loss_ratio: float,
        risk_fraction: float,
        n_trades: int = 100,
        n_simulations: int = 100
    ) -> Dict:
        """
        Monte Carlo simulation of equity growth
        """
        np.random.seed(42)
        
        final_equities = []
        max_drawdowns = []
        
        for _ in range(n_simulations):
            equity = [self.capital]
            peak = self.capital
            max_dd = 0
            
            for _ in range(n_trades):
                if np.random.random() < win_rate:
                    # Win
                    pnl_pct = risk_fraction * avg_win_loss_ratio
                else:
                    # Loss
                    pnl_pct = -risk_fraction
                
                equity.append(equity[-1] * (1 + pnl_pct))
                
                if equity[-1] > peak:
                    peak = equity[-1]
                dd = (peak - equity[-1]) / peak * 100
                if dd > max_dd:
                    max_dd = dd
            
            final_equities.append(equity[-1])
            max_drawdowns.append(max_dd)
        
        return {
            'mean_final_equity': np.mean(final_equities),
            'median_final_equity': np.median(final_equities),
            'worst_case': np.percentile(final_equities, 5),
            'best_case': np.percentile(final_equities, 95),
            'mean_max_drawdown': np.mean(max_drawdowns),
            'probability_of_loss': sum(1 for e in final_equities if e < self.capital) / n_simulations * 100,
            'growth_rate': (np.mean(final_equities) / self.capital - 1) * 100
        }
    
    def _empty_result(self) -> Dict:
        """Return empty result for invalid inputs"""
        return {
            'shares': 0,
            'position_value': 0,
            'risk_amount': 0,
            'risk_pct': 0,
            'position_pct': 0,
            'method': 'N/A'
        }
