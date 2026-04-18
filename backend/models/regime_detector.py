"""
Market Regime Detector using HMM and Rule-based methods
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class RegimeDetector:
    """
    Market Regime Detection using:
    1. Rule-based classification (Nifty vs 200 EMA, VIX levels, FII flow)
    2. Hidden Markov Model for probabilistic regime estimation
    
    Regimes:
    - BULL_TRENDING: Strong uptrend, low volatility
    - BULL_VOLATILE: Uptrend with high volatility
    - SIDEWAYS: Range-bound market
    - BEAR_VOLATILE: Downtrend with high volatility
    - BEAR_TRENDING: Strong downtrend
    """
    
    REGIMES = [
        'BULL_TRENDING',
        'BULL_VOLATILE', 
        'SIDEWAYS',
        'BEAR_VOLATILE',
        'BEAR_TRENDING'
    ]
    
    def __init__(self):
        self.hmm_model = None
        self.current_regime = None
        self.regime_probabilities = {}
        
    def classify_regime_rules(
        self,
        nifty_price: float,
        nifty_ema_200: float,
        vix: float,
        fii_net_5d: float
    ) -> Tuple[str, Dict[str, float]]:
        """
        Rule-based regime classification
        
        Args:
            nifty_price: Current Nifty50 price
            nifty_ema_200: 200-day EMA of Nifty50
            vix: India VIX level
            fii_net_5d: 5-day net FII flow in crores
            
        Returns:
            Tuple of (regime_name, probability_dict)
        """
        # Calculate conditions
        above_200_ema = nifty_price > nifty_ema_200
        ema_buffer = abs(nifty_price - nifty_ema_200) / nifty_ema_200
        
        vix_low = vix < 15
        vix_medium = 15 <= vix < 20
        vix_high = vix >= 20
        
        fii_positive = fii_net_5d > 500
        fii_negative = fii_net_5d < -500
        fii_neutral = -500 <= fii_net_5d <= 500
        
        # Score each regime
        scores = {regime: 0.0 for regime in self.REGIMES}
        
        # BULL_TRENDING
        if above_200_ema and ema_buffer > 0.02:
            scores['BULL_TRENDING'] += 30
        if vix_low:
            scores['BULL_TRENDING'] += 25
        if fii_positive:
            scores['BULL_TRENDING'] += 20
        
        # BULL_VOLATILE
        if above_200_ema:
            scores['BULL_VOLATILE'] += 20
        if vix_medium or vix_high:
            scores['BULL_VOLATILE'] += 25
        if fii_positive or fii_neutral:
            scores['BULL_VOLATILE'] += 15
        
        # SIDEWAYS
        if ema_buffer < 0.02:
            scores['SIDEWAYS'] += 30
        if vix_medium:
            scores['SIDEWAYS'] += 20
        if fii_neutral:
            scores['SIDEWAYS'] += 20
        
        # BEAR_VOLATILE
        if not above_200_ema:
            scores['BEAR_VOLATILE'] += 20
        if vix_high:
            scores['BEAR_VOLATILE'] += 30
        if fii_negative:
            scores['BEAR_VOLATILE'] += 20
        
        # BEAR_TRENDING
        if not above_200_ema and ema_buffer > 0.02:
            scores['BEAR_TRENDING'] += 30
        if vix_medium:
            scores['BEAR_TRENDING'] += 15
        if fii_negative:
            scores['BEAR_TRENDING'] += 25
        
        # Normalize to probabilities
        total = sum(scores.values()) + 1e-6
        probabilities = {regime: score / total for regime, score in scores.items()}
        
        # Get highest probability regime
        current_regime = max(probabilities, key=probabilities.get)
        
        self.current_regime = current_regime
        self.regime_probabilities = probabilities
        
        return current_regime, probabilities
    
    def train_hmm(self, returns: np.ndarray, n_states: int = 5):
        """
        Train Hidden Markov Model on returns data
        
        Args:
            returns: Array of daily returns
            n_states: Number of hidden states
        """
        try:
            from hmmlearn.hmm import GaussianHMM
            
            # Prepare data
            returns = returns.reshape(-1, 1)
            
            # Train HMM
            self.hmm_model = GaussianHMM(
                n_components=n_states,
                covariance_type="full",
                n_iter=1000,
                random_state=42
            )
            
            self.hmm_model.fit(returns)
            logger.info(f"HMM trained with {n_states} states")
            
        except ImportError:
            logger.warning("hmmlearn not available, using rule-based only")
        except Exception as e:
            logger.error(f"HMM training failed: {e}")
    
    def predict_hmm_regime(self, returns: np.ndarray) -> Tuple[str, Dict[str, float]]:
        """
        Predict regime using trained HMM
        
        Args:
            returns: Recent returns data
            
        Returns:
            Tuple of (regime_name, probability_dict)
        """
        if self.hmm_model is None:
            return self.current_regime or 'SIDEWAYS', {}
        
        try:
            returns = returns.reshape(-1, 1)
            
            # Get hidden state probabilities
            state_probs = self.hmm_model.predict_proba(returns)
            current_probs = state_probs[-1]  # Latest probability
            
            # Map states to regime names based on mean returns
            state_means = self.hmm_model.means_.flatten()
            state_vars = np.array([self.hmm_model.covars_[i][0][0] for i in range(len(state_means))])
            
            # Sort states by mean return
            sorted_indices = np.argsort(state_means)
            
            # Map to regime names
            regime_mapping = {
                sorted_indices[0]: 'BEAR_TRENDING',
                sorted_indices[1]: 'BEAR_VOLATILE',
                sorted_indices[2]: 'SIDEWAYS',
                sorted_indices[3]: 'BULL_VOLATILE',
                sorted_indices[4]: 'BULL_TRENDING'
            }
            
            probabilities = {
                regime_mapping.get(i, f'STATE_{i}'): prob 
                for i, prob in enumerate(current_probs)
            }
            
            current_state = self.hmm_model.predict(returns)[-1]
            current_regime = regime_mapping.get(current_state, 'SIDEWAYS')
            
            return current_regime, probabilities
            
        except Exception as e:
            logger.error(f"HMM prediction failed: {e}")
            return self.current_regime or 'SIDEWAYS', {}
    
    def get_regime_characteristics(self, regime: str) -> Dict:
        """
        Get trading characteristics for a regime
        
        Args:
            regime: Regime name
            
        Returns:
            Dictionary with trading parameters
        """
        characteristics = {
            'BULL_TRENDING': {
                'description': 'Strong uptrend with low volatility. Best for momentum strategies.',
                'recommended_strategies': ['Momentum + Delivery', 'Quality Momentum', '52W Breakout'],
                'position_size_multiplier': 1.2,
                'stop_loss_buffer': 0.8,
                'profit_target_multiplier': 1.3,
                'max_positions': 8,
                'sector_allocation': {'IT': 25, 'Banking': 20, 'Auto': 15, 'Others': 40}
            },
            'BULL_VOLATILE': {
                'description': 'Uptrend with higher volatility. Good for swing trades with wider stops.',
                'recommended_strategies': ['VWAP Reversal', 'BB Squeeze', 'FII Divergence'],
                'position_size_multiplier': 0.9,
                'stop_loss_buffer': 1.2,
                'profit_target_multiplier': 1.0,
                'max_positions': 6,
                'sector_allocation': {'IT': 20, 'Pharma': 20, 'FMCG': 20, 'Others': 40}
            },
            'SIDEWAYS': {
                'description': 'Range-bound market. Best for mean reversion and options strategies.',
                'recommended_strategies': ['Pairs Trading', 'BB Squeeze', 'VWAP Reversal'],
                'position_size_multiplier': 0.8,
                'stop_loss_buffer': 1.0,
                'profit_target_multiplier': 0.8,
                'max_positions': 5,
                'sector_allocation': {'FMCG': 25, 'Pharma': 25, 'IT': 20, 'Others': 30}
            },
            'BEAR_VOLATILE': {
                'description': 'Downtrend with high volatility. Defensive positions recommended.',
                'recommended_strategies': ['Quality Momentum', 'Small Cap Value', 'Pairs Trading'],
                'position_size_multiplier': 0.6,
                'stop_loss_buffer': 1.5,
                'profit_target_multiplier': 0.7,
                'max_positions': 4,
                'sector_allocation': {'FMCG': 30, 'Pharma': 30, 'IT': 20, 'Others': 20}
            },
            'BEAR_TRENDING': {
                'description': 'Strong downtrend. Minimize exposure, focus on hedging.',
                'recommended_strategies': ['Pairs Trading', 'Small Cap Value'],
                'position_size_multiplier': 0.4,
                'stop_loss_buffer': 2.0,
                'profit_target_multiplier': 0.5,
                'max_positions': 3,
                'sector_allocation': {'FMCG': 40, 'Pharma': 30, 'Cash': 30}
            }
        }
        
        return characteristics.get(regime, characteristics['SIDEWAYS'])
    
    def get_regime_badge_style(self, regime: str) -> Dict:
        """Get styling for regime badge"""
        styles = {
            'BULL_TRENDING': {'color': '#10B981', 'bg': '#10B98120', 'label': 'BULL TRENDING'},
            'BULL_VOLATILE': {'color': '#3B82F6', 'bg': '#3B82F620', 'label': 'BULL VOLATILE'},
            'SIDEWAYS': {'color': '#F59E0B', 'bg': '#F59E0B20', 'label': 'SIDEWAYS'},
            'BEAR_VOLATILE': {'color': '#EF4444', 'bg': '#EF444420', 'label': 'BEAR VOLATILE'},
            'BEAR_TRENDING': {'color': '#DC2626', 'bg': '#DC262620', 'label': 'BEAR TRENDING'},
        }
        return styles.get(regime, styles['SIDEWAYS'])
