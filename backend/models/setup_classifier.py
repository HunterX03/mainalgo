"""
Setup Quality Classifier using XGBoost
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
import pickle
import os

logger = logging.getLogger(__name__)


class SetupQualityClassifier:
    """
    Binary classifier for setup quality using XGBoost
    
    Predicts probability of a trade setup being successful
    based on indicator values, pattern characteristics, and market conditions.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.feature_names = [
            'rsi', 'macd_hist', 'bb_position', 'volume_ratio',
            'atr_pct', 'trend_strength', 'regime_score',
            'delivery_pct', 'oi_change_pct', 'sector_rs',
            'days_since_52w_high', 'distance_from_support',
            'gap_pct', 'prev_day_range_pct'
        ]
        self.scaler = None
        self.is_trained = False
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def prepare_features(self, setup_data: Dict) -> np.ndarray:
        """
        Prepare feature vector from setup data
        
        Args:
            setup_data: Dictionary with technical indicators and market data
            
        Returns:
            Feature array for prediction
        """
        features = []
        
        for feature_name in self.feature_names:
            value = setup_data.get(feature_name, 0)
            features.append(value if value is not None else 0)
        
        return np.array(features).reshape(1, -1)
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        validation_split: float = 0.2
    ) -> Dict:
        """
        Train the XGBoost classifier
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (1 for successful setup, 0 for failed)
            validation_split: Fraction of data for validation
            
        Returns:
            Dictionary with training metrics
        """
        try:
            import xgboost as xgb
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            
            # Scale features
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            
            # Split data
            X_train, X_val, y_train, y_val = train_test_split(
                X_scaled, y, test_size=validation_split, random_state=42, stratify=y
            )
            
            # Train XGBoost
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                objective='binary:logistic',
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )
            
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            self.is_trained = True
            
            # Calculate metrics
            y_pred = self.model.predict(X_val)
            y_prob = self.model.predict_proba(X_val)[:, 1]
            
            metrics = {
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred),
                'recall': recall_score(y_val, y_pred),
                'f1_score': f1_score(y_val, y_pred),
                'feature_importance': dict(zip(self.feature_names, self.model.feature_importances_)),
                'n_train_samples': len(X_train),
                'n_val_samples': len(X_val)
            }
            
            logger.info(f"Model trained. Accuracy: {metrics['accuracy']:.2%}")
            return metrics
            
        except ImportError as e:
            logger.error(f"Required library not available: {e}")
            return {}
        except Exception as e:
            logger.error(f"Training failed: {e}")
            return {}
    
    def predict(self, setup_data: Dict) -> Tuple[float, str]:
        """
        Predict setup quality
        
        Args:
            setup_data: Dictionary with technical indicators
            
        Returns:
            Tuple of (probability, quality_label)
        """
        if not self.is_trained:
            # Return mock prediction
            return self._mock_predict(setup_data)
        
        try:
            features = self.prepare_features(setup_data)
            features_scaled = self.scaler.transform(features)
            
            probability = self.model.predict_proba(features_scaled)[0, 1]
            
            if probability >= 0.8:
                label = 'HIGH'
            elif probability >= 0.65:
                label = 'MEDIUM'
            else:
                label = 'LOW'
            
            return probability, label
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return self._mock_predict(setup_data)
    
    def _mock_predict(self, setup_data: Dict) -> Tuple[float, str]:
        """Generate mock prediction when model not trained"""
        # Simple rule-based scoring
        score = 0.5
        
        rsi = setup_data.get('rsi', 50)
        if 40 <= rsi <= 60:
            score += 0.1
        elif rsi < 30 or rsi > 70:
            score += 0.05  # Oversold/overbought can be good
        
        volume_ratio = setup_data.get('volume_ratio', 1.0)
        if volume_ratio > 1.5:
            score += 0.1
        
        delivery_pct = setup_data.get('delivery_pct', 50)
        if delivery_pct > 60:
            score += 0.1
        
        trend_strength = setup_data.get('trend_strength', 0)
        if trend_strength > 0.5:
            score += 0.1
        
        regime_score = setup_data.get('regime_score', 0.5)
        score += regime_score * 0.1
        
        # Add some randomness
        score += np.random.uniform(-0.05, 0.05)
        
        probability = min(0.95, max(0.3, score))
        
        if probability >= 0.8:
            label = 'HIGH'
        elif probability >= 0.65:
            label = 'MEDIUM'
        else:
            label = 'LOW'
        
        return round(probability, 3), label
    
    def save_model(self, path: str):
        """Save trained model to file"""
        if self.is_trained:
            with open(path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'scaler': self.scaler,
                    'feature_names': self.feature_names
                }, f)
            logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load trained model from file"""
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                self.feature_names = data['feature_names']
                self.is_trained = True
            logger.info(f"Model loaded from {path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
    
    def generate_training_data(self, n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic training data for demonstration
        
        In production, this should be replaced with historical trade data
        """
        np.random.seed(42)
        
        # Generate features
        X = np.zeros((n_samples, len(self.feature_names)))
        
        # RSI
        X[:, 0] = np.random.uniform(20, 80, n_samples)
        
        # MACD histogram
        X[:, 1] = np.random.uniform(-5, 5, n_samples)
        
        # Bollinger Band position (0 to 1)
        X[:, 2] = np.random.uniform(0, 1, n_samples)
        
        # Volume ratio
        X[:, 3] = np.random.uniform(0.5, 3, n_samples)
        
        # ATR %
        X[:, 4] = np.random.uniform(1, 5, n_samples)
        
        # Trend strength
        X[:, 5] = np.random.uniform(-1, 1, n_samples)
        
        # Regime score
        X[:, 6] = np.random.uniform(0, 1, n_samples)
        
        # Delivery %
        X[:, 7] = np.random.uniform(30, 80, n_samples)
        
        # OI change %
        X[:, 8] = np.random.uniform(-30, 50, n_samples)
        
        # Sector RS
        X[:, 9] = np.random.uniform(-2, 2, n_samples)
        
        # Days since 52w high
        X[:, 10] = np.random.uniform(0, 250, n_samples)
        
        # Distance from support
        X[:, 11] = np.random.uniform(0, 20, n_samples)
        
        # Gap %
        X[:, 12] = np.random.uniform(-3, 5, n_samples)
        
        # Previous day range %
        X[:, 13] = np.random.uniform(1, 5, n_samples)
        
        # Generate labels based on feature combinations
        y = np.zeros(n_samples)
        
        for i in range(n_samples):
            score = 0
            
            # Good RSI levels
            if 40 <= X[i, 0] <= 60:
                score += 1
            
            # Positive MACD
            if X[i, 1] > 0:
                score += 1
            
            # High volume
            if X[i, 3] > 1.5:
                score += 1
            
            # Strong trend
            if X[i, 5] > 0.3:
                score += 1
            
            # Good regime
            if X[i, 6] > 0.5:
                score += 1
            
            # High delivery
            if X[i, 7] > 55:
                score += 1
            
            # Positive OI change
            if X[i, 8] > 10:
                score += 1
            
            # Near 52w high (momentum)
            if X[i, 10] < 30:
                score += 1
            
            # Probability of success based on score
            prob = score / 8 + np.random.uniform(-0.15, 0.15)
            y[i] = 1 if np.random.random() < prob else 0
        
        return X, y
