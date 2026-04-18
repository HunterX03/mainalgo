"""
FinBERT Sentiment Analyzer for Financial News
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
import logging
import re

logger = logging.getLogger(__name__)


class SentimentAnalyzer:
    """
    Financial sentiment analysis using FinBERT
    
    Note: For full FinBERT functionality, install transformers and torch:
    pip install transformers torch
    
    Falls back to rule-based sentiment when FinBERT not available.
    """
    
    def __init__(self, use_finbert: bool = True):
        self.model = None
        self.tokenizer = None
        self.use_finbert = use_finbert
        self.finbert_available = False
        
        if use_finbert:
            self._load_finbert()
        
        # Rule-based sentiment words
        self.positive_words = [
            'growth', 'profit', 'beat', 'surge', 'rally', 'upgrade', 'bullish',
            'record', 'expansion', 'dividend', 'buyback', 'outperform', 'strong',
            'positive', 'gains', 'higher', 'increase', 'improve', 'recovery',
            'breakthrough', 'success', 'optimistic', 'exceed', 'robust'
        ]
        
        self.negative_words = [
            'loss', 'decline', 'fall', 'crash', 'downgrade', 'bearish', 'miss',
            'cut', 'layoff', 'default', 'bankruptcy', 'weak', 'negative',
            'drop', 'lower', 'decrease', 'concern', 'risk', 'slowdown',
            'warning', 'failure', 'pessimistic', 'underperform', 'struggle'
        ]
    
    def _load_finbert(self):
        """Load FinBERT model"""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch
            
            model_name = "ProsusAI/finbert"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.finbert_available = True
            logger.info("FinBERT model loaded successfully")
            
        except ImportError:
            logger.warning("transformers/torch not available. Using rule-based sentiment.")
            self.finbert_available = False
        except Exception as e:
            logger.error(f"Failed to load FinBERT: {e}")
            self.finbert_available = False
    
    def analyze_text(self, text: str) -> Dict:
        """
        Analyze sentiment of a single text
        
        Args:
            text: Financial news text
            
        Returns:
            Dictionary with sentiment score and label
        """
        if self.finbert_available:
            return self._analyze_with_finbert(text)
        else:
            return self._analyze_rule_based(text)
    
    def _analyze_with_finbert(self, text: str) -> Dict:
        """Analyze using FinBERT model"""
        try:
            import torch
            
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            probs = probs.numpy()[0]
            
            # FinBERT outputs: positive, negative, neutral
            labels = ['positive', 'negative', 'neutral']
            sentiment_idx = np.argmax(probs)
            
            # Calculate composite score (-1 to 1)
            score = probs[0] - probs[1]  # positive - negative
            
            return {
                'text': text[:100] + '...' if len(text) > 100 else text,
                'sentiment': labels[sentiment_idx],
                'score': round(float(score), 3),
                'probabilities': {
                    'positive': round(float(probs[0]), 3),
                    'negative': round(float(probs[1]), 3),
                    'neutral': round(float(probs[2]), 3)
                },
                'method': 'finbert'
            }
            
        except Exception as e:
            logger.error(f"FinBERT analysis failed: {e}")
            return self._analyze_rule_based(text)
    
    def _analyze_rule_based(self, text: str) -> Dict:
        """Analyze using rule-based approach"""
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        positive_count = sum(1 for w in words if w in self.positive_words)
        negative_count = sum(1 for w in words if w in self.negative_words)
        total_sentiment_words = positive_count + negative_count
        
        if total_sentiment_words == 0:
            score = 0
            sentiment = 'neutral'
        else:
            score = (positive_count - negative_count) / total_sentiment_words
            
            if score > 0.2:
                sentiment = 'positive'
            elif score < -0.2:
                sentiment = 'negative'
            else:
                sentiment = 'neutral'
        
        return {
            'text': text[:100] + '...' if len(text) > 100 else text,
            'sentiment': sentiment,
            'score': round(score, 3),
            'probabilities': {
                'positive': round(max(0, score), 3),
                'negative': round(max(0, -score), 3),
                'neutral': round(1 - abs(score), 3)
            },
            'positive_words': positive_count,
            'negative_words': negative_count,
            'method': 'rule_based'
        }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict]:
        """Analyze multiple texts"""
        return [self.analyze_text(text) for text in texts]
    
    def analyze_news_feed(self, news_items: List[Dict]) -> pd.DataFrame:
        """
        Analyze a news feed with headlines
        
        Args:
            news_items: List of dicts with 'headline', 'source', 'stocks' keys
            
        Returns:
            DataFrame with sentiment analysis results
        """
        results = []
        
        for item in news_items:
            headline = item.get('headline', '')
            sentiment = self.analyze_text(headline)
            
            results.append({
                'headline': headline,
                'source': item.get('source', 'Unknown'),
                'stocks': item.get('stocks', []),
                'sentiment': sentiment['sentiment'],
                'score': sentiment['score'],
                'timestamp': item.get('timestamp', datetime.now().isoformat())
            })
        
        return pd.DataFrame(results)
    
    def get_stock_sentiment(
        self,
        news_df: pd.DataFrame,
        symbol: str
    ) -> Dict:
        """
        Get aggregated sentiment for a specific stock
        
        Args:
            news_df: DataFrame with analyzed news
            symbol: Stock symbol
            
        Returns:
            Aggregated sentiment for the stock
        """
        # Filter news for this stock
        stock_news = news_df[news_df['stocks'].apply(lambda x: symbol in x if isinstance(x, list) else False)]
        
        if len(stock_news) == 0:
            return {
                'symbol': symbol,
                'avg_sentiment': 0,
                'sentiment_label': 'neutral',
                'news_count': 0,
                'positive_count': 0,
                'negative_count': 0
            }
        
        avg_score = stock_news['score'].mean()
        
        if avg_score > 0.2:
            label = 'bullish'
        elif avg_score < -0.2:
            label = 'bearish'
        else:
            label = 'neutral'
        
        return {
            'symbol': symbol,
            'avg_sentiment': round(avg_score, 3),
            'sentiment_label': label,
            'news_count': len(stock_news),
            'positive_count': len(stock_news[stock_news['sentiment'] == 'positive']),
            'negative_count': len(stock_news[stock_news['sentiment'] == 'negative'])
        }
    
    def generate_mock_news(self, n_items: int = 10) -> List[Dict]:
        """Generate mock news items for testing"""
        from utils.constants import FNO_STOCKS
        
        templates = [
            ("{stock} reports {adj} Q3 results, {metric} {direction} by {pct}%", ['strong', 'weak']),
            ("{stock} announces ₹{amount} Cr {action} plan", ['expansion', 'cost-cutting']),
            ("Analysts {action} {stock} after {event}", ['upgrade', 'downgrade']),
            ("{stock} {direction} {pct}% on {reason}", ['surges', 'falls']),
            ("FIIs {action} {stock} worth ₹{amount} Cr", ['accumulate', 'sell']),
        ]
        
        news_items = []
        np.random.seed(int(datetime.now().timestamp()) % 1000)
        
        for _ in range(n_items):
            stock = np.random.choice(FNO_STOCKS[:30])
            template, options = templates[np.random.randint(0, len(templates))]
            
            adj = np.random.choice(options)
            direction = np.random.choice(['up', 'down'])
            pct = np.random.randint(2, 15)
            amount = np.random.randint(100, 5000)
            
            headline = template.format(
                stock=stock,
                adj=adj,
                metric='revenue',
                direction=direction,
                pct=pct,
                amount=amount,
                action=np.random.choice(options),
                event='earnings',
                reason='sector momentum'
            )
            
            news_items.append({
                'headline': headline,
                'source': np.random.choice(['ET', 'Mint', 'BS', 'Reuters', 'CNBC']),
                'stocks': [stock],
                'timestamp': datetime.now().isoformat()
            })
        
        return news_items
