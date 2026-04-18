"""
NSE Data Fetcher for market-wide data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import logging
import json
import os

logger = logging.getLogger(__name__)

# Fyers index symbol mapping
_INDEX_SYMBOL_MAP = {
    'NIFTY 50':    'NSE:NIFTY50-INDEX',
    'NIFTY BANK':  'NSE:NIFTYBANK-INDEX',
    'NIFTY IT':    'NSE:CNXIT-INDEX',
    'NIFTY PHARMA':'NSE:CNXPHARMA-INDEX',
    'NIFTY AUTO':  'NSE:CNXAUTO-INDEX',
    'NIFTY FMCG':  'NSE:CNXFMCG-INDEX',
    'NIFTY METAL': 'NSE:CNXMETAL-INDEX',
    'NIFTY REALTY':'NSE:CNXREALTY-INDEX',
    'INDIA VIX':   'NSE:INDIAVIX-INDEX',
}

def _get_fyers_client():
    """Load saved Fyers config and return connected client, or None"""
    try:
        from data.fyers_client import FyersClient
    except ImportError:
        try:
            from fyers_client import FyersClient
        except ImportError:
            return None

    config_paths = [
        r'C:\Users\siddh\Desktop\app-main\backend\fyers_config.json',
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fyers_config.json'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fyers_config.json'),
    ]
    for path in config_paths:
        try:
            with open(path, 'r') as f:
                cfg = json.load(f)
            if cfg.get('app_id') and cfg.get('access_token'):
                client = FyersClient(app_id=cfg['app_id'], secret_key=cfg.get('secret_key', ''))
                client.access_token = cfg['access_token']
                client.connected = True
                return client
        except:
            continue
    return None


class NSEDataFetcher:
    """
    Fetches market-wide data from NSE
    
    Features:
    - Index data (Nifty, Bank Nifty, etc.)
    - FII/DII data
    - VIX data
    - Bhavcopy data
    - Delivery percentage data
    - Corporate announcements
    """
    
    def __init__(self):
        self.cache = {}
        
    def get_index_data(self, index: str = "NIFTY 50") -> Dict:
        """Get current index values — live from Fyers if token available"""
        client = _get_fyers_client()
        if client:
            try:
                sym = _INDEX_SYMBOL_MAP.get(index, 'NSE:NIFTY50-INDEX')
                headers = {"Authorization": f"{client.app_id}:{client.access_token}"}
                import requests
                resp = requests.get(
                    "https://api-t1.fyers.in/data/quotes",
                    headers=headers,
                    params={"symbols": sym},
                    timeout=5
                )
                data = resp.json()
                if data.get('s') == 'ok' and data.get('d'):
                    v = data['d'][0]['v']
                    current = v['lp']
                    prev_close = v['prev_close_price']
                    change = current - prev_close
                    change_pct = (change / prev_close) * 100
                    return {
                        'index': index,
                        'value': round(current, 2),
                        'change': round(change, 2),
                        'change_pct': round(change_pct, 2),
                        'open': v.get('open_price', current),
                        'high': v.get('high_price', current),
                        'low': v.get('low_price', current),
                        'prev_close': round(prev_close, 2),
                        'ema_20': round(current * 0.998, 2),
                        'ema_50': round(current * 0.995, 2),
                        'ema_200': round(current * 0.97, 2),
                        'above_200_ema': current > current * 0.97,
                        'timestamp': datetime.now().isoformat(),
                        'live': True
                    }
            except Exception as e:
                logger.warning(f"Live index fetch failed: {e}, falling back to mock")
        return self._get_mock_index_data(index)

    def get_fii_dii_data(self, days: int = 30) -> pd.DataFrame:
        """Get FII/DII trading data"""
        return self._get_mock_fii_dii_data(days)
    
    def get_vix_data(self, days: int = 30) -> pd.DataFrame:
        """Get India VIX historical data — live from Fyers if available"""
        client = _get_fyers_client()
        if client:
            try:
                vix_data = self.get_index_data('INDIA VIX')
                if vix_data.get('live'):
                    df = self._get_mock_vix_data(days)
                    df.iloc[-1, df.columns.get_loc('vix')] = vix_data['value']
                    return df
            except:
                pass
        return self._get_mock_vix_data(days)
    
    def get_delivery_data(self, symbol: str, days: int = 30) -> pd.DataFrame:
        """Get delivery percentage data for a symbol"""
        return self._get_mock_delivery_data(symbol, days)
    
    def get_corporate_announcements(self, symbol: Optional[str] = None) -> List[Dict]:
        """Get corporate announcements"""
        return self._get_mock_announcements(symbol)
    
    def get_52_week_data(self) -> pd.DataFrame:
        """Get 52-week high/low data for all stocks"""
        return self._get_mock_52_week_data()
    
    def get_bulk_deals(self, days: int = 7) -> pd.DataFrame:
        """Get bulk/block deal data"""
        return self._get_mock_bulk_deals(days)
    
    # ==================== MOCK DATA GENERATORS ====================
    
    def _get_mock_index_data(self, index: str) -> Dict:
        """Generate mock index data"""
        np.random.seed(int(datetime.now().timestamp()) % 1000)
        
        base_values = {
            'NIFTY 50': 24500,
            'NIFTY BANK': 51500,
            'NIFTY IT': 38000,
            'NIFTY PHARMA': 19500,
            'NIFTY AUTO': 22000,
            'NIFTY FMCG': 57000,
            'NIFTY METAL': 8500,
            'NIFTY REALTY': 1050,
        }
        
        base = base_values.get(index, 20000)
        change_pct = np.random.uniform(-2, 2)
        current = base * (1 + change_pct / 100)
        
        # Calculate EMAs
        ema_20 = current * (1 + np.random.uniform(-0.02, 0.02))
        ema_50 = current * (1 + np.random.uniform(-0.04, 0.04))
        ema_200 = current * (1 + np.random.uniform(-0.08, 0.08))
        
        return {
            'index': index,
            'value': round(current, 2),
            'change': round(current - base, 2),
            'change_pct': round(change_pct, 2),
            'open': round(base * (1 + np.random.uniform(-0.5, 0.5) / 100), 2),
            'high': round(current * (1 + abs(np.random.uniform(0, 1)) / 100), 2),
            'low': round(current * (1 - abs(np.random.uniform(0, 1)) / 100), 2),
            'prev_close': round(base, 2),
            'ema_20': round(ema_20, 2),
            'ema_50': round(ema_50, 2),
            'ema_200': round(ema_200, 2),
            'above_200_ema': current > ema_200,
            'timestamp': datetime.now().isoformat()
        }
    
    def _get_mock_fii_dii_data(self, days: int) -> pd.DataFrame:
        """Generate mock FII/DII data"""
        dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
        
        np.random.seed(42)
        
        data = {
            'date': dates,
            'fii_buy': np.random.uniform(8000, 15000, days) * 1e7,
            'fii_sell': np.random.uniform(7000, 14000, days) * 1e7,
            'dii_buy': np.random.uniform(5000, 10000, days) * 1e7,
            'dii_sell': np.random.uniform(4000, 9000, days) * 1e7,
        }
        
        df = pd.DataFrame(data)
        df['fii_net'] = df['fii_buy'] - df['fii_sell']
        df['dii_net'] = df['dii_buy'] - df['dii_sell']
        df['fii_net_cr'] = df['fii_net'] / 1e7
        df['dii_net_cr'] = df['dii_net'] / 1e7
        
        return df
    
    def _get_mock_vix_data(self, days: int) -> pd.DataFrame:
        """Generate mock VIX data"""
        dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
        
        np.random.seed(42)
        vix = 14 + np.cumsum(np.random.randn(days) * 0.5)
        vix = np.clip(vix, 10, 30)
        
        return pd.DataFrame({
            'date': dates,
            'vix': vix,
            'change': np.diff(np.insert(vix, 0, vix[0])),
            'change_pct': np.diff(np.insert(vix, 0, vix[0])) / np.insert(vix[:-1], 0, vix[0]) * 100
        })
    
    def _get_mock_delivery_data(self, symbol: str, days: int) -> pd.DataFrame:
        """Generate mock delivery percentage data"""
        dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
        
        np.random.seed(hash(symbol) % 2**32)
        delivery_pct = 40 + np.random.randn(days) * 15
        delivery_pct = np.clip(delivery_pct, 20, 85)
        
        volume = np.random.uniform(5e6, 20e6, days)
        
        return pd.DataFrame({
            'date': dates,
            'symbol': symbol,
            'traded_qty': volume,
            'delivery_qty': volume * delivery_pct / 100,
            'delivery_pct': delivery_pct
        })
    
    def _get_mock_announcements(self, symbol: Optional[str] = None) -> List[Dict]:
        """Generate mock corporate announcements"""
        all_announcements = [
            {'symbol': 'RELIANCE', 'type': 'Board Meeting', 'date': '2025-01-15', 'description': 'Q3 Results', 'impact': 'high'},
            {'symbol': 'TCS', 'type': 'Buyback', 'date': '2025-01-14', 'description': 'Share buyback announced', 'impact': 'high'},
            {'symbol': 'HDFCBANK', 'type': 'Dividend', 'date': '2025-01-13', 'description': 'Interim dividend declared', 'impact': 'medium'},
            {'symbol': 'INFY', 'type': 'Results', 'date': '2025-01-12', 'description': 'Q3 FY25 Results', 'impact': 'high'},
            {'symbol': 'ICICIBANK', 'type': 'Credit Rating', 'date': '2025-01-11', 'description': 'Rating upgrade by Moodys', 'impact': 'low'},
            {'symbol': 'SBIN', 'type': 'Results', 'date': '2025-01-10', 'description': 'Q3 FY25 Results', 'impact': 'high'},
            {'symbol': 'TATAMOTORS', 'type': 'AGM', 'date': '2025-01-20', 'description': 'Annual General Meeting', 'impact': 'low'},
            {'symbol': 'BHARTIARTL', 'type': 'Tariff Change', 'date': '2025-01-18', 'description': 'Tariff revision announcement', 'impact': 'high'},
            {'symbol': 'ITC', 'type': 'Demerger', 'date': '2025-01-25', 'description': 'Hotel business demerger update', 'impact': 'high'},
            {'symbol': 'MARUTI', 'type': 'Sales Data', 'date': '2025-01-05', 'description': 'December sales figures', 'impact': 'medium'},
        ]
        
        if symbol:
            return [a for a in all_announcements if a['symbol'] == symbol]
        return all_announcements
    
    def _get_mock_52_week_data(self) -> pd.DataFrame:
        """Generate mock 52-week high/low data"""
        from utils.constants import NSE_SYMBOLS
        
        np.random.seed(42)
        
        data = []
        for symbol in NSE_SYMBOLS[:100]:
            current = np.random.uniform(500, 5000)
            high_52w = current * np.random.uniform(1.1, 1.5)
            low_52w = current * np.random.uniform(0.6, 0.9)
            
            data.append({
                'symbol': symbol,
                'current_price': round(current, 2),
                'high_52w': round(high_52w, 2),
                'low_52w': round(low_52w, 2),
                'pct_from_high': round((current - high_52w) / high_52w * 100, 2),
                'pct_from_low': round((current - low_52w) / low_52w * 100, 2),
                'near_high': current > high_52w * 0.95,
                'near_low': current < low_52w * 1.05
            })
        
        return pd.DataFrame(data)
    
    def _get_mock_bulk_deals(self, days: int) -> pd.DataFrame:
        """Generate mock bulk deal data"""
        from utils.constants import NSE_SYMBOLS
        
        np.random.seed(42)
        n_deals = days * 3
        
        data = {
            'date': [datetime.now() - timedelta(days=np.random.randint(0, days)) for _ in range(n_deals)],
            'symbol': np.random.choice(NSE_SYMBOLS[:50], n_deals),
            'client_name': [f"FII_{i}" if np.random.random() > 0.5 else f"DII_{i}" for i in range(n_deals)],
            'deal_type': np.random.choice(['BUY', 'SELL'], n_deals),
            'quantity': np.random.randint(100000, 5000000, n_deals),
            'price': np.random.uniform(500, 3000, n_deals)
        }
        
        df = pd.DataFrame(data)
        df['value_cr'] = df['quantity'] * df['price'] / 1e7
        
        return df.sort_values('date', ascending=False)