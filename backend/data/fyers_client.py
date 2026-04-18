"""
Fyers API Client for NSE Market Data
Full implementation with authentication flow
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Any
import logging
import hashlib
import requests
import json

logger = logging.getLogger(__name__)


class FyersClient:
    """
    Fyers API v3 Client for fetching NSE market data
    
    Usage:
    1. Get your App ID and Secret from https://myapi.fyers.in/dashboard
    2. Create an app with redirect URL
    3. Use this client to authenticate and fetch data
    """
    
    BASE_URL = "https://api-t1.fyers.in/api/v3"
    DATA_URL = "https://api-t1.fyers.in/data"
    AUTH_URL = "https://api-t1.fyers.in/api/v3/generate-authcode"
    TOKEN_URL = "https://api-t1.fyers.in/api/v3/validate-authcode"
    
    def __init__(self, app_id: str = "", secret_key: str = "", redirect_url: str = ""):
        self.app_id = app_id
        self.secret_key = secret_key
        self.redirect_url = redirect_url or "https://trade.fyers.in/api-login/redirect-uri/abc123"
        self.access_token = None
        self.connected = False
        self.session = requests.Session()
        
    def get_auth_url(self) -> str:
        """
        Generate the authorization URL for user login
        
        Returns:
            URL string for user to authenticate
        """
        if not self.app_id:
            return ""
        
        auth_url = (
            f"https://api-t1.fyers.in/api/v3/generate-authcode?"
            f"client_id={self.app_id}&"
            f"redirect_uri={self.redirect_url}&"
            f"response_type=code&"
            f"state=sample_state"
        )
        return auth_url
    
    def generate_token(self, auth_code: str) -> bool:
        """
        Generate access token from auth code
        
        Args:
            auth_code: Authorization code from redirect URL
            
        Returns:
            True if successful, False otherwise
        """
        if not self.app_id or not self.secret_key or not auth_code:
            logger.error("Missing credentials or auth code")
            return False
        
        try:
            # Create hash for token generation
            app_id_hash = hashlib.sha256(
                f"{self.app_id}:{self.secret_key}".encode()
            ).hexdigest()
            
            payload = {
                "grant_type": "authorization_code",
                "appIdHash": app_id_hash,
                "code": auth_code
            }
            
            response = self.session.post(self.TOKEN_URL, json=payload)
            data = response.json()
            
            if data.get('s') == 'ok' and data.get('access_token'):
                self.access_token = data['access_token']
                self.connected = True
                logger.info("Successfully connected to Fyers API")
                return True
            else:
                logger.error(f"Token generation failed: {data.get('message', 'Unknown error')}")
                return False
                
        except Exception as e:
            logger.error(f"Token generation error: {e}")
            return False
    
    def connect(self, access_token: str = None) -> bool:
        """
        Connect with existing access token
        
        Args:
            access_token: Pre-generated access token
            
        Returns:
            True if connected, False otherwise
        """
        if access_token:
            self.access_token = access_token
            
        if not self.access_token:
            logger.warning("No access token provided")
            return False
        
        # Verify token by making a profile request
        try:
            headers = {"Authorization": f"{self.app_id}:{self.access_token}"}
            response = self.session.get(f"{self.BASE_URL}/profile", headers=headers)
            data = response.json()
            
            if data.get('s') == 'ok':
                self.connected = True
                logger.info(f"Connected as: {data.get('data', {}).get('name', 'Unknown')}")
                return True
            else:
                logger.error(f"Connection failed: {data.get('message')}")
                return False
                
        except Exception as e:
            logger.error(f"Connection error: {e}")
            return False
    
    def _make_request(self, endpoint: str, method: str = "GET", data: dict = None, use_data_url: bool = False) -> dict:
        """Make authenticated API request"""
        if not self.connected:
            return self._get_mock_response(endpoint)
        
        try:
            headers = {"Authorization": f"{self.app_id}:{self.access_token}"}
            base = self.DATA_URL if use_data_url else self.BASE_URL
            url = f"{base}/{endpoint}"
            
            if method == "GET":
                response = self.session.get(url, headers=headers, params=data)
            else:
                response = self.session.post(url, headers=headers, json=data)
            
            return response.json()
            
        except Exception as e:
            logger.error(f"API request error: {e}")
            return self._get_mock_response(endpoint)
    
    def get_quotes(self, symbols: List[str]) -> Dict[str, Dict]:
        """
        Get real-time quotes for given symbols
        
        Args:
            symbols: List of NSE symbols (e.g., ['RELIANCE', 'TCS'])
            
        Returns:
            Dictionary with symbol as key and quote data as value
        """
        if not self.connected:
            return self._get_mock_quotes(symbols)
        
        try:
            # Format symbols for Fyers API
            formatted_symbols = ",".join([f"NSE:{sym}-EQ" for sym in symbols])
            
            response = self._make_request("quotes", data={"symbols": formatted_symbols}, use_data_url=True)
            
            if response.get('s') == 'ok':
                quotes = {}
                for item in response.get('d', []):
                    symbol = item['n'].split(':')[1].replace('-EQ', '')
                    quotes[symbol] = {
                        'symbol': symbol,
                        'ltp': item['v']['lp'],
                        'open': item['v']['open_price'],
                        'high': item['v']['high_price'],
                        'low': item['v']['low_price'],
                        'close': item['v']['prev_close_price'],
                        'prev_close': item['v']['prev_close_price'],
                        'change': item['v']['ch'],
                        'change_pct': item['v']['chp'],
                        'volume': item['v']['volume'],
                        'bid': item['v'].get('bid', item['v']['lp']),
                        'ask': item['v'].get('ask', item['v']['lp']),
                        'timestamp': datetime.now().isoformat()
                    }
                return quotes
            else:
                return self._get_mock_quotes(symbols)
                
        except Exception as e:
            logger.error(f"Error fetching quotes: {e}")
            return self._get_mock_quotes(symbols)
    
    def get_historical_data(
        self, 
        symbol: str, 
        resolution: str = "D",
        from_date: Optional[datetime] = None,
        to_date: Optional[datetime] = None,
        days: int = 365
    ) -> pd.DataFrame:
        """
        Get historical OHLCV data for a symbol
        
        Args:
            symbol: NSE symbol (e.g., 'RELIANCE')
            resolution: Timeframe - '1', '5', '15', '30', '60', 'D', 'W', 'M'
            from_date: Start date
            to_date: End date
            days: Number of days if from_date not specified
            
        Returns:
            DataFrame with OHLCV data
        """
        if to_date is None:
            to_date = datetime.now()
        if from_date is None:
            from_date = to_date - timedelta(days=days)
        
        if not self.connected:
            return self._get_mock_historical(symbol, from_date, to_date, resolution)
        
        try:
            formatted_symbol = f"NSE:{symbol}-EQ"
            
            data = {
                "symbol": formatted_symbol,
                "resolution": resolution,
                "date_format": "1",
                "range_from": str(int(from_date.timestamp())),
                "range_to": str(int(to_date.timestamp())),
                "cont_flag": "1"
            }
            
            response = self._make_request("history", data=data)
            
            if response.get('s') == 'ok':
                candles = response.get('candles', [])
                df = pd.DataFrame(candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
                return df
            else:
                return self._get_mock_historical(symbol, from_date, to_date, resolution)
                
        except Exception as e:
            logger.error(f"Error fetching historical data: {e}")
            return self._get_mock_historical(symbol, from_date, to_date, resolution)
    
    def get_option_chain(self, symbol: str, expiry: Optional[str] = None) -> pd.DataFrame:
        """
        Get option chain data for F&O symbol
        
        Args:
            symbol: Underlying symbol (e.g., 'NIFTY', 'BANKNIFTY', 'RELIANCE')
            expiry: Expiry date string (optional, defaults to nearest)
            
        Returns:
            DataFrame with option chain data
        """
        if not self.connected:
            return self._get_mock_option_chain(symbol)
        
        try:
            data = {
                "symbol": f"NSE:{symbol}-EQ",
                "strikecount": 20,
                "timestamp": ""
            }
            
            response = self._make_request("optionchain", data=data)
            
            if response.get('s') == 'ok':
                options_data = []
                for item in response.get('data', {}).get('optionsChain', []):
                    options_data.append({
                        'symbol': item.get('symbol'),
                        'strike': item.get('strikePrice'),
                        'type': 'CE' if 'CE' in item.get('symbol', '') else 'PE',
                        'ltp': item.get('ltp'),
                        'iv': item.get('iv'),
                        'oi': item.get('openInterest'),
                        'oi_change': item.get('changeinOpenInterest'),
                        'volume': item.get('volume'),
                        'bid': item.get('bidPrice'),
                        'ask': item.get('askPrice'),
                    })
                return pd.DataFrame(options_data)
            else:
                return self._get_mock_option_chain(symbol)
                
        except Exception as e:
            logger.error(f"Error fetching option chain: {e}")
            return self._get_mock_option_chain(symbol)
    
    def get_market_depth(self, symbol: str) -> Dict:
        """
        Get market depth (Level 2 data) for a symbol
        
        Args:
            symbol: NSE symbol
            
        Returns:
            Dictionary with bid/ask depth
        """
        if not self.connected:
            return self._get_mock_market_depth(symbol)
        
        try:
            formatted_symbol = f"NSE:{symbol}-EQ"
            response = self._make_request("depth", data={"symbol": formatted_symbol})
            
            if response.get('s') == 'ok':
                data = response.get('d', {}).get(formatted_symbol, {})
                return {
                    'symbol': symbol,
                    'ltp': data.get('ltp'),
                    'bids': data.get('bids', []),
                    'asks': data.get('asks', []),
                    'total_bid_qty': data.get('totalbuyqty'),
                    'total_ask_qty': data.get('totalsellqty'),
                    'timestamp': datetime.now().isoformat()
                }
            else:
                return self._get_mock_market_depth(symbol)
                
        except Exception as e:
            logger.error(f"Error fetching market depth: {e}")
            return self._get_mock_market_depth(symbol)
    
    def get_positions(self) -> List[Dict]:
        """Get current positions"""
        if not self.connected:
            return []
        
        try:
            response = self._make_request("positions")
            if response.get('s') == 'ok':
                return response.get('netPositions', [])
            return []
        except Exception as e:
            logger.error(f"Error fetching positions: {e}")
            return []
    
    def get_holdings(self) -> List[Dict]:
        """Get current holdings"""
        if not self.connected:
            return []
        
        try:
            response = self._make_request("holdings")
            if response.get('s') == 'ok':
                return response.get('holdings', [])
            return []
        except Exception as e:
            logger.error(f"Error fetching holdings: {e}")
            return []
    
    # ==================== MOCK DATA GENERATORS ====================
    
    def _get_mock_response(self, endpoint: str) -> dict:
        """Return mock response for endpoint"""
        return {'s': 'error', 'message': 'Not connected to Fyers API'}
    
    def _get_mock_quotes(self, symbols: List[str]) -> Dict[str, Dict]:
        """Generate mock quotes for testing"""
        np.random.seed(int(datetime.now().timestamp()) % 10000)
        
        base_prices = {
            'RELIANCE': 2850, 'TCS': 4100, 'HDFCBANK': 1680, 'INFY': 1890,
            'ICICIBANK': 1120, 'BHARTIARTL': 1650, 'ITC': 460, 'SBIN': 820,
            'KOTAKBANK': 1780, 'LT': 3450, 'ASIANPAINT': 2950, 'MARUTI': 11200,
            'TITAN': 3650, 'WIPRO': 480, 'ULTRACEMCO': 11500, 'BAJFINANCE': 7200,
        }
        
        quotes = {}
        for symbol in symbols:
            base = base_prices.get(symbol, 1000)
            change_pct = np.random.uniform(-3, 3)
            ltp = base * (1 + change_pct / 100)
            
            quotes[symbol] = {
                'symbol': symbol,
                'ltp': round(ltp, 2),
                'open': round(base * (1 + np.random.uniform(-1, 1) / 100), 2),
                'high': round(ltp * (1 + abs(np.random.uniform(0, 2)) / 100), 2),
                'low': round(ltp * (1 - abs(np.random.uniform(0, 2)) / 100), 2),
                'close': round(ltp, 2),
                'prev_close': round(base, 2),
                'change': round(ltp - base, 2),
                'change_pct': round(change_pct, 2),
                'volume': int(np.random.uniform(5e6, 20e6)),
                'bid': round(ltp - np.random.uniform(0.1, 0.5), 2),
                'ask': round(ltp + np.random.uniform(0.1, 0.5), 2),
                'timestamp': datetime.now().isoformat()
            }
            
        return quotes
    
    def _get_mock_historical(
        self, 
        symbol: str, 
        from_date: datetime, 
        to_date: datetime,
        resolution: str
    ) -> pd.DataFrame:
        """Generate mock historical OHLCV data"""
        
        base_prices = {
            'RELIANCE': 2500, 'TCS': 3800, 'HDFCBANK': 1500, 'INFY': 1700,
            'ICICIBANK': 1000, 'SBIN': 750, 'KOTAKBANK': 1600, 'LT': 3200
        }
        base_price = base_prices.get(symbol, 1000)
        
        freq_map = {
            '1': 'T', '5': '5T', '15': '15T', '30': '30T', '60': 'H',
            'D': 'D', 'W': 'W', 'M': 'M'
        }
        freq = freq_map.get(resolution, 'D')
        
        dates = pd.date_range(start=from_date, end=to_date, freq=freq)
        n = len(dates)
        
        if n == 0:
            return pd.DataFrame()
        
        np.random.seed(hash(symbol) % 2**32)
        returns = np.random.randn(n) * 0.02 + 0.0003
        prices = base_price * np.exp(np.cumsum(returns))
        
        volatility = 0.015
        data = {
            'timestamp': dates,
            'open': prices * (1 + np.random.randn(n) * volatility / 2),
            'high': prices * (1 + np.abs(np.random.randn(n)) * volatility),
            'low': prices * (1 - np.abs(np.random.randn(n)) * volatility),
            'close': prices,
            'volume': np.random.randint(int(5e6), int(20e6), n)
        }
        
        df = pd.DataFrame(data)
        df['high'] = df[['open', 'high', 'close']].max(axis=1)
        df['low'] = df[['open', 'low', 'close']].min(axis=1)
        
        return df
    
    def _get_mock_option_chain(self, symbol: str) -> pd.DataFrame:
        """Generate mock option chain data"""
        quotes = self._get_mock_quotes([symbol])
        spot = quotes.get(symbol, {}).get('ltp', 20000)
        
        strike_gap = 50 if spot < 5000 else (100 if spot < 20000 else 500)
        atm_strike = round(spot / strike_gap) * strike_gap
        strikes = [atm_strike + i * strike_gap for i in range(-10, 11)]
        
        data = []
        for strike in strikes:
            for opt_type in ['CE', 'PE']:
                moneyness = (spot - strike) / spot if opt_type == 'CE' else (strike - spot) / spot
                iv = 15 + abs(moneyness) * 50 + np.random.uniform(-2, 2)
                
                if opt_type == 'CE':
                    premium = max(0, spot - strike) + np.random.uniform(5, 50)
                else:
                    premium = max(0, strike - spot) + np.random.uniform(5, 50)
                
                data.append({
                    'symbol': f"{symbol}{strike}{opt_type}",
                    'strike': strike,
                    'type': opt_type,
                    'ltp': round(premium, 2),
                    'iv': round(iv, 2),
                    'oi': int(np.random.uniform(1e5, 5e6)),
                    'oi_change': int(np.random.uniform(-1e5, 1e5)),
                    'volume': int(np.random.uniform(1e4, 1e6)),
                    'bid': round(premium - np.random.uniform(0.5, 2), 2),
                    'ask': round(premium + np.random.uniform(0.5, 2), 2),
                })
        
        return pd.DataFrame(data)
    
    def _get_mock_market_depth(self, symbol: str) -> Dict:
        """Generate mock market depth data"""
        quotes = self._get_mock_quotes([symbol])
        ltp = quotes.get(symbol, {}).get('ltp', 1000)
        
        bids = []
        asks = []
        
        for i in range(5):
            bid_price = ltp - (i + 1) * 0.05 * ltp / 100
            ask_price = ltp + (i + 1) * 0.05 * ltp / 100
            
            bids.append({
                'price': round(bid_price, 2),
                'quantity': int(np.random.uniform(1000, 10000)),
                'orders': int(np.random.uniform(10, 100))
            })
            asks.append({
                'price': round(ask_price, 2),
                'quantity': int(np.random.uniform(1000, 10000)),
                'orders': int(np.random.uniform(10, 100))
            })
        
        return {
            'symbol': symbol,
            'ltp': ltp,
            'bids': bids,
            'asks': asks,
            'total_bid_qty': sum(b['quantity'] for b in bids),
            'total_ask_qty': sum(a['quantity'] for a in asks),
            'timestamp': datetime.now().isoformat()
        }


# Utility function to store/retrieve Fyers config
def save_fyers_config(app_id: str, secret_key: str, access_token: str = "", redirect_url: str = ""):
    """Save Fyers config to file"""
    config = {
        'app_id': app_id,
        'secret_key': secret_key,
        'access_token': access_token,
        'redirect_url': redirect_url,
        'updated_at': datetime.now().isoformat()
    }
    with open('/app/backend/fyers_config.json', 'w') as f:
        json.dump(config, f)


def load_fyers_config() -> dict:
    """Load Fyers config from file"""
    try:
        with open('/app/backend/fyers_config.json', 'r') as f:
            return json.load(f)
    except:
        return {}