from fastapi import FastAPI, APIRouter, HTTPException, Query
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app
app = FastAPI(title="NSE Quant Trading Platform API")

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==================== MODELS ====================

class FyersConfig(BaseModel):
    app_id: str = ""
    secret_key: str = ""
    redirect_url: str = ""

class SignalResponse(BaseModel):
    rank: int
    ticker: str
    strategy: str
    entry_zone: str
    target1: str
    target2: str
    stop_loss: str
    rr_ratio: str
    confidence: str
    hold: str
    sentiment: str

class MarketRegimeResponse(BaseModel):
    regime: str
    regime_label: str
    color: str
    nifty_price: float
    nifty_change_pct: float
    vix: float
    vix_change_pct: float
    fii_net: float
    dii_net: float
    above_200_ema: bool
    probabilities: Dict[str, float]

class BacktestRequest(BaseModel):
    strategy: str
    start_date: str
    end_date: str
    capital: float = 500000
    risk_model: str = "fixed_fractional"
    risk_pct: float = 1.0

class BacktestResponse(BaseModel):
    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    win_rate: float
    profit_factor: float
    total_trades: int
    equity_curve: List[float]
    monthly_returns: List[List[float]]

# ==================== CONSTANTS ====================

NSE_STOCKS = [
    'RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK', 'HINDUNILVR', 'BHARTIARTL', 'ITC',
    'SBIN', 'KOTAKBANK', 'LT', 'AXISBANK', 'ASIANPAINT', 'MARUTI', 'TITAN', 'BAJFINANCE',
    'WIPRO', 'ULTRACEMCO', 'NTPC', 'SUNPHARMA', 'TATAMOTORS', 'HCLTECH', 'POWERGRID', 'M&M'
]

STRATEGIES = [
    'ORB Modified', 'VWAP Reversal', 'Expiry Day Momentum', 'Gap and Go/Fade',
    'Institutional Order Block', 'Momentum + Delivery %', 'BB Squeeze', 'FII Divergence',
    'PEAD (Earnings)', '52-Week Breakout + OI', 'Quality Momentum', 'Sector Rotation', 'Small Cap Value'
]

# ==================== HELPER FUNCTIONS ====================

def generate_mock_signals(n: int = 10) -> List[Dict]:
    """Generate mock trading signals"""
    np.random.seed(int(datetime.now().timestamp()) % 10000)
    
    base_prices = {
        'RELIANCE': 2850, 'TCS': 4100, 'HDFCBANK': 1680, 'INFY': 1890,
        'ICICIBANK': 1120, 'BHARTIARTL': 1650, 'ITC': 460, 'SBIN': 820,
        'KOTAKBANK': 1780, 'LT': 3450, 'ASIANPAINT': 2950, 'MARUTI': 11200,
    }
    
    signals = []
    used_stocks = set()
    
    for i in range(n):
        available = [s for s in base_prices.keys() if s not in used_stocks]
        if not available:
            break
        
        ticker = np.random.choice(available)
        used_stocks.add(ticker)
        base = base_prices[ticker]
        
        entry_low = base * np.random.uniform(0.98, 1.0)
        entry_high = base * np.random.uniform(1.0, 1.02)
        target1 = base * np.random.uniform(1.03, 1.06)
        target2 = base * np.random.uniform(1.06, 1.10)
        stop_loss = base * np.random.uniform(0.95, 0.98)
        
        rr = (target1 - base) / (base - stop_loss)
        confidence = min(95, 70 + np.random.uniform(0, 20))
        
        signals.append({
            'rank': i + 1,
            'ticker': ticker,
            'strategy': np.random.choice(STRATEGIES),
            'entry_zone': f"₹{entry_low:,.0f}-{entry_high:,.0f}",
            'target1': f"₹{target1:,.0f}",
            'target2': f"₹{target2:,.0f}",
            'stop_loss': f"₹{stop_loss:,.0f}",
            'rr_ratio': f"{rr:.1f}:1",
            'confidence': f"{confidence:.0f}%",
            'hold': np.random.choice(['2-3d', '3-5d', '5-7d', '7-10d']),
            'sentiment': np.random.choice(['bullish', 'neutral', 'bearish'])
        })
    
    return sorted(signals, key=lambda x: float(x['confidence'].replace('%', '')), reverse=True)

def detect_market_regime() -> Dict:
    """Detect current market regime"""
    np.random.seed(int(datetime.now().timestamp()) % 1000)
    
    nifty_price = 24500 + np.random.uniform(-500, 500)
    nifty_ema_200 = 24000
    vix = 12 + np.random.uniform(0, 8)
    fii_net = np.random.uniform(-2000, 3000)
    dii_net = np.random.uniform(-1000, 2000)
    
    above_ema = nifty_price > nifty_ema_200
    
    if above_ema and vix < 15 and fii_net > 500:
        regime = 'BULL_TRENDING'
    elif above_ema and vix >= 15:
        regime = 'BULL_VOLATILE'
    elif not above_ema and vix >= 20:
        regime = 'BEAR_VOLATILE'
    elif not above_ema:
        regime = 'BEAR_TRENDING'
    else:
        regime = 'SIDEWAYS'
    
    regime_colors = {
        'BULL_TRENDING': '#10B981',
        'BULL_VOLATILE': '#3B82F6',
        'SIDEWAYS': '#F59E0B',
        'BEAR_VOLATILE': '#EF4444',
        'BEAR_TRENDING': '#DC2626'
    }
    
    regime_labels = {
        'BULL_TRENDING': 'BULL TRENDING',
        'BULL_VOLATILE': 'BULL VOLATILE',
        'SIDEWAYS': 'SIDEWAYS',
        'BEAR_VOLATILE': 'BEAR VOLATILE',
        'BEAR_TRENDING': 'BEAR TRENDING'
    }
    
    return {
        'regime': regime,
        'regime_label': regime_labels[regime],
        'color': regime_colors[regime],
        'nifty_price': round(nifty_price, 2),
        'nifty_change_pct': round(np.random.uniform(-2, 2), 2),
        'vix': round(vix, 2),
        'vix_change_pct': round(np.random.uniform(-10, 10), 2),
        'fii_net': round(fii_net, 0),
        'dii_net': round(dii_net, 0),
        'above_200_ema': above_ema,
        'probabilities': {
            'BULL_TRENDING': round(np.random.uniform(0.1, 0.4), 2),
            'BULL_VOLATILE': round(np.random.uniform(0.1, 0.3), 2),
            'SIDEWAYS': round(np.random.uniform(0.1, 0.3), 2),
            'BEAR_VOLATILE': round(np.random.uniform(0.05, 0.2), 2),
            'BEAR_TRENDING': round(np.random.uniform(0.05, 0.15), 2)
        }
    }

def generate_backtest_results(capital: float, strategy: str) -> Dict:
    """Generate backtest results"""
    np.random.seed(hash(strategy) % 2**32)
    
    n_trades = np.random.randint(80, 200)
    win_rate = np.random.uniform(0.75, 0.88)
    
    # Generate equity curve
    equity = [capital]
    for _ in range(n_trades):
        if np.random.random() < win_rate:
            change = np.random.uniform(0.01, 0.05)
        else:
            change = np.random.uniform(-0.03, -0.01)
        equity.append(equity[-1] * (1 + change))
    
    total_return = (equity[-1] - capital) / capital * 100
    years = n_trades / 252
    cagr = ((equity[-1] / capital) ** (1/max(years, 0.1)) - 1) * 100
    
    # Sharpe ratio
    returns = np.diff(equity) / equity[:-1]
    sharpe = (np.mean(returns) * 252) / (np.std(returns) * np.sqrt(252)) if np.std(returns) > 0 else 0
    
    # Max drawdown
    peak = np.maximum.accumulate(equity)
    drawdown = (peak - equity) / peak * 100
    max_dd = np.max(drawdown)
    
    # Monthly returns (3 years x 12 months)
    monthly = np.random.randn(3, 12) * 5 + 2
    
    return {
        'total_return': round(total_return, 2),
        'cagr': round(cagr, 2),
        'sharpe_ratio': round(sharpe, 2),
        'sortino_ratio': round(sharpe * 1.3, 2),
        'max_drawdown': round(max_dd, 2),
        'win_rate': round(win_rate * 100, 2),
        'profit_factor': round(np.random.uniform(2.0, 3.5), 2),
        'total_trades': n_trades,
        'equity_curve': [round(e, 2) for e in equity],
        'monthly_returns': monthly.tolist()
    }

def generate_stock_data(symbol: str) -> Dict:
    """Generate comprehensive stock data with technical indicators"""
    np.random.seed(hash(symbol) % 2**32)
    
    base_prices = {
        'RELIANCE': 2850, 'TCS': 4100, 'HDFCBANK': 1680, 'INFY': 1890,
        'ICICIBANK': 1120, 'BHARTIARTL': 1650, 'ITC': 460, 'SBIN': 820,
    }
    base = base_prices.get(symbol, 1000)
    
    # Generate OHLCV data (100 days)
    dates = pd.date_range(end=datetime.now(), periods=100, freq='D')
    returns = np.random.randn(100) * 0.02 + 0.001
    prices = base * np.exp(np.cumsum(returns))
    
    ohlcv = []
    for i, (date, close) in enumerate(zip(dates, prices)):
        open_price = close * (1 + np.random.randn() * 0.005)
        high = max(open_price, close) * (1 + abs(np.random.randn()) * 0.01)
        low = min(open_price, close) * (1 - abs(np.random.randn()) * 0.01)
        ohlcv.append({
            'date': date.strftime('%Y-%m-%d'),
            'open': round(open_price, 2),
            'high': round(high, 2),
            'low': round(low, 2),
            'close': round(close, 2),
            'volume': int(np.random.uniform(5e6, 15e6))
        })
    
    # Calculate EMAs
    close_series = pd.Series([c['close'] for c in ohlcv])
    ema20 = close_series.ewm(span=20).mean().tolist()
    ema50 = close_series.ewm(span=50).mean().tolist()
    ema200 = close_series.ewm(span=200, min_periods=1).mean().tolist()
    
    # Calculate RSI
    delta = close_series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    rsi = (100 - (100 / (1 + rs))).fillna(50).tolist()
    
    # Calculate MACD
    ema12 = close_series.ewm(span=12).mean()
    ema26 = close_series.ewm(span=26).mean()
    macd_line = (ema12 - ema26).tolist()
    signal_line = pd.Series(macd_line).ewm(span=9).mean().tolist()
    macd_hist = [(m - s) for m, s in zip(macd_line, signal_line)]
    
    # Calculate Bollinger Bands
    sma20 = close_series.rolling(window=20).mean()
    std20 = close_series.rolling(window=20).std()
    bb_upper = (sma20 + 2 * std20).bfill().tolist()
    bb_lower = (sma20 - 2 * std20).bfill().tolist()
    bb_middle = sma20.bfill().tolist()
    
    # VWAP calculation (simplified)
    volumes = [c['volume'] for c in ohlcv]
    typical_prices = [(c['high'] + c['low'] + c['close']) / 3 for c in ohlcv]
    cumulative_tp_vol = np.cumsum([tp * v for tp, v in zip(typical_prices, volumes)])
    cumulative_vol = np.cumsum(volumes)
    vwap = [round(tpv / v, 2) if v > 0 else 0 for tpv, v in zip(cumulative_tp_vol, cumulative_vol)]
    
    # Delivery data
    delivery_pct = (45 + np.random.randn(30) * 10).clip(25, 80).tolist()
    
    # OI data (for F&O stocks)
    oi_data = []
    current_oi = int(np.random.uniform(30e5, 60e5))
    for i in range(30):
        change = int(np.random.uniform(-5e5, 8e5))
        current_oi = max(10e5, current_oi + change)
        oi_data.append({
            'date': (datetime.now() - timedelta(days=29-i)).strftime('%Y-%m-%d'),
            'oi': int(current_oi),
            'oi_change': change,
            'oi_change_pct': round(change / current_oi * 100, 2)
        })
    
    # Support/Resistance levels (Fibonacci)
    high_52w = max([c['high'] for c in ohlcv])
    low_52w = min([c['low'] for c in ohlcv])
    diff = high_52w - low_52w
    fib_levels = {
        '0.0': round(low_52w, 2),
        '0.236': round(low_52w + 0.236 * diff, 2),
        '0.382': round(low_52w + 0.382 * diff, 2),
        '0.5': round(low_52w + 0.5 * diff, 2),
        '0.618': round(low_52w + 0.618 * diff, 2),
        '0.786': round(low_52w + 0.786 * diff, 2),
        '1.0': round(high_52w, 2)
    }
    
    # News sentiment
    news = [
        {'headline': f'{symbol} reports strong Q3 results', 'sentiment': 0.75, 'source': 'ET', 'time': '2h ago'},
        {'headline': f'Analysts upgrade {symbol} target price', 'sentiment': 0.6, 'source': 'Mint', 'time': '5h ago'},
        {'headline': f'{symbol} expansion plans on track', 'sentiment': 0.5, 'source': 'BS', 'time': '1d ago'}
    ]
    
    current_price = round(prices[-1], 2)
    
    return {
        'symbol': symbol,
        'current_price': current_price,
        'change': round(prices[-1] - prices[-2], 2),
        'change_pct': round((prices[-1] - prices[-2]) / prices[-2] * 100, 2),
        'high_52w': round(high_52w, 2),
        'low_52w': round(low_52w, 2),
        'ohlcv': ohlcv,
        'indicators': {
            'ema20': ema20,
            'ema50': ema50,
            'ema200': ema200,
            'rsi': rsi,
            'macd': macd_line,
            'macd_signal': signal_line,
            'macd_hist': macd_hist,
            'bb_upper': bb_upper,
            'bb_middle': bb_middle,
            'bb_lower': bb_lower,
            'vwap': vwap
        },
        'fib_levels': fib_levels,
        'delivery_pct': delivery_pct,
        'oi_data': oi_data,
        'news': news,
        'fundamentals': {
            'pe_ratio': round(np.random.uniform(15, 40), 2),
            'pb_ratio': round(np.random.uniform(2, 8), 2),
            'roe': round(np.random.uniform(12, 28), 2),
            'roce': round(np.random.uniform(10, 25), 2),
            'debt_equity': round(np.random.uniform(0, 1), 2),
            'dividend_yield': round(np.random.uniform(0, 3), 2),
            'market_cap': f"₹{np.random.uniform(1, 15):.1f} L Cr",
            'book_value': round(current_price / np.random.uniform(2, 8), 2),
            'eps': round(current_price / np.random.uniform(15, 40), 2)
        }
    }

def generate_sector_heatmap() -> List[Dict]:
    """Generate sector performance data"""
    sectors = ['IT', 'Banking', 'Pharma', 'Auto', 'FMCG', 'Metal', 'Energy', 'Realty']
    return [
        {'sector': s, 'change': round(np.random.uniform(-3, 4), 2)}
        for s in sectors
    ]

def generate_fii_dii_data(days: int = 30) -> List[Dict]:
    """Generate FII/DII flow data"""
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    return [
        {
            'date': d.isoformat(),
            'fii_net': round(np.random.uniform(-2000, 2500), 0),
            'dii_net': round(np.random.uniform(-1000, 1500), 0)
        }
        for d in dates
    ]

def generate_strategy_info() -> List[Dict]:
    """Generate strategy information"""
    strategies_info = {
        'ORB Modified': {'win_rate': 72, 'avg_rr': 2.1, 'best_regime': 'Bull Volatile', 'allocation': 15},
        'VWAP Reversal': {'win_rate': 68, 'avg_rr': 1.8, 'best_regime': 'Sideways', 'allocation': 10},
        'Expiry Day Momentum': {'win_rate': 75, 'avg_rr': 2.5, 'best_regime': 'Bull Trending', 'allocation': 8},
        'Gap and Go/Fade': {'win_rate': 65, 'avg_rr': 2.0, 'best_regime': 'All Regimes', 'allocation': 12},
        'Institutional Order Block': {'win_rate': 78, 'avg_rr': 2.8, 'best_regime': 'Bull Trending', 'allocation': 15},
        'Momentum + Delivery %': {'win_rate': 82, 'avg_rr': 2.4, 'best_regime': 'Bull Trending', 'allocation': 18},
        'BB Squeeze': {'win_rate': 70, 'avg_rr': 2.2, 'best_regime': 'Low Volatility', 'allocation': 10},
        'FII Divergence': {'win_rate': 74, 'avg_rr': 2.3, 'best_regime': 'Bull Volatile', 'allocation': 12},
        'PEAD (Earnings)': {'win_rate': 80, 'avg_rr': 3.0, 'best_regime': 'All Regimes', 'allocation': 15},
        '52-Week Breakout + OI': {'win_rate': 76, 'avg_rr': 2.6, 'best_regime': 'Bull Trending', 'allocation': 14},
        'Quality Momentum': {'win_rate': 85, 'avg_rr': 2.5, 'best_regime': 'Bull Trending', 'allocation': 20},
        'Sector Rotation': {'win_rate': 71, 'avg_rr': 2.0, 'best_regime': 'All Regimes', 'allocation': 10},
        'Small Cap Value': {'win_rate': 78, 'avg_rr': 3.2, 'best_regime': 'Bull Trending', 'allocation': 15},
    }
    
    return [
        {'name': name, **info}
        for name, info in strategies_info.items()
    ]

# ==================== API ROUTES ====================

@api_router.get("/")
async def root():
    return {"message": "NSE Quant Trading Platform API", "version": "1.0.0"}

@api_router.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now(timezone.utc).isoformat()}

@api_router.get("/market/regime")
async def get_market_regime():
    """Get current market regime"""
    return detect_market_regime()

@api_router.get("/signals/top")
async def get_top_signals(limit: int = Query(10, ge=1, le=20)):
    """Get top trading signals"""
    return generate_mock_signals(limit)

@api_router.get("/stock/{symbol}")
async def get_stock_data(symbol: str):
    """Get comprehensive stock data"""
    symbol = symbol.upper()
    if symbol not in NSE_STOCKS:
        raise HTTPException(status_code=404, detail=f"Stock {symbol} not found")
    return generate_stock_data(symbol)

@api_router.get("/sectors/heatmap")
async def get_sector_heatmap():
    """Get sector performance heatmap"""
    return generate_sector_heatmap()

@api_router.get("/flows/fii-dii")
async def get_fii_dii_flows(days: int = Query(30, ge=7, le=90)):
    """Get FII/DII flow data"""
    return generate_fii_dii_data(days)

@api_router.get("/strategies")
async def get_strategies():
    """Get all strategies with their info"""
    return generate_strategy_info()

@api_router.post("/backtest")
async def run_backtest(request: BacktestRequest):
    """Run backtest for a strategy"""
    return generate_backtest_results(request.capital, request.strategy)

@api_router.get("/risk/position-size")
async def calculate_position_size(
    capital: float = Query(500000),
    entry_price: float = Query(1000),
    stop_loss: float = Query(970),
    risk_pct: float = Query(1.0),
    win_rate: float = Query(0.65),
    avg_rr: float = Query(2.0)
):
    """Calculate position sizes using different methods"""
    risk_per_share = abs(entry_price - stop_loss)
    
    # Fixed Fractional
    ff_risk = capital * risk_pct / 100
    ff_shares = int(ff_risk / risk_per_share) if risk_per_share > 0 else 0
    
    # Kelly Criterion
    kelly_pct = win_rate - (1 - win_rate) / avg_rr
    half_kelly = max(0, min(kelly_pct / 2, 0.25))
    kelly_risk = capital * half_kelly
    kelly_shares = int(kelly_risk / risk_per_share) if risk_per_share > 0 else 0
    
    return {
        'fixed_fractional': {
            'shares': ff_shares,
            'position_value': round(ff_shares * entry_price, 2),
            'risk_amount': round(ff_risk, 2),
            'risk_pct': risk_pct
        },
        'half_kelly': {
            'shares': kelly_shares,
            'position_value': round(kelly_shares * entry_price, 2),
            'risk_amount': round(kelly_risk, 2),
            'kelly_pct': round(half_kelly * 100, 2),
            'full_kelly_pct': round(kelly_pct * 100, 2)
        }
    }

@api_router.get("/intraday/signals")
async def get_intraday_signals():
    """Get live intraday signals"""
    signals = [
        {'ticker': 'RELIANCE', 'setup': 'ORB Breakout', 'entry': 2865, 'target': 2910, 'sl': 2840, 'time': '10:05', 'pnl': '+1.2%', 'status': 'active'},
        {'ticker': 'TCS', 'setup': 'VWAP Bounce', 'entry': 4135, 'target': 4180, 'sl': 4110, 'time': '11:30', 'pnl': '+0.8%', 'status': 'active'},
        {'ticker': 'INFY', 'setup': 'Gap Fill', 'entry': 1895, 'target': 1930, 'sl': 1875, 'time': '09:35', 'pnl': '+1.5%', 'status': 'target_hit'},
        {'ticker': 'HDFCBANK', 'setup': 'VWAP Reject', 'entry': 1685, 'target': 1720, 'sl': 1665, 'time': '12:15', 'pnl': '-0.4%', 'status': 'active'},
    ]
    return signals

@api_router.get("/sentiment/news")
async def get_news_sentiment():
    """Get news with sentiment scores"""
    news = [
        {'headline': 'RBI keeps repo rate unchanged at 6.5%', 'source': 'ET', 'sentiment': 0.65, 'stocks': ['HDFCBANK', 'ICICIBANK', 'SBIN']},
        {'headline': 'IT sector faces headwinds as US spending slows', 'source': 'Mint', 'sentiment': -0.42, 'stocks': ['TCS', 'INFY', 'WIPRO']},
        {'headline': 'Reliance Jio reports record subscriber additions', 'source': 'BS', 'sentiment': 0.78, 'stocks': ['RELIANCE']},
        {'headline': 'Auto sales disappoint in December', 'source': 'CNBC', 'sentiment': -0.31, 'stocks': ['MARUTI', 'TATAMOTORS', 'M&M']},
    ]
    return news

@api_router.get("/announcements")
async def get_announcements():
    """Get corporate announcements"""
    return [
        {'symbol': 'RELIANCE', 'type': 'Board Meeting', 'date': 'Jan 15', 'impact': 'high'},
        {'symbol': 'TCS', 'type': 'Buyback', 'date': 'Jan 14', 'impact': 'high'},
        {'symbol': 'HDFCBANK', 'type': 'Dividend', 'date': 'Jan 13', 'impact': 'medium'},
        {'symbol': 'INFY', 'type': 'Results', 'date': 'Jan 12', 'impact': 'high'},
        {'symbol': 'ICICIBANK', 'type': 'Credit Rating', 'date': 'Jan 11', 'impact': 'low'},
    ]

@api_router.get("/vix/history")
async def get_vix_history(days: int = Query(30, ge=7, le=90)):
    """Get VIX historical data"""
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    vix = 14 + np.cumsum(np.random.randn(days) * 0.5)
    vix = np.clip(vix, 10, 30)
    
    return [
        {'date': d.isoformat(), 'vix': round(v, 2)}
        for d, v in zip(dates, vix)
    ]

@api_router.post("/config/fyers")
async def save_fyers_config(config: FyersConfig):
    """Save Fyers API configuration"""
    # Store in MongoDB
    await db.config.update_one(
        {'type': 'fyers'},
        {'$set': {
            'app_id': config.app_id,
            'redirect_url': config.redirect_url,
            'updated_at': datetime.now(timezone.utc).isoformat()
        }},
        upsert=True
    )
    return {"status": "success", "message": "Fyers config saved"}

@api_router.get("/config/fyers")
async def get_fyers_config():
    """Get Fyers API configuration"""
    config = await db.config.find_one({'type': 'fyers'}, {'_id': 0})
    if not config:
        return {'app_id': '', 'redirect_url': ''}
    return config

@api_router.get("/stocks/list")
async def get_stock_list():
    """Get list of available stocks"""
    return NSE_STOCKS

# Include the router
app.include_router(api_router)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
