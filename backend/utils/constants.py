"""
Constants for NSE Quant Trading Platform
"""

# Complete list of NSE F&O stocks
FNO_STOCKS = [
    'RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK', 'HINDUNILVR', 'BHARTIARTL', 'ITC',
    'SBIN', 'KOTAKBANK', 'LT', 'AXISBANK', 'ASIANPAINT', 'MARUTI', 'TITAN', 'BAJFINANCE',
    'WIPRO', 'ULTRACEMCO', 'NTPC', 'SUNPHARMA', 'TATAMOTORS', 'HCLTECH', 'POWERGRID', 'M&M',
    'ONGC', 'TATASTEEL', 'ADANIPORTS', 'JSWSTEEL', 'COALINDIA', 'GRASIM', 'TECHM', 'INDUSINDBK',
    'DRREDDY', 'BAJAJFINSV', 'HEROMOTOCO', 'CIPLA', 'EICHERMOT', 'NESTLEIND', 'DIVISLAB', 'BRITANNIA',
    'HINDALCO', 'APOLLOHOSP', 'BPCL', 'TATACONSUM', 'SBILIFE', 'ADANIENT', 'BAJAJ-AUTO', 'SHRIRAMFIN',
    'HDFCLIFE', 'LTIM', 'TRENT', 'BEL', 'HAL', 'ZOMATO', 'JIOFIN', 'VEDL', 'DLF', 'SIEMENS',
    'ABB', 'GODREJCP', 'DABUR', 'HAVELLS', 'PIDILITIND', 'AMBUJACEM', 'BANKBARODA', 'INDIGO',
    'ICICIPRULI', 'PNB', 'CANBK', 'IDFCFIRSTB', 'FEDERALBNK', 'SBICARD', 'MUTHOOTFIN', 'CHOLAFIN',
    'TATAPOWER', 'ADANIPOWER', 'TORNTPHARM', 'LUPIN', 'AUROPHARMA', 'BIOCON', 'GLAND', 'LAURUSLABS',
    'VOLTAS', 'POLYCAB', 'DIXON', 'IRCTC', 'PAYTM', 'NYKAA', 'DELHIVERY', 'ZYDUSLIFE'
]

# All NSE stocks (top 500 by market cap - representative sample)
NSE_SYMBOLS = FNO_STOCKS + [
    'PAGEIND', 'COLPAL', 'BERGEPAINT', 'MCDOWELL-N', 'TORNTPOWER', 'PEL', 'ABCAPITAL',
    'ASTRAL', 'BALKRISIND', 'BANDHANBNK', 'BATAINDIA', 'BHARATFORG', 'CANFINHOME', 'CHAMBLFERT',
    'COFORGE', 'CONCOR', 'CROMPTON', 'CUB', 'CUMMINSIND', 'DEEPAKNTR', 'ESCORTS', 'EXIDEIND',
    'GLENMARK', 'GMRINFRA', 'GNFC', 'GRANULES', 'GSPL', 'GUJGASLTD', 'HINDCOPPER', 'IDFC',
    'IEX', 'IIFL', 'INDUSTOWER', 'INTELLECT', 'IPCALAB', 'JINDALSTEL', 'JUBLFOOD', 'KAJARIACER',
    'KPITTECH', 'L&TFH', 'LALPATHLAB', 'LICHSGFIN', 'LTTS', 'M&MFIN', 'MANAPPURAM', 'MARICO',
    'MFSL', 'MGL', 'MOTHERSON', 'MPHASIS', 'MRF', 'NAM-INDIA', 'NATIONALUM', 'NAVINFLUOR',
    'NMDC', 'OBEROIRLTY', 'OFSS', 'ONGC', 'PERSISTENT', 'PETRONET', 'PFC', 'PIIND', 'PVR',
    'RAMCOCEM', 'RBLBANK', 'RECLTD', 'SAIL', 'SANOFI', 'SRF', 'STARHEALTH', 'SUNTV', 'SUPREMEIND',
    'TATAELXSI', 'TATACOMM', 'TATACHEM', 'TVSMOTOR', 'UBL', 'UNIONBANK', 'UPL', 'VAKRANGEE',
    'VBL', 'WHIRLPOOL', 'ZEEL', 'AARTIIND', 'ACC', 'ADANIGREEN', 'ADANITRANS', 'ALKEM',
    'APLLTD', 'ASHOKLEY', 'AUBANK', 'AUROPHARMA', 'BAJAJHLDNG', 'BHEL', 'BOSCHLTD', 'CGCL'
]

# Strategy list
STRATEGY_LIST = [
    'ORB Modified',
    'VWAP Reversal',
    'Expiry Day Momentum',
    'Gap and Go/Fade',
    'Institutional Order Block',
    'Momentum + Delivery %',
    'BB Squeeze',
    'FII Divergence',
    'PEAD (Earnings)',
    '52-Week Breakout + OI',
    'Quality Momentum',
    'Sector Rotation',
    'Small Cap Value',
    'Factor Model Multi',
    'Pairs Trading',
    'Volatility Surface'
]

# Sector mapping
SECTOR_MAPPING = {
    'IT': ['TCS', 'INFY', 'WIPRO', 'HCLTECH', 'TECHM', 'LTIM', 'MPHASIS', 'COFORGE', 'PERSISTENT'],
    'Banking': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'KOTAKBANK', 'AXISBANK', 'INDUSINDBK', 'BANKBARODA', 'PNB', 'CANBK'],
    'NBFC': ['BAJFINANCE', 'BAJAJFINSV', 'SHRIRAMFIN', 'CHOLAFIN', 'M&MFIN', 'MUTHOOTFIN', 'SBICARD'],
    'Pharma': ['SUNPHARMA', 'DRREDDY', 'CIPLA', 'DIVISLAB', 'LUPIN', 'AUROPHARMA', 'BIOCON', 'TORNTPHARM'],
    'Auto': ['TATAMOTORS', 'M&M', 'MARUTI', 'BAJAJ-AUTO', 'HEROMOTOCO', 'EICHERMOT', 'TVSMOTOR', 'ASHOKLEY'],
    'FMCG': ['HINDUNILVR', 'ITC', 'NESTLEIND', 'BRITANNIA', 'DABUR', 'MARICO', 'COLPAL', 'GODREJCP', 'TATACONSUM'],
    'Metal': ['TATASTEEL', 'JSWSTEEL', 'HINDALCO', 'VEDL', 'NMDC', 'SAIL', 'JINDALSTEL', 'NATIONALUM', 'HINDCOPPER'],
    'Energy': ['RELIANCE', 'ONGC', 'BPCL', 'COALINDIA', 'NTPC', 'POWERGRID', 'TATAPOWER', 'ADANIPOWER', 'ADANIGREEN'],
    'Realty': ['DLF', 'OBEROIRLTY', 'GODREJPROP', 'PRESTIGE', 'BRIGADE', 'SOBHA'],
    'Cement': ['ULTRACEMCO', 'AMBUJACEM', 'SHREECEM', 'ACC', 'RAMCOCEM', 'JKCEMENT'],
    'Telecom': ['BHARTIARTL', 'IDEA'],
    'Insurance': ['SBILIFE', 'HDFCLIFE', 'ICICIPRULI', 'STARHEALTH'],
    'Capital Goods': ['LT', 'SIEMENS', 'ABB', 'HAL', 'BEL', 'BHEL', 'CUMMINSIND'],
}

# Index constituents
NIFTY50 = [
    'ADANIPORTS', 'ASIANPAINT', 'AXISBANK', 'BAJAJ-AUTO', 'BAJFINANCE', 'BAJAJFINSV', 
    'BHARTIARTL', 'BPCL', 'BRITANNIA', 'CIPLA', 'COALINDIA', 'DIVISLAB', 'DRREDDY', 
    'EICHERMOT', 'GRASIM', 'HCLTECH', 'HDFCBANK', 'HDFCLIFE', 'HEROMOTOCO', 'HINDALCO', 
    'HINDUNILVR', 'ICICIBANK', 'INDUSINDBK', 'INFY', 'ITC', 'JSWSTEEL', 'KOTAKBANK', 
    'LT', 'M&M', 'MARUTI', 'NESTLEIND', 'NTPC', 'ONGC', 'POWERGRID', 'RELIANCE', 
    'SBILIFE', 'SBIN', 'SHRIRAMFIN', 'SUNPHARMA', 'TATACONSUM', 'TATAMOTORS', 
    'TATASTEEL', 'TCS', 'TECHM', 'TITAN', 'TRENT', 'ULTRACEMCO', 'WIPRO'
]

BANKNIFTY = [
    'HDFCBANK', 'ICICIBANK', 'KOTAKBANK', 'AXISBANK', 'SBIN', 'INDUSINDBK',
    'BANKBARODA', 'PNB', 'FEDERALBNK', 'IDFCFIRSTB', 'AUBANK', 'BANDHANBNK'
]

# Market regime thresholds
REGIME_THRESHOLDS = {
    'VIX_LOW': 12,
    'VIX_MEDIUM': 18,
    'VIX_HIGH': 25,
    'FII_POSITIVE_THRESHOLD': 500,  # Crores
    'FII_NEGATIVE_THRESHOLD': -500,
    'NIFTY_EMA_BUFFER': 0.02,  # 2% buffer
}

# Technical indicator parameters
INDICATOR_PARAMS = {
    'RSI_PERIOD': 14,
    'RSI_OVERSOLD': 30,
    'RSI_OVERBOUGHT': 70,
    'MACD_FAST': 12,
    'MACD_SLOW': 26,
    'MACD_SIGNAL': 9,
    'BB_PERIOD': 20,
    'BB_STD': 2,
    'EMA_SHORT': 20,
    'EMA_MEDIUM': 50,
    'EMA_LONG': 200,
    'ATR_PERIOD': 14,
    'VWAP_ANCHOR': 'session',
    'VOLUME_MA_PERIOD': 20,
}

# Factor model weights by regime
FACTOR_WEIGHTS = {
    'BULL_TRENDING': {
        'momentum': 0.30,
        'quality': 0.25,
        'value': 0.15,
        'low_vol': 0.10,
        'size': 0.20
    },
    'BULL_VOLATILE': {
        'momentum': 0.20,
        'quality': 0.30,
        'value': 0.20,
        'low_vol': 0.20,
        'size': 0.10
    },
    'SIDEWAYS': {
        'momentum': 0.15,
        'quality': 0.25,
        'value': 0.30,
        'low_vol': 0.20,
        'size': 0.10
    },
    'BEAR_VOLATILE': {
        'momentum': 0.10,
        'quality': 0.35,
        'value': 0.25,
        'low_vol': 0.25,
        'size': 0.05
    },
    'BEAR_TRENDING': {
        'momentum': 0.05,
        'quality': 0.40,
        'value': 0.30,
        'low_vol': 0.20,
        'size': 0.05
    }
}

# Pairs for statistical arbitrage (historically cointegrated)
COINTEGRATED_PAIRS = [
    ('HDFCBANK', 'ICICIBANK'),
    ('RELIANCE', 'ONGC'),
    ('INFY', 'TCS'),
    ('TATASTEEL', 'JSWSTEEL'),
    ('SUNPHARMA', 'CIPLA'),
    ('MARUTI', 'M&M'),
    ('BHARTIARTL', 'IDEA'),
    ('NTPC', 'POWERGRID'),
    ('HDFC', 'BAJFINANCE'),
    ('SBIN', 'BANKBARODA'),
]

# Risk parameters
RISK_PARAMS = {
    'MAX_POSITION_PCT': 20,  # Max 20% in single position
    'MAX_SECTOR_PCT': 40,    # Max 40% in single sector
    'MAX_DRAWDOWN_LIMIT': 15,  # 15% max drawdown
    'DAILY_LOSS_LIMIT': 3,   # 3% daily loss limit
    'MIN_RR_RATIO': 1.5,     # Minimum reward:risk ratio
    'MAX_KELLY_PCT': 25,     # Cap Kelly at 25%
}

# Scoring weights for signal generation
SIGNAL_WEIGHTS = {
    'technical': 0.35,
    'strategy': 0.30,
    'volume_oi': 0.20,
    'sentiment': 0.15
}
