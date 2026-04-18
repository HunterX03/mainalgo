"""
NSE Quant Trading Platform - Streamlit Application
Professional-grade quantitative trading dashboard for NSE stocks.

Run: streamlit run streamlit_app.py
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from backtesting.backtest_engine import generate_backtest as _real_generate_backtest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from streamlit_backtest_patch import generate_backtest, run_backtest_with_progress
import sys
import os
# Add parent to path for module imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import backend modules
from models.regime_detector import RegimeDetector
from models.factor_model import FactorModel
from models.setup_classifier import SetupQualityClassifier
from data.fyers_client import FyersClient

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="NSE Quant Trading Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    /* Main app background */
    .stApp {
        background-color: #0A0E1A;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1E293B;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0px;
        background-color: #111827;
        border-radius: 4px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #94A3B8;
        border: none;
        padding: 8px 16px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E293B;
        color: #F8FAFC;
        border-radius: 4px;
    }
    
    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 6px;
        padding: 12px 16px;
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.1rem;
        color: #F8FAFC;
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border: 1px solid #1E293B;
        border-radius: 4px;
    }
    
    /* Cards / containers */
    div[data-testid="stExpander"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 6px;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #F8FAFC !important;
        font-weight: 600;
    }
    
    /* Input fields */
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        background-color: #0A0E1A !important;
        color: #F8FAFC !important;
        border-color: #1E293B !important;
    }
    
    /* Regime badge */
    .regime-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    
    /* Strategy card */
    .strategy-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 6px;
        padding: 16px;
        margin-bottom: 12px;
    }
    
    /* Signal table */
    .signal-row {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 4px;
        padding: 8px 12px;
        margin-bottom: 4px;
    }
    
    /* News items */
    .news-item {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 4px;
        padding: 12px;
        margin-bottom: 8px;
    }
    
    /* Intraday card */
    .intraday-card {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 6px;
        padding: 16px;
    }
    
    /* Custom colors */
    .bull { color: #10B981; }
    .bear { color: #EF4444; }
    .accent { color: #3B82F6; }
    .warning { color: #F59E0B; }
    .muted { color: #94A3B8; }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Remove top padding */
    .block-container {
        padding-top: 1rem;
    }
    
    /* Plotly chart background */
    .js-plotly-plot .plotly .main-svg {
        background-color: #111827 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD SAVED CONFIG ====================
import json as _json

def _load_saved_config():
    """Load fyers config from file if it exists, auto-populate session state"""
    config_paths = [
        r'C:\Users\siddh\Desktop\app-main\backend\fyers_config.json',
        '/app/backend/fyers_config.json',
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'backend', 'fyers_config.json'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fyers_config.json'),
    ]
    for path in config_paths:
        try:
            with open(path, 'r') as f:
                cfg = _json.load(f)
                if cfg.get('app_id') and cfg.get('access_token'):
                    return cfg
        except:
            continue
    return {}

if 'fyers_config_loaded' not in st.session_state:
    _cfg = _load_saved_config()
    if _cfg:
        st.session_state['fyers_app_id_saved'] = _cfg.get('app_id', '')
        st.session_state['fyers_secret_saved'] = _cfg.get('secret_key', '')
        st.session_state['fyers_token_saved'] = _cfg.get('access_token', '')
        st.session_state['fyers_connected'] = True
        st.session_state['fyers_live'] = True
    st.session_state['fyers_config_loaded'] = True

# ==================== CONSTANTS ====================

# All NSE-listed stocks (Nifty 50 + Nifty Next 50 + Midcap 150 + Smallcap)
NSE_STOCKS_ALL = [
    # Nifty 50
    'RELIANCE','TCS','HDFCBANK','INFY','ICICIBANK','HINDUNILVR','BHARTIARTL','ITC',
    'SBIN','KOTAKBANK','LT','AXISBANK','ASIANPAINT','MARUTI','TITAN','BAJFINANCE',
    'WIPRO','ULTRACEMCO','NTPC','SUNPHARMA','TATAMOTORS','HCLTECH','POWERGRID','M&M',
    'ADANIENT','ADANIPORTS','BAJAJFINSV','BPCL','BRITANNIA','CIPLA','COALINDIA',
    'DIVISLAB','DRREDDY','EICHERMOT','GRASIM','HDFCLIFE','HEROMOTOCO','INDUSINDBK',
    'JSWSTEEL','NESTLEIND','ONGC','SBILIFE','SHREECEM','TATACONSUM','TATASTEEL',
    'TECHM','TRENT','UPL','VEDL','APOLLOHOSP',
    # Nifty Next 50
    'ZOMATO','NYKAA','POLICYBZR','DMART','PIDILITIND','PAGEIND','HAVELLS','VOLTAS',
    'GODREJCP','MARICO','COLPAL','BERGEPAINT','FORTIS','MAXHEALTH','LICI','RECLTD',
    'PFC','IRFC','NHPC','SJVN','SAIL','NATIONALUM','HINDCOPPER','MOIL','NMDC',
    'CONCOR','IRCTC','INDIANB','IOB','CENTRALBK','BANKINDIA','UNIONBANK','CANBK',
    'PNBHOUSING','LICHSGFIN','MUTHOOTFIN','BAJAJHFL','CHOLAFIN','M&MFIN','SHRIRAMFIN',
    'SUNDARMFIN','ICICIGI','HDFCAMC','NIACL','STARHEALTH','GICRE','IIFL','ANGELONE',
    # Midcap
    'ABCAPITAL','ABFRL','ACC','AIAENG','AJANTPHARMA','ALKYLAMINE','ALKEM','ALOKINDS',
    'AMARAJABAT','AMBUJACEM','APLAPOLLO','APTUS','ARVINDFASN','ASAHIINDIA','ASHOKLEY',
    'ASTRAL','ATUL','AUBANK','AUROPHARMA','AVANTIFEED','BALRAMCHIN','BANDHANBNK',
    'BANKBARODA','BATAINDIA','BAYERCROP','BBTC','BEL','BEML','BHARATFORG','BHEL',
    'BIKAJI','BLUEDART','BLUESTARCO','BOSCHLTD','BRIGADE','BSE','BSOFT','CAMS',
    'CANFINHOME','CARBORUNIV','CASTROLIND','CEATLTD','CESC','CGPOWER','CHAMBLFERT',
    'CHALET','CLEAN','COFORGE','CRAFTSMAN','CUB','CUMMINSIND','CYIENT','DATAPATTNS',
    'DBREALTY','DCB','DEEPAKNTR','DELHIVERY','DELTACORP','DEVYANI','DHANUKA',
    'DIXON','DLF','EDELWEISS','ELGIEQUIP','EMAMILTD','ENGINERSIN','EQUITASBNK',
    'ESCORTS','EXIDEIND','FINEORG','FINPIPE','FLUOROCHEM','FSL','GAIL','GALAXYSURF',
    'GARFIBRES','GESHIP','GHCL','GILLETTE','GLAXO','GMRINFRA','GNFC','GODREJIND',
    'GODREJPROP','GRANULES','GRAPHITE','GRINDWELL','GRSE','GSFC','GSPL','HBLPOWER',
    'HCG','HFCL','HIKAL','HINDPETRO','HOMEFIRST','HUDCO','IEX','IFBIND','IGL',
    'INDHOTEL','INDIAMART','INDIGO','INDRAMEDCO','INDUSTOWER','INOXWIND','INTELLECT',
    'IONEXCHANG','IPCALAB','IRB','ISEC','JBCHEPHARM','JKCEMENT','JKLAKSHMI',
    'JKPAPER','JMFINANCIL','JSWENERGY','JTEKTINDIA','JUBLFOOD','JUBLINGREA',
    'KALYANKJIL','KAMAHOLD','KANSAINER','KEC','KFINTECH','KNRCON','KRBL','KSCL',
    'LALPATHLAB','LATENTVIEW','LAURUSLABS','LEMONTREE','LTIM','LTTS','LUXIND',
    'MAHINDCIE','MANAPPURAM','MASFIN','MAXESTATES','MCX','METROBRAND','MFSL',
    'MGLAMINES','MIDHANI','MINDTREE','MIRCELECTR','MMTC','MOIL','MOTILALOFS',
    'MPHASIS','MRF','MRPL','MSUMI','NAUKRI','NAVINFLUOR','NBCC','NCC','NETWORK18',
    'NIACL','NILKAMAL','NUVAMA','OFSS','OIL','OLECTRA','ORIENTELEC','PARAS',
    'PARKE','PCBL','PERSISTENT','PETRONET','PNB','PRAJIND','PRESTIGE','PRINCEPIPE',
    'PRINFO','PRSMJOHNSN','PSPPROJECT','RADICO','RAJESHEXPO','RALLIS','RAMCOCEM',
    'RAYMOND','RBA','REDINGTON','RELAXO','RENUKA','REPCOHOME','RHI','RKFORGE',
    'ROUTE','RVNL','SAFARI','SAREGAMA','SCI','SEQUENT','SHOPERSTOP','SHYAMMETL',
    'SIEMENS','SKFINDIA','SOBHA','SOLARA','SONACOMS','SPARC','SPANDANA','SRTRANSFIN',
    'STAR','STLTECH','SUBURBANGAS','SUMICHEM','SUPREMEIND','SUVENPHAR','SWANENERGY',
    'SYMPHONY','TANLA','TASTYBITE','TATACHEM','TATACOMM','TATAELXSI','TATAINVEST',
    'TATAPOWER','TATVA','TEAMLEASE','TEGA','TIINDIA','TIMKEN','TTKPRESTIG','TVSHLTD',
    'TVSSCS','UCOBANK','UJJIVANSFB','UNITDSPR','USHAMART','UTIAMC','V2RETAIL',
    'VAIBHAVGBL','VARROC','VBL','VEDL','VINATIORGA','VSTIND','WELCORP','WELSPUNIND',
    'WHIRLPOOL','WINDMACHIN','WIPRO','WOCKPHARMA','XCHANGING','YESBANK','ZENTEC',
    'ZENSARTECH','ZYDUSLIFE','ZUARI',
]

# Keep original for backward compat
NSE_STOCKS = NSE_STOCKS_ALL[:24]

STRATEGY_LIST = [
    'ORB Modified', 'VWAP Reversal', 'Expiry Day Momentum', 'Gap and Go/Fade',
    'Institutional Order Block', 'Momentum + Delivery %', 'BB Squeeze', 'FII Divergence',
    'PEAD (Earnings)', '52-Week Breakout + OI', 'Quality Momentum', 'Sector Rotation', 'Small Cap Value'
]

BASE_PRICES = {
    'RELIANCE': 2850, 'TCS': 4100, 'HDFCBANK': 1680, 'INFY': 1890,
    'ICICIBANK': 1120, 'BHARTIARTL': 1650, 'ITC': 460, 'SBIN': 820,
    'KOTAKBANK': 1780, 'LT': 3450, 'ASIANPAINT': 2950, 'MARUTI': 11200,
    'TITAN': 3650, 'BAJFINANCE': 7200, 'HINDUNILVR': 2600, 'WIPRO': 480,
    'ULTRACEMCO': 11500, 'NTPC': 380, 'SUNPHARMA': 1750, 'TATAMOTORS': 950,
    'HCLTECH': 1850, 'POWERGRID': 320, 'M&M': 2750, 'AXISBANK': 1180,
    'ADANIENT': 2450, 'ADANIPORTS': 1380, 'BAJAJFINSV': 1680, 'BPCL': 340,
    'BRITANNIA': 5200, 'CIPLA': 1580, 'COALINDIA': 490, 'DIVISLAB': 5800,
    'DRREDDY': 6300, 'EICHERMOT': 4900, 'GRASIM': 2750, 'HDFCLIFE': 720,
    'HEROMOTOCO': 4400, 'INDUSINDBK': 1050, 'JSWSTEEL': 920, 'NESTLEIND': 2450,
    'ONGC': 280, 'SBILIFE': 1680, 'SHREECEM': 27000, 'TATACONSUM': 1100,
    'TATASTEEL': 165, 'TECHM': 1680, 'TRENT': 5500, 'UPL': 480, 'VEDL': 470,
    'APOLLOHOSP': 6800, 'ZOMATO': 250, 'NYKAA': 185, 'POLICYBZR': 1650,
    'DMART': 4200, 'PIDILITIND': 3100, 'PAGEIND': 45000, 'HAVELLS': 1750,
    'VOLTAS': 1550, 'GODREJCP': 1350, 'MARICO': 640, 'COLPAL': 2950,
    'BERGEPAINT': 560, 'IRCTC': 820, 'IRFC': 195, 'RECLTD': 510,
    'PFC': 445, 'SAIL': 135, 'NMDC': 225, 'CONCOR': 1080, 'IGL': 320,
    'INDIGO': 4200, 'NAUKRI': 6800, 'MPHASIS': 2950, 'MRF': 128000,
    'OFSS': 12500, 'PERSISTENT': 5800, 'TATAELXSI': 7200, 'COFORGE': 7900,
    'LTIM': 6200, 'LTTS': 5400, 'DLF': 780, 'GODREJPROP': 2850,
    'PRESTIGE': 1750, 'SOBHA': 1850, 'JUBLFOOD': 680, 'DEVYANI': 185,
    'INDHOTEL': 680, 'LEMONTREE': 145, 'BRIGADE': 1200, 'MCX': 6200,
    'BSE': 5800, 'ANGELONE': 3200, 'CAMS': 4500, 'KFINTECH': 1050,
    'MUTHOOTFIN': 2100, 'CHOLAFIN': 1480, 'BAJAJHFL': 185, 'SHRIRAMFIN': 3200,
    'SUNDARMFIN': 4800, 'MANAPPURAM': 195, 'M&MFIN': 295, 'BANDHANBNK': 185,
    'AUBANK': 780, 'EQUITASBNK': 95, 'CUB': 165, 'DCB': 155,
    'YESBANK': 22, 'PNB': 105, 'BANKBARODA': 235, 'UNIONBANK': 125,
    'CANBK': 105, 'INDIANB': 555, 'IOB': 62, 'CENTRALBK': 58,
    'ASHOKLEY': 245, 'BHARATFORG': 1350, 'ESCORTS': 3850, 'MOTHERSON': 165,
    'BOSCHLTD': 38000, 'EXIDEIND': 520, 'AMARAJABAT': 1150, 'CEATLTD': 3200,
    'MRF': 128000, 'TIINDIA': 4200, 'BALKRISIND': 2950, 'TVSHLTD': 2200,
    'KALYANKJIL': 680, 'TITAN': 3650, 'VAIBHAVGBL': 520, 'BATAINDIA': 1450,
    'RELAXO': 1050, 'VSTIND': 3800, 'RAYMOND': 1950, 'PAGEIND': 45000,
    'ABFRL': 285, 'SHOPERSTOP': 895, 'TRENT': 5500, 'METROBRAND': 1150,
    'GAIL': 195, 'PETRONET': 310, 'HINDPETRO': 425, 'MRPL': 195,
    'OIL': 485, 'BPCL': 340, 'IOC': 155, 'ONGC': 280,
    'TATAPOWER': 420, 'ADANIGREEN': 1850, 'ADANITRANS': 1200, 'JSWENERGY': 620,
    'NHPC': 92, 'SJVN': 118, 'CESC': 185, 'TORNTPOWER': 1450,
    'INOXWIND': 195, 'SUZLON': 62, 'RPOWER': 32,
    'SUNPHARMA': 1750, 'DRREDDY': 6300, 'CIPLA': 1580, 'DIVISLAB': 5800,
    'ALKEM': 5500, 'AUROPHARMA': 1350, 'IPCALAB': 2450, 'LAURUSLABS': 560,
    'GRANULES': 620, 'AJANTPHARMA': 2950, 'GLAXO': 2450, 'PFIZER': 5800,
    'NATCOPHARM': 1650, 'SOLARA': 850, 'SPARC': 395, 'WOCKPHARMA': 1080,
    'FORTIS': 680, 'MAXHEALTH': 1050, 'APOLLOHOSP': 6800, 'HCG': 385,
    'NARAYANA': 1350, 'LALPATHLAB': 2850, 'METROPOLIS': 2150, 'THYROCARE': 680,
    'ACC': 2250, 'AMBUJACEM': 580, 'ULTRACEMCO': 11500, 'SHREECEM': 27000,
    'RAMCOCEM': 950, 'JKCEMENT': 4800, 'JKLAKSHMI': 980, 'HEIDELBERG': 245,
    'INDIACEM': 185, 'DALMIA': 1980,
}

SECTOR_MAP = {
    'RELIANCE': 'Energy', 'ONGC': 'Energy', 'BPCL': 'Energy', 'HINDPETRO': 'Energy',
    'GAIL': 'Energy', 'PETRONET': 'Energy', 'OIL': 'Energy', 'TATAPOWER': 'Energy',
    'TCS': 'IT', 'INFY': 'IT', 'WIPRO': 'IT', 'HCLTECH': 'IT', 'TECHM': 'IT',
    'LTIM': 'IT', 'LTTS': 'IT', 'MPHASIS': 'IT', 'PERSISTENT': 'IT', 'COFORGE': 'IT',
    'TATAELXSI': 'IT', 'OFSS': 'IT', 'CYIENT': 'IT', 'ZENSARTECH': 'IT',
    'HDFCBANK': 'Banking', 'ICICIBANK': 'Banking', 'SBIN': 'Banking', 'KOTAKBANK': 'Banking',
    'AXISBANK': 'Banking', 'INDUSINDBK': 'Banking', 'BANDHANBNK': 'Banking',
    'AUBANK': 'Banking', 'YESBANK': 'Banking', 'PNB': 'Banking', 'BANKBARODA': 'Banking',
    'BHARTIARTL': 'Telecom', 'INDUSTOWER': 'Telecom',
    'SUNPHARMA': 'Pharma', 'DRREDDY': 'Pharma', 'CIPLA': 'Pharma', 'DIVISLAB': 'Pharma',
    'HINDUNILVR': 'FMCG', 'ITC': 'FMCG', 'BRITANNIA': 'FMCG', 'NESTLEIND': 'FMCG',
    'MARICO': 'FMCG', 'COLPAL': 'FMCG', 'GODREJCP': 'FMCG', 'EMAMILTD': 'FMCG',
    'MARUTI': 'Auto', 'TATAMOTORS': 'Auto', 'M&M': 'Auto', 'HEROMOTOCO': 'Auto',
    'EICHERMOT': 'Auto', 'BAJAJ-AUTO': 'Auto', 'ASHOKLEY': 'Auto', 'ESCORTS': 'Auto',
    'ASIANPAINT': 'Paints', 'BERGEPAINT': 'Paints', 'KANSAINER': 'Paints', 'PIDILITIND': 'Chemicals',
    'JSWSTEEL': 'Metal', 'TATASTEEL': 'Metal', 'SAIL': 'Metal', 'NMDC': 'Metal',
    'LT': 'Infra', 'ULTRACEMCO': 'Cement', 'SHREECEM': 'Cement', 'ACC': 'Cement',
    'TITAN': 'Consumer', 'BAJFINANCE': 'NBFC', 'BAJAJFINSV': 'NBFC',
    'DLF': 'Realty', 'GODREJPROP': 'Realty', 'PRESTIGE': 'Realty',
    'NTPC': 'Power', 'POWERGRID': 'Power', 'NHPC': 'Power',
    'APOLLOHOSP': 'Healthcare', 'FORTIS': 'Healthcare', 'MAXHEALTH': 'Healthcare',
}

REGIME_COLORS = {
    'BULL_TRENDING': '#10B981',
    'BULL_VOLATILE': '#3B82F6',
    'SIDEWAYS': '#F59E0B',
    'BEAR_VOLATILE': '#EF4444',
    'BEAR_TRENDING': '#DC2626'
}

REGIME_LABELS = {
    'BULL_TRENDING': 'BULL TRENDING',
    'BULL_VOLATILE': 'BULL VOLATILE',
    'SIDEWAYS': 'SIDEWAYS',
    'BEAR_VOLATILE': 'BEAR VOLATILE',
    'BEAR_TRENDING': 'BEAR TRENDING'
}

# ==================== DATA GENERATION ====================

def format_lakh_crore(value):
    if abs(value) >= 1e7:
        return f"₹{value/1e7:.1f} Cr"
    if abs(value) >= 1e5:
        return f"₹{value/1e5:.1f} L"
    return f"₹{value:,.0f}"


@st.cache_data(ttl=60)
def detect_market_regime():
    try:
        from data.nse_data import NSEDataFetcher
        fetcher = NSEDataFetcher()
        nifty_data = fetcher.get_index_data("NIFTY 50")
        vix_data = fetcher.get_index_data("INDIA VIX")
        is_live = nifty_data.get('live', False)
        nifty_price = nifty_data['value']
        nifty_change_pct = nifty_data['change_pct']
        nifty_ema_200 = nifty_data['ema_200']
        vix = vix_data['value'] if is_live else (12 + np.random.uniform(0, 8))
        vix_change_pct = vix_data['change_pct'] if is_live else round(np.random.uniform(-10, 10), 2)
        fii_dii = fetcher.get_fii_dii_data(1)
        fii_net = float(fii_dii['fii_net_cr'].iloc[-1]) if len(fii_dii) else np.random.uniform(-2000, 3000)
        dii_net = float(fii_dii['dii_net_cr'].iloc[-1]) if len(fii_dii) else np.random.uniform(-1000, 2000)
    except Exception:
        np.random.seed(int(datetime.now().timestamp()) % 1000)
        nifty_price = 24500 + np.random.uniform(-500, 500)
        nifty_change_pct = round(np.random.uniform(-2, 2), 2)
        nifty_ema_200 = 24000
        vix = 12 + np.random.uniform(0, 8)
        vix_change_pct = round(np.random.uniform(-10, 10), 2)
        fii_net = np.random.uniform(-2000, 3000)
        dii_net = np.random.uniform(-1000, 2000)
        is_live = False

    detector = RegimeDetector()
    regime, probs = detector.classify_regime_rules(nifty_price, nifty_ema_200, vix, fii_net)

    return {
        'regime': regime,
        'regime_label': REGIME_LABELS.get(regime, regime),
        'color': REGIME_COLORS.get(regime, '#F59E0B'),
        'nifty_price': round(nifty_price, 2),
        'nifty_change_pct': round(nifty_change_pct, 2),
        'vix': round(vix, 2),
        'vix_change_pct': round(vix_change_pct, 2),
        'fii_net': round(fii_net, 0),
        'dii_net': round(dii_net, 0),
        'above_200_ema': nifty_price > nifty_ema_200,
        'probabilities': probs,
        'live': is_live
    }


@st.cache_data(ttl=300)
def generate_signals(n=20):
    np.random.seed(int(datetime.now().timestamp()) % 10000)
    signals = []
    used = set()
    all_tickers = list(BASE_PRICES.keys())
    np.random.shuffle(all_tickers)
    for i, ticker in enumerate(all_tickers):
        if len(signals) >= n:
            break
        if ticker in used:
            continue
        used.add(ticker)
        base = BASE_PRICES[ticker]
        entry_low = base * np.random.uniform(0.98, 1.0)
        entry_high = base * np.random.uniform(1.0, 1.02)
        target1 = base * np.random.uniform(1.03, 1.06)
        target2 = base * np.random.uniform(1.06, 1.10)
        stop_loss = base * np.random.uniform(0.95, 0.98)
        rr = (target1 - base) / max(base - stop_loss, 1)
        confidence = min(95, 70 + np.random.uniform(0, 20))
        sector = SECTOR_MAP.get(ticker, 'Other')
        signals.append({
            'Rank': len(signals) + 1,
            'Ticker': ticker,
            'Sector': sector,
            'Strategy': np.random.choice(STRATEGY_LIST),
            'Entry Zone': f"₹{entry_low:,.0f}–{entry_high:,.0f}",
            'Target 1': f"₹{target1:,.0f}",
            'Target 2': f"₹{target2:,.0f}",
            'Stop Loss': f"₹{stop_loss:,.0f}",
            'R:R': f"{rr:.1f}:1",
            'Confidence': f"{confidence:.0f}%",
            'Hold': np.random.choice(['2-3d', '3-5d', '5-7d', '7-10d']),
        })
    return sorted(signals, key=lambda x: float(x['Confidence'].replace('%', '')), reverse=True)


@st.cache_data(ttl=300)
def generate_stock_data(symbol):
    np.random.seed(hash(symbol) % 2**32)
    base = BASE_PRICES.get(symbol, 1000)

    dates = pd.date_range(end=datetime.now(), periods=100, freq='D')
    returns = np.random.randn(100) * 0.02 + 0.001
    prices = base * np.exp(np.cumsum(returns))

    ohlcv = pd.DataFrame({
        'Date': dates,
        'Open': prices * (1 + np.random.randn(100) * 0.005),
        'High': 0.0, 'Low': 0.0,
        'Close': prices,
        'Volume': np.random.uniform(5e6, 15e6, 100).astype(int)
    })
    ohlcv['High'] = ohlcv[['Open', 'Close']].max(axis=1) * (1 + np.abs(np.random.randn(100)) * 0.01)
    ohlcv['Low'] = ohlcv[['Open', 'Close']].min(axis=1) * (1 - np.abs(np.random.randn(100)) * 0.01)

    close = ohlcv['Close']
    ema20 = close.ewm(span=20).mean()
    ema50 = close.ewm(span=50).mean()
    ema200 = close.ewm(span=200, min_periods=1).mean()

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    rsi = (100 - (100 / (1 + rs))).fillna(50)

    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9).mean()
    macd_hist = macd_line - signal_line

    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    bb_upper = (sma20 + 2 * std20).bfill()
    bb_lower = (sma20 - 2 * std20).bfill()
    bb_middle = sma20.bfill()

    typical = (ohlcv['High'] + ohlcv['Low'] + ohlcv['Close']) / 3
    cum_tp_vol = (typical * ohlcv['Volume']).cumsum()
    cum_vol = ohlcv['Volume'].cumsum()
    vwap = cum_tp_vol / cum_vol

    high_52w = ohlcv['High'].max()
    low_52w = ohlcv['Low'].min()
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

    current_price = round(prices[-1], 2)

    return {
        'symbol': symbol,
        'current_price': current_price,
        'change': round(prices[-1] - prices[-2], 2),
        'change_pct': round((prices[-1] - prices[-2]) / prices[-2] * 100, 2),
        'high_52w': round(high_52w, 2),
        'low_52w': round(low_52w, 2),
        'ohlcv': ohlcv,
        'ema20': ema20, 'ema50': ema50, 'ema200': ema200,
        'rsi': rsi, 'macd': macd_line, 'macd_signal': signal_line, 'macd_hist': macd_hist,
        'bb_upper': bb_upper, 'bb_middle': bb_middle, 'bb_lower': bb_lower,
        'vwap': vwap,
        'fib_levels': fib_levels,
        'fundamentals': {
            'P/E Ratio': round(np.random.uniform(15, 40), 2),
            'P/B Ratio': round(np.random.uniform(2, 8), 2),
            'ROE (%)': round(np.random.uniform(12, 28), 2),
            'ROCE (%)': round(np.random.uniform(10, 25), 2),
            'Debt/Equity': round(np.random.uniform(0, 1), 2),
            'Div Yield (%)': round(np.random.uniform(0, 3), 2),
            'Market Cap': f"₹{np.random.uniform(1, 15):.1f} L Cr",
            'Book Value': round(current_price / np.random.uniform(2, 8), 2),
            'EPS': round(current_price / np.random.uniform(15, 40), 2)
        },
        'news': [
            {'headline': f'{symbol} reports strong Q3 results', 'sentiment': 0.75, 'source': 'ET', 'time': '2h ago'},
            {'headline': f'Analysts upgrade {symbol} target price', 'sentiment': 0.6, 'source': 'Mint', 'time': '5h ago'},
            {'headline': f'{symbol} expansion plans on track', 'sentiment': 0.5, 'source': 'BS', 'time': '1d ago'},
        ]
    }


def get_strategy_info():
    return [
        {'name': 'ORB Modified', 'win_rate': 72, 'avg_rr': 2.1, 'best_regime': 'Bull Volatile', 'allocation': 15},
        {'name': 'VWAP Reversal', 'win_rate': 68, 'avg_rr': 1.8, 'best_regime': 'Sideways', 'allocation': 10},
        {'name': 'Expiry Day Momentum', 'win_rate': 75, 'avg_rr': 2.5, 'best_regime': 'Bull Trending', 'allocation': 8},
        {'name': 'Gap and Go/Fade', 'win_rate': 65, 'avg_rr': 2.0, 'best_regime': 'All Regimes', 'allocation': 12},
        {'name': 'Institutional Order Block', 'win_rate': 78, 'avg_rr': 2.8, 'best_regime': 'Bull Trending', 'allocation': 15},
        {'name': 'Momentum + Delivery %', 'win_rate': 82, 'avg_rr': 2.4, 'best_regime': 'Bull Trending', 'allocation': 18},
        {'name': 'BB Squeeze', 'win_rate': 70, 'avg_rr': 2.2, 'best_regime': 'Low Volatility', 'allocation': 10},
        {'name': 'FII Divergence', 'win_rate': 74, 'avg_rr': 2.3, 'best_regime': 'Bull Volatile', 'allocation': 12},
        {'name': 'PEAD (Earnings)', 'win_rate': 80, 'avg_rr': 3.0, 'best_regime': 'All Regimes', 'allocation': 15},
        {'name': '52-Week Breakout + OI', 'win_rate': 76, 'avg_rr': 2.6, 'best_regime': 'Bull Trending', 'allocation': 14},
        {'name': 'Quality Momentum', 'win_rate': 85, 'avg_rr': 2.5, 'best_regime': 'Bull Trending', 'allocation': 20},
        {'name': 'Sector Rotation', 'win_rate': 71, 'avg_rr': 2.0, 'best_regime': 'All Regimes', 'allocation': 10},
        {'name': 'Small Cap Value', 'win_rate': 78, 'avg_rr': 3.2, 'best_regime': 'Bull Trending', 'allocation': 15},
    ]





def get_sector_heatmap():
    sectors = ['IT', 'Banking', 'Pharma', 'Auto', 'FMCG', 'Metal', 'Energy', 'Realty']
    np.random.seed(int(datetime.now().timestamp()) % 1000)
    return pd.DataFrame({
        'Sector': sectors,
        'Change (%)': [round(np.random.uniform(-3, 4), 2) for _ in sectors]
    })


@st.cache_data(ttl=300)
def generate_screener_data():
    """Generate full NSE stock screener dataset with all metrics"""
    np.random.seed(int(datetime.now().timestamp() // 300) % 99999)
    rows = []
    for sym in NSE_STOCKS_ALL:
        seed = hash(sym) % (2**31)
        rng = np.random.RandomState(seed)
        # Use known base price or generate realistic one
        base = BASE_PRICES.get(sym, rng.uniform(100, 5000))
        # Daily noise
        noise = np.random.uniform(-0.04, 0.04)
        price = round(base * (1 + noise), 2)
        chg_pct = round(noise * 100, 2)
        # Volume (in lakhs)
        vol_lakh = round(rng.uniform(0.5, 500), 2)
        # Market cap tiers
        mcap_tier = rng.choice(['Large', 'Large', 'Mid', 'Mid', 'Small', 'Small', 'Micro'])
        mcap_multipliers = {'Large': rng.uniform(50000, 1500000),
                            'Mid': rng.uniform(5000, 50000),
                            'Small': rng.uniform(500, 5000),
                            'Micro': rng.uniform(50, 500)}
        mcap_cr = round(mcap_multipliers[mcap_tier], 0)
        # 52-week range
        high_52w = round(price * rng.uniform(1.05, 1.80), 2)
        low_52w = round(price * rng.uniform(0.40, 0.95), 2)
        pct_from_high = round((price - high_52w) / high_52w * 100, 2)
        pct_from_low = round((price - low_52w) / low_52w * 100, 2)
        # Technical indicators
        rsi = round(rng.uniform(25, 75), 1)
        pe = round(rng.uniform(8, 80), 1)
        pb = round(rng.uniform(0.5, 12), 1)
        roe = round(rng.uniform(5, 35), 1)
        roce = round(rng.uniform(5, 30), 1)
        debt_eq = round(rng.uniform(0, 3), 2)
        div_yield = round(rng.uniform(0, 5), 2)
        eps_growth = round(rng.uniform(-20, 60), 1)
        rev_growth = round(rng.uniform(-10, 40), 1)
        # Price vs EMAs
        ema20_diff = round(rng.uniform(-8, 8), 2)
        ema50_diff = round(rng.uniform(-15, 15), 2)
        ema200_diff = round(rng.uniform(-30, 30), 2)
        # Delivery %
        delivery_pct = round(rng.uniform(20, 85), 1)
        # MACD signal
        macd_signal = rng.choice(['Bullish', 'Bearish', 'Neutral'])
        bb_signal = rng.choice(['Breakout', 'Squeeze', 'Upper Band', 'Lower Band', 'Mid'])
        sector = SECTOR_MAP.get(sym, rng.choice(['IT', 'Banking', 'FMCG', 'Auto', 'Pharma',
                                                  'Metal', 'Energy', 'Chemicals', 'Consumer',
                                                  'Infra', 'Realty', 'NBFC', 'Power', 'Other']))
        rows.append({
            'Symbol': sym,
            'Sector': sector,
            'Price (₹)': price,
            'Change (%)': chg_pct,
            'Volume (L)': vol_lakh,
            'Mkt Cap (Cr)': mcap_cr,
            'Cap Type': mcap_tier,
            '52W High (₹)': high_52w,
            '52W Low (₹)': low_52w,
            '% from 52W High': pct_from_high,
            '% from 52W Low': pct_from_low,
            'RSI': rsi,
            'P/E': pe,
            'P/B': pb,
            'ROE (%)': roe,
            'ROCE (%)': roce,
            'Debt/Eq': debt_eq,
            'Div Yield (%)': div_yield,
            'EPS Gr (%)': eps_growth,
            'Rev Gr (%)': rev_growth,
            'vs EMA20 (%)': ema20_diff,
            'vs EMA50 (%)': ema50_diff,
            'vs EMA200 (%)': ema200_diff,
            'Delivery (%)': delivery_pct,
            'MACD': macd_signal,
            'BB Signal': bb_signal,
        })
    return pd.DataFrame(rows)


def get_announcements():
    return pd.DataFrame([
        {'Symbol': 'RELIANCE', 'Type': 'Board Meeting', 'Date': 'Jan 15', 'Impact': 'HIGH'},
        {'Symbol': 'TCS', 'Type': 'Buyback', 'Date': 'Jan 14', 'Impact': 'HIGH'},
        {'Symbol': 'HDFCBANK', 'Type': 'Dividend', 'Date': 'Jan 13', 'Impact': 'MEDIUM'},
        {'Symbol': 'INFY', 'Type': 'Results', 'Date': 'Jan 12', 'Impact': 'HIGH'},
        {'Symbol': 'ICICIBANK', 'Type': 'Credit Rating', 'Date': 'Jan 11', 'Impact': 'LOW'},
    ])


def get_news_sentiment():
    return [
        {'headline': 'RBI keeps repo rate unchanged at 6.5%', 'source': 'ET', 'sentiment': 0.65, 'stocks': ['HDFCBANK', 'ICICIBANK', 'SBIN']},
        {'headline': 'IT sector faces headwinds as US spending slows', 'source': 'Mint', 'sentiment': -0.42, 'stocks': ['TCS', 'INFY', 'WIPRO']},
        {'headline': 'Reliance Jio reports record subscriber additions', 'source': 'BS', 'sentiment': 0.78, 'stocks': ['RELIANCE']},
        {'headline': 'Auto sales disappoint in December', 'source': 'CNBC', 'sentiment': -0.31, 'stocks': ['MARUTI', 'TATAMOTORS', 'M&M']},
        {'headline': 'FII buying in banking stocks at 6-month high', 'source': 'ET', 'sentiment': 0.55, 'stocks': ['HDFCBANK', 'ICICIBANK', 'KOTAKBANK']},
    ]


def get_intraday_signals():
    return [
        {'ticker': 'RELIANCE', 'setup': 'ORB Breakout', 'entry': 2865, 'target': 2910, 'sl': 2840, 'time': '10:05', 'pnl': '+1.2%', 'status': 'ACTIVE'},
        {'ticker': 'TCS', 'setup': 'VWAP Bounce', 'entry': 4135, 'target': 4180, 'sl': 4110, 'time': '11:30', 'pnl': '+0.8%', 'status': 'ACTIVE'},
        {'ticker': 'INFY', 'setup': 'Gap Fill', 'entry': 1895, 'target': 1930, 'sl': 1875, 'time': '09:35', 'pnl': '+1.5%', 'status': 'TARGET HIT'},
        {'ticker': 'HDFCBANK', 'setup': 'VWAP Reject', 'entry': 1685, 'target': 1720, 'sl': 1665, 'time': '12:15', 'pnl': '-0.4%', 'status': 'ACTIVE'},
        {'ticker': 'SBIN', 'setup': 'BB Squeeze', 'entry': 825, 'target': 845, 'sl': 812, 'time': '10:45', 'pnl': '+0.6%', 'status': 'ACTIVE'},
        {'ticker': 'ICICIBANK', 'setup': 'Momentum Break', 'entry': 1125, 'target': 1155, 'sl': 1108, 'time': '11:00', 'pnl': '-1.1%', 'status': 'SL HIT'},
    ]


# ==================== CHART BUILDERS ====================

def build_candlestick_chart(stock_data, show_ema20=True, show_ema50=False, show_vwap=True, show_bb=False, show_fib=False):
    ohlcv = stock_data['ohlcv'].tail(60)
    idx = ohlcv.index

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.15, 0.15, 0.15],
        subplot_titles=('', 'RSI (14)', 'MACD', 'Volume')
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=ohlcv['Date'], open=ohlcv['Open'], high=ohlcv['High'],
        low=ohlcv['Low'], close=ohlcv['Close'],
        increasing_line_color='#10B981', decreasing_line_color='#EF4444',
        increasing_fillcolor='#10B981', decreasing_fillcolor='#EF4444',
        name='OHLC'
    ), row=1, col=1)

    # Indicators on price chart
    if show_ema20:
        fig.add_trace(go.Scatter(x=ohlcv['Date'], y=stock_data['ema20'].loc[idx],
            mode='lines', name='EMA 20', line=dict(color='#3B82F6', width=1.5)), row=1, col=1)
    if show_ema50:
        fig.add_trace(go.Scatter(x=ohlcv['Date'], y=stock_data['ema50'].loc[idx],
            mode='lines', name='EMA 50', line=dict(color='#F59E0B', width=1.5)), row=1, col=1)
    if show_vwap:
        fig.add_trace(go.Scatter(x=ohlcv['Date'], y=stock_data['vwap'].loc[idx],
            mode='lines', name='VWAP', line=dict(color='#10B981', width=1, dash='dot')), row=1, col=1)
    if show_bb:
        fig.add_trace(go.Scatter(x=ohlcv['Date'], y=stock_data['bb_upper'].loc[idx],
            mode='lines', name='BB Upper', line=dict(color='#8B5CF6', width=1, dash='dash')), row=1, col=1)
        fig.add_trace(go.Scatter(x=ohlcv['Date'], y=stock_data['bb_lower'].loc[idx],
            mode='lines', name='BB Lower', line=dict(color='#8B5CF6', width=1, dash='dash'),
            fill='tonexty', fillcolor='rgba(139,92,246,0.05)'), row=1, col=1)
    if show_fib:
        for level, price in stock_data['fib_levels'].items():
            fig.add_hline(y=price, line_dash='dash', line_color='#F59E0B',
                opacity=0.4, annotation_text=f"Fib {level}", row=1, col=1)

    # RSI
    rsi = stock_data['rsi'].loc[idx]
    fig.add_trace(go.Scatter(x=ohlcv['Date'], y=rsi, mode='lines', name='RSI',
        line=dict(color='#3B82F6', width=1.5)), row=2, col=1)
    fig.add_hline(y=70, line_dash='dash', line_color='#EF4444', opacity=0.5, row=2, col=1)
    fig.add_hline(y=30, line_dash='dash', line_color='#10B981', opacity=0.5, row=2, col=1)
    fig.add_hline(y=50, line_color='#1E293B', row=2, col=1)

    # MACD
    macd_vals = stock_data['macd'].loc[idx]
    signal_vals = stock_data['macd_signal'].loc[idx]
    hist_vals = stock_data['macd_hist'].loc[idx]
    # FIX: use rgba() instead of 8-char hex colors
    macd_colors = ['rgba(16,185,145,1)' if v >= 0 else 'rgba(239,68,68,1)' for v in hist_vals]

    fig.add_trace(go.Bar(x=ohlcv['Date'], y=hist_vals, name='MACD Hist',
        marker_color=macd_colors, opacity=0.6), row=3, col=1)
    fig.add_trace(go.Scatter(x=ohlcv['Date'], y=macd_vals, mode='lines', name='MACD',
        line=dict(color='#3B82F6', width=1.5)), row=3, col=1)
    fig.add_trace(go.Scatter(x=ohlcv['Date'], y=signal_vals, mode='lines', name='Signal',
        line=dict(color='#F59E0B', width=1.5)), row=3, col=1)

    # Volume
    # FIX: use rgba() instead of 8-char hex colors (#10B98180 -> rgba, #EF444480 -> rgba)
    vol_colors = ['rgba(16,185,145,0.5)' if c >= o else 'rgba(239,68,68,0.5)'
                  for c, o in zip(ohlcv['Close'], ohlcv['Open'])]
    fig.add_trace(go.Bar(x=ohlcv['Date'], y=ohlcv['Volume'], name='Volume',
        marker_color=vol_colors), row=4, col=1)

    fig.update_layout(
        height=800,
        template='plotly_dark',
        paper_bgcolor='#111827',
        plot_bgcolor='#0A0E1A',
        font=dict(family='JetBrains Mono, monospace', color='#94A3B8', size=11),
        showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1,
                    font=dict(size=10)),
        xaxis_rangeslider_visible=False,
        margin=dict(l=60, r=20, t=30, b=20),
    )
    fig.update_xaxes(gridcolor='#1E293B', showgrid=True)
    fig.update_yaxes(gridcolor='#1E293B', showgrid=True)

    return fig


def build_equity_curve(equity, capital):
    fig = go.Figure()
    x = list(range(len(equity)))

    fig.add_trace(go.Scatter(
        x=x, y=equity, mode='lines', name='Portfolio',
        line=dict(color='#3B82F6', width=2),
        fill='tozeroy', fillcolor='rgba(59,130,246,0.1)'
    ))
    fig.add_hline(y=capital, line_dash='dash', line_color='#F59E0B', opacity=0.5,
                  annotation_text='Initial Capital')

    fig.update_layout(
        height=350,
        template='plotly_dark',
        paper_bgcolor='#111827',
        plot_bgcolor='#0A0E1A',
        font=dict(family='JetBrains Mono, monospace', color='#94A3B8'),
        xaxis_title='Trade #', yaxis_title='Portfolio Value (₹)',
        margin=dict(l=60, r=20, t=20, b=40),
    )
    fig.update_xaxes(gridcolor='#1E293B')
    fig.update_yaxes(gridcolor='#1E293B')
    return fig


def build_sector_chart(df):
    # Proper heatmap using go.Heatmap
    sectors = df['Sector'].tolist()
    values = df['Change (%)'].tolist()

    fig = go.Figure(go.Heatmap(
        z=[values],
        x=sectors,
        y=['Change (%)'],
        colorscale=[[0, '#EF4444'], [0.5, '#1E293B'], [1, '#10B981']],
        zmid=0,
        text=[[f"{v:+.2f}%" for v in values]],
        texttemplate="%{text}",
        textfont=dict(size=12, family='JetBrains Mono'),
        showscale=True,
        colorbar=dict(thickness=10, len=0.8, tickfont=dict(size=9))
    ))
    fig.update_layout(
        height=120,
        template='plotly_dark',
        paper_bgcolor='#111827',
        plot_bgcolor='#111827',
        font=dict(family='JetBrains Mono, monospace', color='#94A3B8', size=11),
        margin=dict(l=10, r=60, t=10, b=30),
        yaxis=dict(showticklabels=False),
        xaxis=dict(tickangle=-20),
    )
    return fig

# ==================== SIDEBAR ====================

with st.sidebar:
    st.markdown("### 📊 NSE QUANT")
    st.markdown("---")

    # Fyers API Config
    st.markdown("##### 📡 FYERS API")

    saved_app_id = st.session_state.get('fyers_app_id_saved', '')
    saved_secret = st.session_state.get('fyers_secret_saved', '')

    fyers_app_id = st.text_input("App ID (Client ID)", value=saved_app_id, key="fyers_app_id",
                                  help="Get from https://myapi.fyers.in/dashboard")
    fyers_secret = st.text_input("Secret Key", value=saved_secret, type="password", key="fyers_secret")

    if st.button("🔗 Step 1: Get Auth URL", use_container_width=True, key="fyers_get_url"):
        if fyers_app_id and fyers_secret:
            _client = FyersClient(app_id=fyers_app_id, secret_key=fyers_secret)
            auth_url = _client.get_auth_url()
            st.session_state['fyers_auth_url'] = auth_url
            st.session_state['fyers_pending_app_id'] = fyers_app_id
            st.session_state['fyers_pending_secret'] = fyers_secret
        else:
            st.warning("Enter App ID and Secret Key first")

    if st.session_state.get('fyers_auth_url'):
        st.markdown(f"[🌐 Open Login URL]({st.session_state['fyers_auth_url']})", unsafe_allow_html=False)
        auth_code = st.text_input("Paste auth_code from redirect URL", key="fyers_auth_code",
                                   placeholder="eyJhbGci...")
        if st.button("✅ Step 2: Activate Token", use_container_width=True, key="fyers_activate"):
            if auth_code:
                _client = FyersClient(
                    app_id=st.session_state['fyers_pending_app_id'],
                    secret_key=st.session_state['fyers_pending_secret']
                )
                success = _client.generate_token(auth_code)
                if success:
                    # Save to file
                    _save_paths = [
                        r'C:\Users\siddh\Desktop\app-main\backend\fyers_config.json',
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'backend', 'fyers_config.json'),
                    ]
                    for _p in _save_paths:
                        try:
                            os.makedirs(os.path.dirname(_p), exist_ok=True)
                            with open(_p, 'w') as _f:
                                _json.dump({
                                    'app_id': st.session_state['fyers_pending_app_id'],
                                    'secret_key': st.session_state['fyers_pending_secret'],
                                    'access_token': _client.access_token,
                                    'updated_at': datetime.now().isoformat()
                                }, _f)
                            break
                        except:
                            continue
                    st.session_state['fyers_connected'] = True
                    st.session_state['fyers_live'] = True
                    st.session_state['fyers_token_saved'] = _client.access_token
                    st.session_state['fyers_auth_url'] = None
                    st.success("🎉 OAuth successful! Live data enabled.")
                else:
                    st.error("❌ Token failed. Auth code may be expired — get a new URL.")
            else:
                st.warning("Paste the auth_code first")

    # Status indicator
    if st.session_state.get('fyers_live'):
        st.markdown(
            "<div style='background:#10B98120;border:1px solid #10B981;border-radius:4px;padding:6px 10px;"
            "font-size:0.8rem;color:#10B981;margin-top:8px;'>🟢 LIVE DATA ACTIVE</div>",
            unsafe_allow_html=True
        )
    elif st.session_state.get('fyers_connected'):
        st.markdown(
            "<div style='background:#F59E0B20;border:1px solid #F59E0B;border-radius:4px;padding:6px 10px;"
            "font-size:0.8rem;color:#F59E0B;margin-top:8px;'>🟡 CONFIG SAVED — Complete OAuth for live data</div>",
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            "<div style='background:#EF444420;border:1px solid #EF4444;border-radius:4px;padding:6px 10px;"
            "font-size:0.8rem;color:#EF4444;margin-top:8px;'>🔴 NOT CONNECTED — Mock data</div>",
            unsafe_allow_html=True
        )

    st.caption("Get credentials from [myapi.fyers.in](https://myapi.fyers.in/dashboard)")

    st.markdown("---")

    # Capital & Risk
    st.markdown("##### 💰 CAPITAL & RISK")
    capital = st.number_input("Capital (₹)", min_value=0, max_value=100000000,
                               value=500000, step=10000, key="capital")
    risk_pct = st.slider("Risk per Trade (%)", min_value=0.5, max_value=3.0,
                          value=1.0, step=0.25, key="risk_pct")

    st.markdown("---")

    # Quick Stats
    st.markdown("##### 📊 QUICK STATS")
    c1, c2 = st.columns(2)
    c1.metric("Strategies", "13")
    c2.metric("Risk ₹", f"₹{capital * risk_pct / 100:,.0f}")


# ==================== HEADER ====================

regime = detect_market_regime()

# Header row
h1, h2, h3, h4, h5 = st.columns([2, 1.5, 1, 1, 1])
with h1:
    regime_color = regime['color']
    st.markdown(
        f"<h2 style='margin:0;font-family:JetBrains Mono;color:#3B82F6;'>NSE QUANT</h2>"
        f"<span class='regime-badge' style='background:{regime_color}20;color:{regime_color};border:1px solid {regime_color}40;'>"
        f"{regime['regime_label']}</span>",
        unsafe_allow_html=True
    )
with h2:
    nifty_delta = f"{regime['nifty_change_pct']:+.2f}%"
    live_tag = " 🟢" if regime.get('live') else " 🟡"
    st.metric("NIFTY 50" + live_tag, f"{regime['nifty_price']:,.2f}", nifty_delta)
with h3:
    st.metric("INDIA VIX", f"{regime['vix']:.2f}", f"{regime['vix_change_pct']:+.1f}%")
with h4:
    fii_color = "normal" if regime['fii_net'] >= 0 else "inverse"
    st.metric("FII Flow", format_lakh_crore(regime['fii_net']),
              f"{'🟢' if regime['fii_net'] >= 0 else '🔴'}")
with h5:
    st.metric("DII Flow", format_lakh_crore(regime['dii_net']),
              f"{'🟢' if regime['dii_net'] >= 0 else '🔴'}")

st.markdown("---")


# ==================== MAIN TABS ====================

tab_cmd, tab_stock, tab_strat, tab_bt, tab_risk, tab_sent, tab_intra, tab_screener = st.tabs([
    "📊 COMMAND CENTER",
    "🔍 STOCK DEEP DIVE",
    "🧪 STRATEGY LAB",
    "📈 BACKTEST SUITE",
    "⚖️ RISK MANAGER",
    "📰 SENTIMENT HUB",
    "⚡ INTRADAY MONITOR",
    "🔎 SCREENER",
])


# ==================== TAB 1: COMMAND CENTER ====================
with tab_cmd:
    col_main, col_side = st.columns([3, 1])

    with col_main:
        st.markdown("#### 🎯 TOP 20 SIGNALS")
        signals = generate_signals(20)

        # Render as HTML table with colored columns
        rows_html = ""
        for s in signals:
            conf_val = float(s['Confidence'].replace('%', ''))
            conf_color = '#10B981' if conf_val >= 80 else ('#F59E0B' if conf_val >= 70 else '#94A3B8')
            rows_html += (
                f"<tr>"
                f"<td style='color:#94A3B8'>{s['Rank']}</td>"
                f"<td style='font-weight:600;color:#F8FAFC'>{s['Ticker']}</td>"
                f"<td style='color:#3B82F6;font-size:0.75rem'>{s.get('Sector','')}</td>"
                f"<td style='color:#94A3B8;font-size:0.8rem'>{s['Strategy']}</td>"
                f"<td style='font-family:JetBrains Mono'>{s['Entry Zone']}</td>"
                f"<td style='color:#10B981;font-family:JetBrains Mono;font-weight:600'>{s['Target 1']}</td>"
                f"<td style='color:#10B981;font-family:JetBrains Mono;font-weight:600'>{s['Target 2']}</td>"
                f"<td style='color:#EF4444;font-family:JetBrains Mono;font-weight:600'>{s['Stop Loss']}</td>"
                f"<td style='color:#94A3B8;font-family:JetBrains Mono'>{s['R:R']}</td>"
                f"<td style='color:{conf_color};font-family:JetBrains Mono;font-weight:600'>{s['Confidence']}</td>"
                f"<td style='color:#94A3B8'>{s['Hold']}</td>"
                f"</tr>"
            )
        st.markdown(
            f"<div style='overflow-x:auto'><table style='width:100%;border-collapse:collapse;font-size:0.85rem;'>"
            f"<thead><tr style='border-bottom:1px solid #1E293B;color:#475569;font-size:0.7rem;text-transform:uppercase;'>"
            f"<th style='padding:6px 8px;text-align:left'>#</th>"
            f"<th style='padding:6px 8px;text-align:left'>Ticker</th>"
            f"<th style='padding:6px 8px;text-align:left'>Sector</th>"
            f"<th style='padding:6px 8px;text-align:left'>Strategy</th>"
            f"<th style='padding:6px 8px;text-align:left'>Entry Zone</th>"
            f"<th style='padding:6px 8px;text-align:left'>Target 1</th>"
            f"<th style='padding:6px 8px;text-align:left'>Target 2</th>"
            f"<th style='padding:6px 8px;text-align:left'>Stop Loss</th>"
            f"<th style='padding:6px 8px;text-align:left'>R:R</th>"
            f"<th style='padding:6px 8px;text-align:left'>Confidence</th>"
            f"<th style='padding:6px 8px;text-align:left'>Hold</th>"
            f"</tr></thead>"
            f"<tbody style='color:#F8FAFC'>{rows_html}</tbody></table></div>",
            unsafe_allow_html=True
        )

    with col_side:
        st.markdown("#### 📊 REGIME DETAILS")
        above_ema_text = "Above ✓" if regime['above_200_ema'] else "Below ✗"
        above_ema_color = "#10B981" if regime['above_200_ema'] else "#EF4444"
        st.markdown(f"**Nifty vs 200 EMA:** <span style='color:{above_ema_color}'>{above_ema_text}</span>",
                    unsafe_allow_html=True)

        vix_level = "Low (< 15)" if regime['vix'] < 15 else ("Medium (15-20)" if regime['vix'] < 20 else "High (> 20)")
        vix_color = "#10B981" if regime['vix'] < 15 else ("#F59E0B" if regime['vix'] < 20 else "#EF4444")
        st.markdown(f"**VIX Level:** <span style='color:{vix_color}'>{vix_level}</span>",
                    unsafe_allow_html=True)

        st.markdown("#### 🔥 SECTOR HEATMAP")
        sector_df = get_sector_heatmap()
        _max_abs = max(abs(sector_df['Change (%)'].max()), abs(sector_df['Change (%)'].min()), 0.01)
        _cells = ""
        for _, _row in sector_df.iterrows():
            _v = _row['Change (%)']
            _intensity = min(int(abs(_v) / _max_abs * 180), 180)
            _bg = f"rgba(16,185,129,{_intensity/255:.2f})" if _v >= 0 else f"rgba(239,68,68,{_intensity/255:.2f})"
            _cells += (
                f"<div style='background:{_bg};border:1px solid #1E293B;border-radius:4px;"
                f"padding:8px 4px;text-align:center;'>"
                f"<div style='font-size:0.7rem;color:#F8FAFC;font-weight:600;'>{_row['Sector']}</div>"
                f"<div style='font-family:JetBrains Mono;font-size:0.8rem;color:#F8FAFC;font-weight:700;'>"
                f"{'%+.2f' % _v}%</div></div>"
            )
        st.markdown(
            f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin-top:8px;'>{_cells}</div>",
            unsafe_allow_html=True
        )

        # Regime probabilities
        st.markdown("#### 🧠 REGIME PROBABILITIES")
        for r, p in regime['probabilities'].items():
            color = REGIME_COLORS.get(r, '#94A3B8')
            label = REGIME_LABELS.get(r, r)
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;margin-bottom:4px;'>"
                f"<span style='color:{color};font-size:0.8rem;'>{label}</span>"
                f"<span style='font-family:JetBrains Mono;font-size:0.8rem;'>{p:.1%}</span></div>",
                unsafe_allow_html=True
            )


# ==================== TAB 2: STOCK DEEP DIVE ====================
with tab_stock:
    selected_stock = st.selectbox("Select Stock", NSE_STOCKS[:8], key="stock_select")
    stock_data = generate_stock_data(selected_stock)

    # Header
    s1, s2 = st.columns([3, 1])
    with s1:
        st.markdown(f"### {stock_data['symbol']}")
        chg_color = '#10B981' if stock_data['change_pct'] >= 0 else '#EF4444'
        st.markdown(
            f"52W High: <span style='color:#10B981'>₹{stock_data['high_52w']:,.2f}</span> | "
            f"52W Low: <span style='color:#EF4444'>₹{stock_data['low_52w']:,.2f}</span>",
            unsafe_allow_html=True
        )
    with s2:
        st.markdown(
            f"<div style='text-align:right;'>"
            f"<div style='font-family:JetBrains Mono;font-size:1.8rem;font-weight:700;'>₹{stock_data['current_price']:,.2f}</div>"
            f"<div style='color:{chg_color};font-family:JetBrains Mono;'>"
            f"{stock_data['change']:+.2f} ({stock_data['change_pct']:+.2f}%)</div></div>",
            unsafe_allow_html=True
        )

    # Chart controls
    ch1, ch2, ch3, ch4, ch5 = st.columns(5)
    show_ema20 = ch1.checkbox("EMA 20", value=True, key="ema20")
    show_ema50 = ch2.checkbox("EMA 50", value=False, key="ema50")
    show_vwap = ch3.checkbox("VWAP", value=True, key="vwap")
    show_bb = ch4.checkbox("Bollinger", value=False, key="bb")
    show_fib = ch5.checkbox("Fibonacci", value=False, key="fib")

    # Main chart
    chart = build_candlestick_chart(stock_data, show_ema20, show_ema50, show_vwap, show_bb, show_fib)
    st.plotly_chart(chart, use_container_width=True)

    # Fundamentals + News
    f1, f2 = st.columns(2)
    with f1:
        st.markdown("#### 📊 Fundamentals")
        fund = stock_data['fundamentals']
        fc1, fc2, fc3, fc4 = st.columns(4)
        items = list(fund.items())
        for i, (k, v) in enumerate(items[:4]):
            [fc1, fc2, fc3, fc4][i].metric(k, str(v))
        fc5, fc6, fc7, fc8 = st.columns(4)
        for i, (k, v) in enumerate(items[4:8]):
            [fc5, fc6, fc7, fc8][i].metric(k, str(v))
        if len(items) > 8:
            st.metric(items[8][0], str(items[8][1]))

    with f2:
        st.markdown("#### 📰 Recent News")
        for n in stock_data['news']:
            sent_color = '#10B981' if n['sentiment'] > 0.3 else ('#EF4444' if n['sentiment'] < -0.3 else '#3B82F6')
            sent_label = 'BULLISH' if n['sentiment'] > 0.3 else ('BEARISH' if n['sentiment'] < -0.3 else 'NEUTRAL')
            st.markdown(
                f"<div class='news-item'>"
                f"<p style='margin-bottom:4px;'>{n['headline']}</p>"
                f"<div style='display:flex;justify-content:space-between;'>"
                f"<span style='color:{sent_color};font-size:0.75rem;font-weight:600;'>{sent_label}</span>"
                f"<span style='color:#475569;font-size:0.75rem;'>{n['source']} &bull; {n['time']}</span>"
                f"</div></div>",
                unsafe_allow_html=True
            )


# ==================== TAB 3: STRATEGY LAB ====================
with tab_strat:
    st.markdown("#### 🧪 STRATEGY LAB")
    st.caption("Configure, analyze, and backtest individual strategies")

    strategies = get_strategy_info()

    # Grid of strategy cards (3 per row)
    for i in range(0, len(strategies), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            if i + j < len(strategies):
                s = strategies[i + j]
                with col:
                    wr_color = '#10B981' if s['win_rate'] >= 80 else ('#F59E0B' if s['win_rate'] >= 70 else '#94A3B8')
                    st.markdown(
                        f"<div class='strategy-card'>"
                        f"<div style='display:flex;justify-content:space-between;margin-bottom:8px;'>"
                        f"<span style='font-weight:600;'>{s['name']}</span>"
                        f"<span style='background:rgba(59,130,246,0.1);color:#3B82F6;padding:2px 8px;border-radius:2px;font-size:0.7rem;'>{s['allocation']}% alloc</span>"
                        f"</div>"
                        f"<div style='display:grid;grid-template-columns:1fr 1fr;gap:4px;margin-bottom:8px;'>"
                        f"<div><span style='color:#475569;font-size:0.7rem;text-transform:uppercase;'>Win Rate</span><br>"
                        f"<span style='font-family:JetBrains Mono;font-size:1rem;font-weight:600;color:{wr_color};'>{s['win_rate']}%</span></div>"
                        f"<div><span style='color:#475569;font-size:0.7rem;text-transform:uppercase;'>Avg R:R</span><br>"
                        f"<span style='font-family:JetBrains Mono;font-size:1rem;font-weight:600;'>{s['avg_rr']}:1</span></div>"
                        f"</div>"
                        f"<div style='font-size:0.8rem;color:#94A3B8;'>Best in: <span style='color:#3B82F6;'>{s['best_regime']}</span></div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    if col.button(f"Backtest", key=f"bt_{s['name']}", use_container_width=True):
                        st.session_state['backtest_strategy'] = s['name']
                        st.session_state['run_backtest'] = True


# ==================== TAB 4: BACKTEST SUITE ====================
with tab_bt:
    st.markdown("#### 📈 BACKTEST SUITE")

    bt_strategy = st.selectbox("Strategy", STRATEGY_LIST, key="bt_strat_select")

    bc1, bc2, bc3 = st.columns(3)
    bt_capital = bc1.number_input("Capital (₹)", value=capital, step=50000, key="bt_cap")
    bt_start = bc2.date_input("Start Date", value=datetime(2023, 1, 1), key="bt_start")
    bt_end = bc3.date_input("End Date", value=datetime(2025, 1, 1), key="bt_end")

    if st.button("🚀 Run Backtest", use_container_width=True, key="run_bt_btn"):

        st.session_state['bt_results'] = run_backtest_with_progress(
            bt_capital,
            bt_strategy,
            start=bt_start.strftime("%Y-%m-%d"),
            end=bt_end.strftime("%Y-%m-%d"),
    )
    st.session_state['bt_name'] = bt_strategy

    # Also check if a strategy button was clicked from Strategy Lab
    if st.session_state.get('run_backtest', False):
        strat_name = st.session_state.get('backtest_strategy', bt_strategy)
        st.session_state['bt_results'] = generate_backtest(capital, strat_name)
        st.session_state['bt_name'] = strat_name
        st.session_state['run_backtest'] = False

    results = st.session_state.get('bt_results')
    if results:
        st.markdown(f"**Strategy:** {st.session_state.get('bt_name', bt_strategy)}")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        tr_color = "normal" if results['total_return'] >= 0 else "inverse"
        m1.metric("Total Return", f"{results['total_return']:.2f}%",
                   delta=f"{results['total_return']:+.1f}%")
        m2.metric("CAGR", f"{results['cagr']:.2f}%")
        m3.metric("Sharpe Ratio", f"{results['sharpe']:.2f}")
        m4.metric("Max Drawdown", f"-{results['max_drawdown']:.2f}%")
        m5.metric("Win Rate", f"{results['win_rate']:.1f}%")
        m6.metric("Profit Factor", f"{results['profit_factor']:.2f}")

        st.markdown("##### 📈 Equity Curve")
        eq_fig = build_equity_curve(results['equity_curve'], bt_capital)
        st.plotly_chart(eq_fig, use_container_width=True)

        em1, em2 = st.columns(2)
        em1.metric("Total Trades", results['total_trades'])
        em2.metric("Final Capital", f"₹{results['equity_curve'][-1]:,.0f}")
    else:
        st.info("Select a strategy and click 'Run Backtest' to see results, or click Backtest on a Strategy Lab card.")


# ==================== TAB 5: RISK MANAGER ====================
with tab_risk:
    st.markdown("#### ⚖️ RISK MANAGER")

    r1, r2 = st.columns(2)

    with r1:
        st.markdown("##### 📐 Fixed Fractional")
        st.markdown(
            f"<div class='strategy-card'>"
            f"<div style='margin-bottom:12px;'>"
            f"<span style='color:#94A3B8;font-size:0.7rem;text-transform:uppercase;'>Risk per Trade</span><br>"
            f"<span style='font-family:JetBrains Mono;font-size:1.2rem;font-weight:600;'>{risk_pct}%</span></div>"
            f"<div style='margin-bottom:12px;'>"
            f"<span style='color:#94A3B8;font-size:0.7rem;text-transform:uppercase;'>Capital at Risk</span><br>"
            f"<span style='font-family:JetBrains Mono;font-size:1.2rem;font-weight:600;'>₹{capital * risk_pct / 100:,.0f}</span></div>"
            f"<div style='margin-bottom:12px;'>"
            f"<span style='color:#94A3B8;font-size:0.7rem;text-transform:uppercase;'>Max Positions</span><br>"
            f"<span style='font-family:JetBrains Mono;font-size:1.2rem;font-weight:600;'>{int(100 / risk_pct / 5)}</span></div>"
            f"<p style='color:#94A3B8;font-size:0.85rem;margin-top:12px;'>Simple, consistent risk. Best for most traders. "
            f"Risks a fixed percentage of capital on each trade.</p>"
            f"</div>",
            unsafe_allow_html=True
        )

    with r2:
        st.markdown("##### 📊 Kelly Criterion")
        st.markdown(
            f"<div class='strategy-card'>"
            f"<div style='margin-bottom:12px;'>"
            f"<span style='color:#94A3B8;font-size:0.7rem;text-transform:uppercase;'>Full Kelly</span><br>"
            f"<span style='font-family:JetBrains Mono;font-size:1.2rem;font-weight:600;color:#F59E0B;'>15.0%</span></div>"
            f"<div style='margin-bottom:12px;'>"
            f"<span style='color:#94A3B8;font-size:0.7rem;text-transform:uppercase;'>Half Kelly (Recommended)</span><br>"
            f"<span style='font-family:JetBrains Mono;font-size:1.2rem;font-weight:600;color:#3B82F6;'>7.5%</span></div>"
            f"<div style='margin-bottom:12px;'>"
            f"<span style='color:#94A3B8;font-size:0.7rem;text-transform:uppercase;'>Quarter Kelly</span><br>"
            f"<span style='font-family:JetBrains Mono;font-size:1.2rem;font-weight:600;color:#10B981;'>3.75%</span></div>"
            f"<p style='color:#94A3B8;font-size:0.85rem;margin-top:12px;'>Optimal growth with acceptable risk. "
            f"Half Kelly balances growth rate and drawdown protection.</p>"
            f"</div>",
            unsafe_allow_html=True
        )

    # Position Size Calculator
    st.markdown("---")
    st.markdown("##### 🧮 Position Size Calculator")
    pc1, pc2, pc3 = st.columns(3)
    entry_price = pc1.number_input("Entry Price (₹)", value=2850.0, step=10.0, key="ps_entry")
    stop_loss_price = pc2.number_input("🔴 Stop Loss (₹)", value=2790.0, step=10.0, key="ps_sl")
    target_price = pc3.number_input("🟢 Target Price (₹)", value=2950.0, step=10.0, key="ps_target")

    risk_per_share = abs(entry_price - stop_loss_price)
    if risk_per_share > 0:
        ff_risk_amt = capital * risk_pct / 100
        ff_shares = int(ff_risk_amt / risk_per_share)
        rr_ratio = (target_price - entry_price) / risk_per_share
        profit_amt = ff_shares * (target_price - entry_price)
        profit_pct = (target_price - entry_price) / entry_price * 100

        st.markdown(
            f"<div style='display:flex;gap:16px;padding:12px;background:#111827;border:1px solid #1E293B;"
            f"border-radius:6px;margin-bottom:12px;font-family:JetBrains Mono;'>"
            f"<div><span style='color:#94A3B8;font-size:0.65rem;text-transform:uppercase;'>Entry</span><br>"
            f"<span style='font-size:1.1rem;font-weight:600;'>₹{entry_price:,.2f}</span></div>"
            f"<div><span style='color:#94A3B8;font-size:0.65rem;text-transform:uppercase;'>Stop Loss</span><br>"
            f"<span style='font-size:1.1rem;font-weight:600;color:#EF4444;'>₹{stop_loss_price:,.2f}</span></div>"
            f"<div><span style='color:#94A3B8;font-size:0.65rem;text-transform:uppercase;'>Target</span><br>"
            f"<span style='font-size:1.1rem;font-weight:600;color:#10B981;'>₹{target_price:,.2f}</span></div>"
            f"<div><span style='color:#94A3B8;font-size:0.65rem;text-transform:uppercase;'>Profit %</span><br>"
            f"<span style='font-size:1.1rem;font-weight:600;color:#10B981;'>+{profit_pct:.2f}%</span></div>"
            f"<div><span style='color:#94A3B8;font-size:0.65rem;text-transform:uppercase;'>Profit ₹</span><br>"
            f"<span style='font-size:1.1rem;font-weight:600;color:#10B981;'>₹{profit_amt:,.0f}</span></div>"
            f"</div>",
            unsafe_allow_html=True
        )

        ps1, ps2, ps3, ps4 = st.columns(4)
        ps1.metric("Shares (FF)", ff_shares)
        ps2.metric("Position Value", f"₹{ff_shares * entry_price:,.0f}")
        ps3.metric("Risk Amount", f"₹{ff_risk_amt:,.0f}")
        ps4.metric("R:R Ratio", f"{rr_ratio:.1f}:1")


# ==================== TAB 6: SENTIMENT HUB ====================
with tab_sent:
    st.markdown("#### 📰 SENTIMENT HUB")

    se1, se2 = st.columns(2)

    with se1:
        st.markdown("##### 📢 Corporate Announcements")
        ann_df = get_announcements()
        for _, row in ann_df.iterrows():
            impact_colors = {'HIGH': '#EF4444', 'MEDIUM': '#F59E0B', 'LOW': '#94A3B8'}
            imp_color = impact_colors.get(row['Impact'], '#94A3B8')
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:12px;padding:10px 0;border-bottom:1px solid #1E293B;'>"
                f"<span style='background:#1E293B;padding:4px 8px;border-radius:2px;font-family:JetBrains Mono;font-size:0.75rem;color:#3B82F6;min-width:80px;text-align:center;'>{row['Symbol']}</span>"
                f"<span style='flex:1;font-size:0.85rem;'>{row['Type']}</span>"
                f"<span style='color:#475569;font-size:0.75rem;'>{row['Date']}</span>"
                f"<span style='background:{imp_color}15;color:{imp_color};padding:2px 8px;border-radius:2px;font-size:0.65rem;text-transform:uppercase;'>{row['Impact']}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

    with se2:
        st.markdown("##### 📰 News Sentiment (FinBERT)")
        news = get_news_sentiment()
        for n in news:
            sent_color = '#10B981' if n['sentiment'] > 0.3 else ('#EF4444' if n['sentiment'] < -0.3 else '#3B82F6')
            st.markdown(
                f"<div class='news-item'>"
                f"<p style='margin-bottom:6px;font-size:0.9rem;'>{n['headline']}</p>"
                f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
                f"<span style='color:#475569;font-size:0.75rem;'>{', '.join(n['stocks'])}</span>"
                f"<span style='font-family:JetBrains Mono;font-size:0.8rem;font-weight:600;color:{sent_color};'>"
                f"{n['sentiment']:+.2f}</span>"
                f"</div></div>",
                unsafe_allow_html=True
            )

    # Sentiment gauge
    st.markdown("---")
    avg_sentiment = np.mean([n['sentiment'] for n in news])
    sent_label = "BULLISH" if avg_sentiment > 0.2 else ("BEARISH" if avg_sentiment < -0.2 else "NEUTRAL")
    sent_color = "#10B981" if avg_sentiment > 0.2 else ("#EF4444" if avg_sentiment < -0.2 else "#F59E0B")
    st.markdown(
        f"<div style='text-align:center;padding:16px;'>"
        f"<span style='color:#94A3B8;font-size:0.8rem;text-transform:uppercase;'>Overall Market Sentiment</span><br>"
        f"<span style='font-family:JetBrains Mono;font-size:2rem;font-weight:700;color:{sent_color};'>"
        f"{sent_label} ({avg_sentiment:+.2f})</span></div>",
        unsafe_allow_html=True
    )


# ==================== TAB 7: INTRADAY MONITOR ====================
with tab_intra:
    st.markdown("#### ⚡ INTRADAY MONITOR")

    # Status bar
    im1, im2, im3, im4 = st.columns(4)
    im1.metric("Market Status", "OPEN")
    im2.metric("Next Refresh", "5 min")
    intraday_signals = get_intraday_signals()
    active_count = sum(1 for s in intraday_signals if s['status'] == 'ACTIVE')
    im3.metric("Active Signals", active_count)
    im4.metric("Day P&L", "+₹12,450")

    st.markdown("---")

    # Signal cards grid
    for i in range(0, len(intraday_signals), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            if i + j < len(intraday_signals):
                sig = intraday_signals[i + j]
                status_colors = {'ACTIVE': '#3B82F6', 'TARGET HIT': '#10B981', 'SL HIT': '#EF4444'}
                stat_color = status_colors.get(sig['status'], '#94A3B8')
                pnl_color = '#10B981' if sig['pnl'].startswith('+') else '#EF4444'

                with col:
                    st.markdown(
                        f"<div class='intraday-card'>"
                        f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>"
                        f"<div style='display:flex;align-items:center;gap:8px;'>"
                        f"<span style='font-weight:600;font-size:1.1rem;'>{sig['ticker']}</span>"
                        f"<span style='background:{stat_color}20;color:{stat_color};padding:2px 8px;border-radius:2px;font-size:0.65rem;font-weight:600;'>"
                        f"{sig['status']}</span></div>"
                        f"<span style='font-family:JetBrains Mono;font-size:1.2rem;font-weight:600;color:{pnl_color};'>{sig['pnl']}</span>"
                        f"</div>"
                        f"<div style='color:#94A3B8;font-size:0.8rem;margin-bottom:10px;'>{sig['setup']} &bull; Signal @ {sig['time']}</div>"
                        f"<div style='display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;'>"
                        f"<div><span style='color:#475569;font-size:0.65rem;text-transform:uppercase;'>Entry</span><br>"
                        f"<span style='font-family:JetBrains Mono;font-size:0.85rem;'>₹{sig['entry']:,}</span></div>"
                        f"<div><span style='color:#475569;font-size:0.65rem;text-transform:uppercase;'>Target</span><br>"
                        f"<span style='font-family:JetBrains Mono;font-size:0.85rem;color:#10B981;'>₹{sig['target']:,}</span></div>"
                        f"<div><span style='color:#475569;font-size:0.65rem;text-transform:uppercase;'>Stop Loss</span><br>"
                        f"<span style='font-family:JetBrains Mono;font-size:0.85rem;color:#EF4444;'>₹{sig['sl']:,}</span></div>"
                        f"</div></div>",
                        unsafe_allow_html=True
                    )


# ==================== TAB 8: SCREENER ====================
with tab_screener:
    st.markdown("#### 🔎 NSE STOCK SCREENER")
    st.caption(f"All NSE-listed stocks · {len(NSE_STOCKS_ALL)} symbols · Sortable & filterable like Screener.in / Tickertape")

    scr_df = generate_screener_data()

    # ---- FILTER PANEL ----
    with st.expander("⚙️ FILTERS & PARAMETERS", expanded=True):
        f1, f2, f3, f4 = st.columns(4)

        with f1:
            st.markdown("**Price & Volume**")
            price_min = st.number_input("Price Min (₹)", value=0, step=10, key="sc_pmin")
            price_max = st.number_input("Price Max (₹)", value=200000, step=100, key="sc_pmax")
            vol_min = st.number_input("Min Volume (Lakhs)", value=0.0, step=1.0, key="sc_vmin")

        with f2:
            st.markdown("**Market Cap**")
            cap_types = st.multiselect("Cap Type", ['Large', 'Mid', 'Small', 'Micro'],
                                        default=['Large', 'Mid', 'Small', 'Micro'], key="sc_cap")
            mcap_min = st.number_input("Min Mkt Cap (Cr)", value=0, step=500, key="sc_mcmin")
            mcap_max = st.number_input("Max Mkt Cap (Cr)", value=2000000, step=10000, key="sc_mcmax")

        with f3:
            st.markdown("**Technicals**")
            rsi_min = st.slider("RSI Min", 0, 100, 0, key="sc_rsimin")
            rsi_max = st.slider("RSI Max", 0, 100, 100, key="sc_rsimax")
            macd_filter = st.multiselect("MACD Signal", ['Bullish', 'Bearish', 'Neutral'],
                                          default=['Bullish', 'Bearish', 'Neutral'], key="sc_macd")
            near_52w_high = st.checkbox("Near 52W High (within 5%)", key="sc_52h")
            near_52w_low = st.checkbox("Near 52W Low (within 5%)", key="sc_52l")

        with f4:
            st.markdown("**Fundamentals**")
            pe_max = st.number_input("Max P/E", value=200.0, step=5.0, key="sc_pe")
            roe_min = st.number_input("Min ROE (%)", value=0.0, step=1.0, key="sc_roe")
            debt_max = st.number_input("Max Debt/Equity", value=10.0, step=0.5, key="sc_debt")
            div_min = st.number_input("Min Div Yield (%)", value=0.0, step=0.5, key="sc_div")

        sf1, sf2 = st.columns(2)
        with sf1:
            sectors_all = sorted(scr_df['Sector'].unique().tolist())
            sector_filter = st.multiselect("Sectors", sectors_all, default=sectors_all, key="sc_sect")
        with sf2:
            above_ema200 = st.checkbox("Price > EMA 200", key="sc_ema200")
            above_ema50 = st.checkbox("Price > EMA 50", key="sc_ema50")
            positive_change = st.checkbox("Positive Day Change Only", key="sc_pos")
            bb_filter = st.multiselect("BB Signal", ['Breakout', 'Squeeze', 'Upper Band', 'Lower Band', 'Mid'],
                                        default=['Breakout', 'Squeeze', 'Upper Band', 'Lower Band', 'Mid'], key="sc_bb")

    # ---- APPLY FILTERS ----
    df_f = scr_df.copy()
    df_f = df_f[df_f['Price (₹)'].between(price_min, price_max)]
    df_f = df_f[df_f['Volume (L)'] >= vol_min]
    df_f = df_f[df_f['Mkt Cap (Cr)'].between(mcap_min, mcap_max)]
    df_f = df_f[df_f['Cap Type'].isin(cap_types)]
    df_f = df_f[df_f['RSI'].between(rsi_min, rsi_max)]
    df_f = df_f[df_f['P/E'] <= pe_max]
    df_f = df_f[df_f['ROE (%)'] >= roe_min]
    df_f = df_f[df_f['Debt/Eq'] <= debt_max]
    df_f = df_f[df_f['Div Yield (%)'] >= div_min]
    df_f = df_f[df_f['Sector'].isin(sector_filter)]
    df_f = df_f[df_f['MACD'].isin(macd_filter)]
    df_f = df_f[df_f['BB Signal'].isin(bb_filter)]
    if near_52w_high:
        df_f = df_f[df_f['% from 52W High'] >= -5]
    if near_52w_low:
        df_f = df_f[df_f['% from 52W Low'] <= 5]
    if above_ema200:
        df_f = df_f[df_f['vs EMA200 (%)'] > 0]
    if above_ema50:
        df_f = df_f[df_f['vs EMA50 (%)'] > 0]
    if positive_change:
        df_f = df_f[df_f['Change (%)'] > 0]

    # ---- SORT CONTROLS ----
    sort_col_label, sort_dir_col = st.columns([3, 1])
    with sort_col_label:
        numeric_cols = ['Price (₹)', 'Change (%)', 'Volume (L)', 'Mkt Cap (Cr)',
                        '% from 52W High', '% from 52W Low', 'RSI', 'P/E', 'P/B',
                        'ROE (%)', 'ROCE (%)', 'Debt/Eq', 'Div Yield (%)',
                        'EPS Gr (%)', 'Rev Gr (%)', 'vs EMA20 (%)', 'vs EMA50 (%)',
                        'vs EMA200 (%)', 'Delivery (%)']
        sort_by = st.selectbox("Sort by", numeric_cols, index=3, key="sc_sort")
    with sort_dir_col:
        sort_asc = st.radio("Order", ["↓ Desc", "↑ Asc"], key="sc_asc", horizontal=True) == "↑ Asc"

    df_f = df_f.sort_values(sort_by, ascending=sort_asc).reset_index(drop=True)
    df_f.index = df_f.index + 1

    # ---- SUMMARY BAR ----
    sm1, sm2, sm3, sm4, sm5 = st.columns(5)
    sm1.metric("Stocks Found", len(df_f))
    sm2.metric("Gainers", int((df_f['Change (%)'] > 0).sum()))
    sm3.metric("Losers", int((df_f['Change (%)'] < 0).sum()))
    avg_rsi = round(df_f['RSI'].mean(), 1) if len(df_f) else 0
    sm4.metric("Avg RSI", avg_rsi)
    avg_pe = round(df_f['P/E'].mean(), 1) if len(df_f) else 0
    sm5.metric("Avg P/E", avg_pe)

    st.markdown("---")

    # ---- RENDER TABLE ----
    if len(df_f) == 0:
        st.info("No stocks match your filters. Try widening the criteria.")
    else:
        # Build HTML table with color coding
        display_cols = ['Symbol', 'Sector', 'Price (₹)', 'Change (%)', 'Volume (L)',
                        'Mkt Cap (Cr)', 'Cap Type', '52W High (₹)', '52W Low (₹)',
                        '% from 52W High', '% from 52W Low', 'RSI', 'P/E', 'P/B',
                        'ROE (%)', 'ROCE (%)', 'Debt/Eq', 'Div Yield (%)',
                        'EPS Gr (%)', 'Rev Gr (%)', 'vs EMA20 (%)', 'vs EMA50 (%)',
                        'vs EMA200 (%)', 'Delivery (%)', 'MACD', 'BB Signal']

        header_html = "".join(
            f"<th style='padding:6px 10px;text-align:right;white-space:nowrap;"
            f"color:#475569;font-size:0.68rem;text-transform:uppercase;"
            f"border-bottom:1px solid #1E293B;position:sticky;top:0;background:#111827;'>{c}</th>"
            for c in display_cols
        )

        def _num_color(val, col):
            """Return color for numeric values — green positive, red negative"""
            green_positive = ['Change (%)', '% from 52W Low', 'ROE (%)', 'ROCE (%)',
                              'Div Yield (%)', 'EPS Gr (%)', 'Rev Gr (%)',
                              'vs EMA20 (%)', 'vs EMA50 (%)', 'vs EMA200 (%)', 'Delivery (%)']
            red_negative = green_positive
            if col in green_positive:
                return '#10B981' if val > 0 else ('#EF4444' if val < 0 else '#94A3B8')
            if col == '% from 52W High':
                return '#10B981' if val >= -3 else ('#F59E0B' if val >= -15 else '#94A3B8')
            if col == 'RSI':
                return '#10B981' if 40 <= val <= 60 else ('#F59E0B' if val > 70 or val < 30 else '#F8FAFC')
            if col == 'Debt/Eq':
                return '#10B981' if val < 0.5 else ('#F59E0B' if val < 1.5 else '#EF4444')
            return '#F8FAFC'

        rows_html = ""
        for idx, row in df_f.head(500).iterrows():
            row_cells = ""
            for col in display_cols:
                val = row[col]
                if col == 'Symbol':
                    row_cells += f"<td style='padding:5px 10px;font-weight:700;color:#F8FAFC;white-space:nowrap;font-family:JetBrains Mono'>{val}</td>"
                elif col == 'Sector':
                    row_cells += f"<td style='padding:5px 10px;color:#3B82F6;font-size:0.78rem;white-space:nowrap'>{val}</td>"
                elif col == 'Cap Type':
                    cap_colors = {'Large': '#10B981', 'Mid': '#3B82F6', 'Small': '#F59E0B', 'Micro': '#94A3B8'}
                    cc = cap_colors.get(val, '#94A3B8')
                    row_cells += f"<td style='padding:5px 10px;text-align:right'><span style='background:{cc}20;color:{cc};padding:2px 6px;border-radius:3px;font-size:0.7rem;font-weight:600'>{val}</span></td>"
                elif col == 'MACD':
                    mc = '#10B981' if val == 'Bullish' else ('#EF4444' if val == 'Bearish' else '#94A3B8')
                    row_cells += f"<td style='padding:5px 10px;text-align:right;color:{mc};font-size:0.78rem;font-weight:600'>{val}</td>"
                elif col == 'BB Signal':
                    bc = '#10B981' if val == 'Breakout' else ('#F59E0B' if val == 'Squeeze' else '#94A3B8')
                    row_cells += f"<td style='padding:5px 10px;text-align:right;color:{bc};font-size:0.78rem'>{val}</td>"
                elif isinstance(val, float):
                    color = _num_color(val, col)
                    prefix = '+' if isinstance(val, float) and val > 0 and col in [
                        'Change (%)', '% from 52W Low', 'EPS Gr (%)', 'Rev Gr (%)',
                        'vs EMA20 (%)', 'vs EMA50 (%)', 'vs EMA200 (%)'] else ''
                    if col in ['Price (₹)', '52W High (₹)', '52W Low (₹)', 'Mkt Cap (Cr)']:
                        disp = f"₹{val:,.0f}" if val >= 100 else f"₹{val:.2f}"
                    elif col == 'Mkt Cap (Cr)':
                        disp = f"₹{val:,.0f}"
                    else:
                        disp = f"{prefix}{val:.1f}"
                        if '%' in col or col in ['ROE (%)', 'ROCE (%)', 'Div Yield (%)']:
                            disp += '%'
                    row_cells += f"<td style='padding:5px 10px;text-align:right;color:{color};font-family:JetBrains Mono;font-size:0.82rem'>{disp}</td>"
                else:
                    row_cells += f"<td style='padding:5px 10px;text-align:right;color:#F8FAFC;font-family:JetBrains Mono;font-size:0.82rem'>{val}</td>"

            bg = '#0D1117' if idx % 2 == 0 else '#111827'
            rows_html += f"<tr style='background:{bg};border-bottom:1px solid #1E293B0A'>{row_cells}</tr>"

        st.markdown(
            f"<div style='overflow-x:auto;max-height:650px;overflow-y:auto;"
            f"border:1px solid #1E293B;border-radius:6px;'>"
            f"<table style='width:100%;border-collapse:collapse;font-size:0.85rem;'>"
            f"<thead><tr>{header_html}</tr></thead>"
            f"<tbody>{rows_html}</tbody></table></div>",
            unsafe_allow_html=True
        )

        if len(df_f) > 500:
            st.caption(f"Showing top 500 of {len(df_f)} results. Refine filters to narrow down.")

        # Download button
        csv = df_f[display_cols].to_csv(index=False)
        st.download_button("⬇️ Download CSV", csv, "nse_screener.csv", "text/csv", key="sc_dl")


# ==================== FOOTER ====================
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#475569;font-size:0.75rem;padding:8px 0;'>"
    "NSE Quant Trading Platform v1.0 | Data refreshes every 5 minutes | "
    "<span style='color:#3B82F6;'>Fyers API</span> &bull; "
    "<span style='color:#10B981;'>FinBERT Sentiment</span> &bull; "
    "<span style='color:#F59E0B;'>ML Models</span></div>",
    unsafe_allow_html=True
)