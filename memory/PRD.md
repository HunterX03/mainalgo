# NSE Quant Trading Platform - PRD

## Original Problem Statement
Build a comprehensive single-page trading application for NSE with:
- All 2000+ NSE stocks with top 10 recommendations
- Market regime detection, technical indicators (Fib, RSI, MACD, VWAP)
- Quant strategies: Multi-factor model, Pairs Trading, Options Flow analysis
- ML models for setup quality, regime detection, exit optimization
- 7 sections: Command Center, Stock Deep Dive, Strategy Lab, Backtest Suite, Risk Manager, Sentiment Hub, Intraday Monitor
- Fyers API integration, Screener.in scraping, FinBERT sentiment
- 80%+ win rate backtests
- **Streamlit frontend** (user's explicit choice)

## User Personas
1. **Retail Trader** - Uses top 10 signals for swing trading
2. **Quant Analyst** - Backtests strategies and analyzes factor models
3. **Day Trader** - Uses Intraday Monitor for ORB, VWAP setups
4. **Portfolio Manager** - Uses Risk Manager for position sizing

## Architecture
- **Primary UI**: Streamlit application (`/app/backend/streamlit_app.py`)
- **Backend API**: FastAPI (`/app/backend/server.py`) on port 8001
- **Preview Frontend**: React landing page with setup instructions
- **Database**: MongoDB (for config storage)
- **Charts**: Plotly interactive charts in Streamlit
- **ML Models**: HMM (regime), XGBoost (setup classifier), Multi-factor model

## What's Been Implemented

### Streamlit App (Primary Deliverable) - Apr 2026
- 7 tabs: Command Center, Stock Deep Dive, Strategy Lab, Backtest Suite, Risk Manager, Sentiment Hub, Intraday Monitor
- Dark institutional theme via custom CSS + `.streamlit/config.toml`
- Interactive Plotly charts: Candlestick with EMA/VWAP/BB/Fibonacci overlays, RSI, MACD, Volume subplots
- Sidebar: Fyers API config, Capital/Risk settings, Quick Stats
- Sector heatmap with horizontal bar chart
- Regime detection with probabilities display
- Position size calculator (Fixed Fractional + Kelly Criterion)
- FinBERT-style news sentiment with market mood gauge
- Intraday signal cards with status tracking
- Equity curve visualization for backtests

### Backend (FastAPI) - Jan 2026
- `/api/health` - Health check
- `/api/market/regime` - Market regime detection with HMM probabilities
- `/api/signals/top` - Top 10 trading signals with R:R and confidence
- `/api/strategies` - All 13 strategies with win rates and allocation %
- `/api/backtest` - Full backtesting with equity curve and metrics
- `/api/sectors/heatmap` - Sector performance
- `/api/flows/fii-dii` - FII/DII flow data
- `/api/intraday/signals` - Live intraday signals
- `/api/sentiment/news` - News with sentiment scores
- `/api/stock/{symbol}` - Comprehensive stock data with OHLCV + indicators
- `/api/announcements` - Corporate announcements
- `/api/risk/position-size` - Position size calculator
- `/api/config/fyers` - Fyers API config storage (MongoDB)
- `/api/vix/history` - VIX historical data
- `/api/stocks/list` - Available stock list

### ML Modules
- `models/regime_detector.py` - HMM-based market regime detection (5 states)
- `models/factor_model.py` - Multi-factor model (Value, Momentum, Quality, Low Vol, Size)
- `models/setup_classifier.py` - XGBoost setup quality classifier
- `models/pairs_trading.py` - Statistical pairs trading with cointegration

### Data Modules
- `data/fyers_client.py` - Full Fyers API v3 client with auth flow + mock fallback
- `data/screener_scraper.py` - Screener.in web scraper
- `data/nse_data.py` - NSE market data fetcher

### React Landing Page - Apr 2026
- Professional dark-themed landing page at preview URL
- 8 feature cards describing all sections
- "How to Run Locally" guide with 3 steps
- Project structure display
- FastAPI + Jupyter setup instructions
- Key dependencies list

### Other
- `/app/backend/notebooks/ml_model_training.ipynb` - Jupyter notebook for ML training
- `/app/backend/.streamlit/config.toml` - Streamlit dark theme configuration

## Prioritized Backlog

### P0 (Critical) - DONE
- [x] Core trading signals display
- [x] Market regime detection
- [x] Backtesting engine
- [x] Streamlit UI with 7 sections
- [x] Interactive Plotly charts
- [x] Setup instructions for GitHub deployment

### P1 (High)
- [ ] Connect real Fyers API (user needs to add credentials)
- [ ] Real FinBERT model (requires transformers/torch installation)
- [ ] Real-time WebSocket data feed
- [ ] Real Screener.in scraping integration

### P2 (Medium)
- [ ] Options flow analysis (IV surface)
- [ ] Order flow imbalance signals
- [ ] Earnings surprise predictor
- [ ] CNN pattern recognition
- [ ] Connect trained ML models to Streamlit app dynamically

### P3 (Nice to have)
- [ ] Export trades to CSV
- [ ] Email/SMS alerts
- [ ] Paper trading mode
- [ ] Mobile responsive improvements
- [ ] Live portfolio tracking

## Testing Status
- Backend: 18/18 API tests passed (iteration_2)
- Frontend: All UI elements verified (iteration_2)
- Core modules: All 7 verified via unit tests
- Test reports: `/app/test_reports/iteration_1.json`, `/app/test_reports/iteration_2.json`

## Mocked Integrations
- Fyers API data (placeholder, user needs API key)
- Screener.in scraping (placeholder)
- FinBERT responses (mock sentiment scores)
- Live NSE market data (synthetic generation)
- Stock OHLCV data (random walk simulation)
