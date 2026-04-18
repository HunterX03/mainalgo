import React from 'react';
import './App.css';

const API_URL = process.env.REACT_APP_BACKEND_URL || '';

function App() {
  return (
    <div className="landing-page" data-testid="app-container">
      <div className="landing-hero">
        <div className="landing-badge" data-testid="landing-badge">STREAMLIT APPLICATION</div>
        <h1 className="landing-title" data-testid="landing-title">NSE Quant Trading Platform</h1>
        <p className="landing-subtitle">
          Professional-grade quantitative trading dashboard for NSE stocks with HMM regime detection,
          13+ trading strategies, XGBoost setup classifier, and FinBERT sentiment analysis.
        </p>

        <div className="feature-grid" data-testid="feature-grid">
          <div className="feature-card">
            <div className="feature-icon">📊</div>
            <h3>Command Center</h3>
            <p>Top 10 signals with R:R ratios, confidence scores, sector heatmap, and regime detection</p>
          </div>
          <div className="feature-card">
            <div className="feature-icon">🔍</div>
            <h3>Stock Deep Dive</h3>
            <p>Interactive Plotly candlestick charts with EMA, VWAP, Bollinger Bands, RSI, MACD, and Fibonacci</p>
          </div>
          <div className="feature-card">
            <div className="feature-icon">🧪</div>
            <h3>Strategy Lab</h3>
            <p>13 quantitative strategies including ORB, VWAP Reversal, BB Squeeze, and Quality Momentum</p>
          </div>
          <div className="feature-card">
            <div className="feature-icon">📈</div>
            <h3>Backtest Suite</h3>
            <p>Full backtesting engine with equity curves, Sharpe ratio, max drawdown, and profit factor</p>
          </div>
          <div className="feature-card">
            <div className="feature-icon">⚖️</div>
            <h3>Risk Manager</h3>
            <p>Fixed Fractional and Kelly Criterion position sizing with interactive calculator</p>
          </div>
          <div className="feature-card">
            <div className="feature-icon">📰</div>
            <h3>Sentiment Hub</h3>
            <p>FinBERT-powered news sentiment, corporate announcements, and market mood gauge</p>
          </div>
          <div className="feature-card">
            <div className="feature-icon">⚡</div>
            <h3>Intraday Monitor</h3>
            <p>Live intraday signals with ORB, VWAP, Gap setups and real-time P&L tracking</p>
          </div>
          <div className="feature-card">
            <div className="feature-icon">🤖</div>
            <h3>ML Models</h3>
            <p>HMM regime detection, XGBoost setup classifier, multi-factor model, Jupyter training notebook</p>
          </div>
        </div>

        <div className="setup-section" data-testid="setup-section">
          <h2>🚀 How to Run Locally</h2>
          <div className="setup-steps">
            <div className="step">
              <div className="step-number">1</div>
              <div className="step-content">
                <h4>Clone & Install</h4>
                <pre><code>{`git clone <your-repo-url>
cd <your-repo>/backend
pip install -r requirements.txt`}</code></pre>
              </div>
            </div>
            <div className="step">
              <div className="step-number">2</div>
              <div className="step-content">
                <h4>Run Streamlit App</h4>
                <pre><code>{`cd backend
streamlit run streamlit_app.py`}</code></pre>
              </div>
            </div>
            <div className="step">
              <div className="step-number">3</div>
              <div className="step-content">
                <h4>Open in Browser</h4>
                <pre><code>{`# Opens automatically at http://localhost:8501
# Enter your Fyers API credentials in the sidebar for live data`}</code></pre>
              </div>
            </div>
          </div>

          <div className="api-section">
            <h3>FastAPI Backend (Optional)</h3>
            <p>The Streamlit app is self-contained, but you can also run the FastAPI backend for API access:</p>
            <pre><code>{`cd backend
uvicorn server:app --host 0.0.0.0 --port 8001 --reload

# API endpoints available at http://localhost:8001/api/
# Health check: GET /api/health
# Market regime: GET /api/market/regime
# Top signals: GET /api/signals/top
# Stock data: GET /api/stock/RELIANCE
# Backtest: POST /api/backtest`}</code></pre>
          </div>

          <div className="api-section">
            <h3>Jupyter Notebook (ML Training)</h3>
            <p>Train HMM, XGBoost, and other ML models:</p>
            <pre><code>{`cd backend/notebooks
jupyter notebook ml_model_training.ipynb`}</code></pre>
          </div>

          <div className="api-section">
            <h3>Project Structure</h3>
            <pre><code>{`backend/
├── streamlit_app.py          # Main Streamlit Dashboard (RUN THIS)
├── server.py                 # FastAPI Backend (optional API server)
├── .streamlit/config.toml    # Streamlit dark theme config
├── requirements.txt          # Python dependencies
├── data/
│   ├── fyers_client.py       # Fyers API v3 client (copy-paste ready)
│   ├── screener_scraper.py   # Screener.in web scraper
│   └── nse_data.py           # NSE market data fetcher
├── models/
│   ├── regime_detector.py    # HMM Market Regime Detection
│   ├── factor_model.py       # Multi-Factor Model (Value, Momentum, Quality)
│   ├── setup_classifier.py   # XGBoost Setup Quality Classifier
│   └── pairs_trading.py      # Statistical Pairs Trading
├── strategies/
│   └── strategy_engine.py    # Signal Generation Engine
├── backtesting/
│   └── backtest_engine.py    # Backtesting Engine
├── risk/
│   └── position_sizing.py    # Position Sizing (FF, Kelly)
├── sentiment/
│   └── finbert_analyzer.py   # FinBERT Sentiment Analyzer
└── notebooks/
    └── ml_model_training.ipynb  # Jupyter ML Training Notebook`}</code></pre>
          </div>

          <div className="api-section">
            <h3>Key Dependencies</h3>
            <pre><code>{`streamlit>=1.30
plotly>=5.0
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
hmmlearn>=0.3
requests`}</code></pre>
          </div>
        </div>

        <div className="landing-footer" data-testid="landing-footer">
          <p>
            NSE Quant Trading Platform v1.0 |
            <span className="accent"> Fyers API</span> •
            <span className="bull"> FinBERT Sentiment</span> •
            <span className="warning"> HMM + XGBoost</span>
          </p>
          <p className="hint">
            API Health: <a href={`${API_URL}/api/health`} target="_blank" rel="noopener noreferrer">{API_URL}/api/health</a>
          </p>
        </div>
      </div>
    </div>
  );
}

export default App;
