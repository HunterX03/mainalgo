"""
Backend API Tests for NSE Quant Trading Platform
Tests all API endpoints for status codes and response data validation
"""
import pytest
import requests
import os

BASE_URL = os.environ.get('REACT_APP_BACKEND_URL', '').rstrip('/')

class TestHealthEndpoint:
    """Health check endpoint tests"""
    
    def test_health_check(self):
        """Test GET /api/health returns healthy status"""
        response = requests.get(f"{BASE_URL}/api/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "timestamp" in data
        print(f"Health check passed: {data}")


class TestMarketRegimeEndpoint:
    """Market regime detection endpoint tests"""
    
    def test_market_regime(self):
        """Test GET /api/market/regime returns regime data"""
        response = requests.get(f"{BASE_URL}/api/market/regime")
        assert response.status_code == 200
        data = response.json()
        
        # Validate required fields
        assert "regime_label" in data
        assert "nifty_price" in data
        assert "vix" in data
        assert "regime" in data
        assert "color" in data
        assert "probabilities" in data
        
        # Validate data types
        assert isinstance(data["nifty_price"], (int, float))
        assert isinstance(data["vix"], (int, float))
        assert isinstance(data["probabilities"], dict)
        
        print(f"Market regime: {data['regime_label']}, Nifty: {data['nifty_price']}, VIX: {data['vix']}")


class TestSignalsEndpoint:
    """Trading signals endpoint tests"""
    
    def test_top_signals(self):
        """Test GET /api/signals/top returns trading signals array"""
        response = requests.get(f"{BASE_URL}/api/signals/top")
        assert response.status_code == 200
        data = response.json()
        
        # Should return a list
        assert isinstance(data, list)
        assert len(data) > 0
        
        # Validate first signal structure
        signal = data[0]
        required_fields = ['rank', 'ticker', 'strategy', 'entry_zone', 'target1', 'target2', 'stop_loss', 'rr_ratio', 'confidence', 'hold', 'sentiment']
        for field in required_fields:
            assert field in signal, f"Missing field: {field}"
        
        print(f"Top signals returned: {len(data)} signals")
    
    def test_top_signals_with_limit(self):
        """Test GET /api/signals/top with limit parameter"""
        response = requests.get(f"{BASE_URL}/api/signals/top?limit=5")
        assert response.status_code == 200
        data = response.json()
        assert len(data) <= 5
        print(f"Limited signals returned: {len(data)} signals")


class TestStockDataEndpoint:
    """Stock data endpoint tests"""
    
    def test_stock_reliance(self):
        """Test GET /api/stock/RELIANCE returns stock data with ohlcv, indicators"""
        response = requests.get(f"{BASE_URL}/api/stock/RELIANCE")
        assert response.status_code == 200
        data = response.json()
        
        # Validate required fields
        assert "symbol" in data
        assert data["symbol"] == "RELIANCE"
        assert "ohlcv" in data
        assert "indicators" in data
        assert "current_price" in data
        
        # Validate OHLCV data
        assert isinstance(data["ohlcv"], list)
        assert len(data["ohlcv"]) > 0
        ohlcv_item = data["ohlcv"][0]
        assert "date" in ohlcv_item
        assert "open" in ohlcv_item
        assert "high" in ohlcv_item
        assert "low" in ohlcv_item
        assert "close" in ohlcv_item
        assert "volume" in ohlcv_item
        
        # Validate indicators
        indicators = data["indicators"]
        assert "ema20" in indicators
        assert "rsi" in indicators
        assert "macd" in indicators
        assert "bb_upper" in indicators
        assert "vwap" in indicators
        
        print(f"Stock data for RELIANCE: price={data['current_price']}, ohlcv_days={len(data['ohlcv'])}")
    
    def test_stock_not_found(self):
        """Test GET /api/stock/INVALID returns 404"""
        response = requests.get(f"{BASE_URL}/api/stock/INVALIDSTOCK")
        assert response.status_code == 404


class TestStrategiesEndpoint:
    """Strategies endpoint tests"""
    
    def test_get_strategies(self):
        """Test GET /api/strategies returns 13 strategies"""
        response = requests.get(f"{BASE_URL}/api/strategies")
        assert response.status_code == 200
        data = response.json()
        
        # Should return 13 strategies
        assert isinstance(data, list)
        assert len(data) == 13, f"Expected 13 strategies, got {len(data)}"
        
        # Validate strategy structure
        strategy = data[0]
        assert "name" in strategy
        assert "win_rate" in strategy
        assert "avg_rr" in strategy
        assert "best_regime" in strategy
        
        print(f"Strategies returned: {len(data)} strategies")


class TestSectorHeatmapEndpoint:
    """Sector heatmap endpoint tests"""
    
    def test_sector_heatmap(self):
        """Test GET /api/sectors/heatmap returns sector data"""
        response = requests.get(f"{BASE_URL}/api/sectors/heatmap")
        assert response.status_code == 200
        data = response.json()
        
        # Should return a list of sectors
        assert isinstance(data, list)
        assert len(data) > 0
        
        # Validate sector structure
        sector = data[0]
        assert "sector" in sector
        assert "change" in sector
        assert isinstance(sector["change"], (int, float))
        
        print(f"Sector heatmap returned: {len(data)} sectors")


class TestBacktestEndpoint:
    """Backtest endpoint tests"""
    
    def test_backtest(self):
        """Test POST /api/backtest returns backtest results with equity_curve"""
        payload = {
            "strategy": "ORB Modified",
            "start_date": "2023-01-01",
            "end_date": "2024-01-01",
            "capital": 500000,
            "risk_model": "fixed_fractional",
            "risk_pct": 1.0
        }
        response = requests.post(f"{BASE_URL}/api/backtest", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        # Validate required fields
        assert "total_return" in data
        assert "cagr" in data
        assert "sharpe_ratio" in data
        assert "max_drawdown" in data
        assert "win_rate" in data
        assert "profit_factor" in data
        assert "total_trades" in data
        assert "equity_curve" in data
        
        # Validate equity curve
        assert isinstance(data["equity_curve"], list)
        assert len(data["equity_curve"]) > 0
        
        print(f"Backtest results: return={data['total_return']}%, sharpe={data['sharpe_ratio']}, trades={data['total_trades']}")


class TestIntradaySignalsEndpoint:
    """Intraday signals endpoint tests"""
    
    def test_intraday_signals(self):
        """Test GET /api/intraday/signals returns intraday signal data"""
        response = requests.get(f"{BASE_URL}/api/intraday/signals")
        assert response.status_code == 200
        data = response.json()
        
        # Should return a list
        assert isinstance(data, list)
        assert len(data) > 0
        
        # Validate signal structure
        signal = data[0]
        assert "ticker" in signal
        assert "setup" in signal
        assert "entry" in signal
        assert "target" in signal
        assert "sl" in signal
        assert "status" in signal
        
        print(f"Intraday signals returned: {len(data)} signals")


class TestSentimentNewsEndpoint:
    """Sentiment news endpoint tests"""
    
    def test_sentiment_news(self):
        """Test GET /api/sentiment/news returns news with sentiment scores"""
        response = requests.get(f"{BASE_URL}/api/sentiment/news")
        assert response.status_code == 200
        data = response.json()
        
        # Should return a list
        assert isinstance(data, list)
        assert len(data) > 0
        
        # Validate news structure
        news = data[0]
        assert "headline" in news
        assert "source" in news
        assert "sentiment" in news
        assert isinstance(news["sentiment"], (int, float))
        
        print(f"Sentiment news returned: {len(data)} news items")


class TestAnnouncementsEndpoint:
    """Corporate announcements endpoint tests"""
    
    def test_announcements(self):
        """Test GET /api/announcements returns corporate announcements"""
        response = requests.get(f"{BASE_URL}/api/announcements")
        assert response.status_code == 200
        data = response.json()
        
        # Should return a list
        assert isinstance(data, list)
        assert len(data) > 0
        
        # Validate announcement structure
        announcement = data[0]
        assert "symbol" in announcement
        assert "type" in announcement
        assert "date" in announcement
        assert "impact" in announcement
        
        print(f"Announcements returned: {len(data)} announcements")


class TestFyersConfigEndpoint:
    """Fyers config endpoint tests"""
    
    def test_save_fyers_config(self):
        """Test POST /api/config/fyers saves fyers config"""
        payload = {
            "app_id": "TEST_APP_ID",
            "secret_key": "TEST_SECRET",
            "redirect_url": "http://localhost:8501"
        }
        response = requests.post(f"{BASE_URL}/api/config/fyers", json=payload)
        assert response.status_code == 200
        data = response.json()
        
        assert "status" in data
        assert data["status"] == "success"
        
        print(f"Fyers config saved: {data}")
    
    def test_get_fyers_config(self):
        """Test GET /api/config/fyers retrieves config"""
        response = requests.get(f"{BASE_URL}/api/config/fyers")
        assert response.status_code == 200
        data = response.json()
        
        # Should have app_id field
        assert "app_id" in data
        
        print(f"Fyers config retrieved: {data}")


class TestAdditionalEndpoints:
    """Additional endpoint tests"""
    
    def test_fii_dii_flows(self):
        """Test GET /api/flows/fii-dii returns flow data"""
        response = requests.get(f"{BASE_URL}/api/flows/fii-dii")
        assert response.status_code == 200
        data = response.json()
        
        assert isinstance(data, list)
        assert len(data) > 0
        
        flow = data[0]
        assert "date" in flow
        assert "fii_net" in flow
        assert "dii_net" in flow
        
        print(f"FII/DII flows returned: {len(data)} days")
    
    def test_vix_history(self):
        """Test GET /api/vix/history returns VIX data"""
        response = requests.get(f"{BASE_URL}/api/vix/history")
        assert response.status_code == 200
        data = response.json()
        
        assert isinstance(data, list)
        assert len(data) > 0
        
        vix = data[0]
        assert "date" in vix
        assert "vix" in vix
        
        print(f"VIX history returned: {len(data)} days")
    
    def test_position_size(self):
        """Test GET /api/risk/position-size returns position sizing"""
        response = requests.get(f"{BASE_URL}/api/risk/position-size?capital=500000&entry_price=1000&stop_loss=970&risk_pct=1.0")
        assert response.status_code == 200
        data = response.json()
        
        assert "fixed_fractional" in data
        assert "half_kelly" in data
        assert "shares" in data["fixed_fractional"]
        
        print(f"Position size calculated: FF shares={data['fixed_fractional']['shares']}")
    
    def test_stock_list(self):
        """Test GET /api/stocks/list returns stock list"""
        response = requests.get(f"{BASE_URL}/api/stocks/list")
        assert response.status_code == 200
        data = response.json()
        
        assert isinstance(data, list)
        assert len(data) > 0
        assert "RELIANCE" in data
        
        print(f"Stock list returned: {len(data)} stocks")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
