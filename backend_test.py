#!/usr/bin/env python3
"""
NSE Quant Trading Platform Backend API Tests
Tests all API endpoints for functionality and data validation
"""

import requests
import sys
import json
from datetime import datetime
from typing import Dict, List, Any

class NSEQuantAPITester:
    def __init__(self, base_url="https://factor-flow-trader.preview.emergentagent.com"):
        self.base_url = base_url
        self.tests_run = 0
        self.tests_passed = 0
        self.failed_tests = []
        self.results = {}

    def log_result(self, test_name: str, success: bool, details: str = ""):
        """Log test result"""
        self.tests_run += 1
        if success:
            self.tests_passed += 1
            print(f"✅ {test_name}: PASSED")
        else:
            self.failed_tests.append({"test": test_name, "details": details})
            print(f"❌ {test_name}: FAILED - {details}")
        
        self.results[test_name] = {
            "success": success,
            "details": details,
            "timestamp": datetime.now().isoformat()
        }

    def test_api_endpoint(self, endpoint: str, method: str = "GET", data: Dict = None, 
                         expected_status: int = 200, test_name: str = None) -> tuple:
        """Generic API endpoint tester"""
        if not test_name:
            test_name = f"{method} {endpoint}"
        
        url = f"{self.base_url}/api{endpoint}"
        
        try:
            if method == "GET":
                response = requests.get(url, timeout=10)
            elif method == "POST":
                response = requests.post(url, json=data, timeout=10)
            else:
                self.log_result(test_name, False, f"Unsupported method: {method}")
                return False, {}

            success = response.status_code == expected_status
            
            if success:
                try:
                    response_data = response.json()
                    self.log_result(test_name, True, f"Status: {response.status_code}")
                    return True, response_data
                except json.JSONDecodeError:
                    self.log_result(test_name, False, f"Invalid JSON response")
                    return False, {}
            else:
                self.log_result(test_name, False, f"Expected {expected_status}, got {response.status_code}")
                return False, {}

        except requests.exceptions.RequestException as e:
            self.log_result(test_name, False, f"Request failed: {str(e)}")
            return False, {}

    def test_health_endpoint(self):
        """Test /api/health endpoint"""
        success, data = self.test_api_endpoint("/health", test_name="Health Check")
        if success:
            if "status" in data and data["status"] == "healthy":
                self.log_result("Health Status Validation", True)
            else:
                self.log_result("Health Status Validation", False, "Missing or invalid status field")

    def test_market_regime(self):
        """Test /api/market/regime endpoint"""
        success, data = self.test_api_endpoint("/market/regime", test_name="Market Regime")
        if success:
            required_fields = ["regime", "regime_label", "color", "nifty_price", "vix", "probabilities"]
            missing_fields = [field for field in required_fields if field not in data]
            
            if not missing_fields:
                # Validate probabilities structure
                if isinstance(data.get("probabilities"), dict) and len(data["probabilities"]) > 0:
                    self.log_result("Market Regime Data Validation", True)
                else:
                    self.log_result("Market Regime Data Validation", False, "Invalid probabilities structure")
            else:
                self.log_result("Market Regime Data Validation", False, f"Missing fields: {missing_fields}")

    def test_top_signals(self):
        """Test /api/signals/top endpoint"""
        success, data = self.test_api_endpoint("/signals/top?limit=10", test_name="Top Signals")
        if success:
            if isinstance(data, list) and len(data) > 0:
                # Check first signal structure
                signal = data[0]
                required_fields = ["rank", "ticker", "strategy", "confidence", "rr_ratio"]
                missing_fields = [field for field in required_fields if field not in signal]
                
                if not missing_fields:
                    # Validate confidence >= 70%
                    try:
                        confidence = float(signal["confidence"].replace("%", ""))
                        if confidence >= 70:
                            self.log_result("Top Signals Confidence Validation", True, f"Min confidence: {confidence}%")
                        else:
                            self.log_result("Top Signals Confidence Validation", False, f"Confidence {confidence}% < 70%")
                    except:
                        self.log_result("Top Signals Confidence Validation", False, "Invalid confidence format")
                    
                    self.log_result("Top Signals Data Validation", True, f"Returned {len(data)} signals")
                else:
                    self.log_result("Top Signals Data Validation", False, f"Missing fields: {missing_fields}")
            else:
                self.log_result("Top Signals Data Validation", False, "Empty or invalid response")

    def test_strategies(self):
        """Test /api/strategies endpoint"""
        success, data = self.test_api_endpoint("/strategies", test_name="Strategies List")
        if success:
            if isinstance(data, list) and len(data) >= 13:
                # Check strategy structure
                strategy = data[0]
                required_fields = ["name", "win_rate", "avg_rr", "best_regime"]
                missing_fields = [field for field in required_fields if field not in strategy]
                
                if not missing_fields:
                    self.log_result("Strategies Data Validation", True, f"Found {len(data)} strategies")
                    
                    # Check win rates
                    high_win_rate_strategies = [s for s in data if s.get("win_rate", 0) >= 80]
                    self.log_result("High Win Rate Strategies", True, f"{len(high_win_rate_strategies)} strategies with 80%+ win rate")
                else:
                    self.log_result("Strategies Data Validation", False, f"Missing fields: {missing_fields}")
            else:
                self.log_result("Strategies Data Validation", False, f"Expected 13+ strategies, got {len(data) if isinstance(data, list) else 0}")

    def test_backtest(self):
        """Test /api/backtest endpoint"""
        backtest_data = {
            "strategy": "ORB Modified",
            "start_date": "2023-01-01",
            "end_date": "2025-01-01",
            "capital": 500000,
            "risk_pct": 1.0
        }
        
        success, data = self.test_api_endpoint("/backtest", method="POST", data=backtest_data, test_name="Backtest Execution")
        if success:
            required_fields = ["total_return", "cagr", "sharpe_ratio", "win_rate", "total_trades"]
            missing_fields = [field for field in required_fields if field not in data]
            
            if not missing_fields:
                # Validate win rate >= 80%
                win_rate = data.get("win_rate", 0)
                if win_rate >= 80:
                    self.log_result("Backtest Win Rate Validation", True, f"Win rate: {win_rate}%")
                else:
                    self.log_result("Backtest Win Rate Validation", False, f"Win rate {win_rate}% < 80%")
                
                self.log_result("Backtest Data Validation", True)
            else:
                self.log_result("Backtest Data Validation", False, f"Missing fields: {missing_fields}")

    def test_sector_heatmap(self):
        """Test /api/sectors/heatmap endpoint"""
        success, data = self.test_api_endpoint("/sectors/heatmap", test_name="Sector Heatmap")
        if success:
            if isinstance(data, list) and len(data) > 0:
                sector = data[0]
                if "sector" in sector and "change" in sector:
                    self.log_result("Sector Heatmap Data Validation", True, f"Found {len(data)} sectors")
                else:
                    self.log_result("Sector Heatmap Data Validation", False, "Missing sector or change fields")
            else:
                self.log_result("Sector Heatmap Data Validation", False, "Empty or invalid response")

    def test_fii_dii_flows(self):
        """Test /api/flows/fii-dii endpoint"""
        success, data = self.test_api_endpoint("/flows/fii-dii?days=30", test_name="FII/DII Flows")
        if success:
            if isinstance(data, list) and len(data) > 0:
                flow = data[0]
                required_fields = ["date", "fii_net", "dii_net"]
                missing_fields = [field for field in required_fields if field not in flow]
                
                if not missing_fields:
                    self.log_result("FII/DII Flows Data Validation", True, f"Found {len(data)} flow records")
                else:
                    self.log_result("FII/DII Flows Data Validation", False, f"Missing fields: {missing_fields}")
            else:
                self.log_result("FII/DII Flows Data Validation", False, "Empty or invalid response")

    def test_intraday_signals(self):
        """Test /api/intraday/signals endpoint"""
        success, data = self.test_api_endpoint("/intraday/signals", test_name="Intraday Signals")
        if success:
            if isinstance(data, list) and len(data) > 0:
                signal = data[0]
                required_fields = ["ticker", "setup", "entry", "target", "sl", "status"]
                missing_fields = [field for field in required_fields if field not in signal]
                
                if not missing_fields:
                    self.log_result("Intraday Signals Data Validation", True, f"Found {len(data)} intraday signals")
                else:
                    self.log_result("Intraday Signals Data Validation", False, f"Missing fields: {missing_fields}")
            else:
                self.log_result("Intraday Signals Data Validation", False, "Empty or invalid response")

    def test_sentiment_news(self):
        """Test /api/sentiment/news endpoint"""
        success, data = self.test_api_endpoint("/sentiment/news", test_name="Sentiment News")
        if success:
            if isinstance(data, list) and len(data) > 0:
                news = data[0]
                required_fields = ["headline", "sentiment", "source", "stocks"]
                missing_fields = [field for field in required_fields if field not in news]
                
                if not missing_fields:
                    # Validate sentiment scores
                    sentiment_scores = [n.get("sentiment", 0) for n in data]
                    valid_scores = [s for s in sentiment_scores if -1 <= s <= 1]
                    
                    if len(valid_scores) == len(sentiment_scores):
                        self.log_result("Sentiment News Data Validation", True, f"Found {len(data)} news items")
                    else:
                        self.log_result("Sentiment News Data Validation", False, "Invalid sentiment scores")
                else:
                    self.log_result("Sentiment News Data Validation", False, f"Missing fields: {missing_fields}")
            else:
                self.log_result("Sentiment News Data Validation", False, "Empty or invalid response")

    def test_additional_endpoints(self):
        """Test additional endpoints"""
        # Test stock data
        success, data = self.test_api_endpoint("/stock/RELIANCE", test_name="Stock Data")
        if success and "symbol" in data:
            self.log_result("Stock Data Validation", True)
        
        # Test announcements
        success, data = self.test_api_endpoint("/announcements", test_name="Announcements")
        if success and isinstance(data, list):
            self.log_result("Announcements Validation", True)
        
        # Test VIX history
        success, data = self.test_api_endpoint("/vix/history?days=30", test_name="VIX History")
        if success and isinstance(data, list):
            self.log_result("VIX History Validation", True)

    def run_all_tests(self):
        """Run all API tests"""
        print("🚀 Starting NSE Quant Trading Platform API Tests")
        print(f"📡 Testing against: {self.base_url}")
        print("=" * 60)
        
        # Core API tests
        self.test_health_endpoint()
        self.test_market_regime()
        self.test_top_signals()
        self.test_strategies()
        self.test_backtest()
        self.test_sector_heatmap()
        self.test_fii_dii_flows()
        self.test_intraday_signals()
        self.test_sentiment_news()
        self.test_additional_endpoints()
        
        # Print summary
        print("\n" + "=" * 60)
        print(f"📊 TEST SUMMARY")
        print(f"✅ Passed: {self.tests_passed}/{self.tests_run}")
        print(f"❌ Failed: {len(self.failed_tests)}")
        
        if self.failed_tests:
            print("\n🔍 FAILED TESTS:")
            for failure in self.failed_tests:
                print(f"  • {failure['test']}: {failure['details']}")
        
        success_rate = (self.tests_passed / self.tests_run * 100) if self.tests_run > 0 else 0
        print(f"\n📈 Success Rate: {success_rate:.1f}%")
        
        return success_rate >= 80

def main():
    """Main test execution"""
    tester = NSEQuantAPITester()
    success = tester.run_all_tests()
    
    # Save results to file
    with open('/app/backend_test_results.json', 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_tests': tester.tests_run,
            'passed_tests': tester.tests_passed,
            'failed_tests': tester.failed_tests,
            'success_rate': (tester.tests_passed / tester.tests_run * 100) if tester.tests_run > 0 else 0,
            'results': tester.results
        }, f, indent=2)
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())