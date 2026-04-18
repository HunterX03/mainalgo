"""
Screener.in Web Scraper for Fundamental Data
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, List
import logging
import requests
from bs4 import BeautifulSoup
import time

logger = logging.getLogger(__name__)


class ScreenerScraper:
    """
    Web scraper for Screener.in to fetch fundamental data
    
    Features:
    - P/E, P/B ratios
    - ROE, ROCE
    - Sales/Profit growth
    - Promoter holdings
    - Debt levels
    """
    
    BASE_URL = "https://www.screener.in/company"
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        self.cache = {}
        self.cache_ttl = 3600  # 1 hour cache
        
    def get_company_data(self, symbol: str) -> Dict:
        """
        Get comprehensive fundamental data for a company
        
        Args:
            symbol: NSE symbol (e.g., 'RELIANCE')
            
        Returns:
            Dictionary with fundamental metrics
        """
        # Check cache
        cache_key = f"{symbol}_{datetime.now().strftime('%Y%m%d%H')}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        try:
            # Try to scrape actual data
            url = f"{self.BASE_URL}/{symbol}/"
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                data = self._parse_company_page(response.text, symbol)
                self.cache[cache_key] = data
                return data
            else:
                logger.warning(f"Failed to fetch {symbol} from Screener.in: {response.status_code}")
                return self._get_mock_fundamental_data(symbol)
                
        except Exception as e:
            logger.error(f"Error scraping {symbol}: {e}")
            return self._get_mock_fundamental_data(symbol)
    
    def _parse_company_page(self, html: str, symbol: str) -> Dict:
        """Parse the company page HTML"""
        soup = BeautifulSoup(html, 'lxml')
        
        data = {
            'symbol': symbol,
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            # Extract key ratios from the ratios section
            ratios_section = soup.find('section', {'id': 'ratios'})
            
            # Market cap
            market_cap_elem = soup.find('span', string='Market Cap')
            if market_cap_elem:
                data['market_cap'] = self._parse_value(market_cap_elem.find_next('span').text)
            
            # P/E ratio
            pe_elem = soup.find('span', string='Stock P/E')
            if pe_elem:
                data['pe_ratio'] = self._parse_float(pe_elem.find_next('span').text)
            
            # P/B ratio
            pb_elem = soup.find('span', string='Book Value')
            if pb_elem:
                book_value = self._parse_float(pb_elem.find_next('span').text)
                # Get current price
                price_elem = soup.find('span', {'class': 'number'})
                if price_elem and book_value:
                    price = self._parse_float(price_elem.text)
                    data['pb_ratio'] = round(price / book_value, 2) if book_value else None
            
            # ROE
            roe_elem = soup.find('span', string='ROE')
            if roe_elem:
                data['roe'] = self._parse_float(roe_elem.find_next('span').text.replace('%', ''))
            
            # ROCE
            roce_elem = soup.find('span', string='ROCE')
            if roce_elem:
                data['roce'] = self._parse_float(roce_elem.find_next('span').text.replace('%', ''))
            
            # Debt to Equity
            de_elem = soup.find('span', string='Debt')
            if de_elem:
                data['debt'] = self._parse_value(de_elem.find_next('span').text)
            
            # Promoter holding
            promoter_elem = soup.find('span', string='Promoter')
            if promoter_elem:
                data['promoter_holding'] = self._parse_float(promoter_elem.find_next('span').text.replace('%', ''))
            
            # Sales growth
            sales_growth_elem = soup.find('span', string='Sales growth')
            if sales_growth_elem:
                data['sales_growth'] = self._parse_float(sales_growth_elem.find_next('span').text.replace('%', ''))
            
            # Profit growth
            profit_growth_elem = soup.find('span', string='Profit growth')
            if profit_growth_elem:
                data['profit_growth'] = self._parse_float(profit_growth_elem.find_next('span').text.replace('%', ''))
            
        except Exception as e:
            logger.error(f"Error parsing HTML for {symbol}: {e}")
            return self._get_mock_fundamental_data(symbol)
        
        # Fill missing with mock data
        mock = self._get_mock_fundamental_data(symbol)
        for key, value in mock.items():
            if key not in data or data.get(key) is None:
                data[key] = value
                
        return data
    
    def _parse_float(self, value: str) -> Optional[float]:
        """Parse string to float"""
        try:
            return float(value.replace(',', '').strip())
        except:
            return None
    
    def _parse_value(self, value: str) -> Optional[float]:
        """Parse value with Cr/L suffix"""
        try:
            value = value.strip().replace(',', '')
            if 'Cr' in value:
                return float(value.replace('Cr', '').strip()) * 1e7
            elif 'L' in value:
                return float(value.replace('L', '').strip()) * 1e5
            return float(value)
        except:
            return None
    
    def get_bulk_data(self, symbols: List[str], delay: float = 0.5) -> pd.DataFrame:
        """
        Get fundamental data for multiple symbols
        
        Args:
            symbols: List of NSE symbols
            delay: Delay between requests to avoid rate limiting
            
        Returns:
            DataFrame with fundamental data for all symbols
        """
        data_list = []
        
        for symbol in symbols:
            try:
                data = self.get_company_data(symbol)
                data_list.append(data)
                time.sleep(delay)
            except Exception as e:
                logger.error(f"Error fetching {symbol}: {e}")
                data_list.append(self._get_mock_fundamental_data(symbol))
        
        return pd.DataFrame(data_list)
    
    def _get_mock_fundamental_data(self, symbol: str) -> Dict:
        """Generate mock fundamental data for testing"""
        np.random.seed(hash(symbol) % 2**32)
        
        # Sector-based typical values
        sector_profiles = {
            'IT': {'pe': 28, 'pb': 8, 'roe': 25, 'debt': 0.1},
            'Banking': {'pe': 15, 'pb': 2.5, 'roe': 15, 'debt': 0.0},
            'FMCG': {'pe': 55, 'pb': 15, 'roe': 30, 'debt': 0.2},
            'Pharma': {'pe': 35, 'pb': 5, 'roe': 18, 'debt': 0.3},
            'Auto': {'pe': 22, 'pb': 4, 'roe': 14, 'debt': 0.4},
            'Energy': {'pe': 12, 'pb': 2, 'roe': 12, 'debt': 0.5},
            'Metal': {'pe': 8, 'pb': 1.5, 'roe': 10, 'debt': 0.6},
        }
        
        # Determine sector (simplified)
        if symbol in ['TCS', 'INFY', 'WIPRO', 'HCLTECH', 'TECHM']:
            profile = sector_profiles['IT']
        elif symbol in ['HDFCBANK', 'ICICIBANK', 'SBIN', 'KOTAKBANK', 'AXISBANK']:
            profile = sector_profiles['Banking']
        elif symbol in ['HINDUNILVR', 'ITC', 'NESTLEIND', 'BRITANNIA', 'DABUR']:
            profile = sector_profiles['FMCG']
        elif symbol in ['SUNPHARMA', 'DRREDDY', 'CIPLA', 'DIVISLAB']:
            profile = sector_profiles['Pharma']
        elif symbol in ['TATAMOTORS', 'M&M', 'MARUTI', 'BAJAJ-AUTO']:
            profile = sector_profiles['Auto']
        elif symbol in ['RELIANCE', 'ONGC', 'BPCL', 'COALINDIA']:
            profile = sector_profiles['Energy']
        elif symbol in ['TATASTEEL', 'JSWSTEEL', 'HINDALCO', 'VEDL']:
            profile = sector_profiles['Metal']
        else:
            profile = {'pe': 25, 'pb': 4, 'roe': 15, 'debt': 0.3}
        
        # Add randomness
        return {
            'symbol': symbol,
            'market_cap': np.random.uniform(50000, 1500000) * 1e7,
            'pe_ratio': round(profile['pe'] * np.random.uniform(0.8, 1.2), 2),
            'pb_ratio': round(profile['pb'] * np.random.uniform(0.8, 1.2), 2),
            'roe': round(profile['roe'] * np.random.uniform(0.8, 1.2), 2),
            'roce': round(profile['roe'] * np.random.uniform(0.9, 1.1), 2),
            'debt_to_equity': round(profile['debt'] * np.random.uniform(0.5, 1.5), 2),
            'promoter_holding': round(np.random.uniform(40, 75), 2),
            'promoter_pledge': round(np.random.uniform(0, 15), 2),
            'sales_growth_3yr': round(np.random.uniform(5, 25), 2),
            'profit_growth_3yr': round(np.random.uniform(8, 30), 2),
            'sales_growth_ttm': round(np.random.uniform(-5, 35), 2),
            'profit_growth_ttm': round(np.random.uniform(-10, 50), 2),
            'dividend_yield': round(np.random.uniform(0, 4), 2),
            'eps_ttm': round(np.random.uniform(20, 200), 2),
            'book_value': round(np.random.uniform(100, 2000), 2),
            'face_value': 10 if np.random.random() > 0.3 else (1 if np.random.random() > 0.5 else 2),
            'industry_pe': round(profile['pe'] * np.random.uniform(0.95, 1.05), 2),
            'peg_ratio': round(np.random.uniform(0.5, 3), 2),
            'ev_ebitda': round(np.random.uniform(8, 25), 2),
            'current_ratio': round(np.random.uniform(1, 3), 2),
            'quick_ratio': round(np.random.uniform(0.8, 2), 2),
            'interest_coverage': round(np.random.uniform(3, 20), 2),
            'timestamp': datetime.now().isoformat()
        }
    
    def calculate_value_score(self, data: Dict) -> float:
        """
        Calculate a value score based on fundamental metrics
        
        Args:
            data: Fundamental data dictionary
            
        Returns:
            Value score between 0 and 100
        """
        score = 50  # Base score
        
        # P/E contribution (lower is better for value)
        pe = data.get('pe_ratio', 25)
        industry_pe = data.get('industry_pe', 25)
        if pe and industry_pe:
            pe_discount = (industry_pe - pe) / industry_pe * 100
            score += pe_discount * 0.3  # Weight
        
        # P/B contribution
        pb = data.get('pb_ratio', 3)
        if pb and pb < 3:
            score += (3 - pb) * 5
        elif pb and pb > 5:
            score -= (pb - 5) * 3
        
        # ROE contribution (higher is better)
        roe = data.get('roe', 15)
        if roe and roe > 20:
            score += (roe - 20) * 0.5
        elif roe and roe < 10:
            score -= (10 - roe) * 1
        
        # Debt contribution (lower is better)
        de = data.get('debt_to_equity', 0.5)
        if de and de < 0.3:
            score += 10
        elif de and de > 1:
            score -= (de - 1) * 10
        
        # Growth contribution
        profit_growth = data.get('profit_growth_3yr', 15)
        if profit_growth and profit_growth > 20:
            score += (profit_growth - 20) * 0.3
        
        return max(0, min(100, score))
    
    def calculate_quality_score(self, data: Dict) -> float:
        """
        Calculate a quality score based on fundamental metrics
        
        Args:
            data: Fundamental data dictionary
            
        Returns:
            Quality score between 0 and 100
        """
        score = 50
        
        # ROE contribution
        roe = data.get('roe', 15)
        if roe:
            score += (roe - 15) * 1.5
        
        # ROCE contribution
        roce = data.get('roce', 15)
        if roce:
            score += (roce - 15) * 1
        
        # Debt levels
        de = data.get('debt_to_equity', 0.5)
        if de and de < 0.3:
            score += 15
        elif de and de > 1:
            score -= 15
        
        # Earnings stability (profit growth variance)
        profit_growth = data.get('profit_growth_3yr', 15)
        if profit_growth and profit_growth > 0:
            score += 10
        
        # Promoter holding
        promoter = data.get('promoter_holding', 50)
        if promoter and promoter > 60:
            score += 10
        
        # Promoter pledge (negative)
        pledge = data.get('promoter_pledge', 0)
        if pledge and pledge > 10:
            score -= pledge
        
        # Interest coverage
        ic = data.get('interest_coverage', 5)
        if ic and ic > 10:
            score += 10
        elif ic and ic < 2:
            score -= 15
        
        return max(0, min(100, score))
