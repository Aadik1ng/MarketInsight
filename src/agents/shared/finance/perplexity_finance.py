"""
Perplexity Finance API tools for stock data.
Access real-time stock prices, financials, SEC filings, and market data.
"""

import os
import json
import time
import requests
from typing import Dict, Any, List, Optional
from datetime import datetime
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


def fetch_stock_data(ticker: str) -> str:
    """
    Fetches comprehensive financial data for a stock ticker using Perplexity Finance API.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'HDFCBANK', 'RELIANCE', 'TCS')
    
    Returns:
        Formatted string with company info, financials, and market data
    """
    logger.info(f"Fetching stock data for {ticker}")
    
    api_key = os.getenv("PERPLEXITY_API_KEY")
    
    if not api_key:
        logger.error("PERPLEXITY_API_KEY not found in environment")
        return "Error: PERPLEXITY_API_KEY not found in .env file"
    
    try:
        url = "https://api.perplexity.ai/chat/completions"
        
        # Adapt query for Indian stocks (NSE/BSE)
        query = f"""Provide comprehensive financial analysis for {ticker.upper()} (Indian stock - NSE/BSE) including:
1. Company name, sector, and industry
2. Current stock price (in INR) and 1-year price change
3. Market capitalization (in INR crores)
4. Key valuation metrics: P/E ratio, Forward P/E, EPS
5. Financial metrics: Revenue, Revenue growth, Profit margin, Operating margin, ROE
6. Balance Sheet & Cash Flow: Total Debt, Equity, Current Assets, Current Liabilities, Operating Cash Flow, CapEx
7. Dividend yield and Beta
8. Recent performance highlights

CRITICAL: Format response using EXACT labels for parsing:
- "Current Price: Rs.X.XX" or "Stock Price: Rs.X.XX"
- "Market Cap: Rs.X.XX crores" or "Market Capitalization: Rs.X.XX crores"
- "EPS: Rs.X.XX"
- "Revenue: Rs.X.XX crores"
- "Net Income: Rs.X.XX crores"
- "P/E Ratio: X.XX"
- "Profit Margin: X.XX%"
- "ROE: X.XX%"
- "Dividend Yield: X.XX%"

Use these exact labels with colons, rupee signs for currency, and crores for scale.
If any value is not available, explicitly state 'N/A' for that field."""
        
        payload = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a financial data analyst specializing in Indian stock markets (NSE/BSE). Provide accurate, up-to-date financial metrics with specific numbers in INR. Be concise and structured."
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            "temperature": 0.1,
            "max_tokens": 1000
        }
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if "choices" in data and len(data["choices"]) > 0:
            content = data["choices"][0]["message"]["content"]
            result = f"**{ticker.upper()} Financial Data**\n\n{content}"
            logger.info(f"Successfully retrieved stock data for {ticker}")
            return result
        else:
            logger.warning(f"No data returned for {ticker}")
            return f"Error: No data returned for {ticker}"
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed for {ticker}: {str(e)}")
        return f"Error fetching data for {ticker}: {str(e)}"
    except Exception as e:
        logger.error(f"Error processing {ticker}: {str(e)}")
        return f"Error processing {ticker}: {str(e)}"


def compare_stocks(tickers: List[str]) -> str:
    """
    Compare financial metrics across multiple stock tickers using Perplexity Finance API.
    
    Args:
        tickers: List of stock ticker symbols (e.g., ['HDFCBANK', 'ICICIBANK', 'SBIN'])
    
    Returns:
        Formatted comparison of all tickers
    """
    api_key = os.getenv("PERPLEXITY_API_KEY")
    
    if not api_key:
        return "Error: PERPLEXITY_API_KEY not found in .env file"
    
    try:
        tickers_str = ", ".join([t.upper() for t in tickers])
        logger.info(f"Comparing stocks: {tickers_str}")
        
        url = "https://api.perplexity.ai/chat/completions"
        
        query = f"""Compare these Indian stocks (NSE/BSE): {tickers_str}

Provide a comparison table with these metrics for each:
1. Current price (INR) and 1-year performance
2. Market cap (INR crores) and valuation (P/E ratio)
3. Revenue and revenue growth
4. Profit margins and ROE
5. Key competitive advantages

Format as a clear comparison with specific numbers in INR."""
        
        payload = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a financial analyst comparing Indian stocks. Provide side-by-side comparison with specific metrics in INR. Be concise and data-driven."
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            "temperature": 0.1,
            "max_tokens": 1500
        }
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if "choices" in data and len(data["choices"]) > 0:
            content = data["choices"][0]["message"]["content"]
            logger.info(f"Successfully compared stocks: {tickers_str}")
            return f"**Stock Comparison: {tickers_str}**\n\n{content}"
        else:
            return f"Error: No comparison data returned for {tickers_str}"
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Error comparing stocks: {str(e)}")
        return f"Error comparing stocks: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


def get_financial_statements(ticker: str) -> str:
    """
    Get financial statements for an Indian company.
    
    Args:
        ticker: Stock ticker symbol (NSE/BSE)
    
    Returns:
        Formatted financial statements and key metrics
    """
    api_key = os.getenv("PERPLEXITY_API_KEY")
    
    if not api_key:
        return "Error: PERPLEXITY_API_KEY not found in .env file"
    
    try:
        logger.info(f"Fetching financial statements for {ticker}")
        url = "https://api.perplexity.ai/chat/completions"
        
        query = f"""Provide financial statement analysis for {ticker.upper()} (Indian stock - NSE/BSE):

**Income Statement:**
- Total Revenue (Rs. crores)
- Operating Income (Rs. crores)
- Net Income (Rs. crores)
- Earnings Per Share (EPS in Rs.)

**Balance Sheet:**
- Total Assets (Rs. crores)
- Total Debt (Rs. crores)
- Shareholders' Equity (Rs. crores)
- Cash and Equivalents (Rs. crores)
- Current Assets (Rs. crores)
- Current Liabilities (Rs. crores)

**Cash Flow:**
- Operating Cash Flow (Rs. crores)
- Free Cash Flow (Rs. crores)
- Capital Expenditures (Rs. crores)

**Key Ratios:**
- Debt-to-Equity ratio
- Current Ratio
- Asset Turnover

Use consistent formatting with Rs. symbol and crores for Indian companies.
If specific numbers are not available, write 'N/A'."""
        
        payload = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a financial analyst specializing in Indian companies. Provide detailed financial statement data with specific numbers in INR crores."
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            "temperature": 0.1,
            "max_tokens": 1500
        }
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if "choices" in data and len(data["choices"]) > 0:
            content = data["choices"][0]["message"]["content"]
            logger.info(f"Successfully retrieved financial statements for {ticker}")
            return f"**{ticker.upper()} Financial Statements**\n\n{content}"
        else:
            return f"Error: No financial statement data returned for {ticker}"
            
    except requests.exceptions.RequestException as e:
        logger.error(f"Error fetching financial statements: {str(e)}")
        return f"Error fetching financial statements for {ticker}: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    # Test
    print("Testing Perplexity Finance API tools...")
    print("\n" + "="*60)
    
    api_key = os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        print("ERROR: PERPLEXITY_API_KEY not set in .env file")
        print("Please add: PERPLEXITY_API_KEY=your_api_key_here")
    else:
        print("API Key found. Testing with Indian stocks...")
        data = fetch_stock_data("HDFCBANK")
        print(data)
        
        print("\n" + "="*60)
        print("\nTesting comparison...")
        comp = compare_stocks(["HDFCBANK", "ICICIBANK"])
        print(comp)


class PerplexityNewsFetcher:
    """Fetch company news using Perplexity API with rate limiting"""
    
    def __init__(self, requests_per_minute: int = 20):
        """
        Initialize fetcher
        
        Args:
            requests_per_minute: Max API requests per minute (default 20 for safety)
        """
        self.api_key = os.getenv("PERPLEXITY_API_KEY")
        if not self.api_key:
            raise ValueError("PERPLEXITY_API_KEY not found in .env")
        
        self.url = "https://api.perplexity.ai/chat/completions"
        self.requests_per_minute = requests_per_minute
        self.delay_between_requests = 60.0 / requests_per_minute  # seconds
        self.last_request_time = 0
        
        logger.info(f"📰 Perplexity News Fetcher initialized (rate limit: {requests_per_minute} req/min)")
    
    def _rate_limit(self):
        """Enforce rate limiting"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.delay_between_requests:
            sleep_time = self.delay_between_requests - time_since_last
            logger.debug(f"⏳ Rate limiting: sleeping {sleep_time:.2f}s")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def fetch_company_news(self, symbol: str, company_name: str) -> List[Dict[str, Any]]:
        """
        Fetch recent news for a company
        
        Args:
            symbol: Stock symbol (e.g., 'HDFCBANK')
            company_name: Company name (e.g., 'HDFC Bank Limited')
        
        Returns:
            List of news articles
        """
        self._rate_limit()
        
        try:
            query = f"""Find the latest 3 news articles about {company_name} ({symbol}) from the past 30 days.
For each article, provide:
1. Title
2. Brief summary (2-3 sentences)
3. Source
4. Date (if available)

Format as a structured list. Include any relevant financial news from global or Indian sources."""
            
            payload = {
                "model": "sonar",  # Use sonar for news (cheaper than sonar-pro)
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a financial news aggregator. Provide concise, factual summaries of recent company news from reliable sources."
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ],
                "temperature": 0.2,
                "max_tokens": 800
            }
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            logger.info(f"📡 Fetching news for {symbol} ({company_name})")
            response = requests.post(self.url, json=payload, headers=headers, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if "choices" in data and len(data["choices"]) > 0:
                content = data["choices"][0]["message"]["content"]
                
                # Parse the response into structured articles
                articles = self._parse_news_response(content, symbol, company_name)
                
                logger.info(f"✅ Found {len(articles)} articles for {symbol}")
                return articles
            else:
                logger.warning(f"⚠️  No news found for {symbol}")
                return []
        
        except requests.exceptions.RequestException as e:
            logger.error(f"❌ API request failed for {symbol}: {e}")
            return []
        except Exception as e:
            logger.error(f"❌ Error fetching news for {symbol}: {e}")
            return []
    
    def _parse_news_response(self, content: str, symbol: str, company_name: str) -> List[Dict[str, Any]]:
        """
        Parse Perplexity response into structured articles
        
        Args:
            content: Raw response text
            symbol: Stock symbol
            company_name: Company name
        
        Returns:
            List of parsed articles
        """
        articles = []
        
        # Simple parsing - split by numbered items
        lines = content.split('\n')
        current_article = {}
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check for article number (1., 2., 3., etc.)
            if line[0].isdigit() and '.' in line[:3]:
                # Save previous article
                if current_article:
                    articles.append(current_article)
                
                # Start new article
                current_article = {
                    'title': line.split('.', 1)[1].strip() if '.' in line else line,
                    'content': '',
                    'source': 'Perplexity News',
                    'source_url': f'https://perplexity.ai/search?q={symbol}+news',
                    'published_at': datetime.now(),
                    'author': None,
                    'company_symbol': symbol,
                    'company_name': company_name
                }
            elif current_article:
                # Add to current article content
                if 'Title:' in line or 'Summary:' in line or 'Source:' in line or 'Date:' in line:
                    key_value = line.split(':', 1)
                    if len(key_value) == 2:
                        key, value = key_value
                        key = key.strip().lower()
                        value = value.strip()
                        
                        if key == 'title':
                            current_article['title'] = value
                        elif key == 'summary':
                            current_article['content'] = value
                        elif key == 'source':
                            current_article['source'] = value
                else:
                    # Append to content
                    current_article['content'] += ' ' + line
        
        # Add last article
        if current_article:
            articles.append(current_article)
        
        # Clean up articles
        for article in articles:
            article['content'] = article['content'].strip()
            if not article['content']:
                article['content'] = article['title']  # Use title as content if no summary
        
        return articles
    
    def fetch_all_companies(self, stock_database_path: str, max_companies: int = None) -> List[Dict[str, Any]]:
        """
        Fetch news for all companies in stock database
        
        Args:
            stock_database_path: Path to stocks.json
            max_companies: Maximum number of companies to fetch (None for all)
        
        Returns:
            List of all articles
        """
        # Load stock database
        with open(stock_database_path, 'r') as f:
            stock_db = json.load(f)
        
        companies = list(stock_db.items())
        if max_companies:
            companies = companies[:max_companies]
        
        logger.info(f"🚀 Fetching news for {len(companies)} companies...")
        logger.info(f"⏱️  Estimated time: {len(companies) * self.delay_between_requests / 60:.1f} minutes")
        
        all_articles = []
        failed_count = 0
        
        for i, (symbol, data) in enumerate(companies, 1):
            company_name = data['name']
            
            logger.info(f"[{i}/{len(companies)}] Processing {symbol}...")
            
            try:
                articles = self.fetch_company_news(symbol, company_name)
                all_articles.extend(articles)
                
                if i % 10 == 0:
                    logger.info(f"📊 Progress: {i}/{len(companies)} companies, {len(all_articles)} articles")
            
            except Exception as e:
                logger.error(f"❌ Failed to fetch {symbol}: {e}")
                failed_count += 1
        
        logger.info(f"✅ Fetching complete!")
        logger.info(f"   Total articles: {len(all_articles)}")
        logger.info(f"   Failed companies: {failed_count}")
        
        return all_articles
