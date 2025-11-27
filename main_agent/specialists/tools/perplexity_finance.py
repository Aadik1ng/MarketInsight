"""
Perplexity Finance API tools for ADK agents.
Access real-time stock prices, financials, SEC filings, and market data.
"""

import os
import requests
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

load_dotenv()


def fetch_stock_data(ticker: str) -> str:
    """
    Fetches comprehensive financial data for a stock ticker using Perplexity Finance API.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'MSFT', 'AAPL', 'PFE')
    
    Returns:
        Formatted string with company info, financials, and market data
    """
    print(f"\n[fetch_stock_data] Called with ticker: '{ticker}'")
    
    api_key = os.getenv("PERPLEXITY_API_KEY")
    
    if not api_key:
        print(f"[fetch_stock_data] ERROR: PERPLEXITY_API_KEY not found in environment")
        return "Error: PERPLEXITY_API_KEY not found in .env file"
    
    try:
        print(f"[fetch_stock_data] Calling Perplexity API with sonar-pro model...")
        url = "https://api.perplexity.ai/chat/completions"
        
        query = f"""Provide comprehensive financial analysis for {ticker.upper()} including:
1. Company name, sector, and industry
2. Current stock price and 1-year price change
3. Market capitalization
4. Key valuation metrics: P/E ratio, Forward P/E, EPS
5. Financial metrics: Revenue, Revenue growth, Profit margin, Operating margin, ROE
6. Balance Sheet & Cash Flow: Total Debt, Equity, Current Assets, Current Liabilities, Operating Cash Flow, CapEx
7. Dividend yield and Beta
8. Recent performance highlights

CRITICAL: Format response using EXACT labels for regex extraction:
- "Current Price: $X.XX" or "Stock Price: $X.XX"
- "EPS: $X.XX"
- "Revenue: $X.XX billion" or "Revenue: $X.XX million"
- "Net Income: $X.XX billion" or "Net Income: $X.XX million"
- "Shareholders' Equity: $X.XX billion" or "Equity: $X.XX billion"
- "Total Debt: $X.XX billion"
- "Current Assets: $X.XX billion"
- "Current Liabilities: $X.XX billion"
- "Operating Cash Flow: $X.XX billion"
- "Capital Expenditures: $X.XX billion" or "CapEx: $X.XX billion"
- "R&D Expenses: $X.XX billion" or "R&D: $X.XX billion"
- "P/E Ratio: X.XX"
- "Profit Margin: X.XX%"
- "ROE: X.XX%"

Use these exact labels with colons, dollar signs for currency, and billion/million for scale.
If any value is not available, explicitly state 'N/A' for that field."""
        
        payload = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a financial data analyst. Provide accurate, up-to-date financial metrics with specific numbers. Be concise and structured."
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
        print(f"[fetch_stock_data] API response status: {response.status_code}")
        response.raise_for_status()
        
        data = response.json()
        
        if "choices" in data and len(data["choices"]) > 0:
            content = data["choices"][0]["message"]["content"]
            result = f"**{ticker.upper()} Financial Data**\n\n{content}"
            print(f"[fetch_stock_data] ✓ SUCCESS: Retrieved {len(result)} characters")
            print(f"[fetch_stock_data] Preview: {result[:200]}...")
            return result
        else:
            print(f"[fetch_stock_data] ✗ WARNING: No data in API response")
            return f"Error: No data returned for {ticker}"
            
    except requests.exceptions.RequestException as e:
        print(f"[fetch_stock_data] ✗ ERROR: Request failed - {str(e)}")
        return f"Error fetching data for {ticker}: {str(e)}"
    except Exception as e:
        print(f"[fetch_stock_data] ✗ ERROR: {str(e)}")
        return f"Error processing {ticker}: {str(e)}"


def compare_stocks(tickers: List[str]) -> str:
    """
    Compare financial metrics across multiple stock tickers using Perplexity Finance API.
    
    Args:
        tickers: List of stock ticker symbols (e.g., ['MSFT', 'AAPL', 'GOOGL'])
    
    Returns:
        Formatted comparison of all tickers
    """
    api_key = os.getenv("PERPLEXITY_API_KEY")
    
    if not api_key:
        return "Error: PERPLEXITY_API_KEY not found in .env file"
    
    try:
        tickers_str = ", ".join([t.upper() for t in tickers])
        
        url = "https://api.perplexity.ai/chat/completions"
        
        query = f"""Compare these stocks: {tickers_str}

Provide a comparison table with these metrics for each:
1. Current price and 1-year performance
2. Market cap and valuation (P/E ratio)
3. Revenue and revenue growth
4. Profit margins and ROE
5. Key competitive advantages

Format as a clear comparison with specific numbers."""
        
        payload = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a financial analyst comparing stocks. Provide side-by-side comparison with specific metrics. Be concise and data-driven."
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
            return f"**Stock Comparison: {tickers_str}**\n\n{content}"
        else:
            return f"Error: No comparison data returned for {tickers_str}"
            
    except requests.exceptions.RequestException as e:
        return f"Error comparing stocks: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"


def get_financial_statements(ticker: str) -> str:
    """
    Get financial statements and SEC filing data for a company using Perplexity Finance API.
    
    Args:
        ticker: Stock ticker symbol
    
    Returns:
        Formatted financial statements and key metrics from latest filings
    """
    api_key = os.getenv("PERPLEXITY_API_KEY")
    
    if not api_key:
        return "Error: PERPLEXITY_API_KEY not found in .env file"
    
    try:
        url = "https://api.perplexity.ai/chat/completions"
        
        query = f"""Provide financial statement analysis for {ticker.upper()} from latest SEC filings (10-K/10-Q):

**Income Statement:**
- Total Revenue
- Operating Income
- Net Income
- Earnings Per Share (EPS)

**Balance Sheet:**
- Total Assets
- Total Debt
- Shareholders' Equity
- Cash and Equivalents
- Current Assets
- Current Liabilities

**Cash Flow:**
- Operating Cash Flow
- Free Cash Flow
- Capital Expenditures

**Key Ratios:**
- Debt-to-Equity ratio
- Current Ratio
- Asset Turnover

CRITICAL: Use consistent formatting for regex extraction:
- "Revenue: $X.XX billion" or "Total Revenue: $X.XX billion"
- "Net Income: $X.XX billion"
- "Shareholders' Equity: $X.XX billion" or "Equity: $X.XX billion"
- "Total Debt: $X.XX billion"
- "Current Assets: $X.XX billion"
- "Current Liabilities: $X.XX billion"
- "Operating Cash Flow: $X.XX billion"
- "Capital Expenditures: $X.XX billion"
- "R&D Expenses: $X.XX billion" (if applicable)
- "EPS: $X.XX"
Always include dollar signs and billion/million scale indicators.
If specific numbers are not found in the text, write 'N/A'."""
        
        payload = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a financial analyst with access to SEC filings. Provide detailed financial statement data with specific numbers from official filings."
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
            return f"**{ticker.upper()} Financial Statements (Latest Filings)**\n\n{content}"
        else:
            return f"Error: No financial statement data returned for {ticker}"
            
    except requests.exceptions.RequestException as e:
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
        print("API Key found. Testing...")
        data = fetch_stock_data("MSFT")
        print(data)
        
        print("\n" + "="*60)
        print("\nTesting comparison...")
        comp = compare_stocks(["MSFT", "AAPL"])
        print(comp)
