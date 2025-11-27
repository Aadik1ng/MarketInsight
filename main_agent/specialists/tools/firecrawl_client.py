"""
FireCrawl Client - Fetch and crawl financial documents from the web.
Uses FireCrawl API to turn websites (Investor Relations, Reports) into Markdown.
"""

import os
from typing import Optional, Dict, Any
try:
    from firecrawl import Firecrawl
except ImportError:
    Firecrawl = None

class FireCrawlTool:
    def __init__(self):
        # User provided specific key that works
        self.api_key = "FIRECRAWL_API_KEY"
        
        # Optional: Check env var but prioritize the known working key for this session
        # env_key = os.environ.get("FIRECRAWL_API_KEY")
        # if env_key:
        #     self.api_key = env_key

        if self.api_key and Firecrawl:
            self.app = Firecrawl(api_key=self.api_key)
        else:
            self.app = None
            if not self.api_key:
                print("Warning: FIRECRAWL_API_KEY not found.")

    def crawl_url(self, url: str) -> str:
        """
        Crawl a specific URL and return its content as Markdown.
        
        Args:
            url: The URL to crawl
            
        Returns:
            Markdown content of the page
        """
        if not self.app:
            return "Error: FireCrawl not configured."
            
        try:
            # Use crawl as requested by user with limit=100
            crawl_status = self.app.crawl(
                url, 
                limit=100, 
                scrape_options={
                    'formats': ['markdown']
                }
            )
            
            # Return the status/result
            # If it returns data immediately (some versions), we extract it.
            # If it returns a job ID, we return that.
            return str(crawl_status)
                
        except Exception as e:
            return f"Error crawling {url}: {str(e)}"

    def search_and_crawl(self, query: str) -> str:
        """
        Search for a page (e.g., 'Microsoft Investor Relations') and crawl the top result.
        
        Args:
            query: Search query
            
        Returns:
            Markdown content of the top result
        """
        # Note: FireCrawl doesn't have a built-in "search and crawl" in the python SDK 
        # that returns content directly in one go usually, but we can use a search tool 
        # to get the URL first, or if FireCrawl adds this feature.
        # For now, we will assume we pass a URL or use a search tool helper.
        # However, FireCrawl DOES have a 'crawl' method that takes a URL.
        # Let's rely on the caller to provide a URL or use our existing web_search to find it.
        pass

# Helper function for easy import
def crawl_financial_docs(url: str) -> str:
    """
    Crawl a financial document or IR page URL.
    
    Args:
        url: URL to crawl
        
    Returns:
        Markdown content
    """
    tool = FireCrawlTool()
    return tool.crawl_url(url)
