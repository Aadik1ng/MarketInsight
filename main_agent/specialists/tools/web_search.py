"""
Web Search Tools - Google Custom Search and Tavily integration.
Supports iterative search strategies for deep research.
"""

import os
import requests
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()


class WebSearchTool:
    """Web search with multiple providers."""
    
    def __init__(self):
        # Google Custom Search
        self.google_api_key = os.getenv("GOOGLE_SEARCH_API_KEY")
        self.google_engine_id = os.getenv("GOOGLE_SEARCH_ENGINE_ID")
        
        # Tavily (fallback)
        self.tavily_api_key = os.getenv("TAVILY_API_KEY")
        
        self.enabled = bool(self.google_api_key or self.tavily_api_key)
    
    def search_google(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """Search using Google Custom Search API."""
        if not self.google_api_key or not self.google_engine_id:
            return []
        
        try:
            url = "https://www.googleapis.com/customsearch/v1"
            params = {
                "key": self.google_api_key,
                "cx": self.google_engine_id,
                "q": query,
                "num": num_results
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for item in data.get("items", []):
                results.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", ""),
                    "url": item.get("link", ""),
                    "source": "google"
                })
            
            return results
            
        except Exception as e:
            print(f"Google search error: {e}")
            return []
    
    def search_tavily(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """Search using Tavily API."""
        if not self.tavily_api_key:
            return []
        
        try:
            url = "https://api.tavily.com/search"
            headers = {"Content-Type": "application/json"}
            payload = {
                "api_key": self.tavily_api_key,
                "query": query,
                "search_depth": "advanced",
                "max_results": num_results
            }
            
            response = requests.post(url, json=payload, headers=headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for item in data.get("results", []):
                results.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("content", ""),
                    "url": item.get("url", ""),
                    "score": item.get("score", 0),
                    "source": "tavily"
                })
            
            return results
            
        except Exception as e:
            print(f"Tavily search error: {e}")
            return []


def search_web(query: str, num_results: int) -> List[Dict[str, Any]]:
    """
    Search the web using available search providers.
    Uses Google Custom Search API primarily.
    
    Args:
        query: Search query string
        num_results: Number of results to return (1-10)
    
    Returns:
        List of search results with title, snippet, and url
    """
    print(f"\n[search_web] Called with query: '{query}', num_results: {num_results}")
    
    # Ensure num_results is valid integer
    try:
        limit = int(num_results)
        limit = max(1, min(limit, 10))  # Clamp between 1 and 10
    except (ValueError, TypeError):
        limit = 5

    searcher = WebSearchTool()
    
    if not searcher.enabled:
        print(f"[search_web] ERROR: No search API keys configured")
        return [{"error": "No search API keys configured. Set GOOGLE_SEARCH_API_KEY in .env"}]
    
    # Try Google first
    print(f"[search_web] Trying Google Custom Search...")
    results = searcher.search_google(query, limit)
    if results:
        print(f"[search_web] ✓ SUCCESS: Retrieved {len(results)} results from Google")
        if results and not isinstance(results[0], dict) or 'error' not in results[0]:
            print(f"[search_web] First result: {results[0].get('title', 'N/A')[:60]}...")
        return results
    
    # Fallback to Tavily
    print(f"[search_web] Google failed, trying Tavily...")
    results = searcher.search_tavily(query, limit)
    if results:
        print(f"[search_web] ✓ SUCCESS: Retrieved {len(results)} results from Tavily")
        return results
    
    print(f"[search_web] ✗ ERROR: All search providers failed")
    return [{"error": "No results found"}]


def iterative_search(initial_query: str, depth: int = 3, max_results_per_query: int = 3) -> Dict[str, Any]:
    """Perform iterative web searches."""
    all_results = {
        "queries": [initial_query],
        "results": [],
        "depth": depth
    }
    
    current_query = initial_query
    
    for i in range(depth):
        results = search_web(current_query, num_results=max_results_per_query)
        all_results["results"].extend(results)
        
        if i < depth - 1 and results:
            current_query = f"{initial_query} {results[0]['snippet'][:50]}"
            all_results["queries"].append(current_query)
    
    return all_results


def parse_search_results(results: List[Dict[str, Any]]) -> str:
    """Parse and format search results."""
    if not results:
        return "No search results found."
    
    formatted = []
    for i, result in enumerate(results, 1):
        formatted.append(f"{i}. {result.get('title', 'No title')}")
        formatted.append(f"   {result.get('snippet', 'No snippet')}")
        formatted.append(f"   URL: {result.get('url', 'No URL')}\n")
    
    return "\n".join(formatted)


if __name__ == "__main__":
    print("Web Search Tool - Import Test")
    print(f"Initialized: {WebSearchTool().enabled}")
