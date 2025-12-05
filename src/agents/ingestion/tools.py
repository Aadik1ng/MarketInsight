"""
Ingestion Tools - LangGraph Tool Definitions
"""

from typing import Dict, Any
from langchain_core.tools import tool
from loguru import logger

from src.agents.ingestion.agent import NewsIngestionAgent


@tool("ingest_news")
def ingest_news_tool(source_name: str = 'all') -> Dict[str, Any]:
    """
    Fetch news articles from RSS feeds.
    
    Fetches news from configured RSS sources and prepares them for processing.
    Can fetch from all sources or a specific source.
    
    Args:
        source_name: Name of RSS source to fetch from, or 'all' for all sources
    
    Returns:
        Dictionary with:
        - articles: List of fetched articles
        - total_articles: Number of articles fetched
        - source_name: Source that was fetched
    """
    agent = NewsIngestionAgent()
    
    try:
        articles = agent.fetch_news(source_name=source_name)
        
        logger.info(f"✅ Ingestion complete: {len(articles)} articles fetched from {source_name}")
        
        return {
            'articles': articles,
            'total_articles': len(articles),
            'source_name': source_name
        }
    
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        return {
            'articles': [],
            'total_articles': 0,
            'source_name': source_name,
            'errors': [str(e)]
        }
