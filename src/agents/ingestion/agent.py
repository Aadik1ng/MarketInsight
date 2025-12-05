"""
Agent 1: News Ingestion Agent
Fetches news from RSS feeds and parses article content
"""

import feedparser
import requests
from newspaper import Article
from datetime import datetime
from typing import List, Dict, Any, Optional
import yaml
from pathlib import Path
from loguru import logger

from src.agents.state import NewsArticleState
from src.config import settings


class NewsIngestionAgent:
    """Agent responsible for fetching and parsing news articles"""
    
    def __init__(self):
        """Initialize news ingestion agent"""
        self.sources = self._load_sources()
        logger.info(f"📰 News Ingestion Agent initialized with {len(self.sources)} sources")
    
    def _load_sources(self) -> List[Dict[str, Any]]:
        """Load RSS sources from configuration"""
        config_path = Path(__file__).parent.parent.parent / "src" / "config" / "rss_sources.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                sources = [s for s in config['sources'] if s.get('enabled', True)]
                return sources
        except Exception as e:
            logger.error(f"Failed to load RSS sources: {e}")
            return []
    
    def fetch_from_source(self, source: Dict[str, Any]) -> List[NewsArticleState]:
        """
        Fetch articles from a single RSS source
        
        Args:
            source: Source configuration dict
        
        Returns:
            List of parsed articles
        """
        articles = []
        source_name = source['name']
        source_url = source['url']
        
        try:
            logger.info(f"🔄 Fetching from {source_name}: {source_url}")
            
            # Parse RSS feed with timeout
            # feedparser doesn't support timeout directly, so we use requests first
            try:
                response = requests.get(
                    source_url,
                    timeout=settings.rss_timeout_seconds,
                    headers={
                        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
                    }
                )
                response.raise_for_status()
                feed = feedparser.parse(response.content)
            except requests.Timeout:
                logger.error(f"⏱️  Timeout fetching {source_name} (>{settings.rss_timeout_seconds}s)")
                return articles
            except requests.RequestException as e:
                logger.error(f"❌ Request failed for {source_name}: {e}")
                return articles
            
            if feed.bozo:
                logger.warning(f"⚠️  Feed parsing warning for {source_name}: {feed.bozo_exception}")
            
            # Process each entry
            for entry in feed.entries[:settings.max_articles_per_fetch]:
                try:
                    article = self._parse_rss_entry(entry, source)
                    if article:
                        articles.append(article)
                except Exception as e:
                    logger.error(f"Failed to parse entry from {source_name}: {e}")
                    continue
            
            logger.info(f"✅ Fetched {len(articles)} articles from {source_name}")
            
        except Exception as e:
            logger.error(f"❌ Failed to fetch from {source_name}: {e}")
        
        return articles
    
    def _parse_rss_entry(self, entry: Any, source: Dict[str, Any]) -> Optional[NewsArticleState]:
        """
        Parse a single RSS entry into NewsArticleState
        
        Args:
            entry: RSS feed entry
            source: Source configuration
        
        Returns:
            NewsArticleState or None if parsing fails
        """
        try:
            # Extract basic fields
            title = entry.get('title', '').strip()
            link = entry.get('link', '').strip()
            
            if not title or not link:
                return None
            
            # Parse published date
            published_at = self._parse_date(entry)
            
            # Extract content
            content = self._extract_content(entry, link)
            
            if not content or len(content) < settings.min_article_length:
                logger.debug(f"Skipping article (too short): {title[:50]}")
                return None
            
            # Extract author
            author = entry.get('author', None)
            
            # Create article state
            article_state: NewsArticleState = {
                'title': title,
                'content': content,
                'source': source['name'],
                'source_url': link,
                'published_at': published_at,
                'author': author,
                'article_id': None,
                'embedding_id': None,
                'word_count': len(content.split()),
                'is_duplicate': False,
                'canonical_story_id': None,
                'similar_articles': [],
                'similarity_score': None,
                'entities': [],
                'extraction_confidence': 0.0,
                'stock_impacts': [],
                'sentiment_score': None,
                'sentiment_label': None,
                'processing_stage': 'ingested',
                'errors': []
            }
            
            return article_state
            
        except Exception as e:
            logger.error(f"Error parsing RSS entry: {e}")
            return None
    
    def _extract_content(self, entry: Any, url: str) -> str:
        """
        Extract article content from RSS entry or by scraping
        
        Args:
            entry: RSS feed entry
            url: Article URL
        
        Returns:
            Article content text
        """
        # Try to get content from RSS feed first
        content = ""
        
        # Check for content in various RSS fields
        if hasattr(entry, 'content'):
            content = entry.content[0].value if entry.content else ""
        elif hasattr(entry, 'summary'):
            content = entry.summary
        elif hasattr(entry, 'description'):
            content = entry.description
        
        # Clean HTML tags
        if content:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(content, 'html.parser')
            content = soup.get_text(separator=' ', strip=True)
        
        # If content is too short, try scraping the full article
        if len(content) < 200:
            try:
                article = Article(url)
                article.download()
                article.parse()
                content = article.text
            except Exception as e:
                logger.debug(f"Failed to scrape article {url}: {e}")
        
        return content.strip()
    
    def _parse_date(self, entry: Any) -> datetime:
        """Parse published date from RSS entry"""
        try:
            if hasattr(entry, 'published_parsed') and entry.published_parsed:
                from time import mktime
                return datetime.fromtimestamp(mktime(entry.published_parsed))
            elif hasattr(entry, 'updated_parsed') and entry.updated_parsed:
                from time import mktime
                return datetime.fromtimestamp(mktime(entry.updated_parsed))
        except Exception as e:
            logger.debug(f"Failed to parse date: {e}")
        
        # Default to current time
        return datetime.utcnow()
    
    def fetch_all_sources(self) -> List[NewsArticleState]:
        """
        Fetch articles from all enabled sources
        
        Returns:
            List of all fetched articles
        """
        all_articles = []
        
        for source in self.sources:
            articles = self.fetch_from_source(source)
            all_articles.extend(articles)
        
        logger.info(f"📊 Total articles fetched: {len(all_articles)}")
        return all_articles
    
    def fetch_by_priority(self, priority: str) -> List[NewsArticleState]:
        """
        Fetch articles from sources with specific priority
        
        Args:
            priority: Priority level (critical, high, medium, low)
        
        Returns:
            List of fetched articles
        """
        priority_sources = [s for s in self.sources if s.get('priority') == priority]
        all_articles = []
        
        for source in priority_sources:
            articles = self.fetch_from_source(source)
            all_articles.extend(articles)
        
        return all_articles


# LangGraph node function
def ingest_news_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node for news ingestion
    
    Args:
        state: Current workflow state
    
    Returns:
        Updated state with fetched articles
    """
    agent = NewsIngestionAgent()
    
    # Fetch articles
    articles = agent.fetch_all_sources()
    
    # Update state
    state['articles'] = articles
    state['total_articles'] = len(articles)
    state['processed_articles'] = 0
    state['started_at'] = datetime.utcnow()
    
    logger.info(f"✅ Ingestion complete: {len(articles)} articles")
    
    return state


if __name__ == "__main__":
    # Test the agent
    agent = NewsIngestionAgent()
    articles = agent.fetch_all_sources()
    
    print(f"\n📊 Fetched {len(articles)} articles")
    if articles:
        print(f"\n📰 Sample article:")
        sample = articles[0]
        print(f"   Title: {sample['title']}")
        print(f"   Source: {sample['source']}")
        print(f"   Published: {sample['published_at']}")
        print(f"   Content length: {sample['word_count']} words")
