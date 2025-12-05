"""
Agent 5: Storage & Indexing Agent
Persists articles to PostgreSQL and indexes in ChromaDB
"""

from typing import List, Dict, Any
from loguru import logger
from datetime import datetime

from src.agents.state import NewsArticleState
from src.database import get_db
from src.database.models import NewsArticle, Entity, StockImpact, UniqueStory
from src.agents.shared.vector_store.chroma_client import chroma_client
from src.config import settings


class StorageIndexingAgent:
    """Agent responsible for storing and indexing news articles"""
    
    def __init__(self):
        """Initialize storage and indexing agent"""
        logger.info(f"💾 Storage & Indexing Agent initialized")
    
    def store_article(self, article_state: NewsArticleState) -> int:
        """
        Store article in database and index in ChromaDB
        
        Args:
            article_state: Article state to store
        
        Returns:
            Article ID
        """
        with get_db() as db:
            # Check if article already exists (by URL)
            existing = db.query(NewsArticle).filter(
                NewsArticle.source_url == article_state['source_url']
            ).first()
            
            if existing:
                logger.debug(f"Article already exists: {article_state['source_url']}")
                return existing.id
            
            # Create new article
            article = NewsArticle(
                title=article_state['title'],
                content=article_state['content'],
                source=article_state['source'],
                source_url=article_state['source_url'],
                author=article_state.get('author'),
                published_at=article_state['published_at'],
                is_duplicate=article_state['is_duplicate'],
                canonical_story_id=article_state.get('canonical_story_id'),
                word_count=article_state['word_count'],
                sentiment_score=article_state.get('sentiment_score'),
                sentiment_label=article_state.get('sentiment_label')
            )
            
            db.add(article)
            db.flush()  # Get article ID
            
            article_id = article.id
            
            # Store entities
            entity_ids = self._store_entities(db, article_id, article_state['entities'])
            
            # Link entities to article
            for entity_id in entity_ids:
                entity = db.query(Entity).filter(Entity.id == entity_id).first()
                if entity:
                    article.entities.append(entity)
            
            # Store stock impacts
            self._store_stock_impacts(db, article_id, article_state['stock_impacts'])
            
            # Index in ChromaDB (only for unique articles)
            if not article_state['is_duplicate']:
                embedding_id = chroma_client.add_news_article(
                    article_id=article_id,
                    title=article_state['title'],
                    content=article_state['content'],
                    metadata={
                        'source': article_state['source'],
                        'published_at': article_state['published_at'].isoformat() if article_state['published_at'] else '',
                        'word_count': article_state['word_count']
                    }
                )
                article.embedding_id = embedding_id
            
            # Update unique story if duplicate
            if article_state['is_duplicate'] and article_state.get('canonical_story_id'):
                self._update_unique_story(db, article_state['canonical_story_id'], article_id)
            
            logger.info(f"💾 Stored article #{article_id}: {article_state['title'][:50]}...")
            
            return article_id
    
    def _store_entities(
        self,
        db,
        article_id: int,
        entities: List[Dict[str, Any]]
    ) -> List[int]:
        """
        Store entities and return their IDs
        
        Args:
            db: Database session
            article_id: Article ID
            entities: List of entity dicts
        
        Returns:
            List of entity IDs
        """
        entity_ids = []
        
        for entity_data in entities:
            # Check if entity already exists
            existing = db.query(Entity).filter(
                Entity.name == entity_data['name'],
                Entity.entity_type == entity_data['type']
            ).first()
            
            if existing:
                entity_ids.append(existing.id)
                continue
            
            # Create new entity
            entity = Entity(
                name=entity_data['name'],
                entity_type=entity_data['type'],
                normalized_name=entity_data['name'].lower(),
                confidence=entity_data.get('confidence', 1.0),
                extra_data={
                    'stock_symbol': entity_data.get('stock_symbol'),
                    'sector': entity_data.get('sector'),
                    'position': entity_data.get('position')
                }
            )
            
            db.add(entity)
            db.flush()
            
            entity_ids.append(entity.id)
            
            # Index entity in ChromaDB
            chroma_client.add_entity(
                entity_id=entity.id,
                entity_name=entity.name,
                entity_type=entity.entity_type,
                metadata={
                    'normalized_name': entity.normalized_name,
                    'confidence': entity.confidence
                }
            )
        
        return entity_ids
    
    def _store_stock_impacts(
        self,
        db,
        article_id: int,
        impacts: List[Dict[str, Any]]
    ):
        """
        Store stock impacts
        
        Args:
            db: Database session
            article_id: Article ID
            impacts: List of impact dicts
        """
        for impact_data in impacts:
            impact = StockImpact(
                article_id=article_id,
                stock_symbol=impact_data['stock_symbol'],
                company_name=impact_data['company_name'],
                sector=impact_data['sector'],
                confidence=impact_data['confidence'],
                impact_type=impact_data['impact_type']
            )
            
            db.add(impact)
    
    def _update_unique_story(self, db, canonical_story_id: int, duplicate_article_id: int):
        """
        Update unique story with duplicate article
        
        Args:
            db: Database session
            canonical_story_id: Canonical story ID
            duplicate_article_id: Duplicate article ID
        """
        story = db.query(UniqueStory).filter(
            UniqueStory.id == canonical_story_id
        ).first()
        
        if story:
            story.duplicate_count += 1
            story.last_updated_at = datetime.utcnow()
            
            # Add source URL
            duplicate_article = db.query(NewsArticle).filter(
                NewsArticle.id == duplicate_article_id
            ).first()
            
            if duplicate_article:
                source_urls = story.source_urls or []
                if duplicate_article.source_url not in source_urls:
                    source_urls.append(duplicate_article.source_url)
                    story.source_urls = source_urls
    
    def batch_store_articles(self, articles: List[NewsArticleState]) -> Dict[str, Any]:
        """
        Store multiple articles in batch
        
        Args:
            articles: List of article states
        
        Returns:
            Storage statistics
        """
        stored_ids = []
        failed_count = 0
        duplicate_count = 0
        
        for article in articles:
            try:
                # Skip duplicates (they're already linked to canonical story)
                if article['is_duplicate']:
                    duplicate_count += 1
                    # Still store the duplicate article for record keeping
                    article_id = self.store_article(article)
                    stored_ids.append(article_id)
                else:
                    article_id = self.store_article(article)
                    stored_ids.append(article_id)
            
            except Exception as e:
                logger.error(f"Failed to store article: {e}")
                failed_count += 1
        
        stats = {
            'total_articles': len(articles),
            'stored_articles': len(stored_ids),
            'duplicate_articles': duplicate_count,
            'failed_articles': failed_count,
            'article_ids': stored_ids
        }
        
        logger.info(
            f"💾 Batch storage complete: {len(stored_ids)} stored, "
            f"{duplicate_count} duplicates, {failed_count} failed"
        )
        
        return stats


# LangGraph node function
def store_and_index_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph node for storage and indexing
    
    Args:
        state: Current workflow state with processed articles
    
    Returns:
        Updated state with storage results
    """
    agent = StorageIndexingAgent()
    
    articles = state.get('articles', [])
    
    # Batch store articles
    storage_stats = agent.batch_store_articles(articles)
    
    # Update state
    state['new_article_ids'] = storage_stats['article_ids']
    state['processed_articles'] = storage_stats['stored_articles']
    state['failed_articles'] = storage_stats['failed_articles']
    state['completed_at'] = datetime.utcnow()
    
    logger.info(f"✅ Storage and indexing complete")
    
    return state


if __name__ == "__main__":
    # Test the agent
    from datetime import datetime
    
    agent = StorageIndexingAgent()
    
    # Test article
    test_article: NewsArticleState = {
        'title': "Test Article for Storage",
        'content': "This is a test article to verify storage functionality.",
        'source': "Test Source",
        'source_url': "http://test.com/article-123",
        'published_at': datetime.utcnow(),
        'author': "Test Author",
        'article_id': None,
        'embedding_id': None,
        'word_count': 10,
        'is_duplicate': False,
        'canonical_story_id': None,
        'similar_articles': [],
        'similarity_score': None,
        'entities': [
            {'name': 'HDFC Bank', 'type': 'COMPANY', 'confidence': 0.9, 'stock_symbol': 'HDFCBANK', 'sector': 'Banking'}
        ],
        'extraction_confidence': 0.9,
        'stock_impacts': [
            {
                'stock_symbol': 'HDFCBANK',
                'company_name': 'HDFC Bank',
                'sector': 'Banking',
                'confidence': 1.0,
                'impact_type': 'direct'
            }
        ],
        'sentiment_score': 0.5,
        'sentiment_label': 'positive',
        'processing_stage': 'impact_analyzed',
        'errors': []
    }
    
    try:
        article_id = agent.store_article(test_article)
        print(f"\n✅ Test article stored with ID: {article_id}")
    except Exception as e:
        print(f"\n❌ Storage test failed: {e}")
