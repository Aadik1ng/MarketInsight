"""
Deduplication Agent - Core Logic
Identifies duplicate news articles using semantic similarity
"""

from typing import Dict, Any
from loguru import logger
from datetime import datetime, timedelta

from src.agents.state import NewsArticleState, DeduplicationState
from src.agents.shared.vector_store.chroma_client import chroma_client
from src.database import get_db
from src.database.models import NewsArticle, UniqueStory
from src.config import settings


class DeduplicationAgent:
    """Agent responsible for identifying duplicate news articles"""
    
    def __init__(self, similarity_threshold: float = None):
        """
        Initialize deduplication agent
        
        Args:
            similarity_threshold: Minimum similarity score to consider duplicate (0-1)
        """
        self.similarity_threshold = similarity_threshold or settings.similarity_threshold
        logger.info(f"🔍 Deduplication Agent initialized (threshold: {self.similarity_threshold})")
    
    def check_duplicate(self, article: NewsArticleState) -> DeduplicationState:
        """
        Check if article is a duplicate of existing articles
        
        Args:
            article: Article to check
        
        Returns:
            DeduplicationState with duplicate detection results
        """
        # Combine title and content for similarity check
        text = f"{article['title']}\n\n{article['content']}"
        
        # Find similar articles in ChromaDB
        similar_articles = chroma_client.find_similar_articles(
            text=text,
            top_k=10,
            similarity_threshold=self.similarity_threshold
        )
        
        # Determine if duplicate
        is_duplicate = False
        canonical_story_id = None
        max_similarity = 0.0
        dedup_reasoning = ""
        
        if similar_articles:
            # Get the most similar article
            most_similar = similar_articles[0]
            max_similarity = most_similar['similarity']
            
            if max_similarity >= self.similarity_threshold:
                is_duplicate = True
                
                # Get canonical story ID from database
                with get_db() as db:
                    article_id = most_similar['article_id']
                    existing_article = db.query(NewsArticle).filter(
                        NewsArticle.id == article_id
                    ).first()
                    
                    if existing_article:
                        if existing_article.canonical_story_id:
                            canonical_story_id = existing_article.canonical_story_id
                        else:
                            # Create new unique story for the existing article
                            canonical_story_id = self._create_unique_story(
                                db, existing_article
                            )
                
                dedup_reasoning = (
                    f"Duplicate detected: {max_similarity:.2%} similarity with "
                    f"article '{most_similar['title'][:50]}...'"
                )
                logger.info(f"🔄 {dedup_reasoning}")
            else:
                dedup_reasoning = f"Unique article: max similarity {max_similarity:.2%} below threshold"
                logger.info(f"✨ {dedup_reasoning}")
        else:
            dedup_reasoning = "Unique article: no similar articles found"
            logger.info(f"✨ {dedup_reasoning}")
        
        # Create deduplication state
        dedup_state: DeduplicationState = {
            'article': article,
            'similar_articles': similar_articles,
            'is_duplicate': is_duplicate,
            'canonical_story_id': canonical_story_id,
            'similarity_threshold': self.similarity_threshold,
            'max_similarity': max_similarity,
            'dedup_reasoning': dedup_reasoning,
            'errors': []
        }
        
        return dedup_state
    
    def _create_unique_story(self, db, article: NewsArticle) -> int:
        """
        Create a unique story entry for an article
        
        Args:
            db: Database session
            article: NewsArticle instance
        
        Returns:
            Unique story ID
        """
        unique_story = UniqueStory(
            canonical_article_id=article.id,
            title=article.title,
            summary=article.summary,
            first_seen_at=article.published_at,
            duplicate_count=0,
            source_urls=[article.source_url]
        )
        
        db.add(unique_story)
        db.flush()
        
        # Update article with canonical story ID
        article.canonical_story_id = unique_story.id
        
        logger.info(f"📝 Created unique story #{unique_story.id} for article #{article.id}")
        
        return unique_story.id
    
    def update_unique_story(self, canonical_story_id: int, duplicate_article_id: int):
        """
        Update unique story with new duplicate
        
        Args:
            canonical_story_id: ID of the canonical story
            duplicate_article_id: ID of the duplicate article
        """
        with get_db() as db:
            story = db.query(UniqueStory).filter(
                UniqueStory.id == canonical_story_id
            ).first()
            
            if story:
                # Increment duplicate count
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
                
                logger.info(
                    f"📊 Updated story #{canonical_story_id}: "
                    f"{story.duplicate_count} duplicates"
                )
    
    def get_deduplication_stats(self, days: int = 7) -> Dict[str, Any]:
        """
        Get deduplication statistics
        
        Args:
            days: Number of days to look back
        
        Returns:
            Statistics dict
        """
        with get_db() as db:
            since = datetime.utcnow() - timedelta(days=days)
            
            total_articles = db.query(NewsArticle).filter(
                NewsArticle.fetched_at >= since
            ).count()
            
            duplicate_articles = db.query(NewsArticle).filter(
                NewsArticle.fetched_at >= since,
                NewsArticle.is_duplicate == True
            ).count()
            
            unique_stories = db.query(UniqueStory).filter(
                UniqueStory.first_seen_at >= since
            ).count()
            
            dedup_rate = (duplicate_articles / total_articles * 100) if total_articles > 0 else 0
            
            return {
                'total_articles': total_articles,
                'duplicate_articles': duplicate_articles,
                'unique_stories': unique_stories,
                'deduplication_rate': f"{dedup_rate:.1f}%",
                'period_days': days
            }
