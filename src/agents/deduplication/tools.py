"""
Deduplication Tools - LangGraph Tool Definitions
Proper @tool decorated functions for LangGraph ToolNode integration
"""

from typing import List, Dict, Any
from langchain_core.tools import tool
from loguru import logger

from src.agents.deduplication.agent import DeduplicationAgent


@tool("deduplicate_articles")
def deduplicate_articles_tool(articles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Deduplicate a list of news articles using semantic similarity.
    
    This tool checks each article against existing articles in the database
    to identify duplicates based on content similarity. Articles with similarity
    above the threshold are marked as duplicates and linked to their canonical story.
    
    Args:
        articles: List of article dictionaries with title, content, and metadata
    
    Returns:
        Dictionary with:
        - articles: Updated list with deduplication results
        - duplicate_count: Number of duplicates found
        - unique_count: Number of unique articles
    """
    agent = DeduplicationAgent()
    
    duplicate_count = 0
    unique_count = 0
    
    for article in articles:
        try:
            # Check for duplicates
            dedup_result = agent.check_duplicate(article)
            
            # Update article state
            article['is_duplicate'] = dedup_result['is_duplicate']
            article['canonical_story_id'] = dedup_result['canonical_story_id']
            article['similar_articles'] = dedup_result['similar_articles']
            article['similarity_score'] = dedup_result['max_similarity']
            article['processing_stage'] = 'deduplicated'
            
            if dedup_result['is_duplicate']:
                duplicate_count += 1
            else:
                unique_count += 1
        
        except Exception as e:
            logger.error(f"Deduplication failed for article: {e}")
            article['errors'].append(f"Deduplication error: {str(e)}")
    
    logger.info(
        f"✅ Deduplication complete: {duplicate_count} duplicates, "
        f"{unique_count} unique articles"
    )
    
    return {
        'articles': articles,
        'duplicate_count': duplicate_count,
        'unique_count': unique_count
    }


@tool("get_deduplication_stats")
def get_deduplication_stats_tool(days: int = 7) -> Dict[str, Any]:
    """
    Get deduplication statistics for the specified time period.
    
    Args:
        days: Number of days to look back (default: 7)
    
    Returns:
        Statistics dictionary with counts and rates
    """
    agent = DeduplicationAgent()
    return agent.get_deduplication_stats(days=days)
