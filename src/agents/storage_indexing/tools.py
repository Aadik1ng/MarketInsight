"""
Storage and Indexing Tools - LangGraph Tool Definitions
"""

from typing import List, Dict, Any
from langchain_core.tools import tool
from loguru import logger

from src.agents.storage_indexing.agent import StorageIndexingAgent


@tool("store_and_index")
def store_and_index_tool(articles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Store articles in database and index in ChromaDB for semantic search.
    
    Saves articles to PostgreSQL/SQLite database and creates vector embeddings
    in ChromaDB for semantic similarity search.
    
    Args:
        articles: List of processed article dictionaries
    
    Returns:
        Dictionary with:
        - articles: Updated list with database IDs
        - stored_count: Number of articles successfully stored
        - indexed_count: Number of articles indexed in ChromaDB
    """
    agent = StorageIndexingAgent()
    
    stored_count = 0
    indexed_count = 0
    
    for article in articles:
        try:
            # Store and index
            storage_result = agent.store_and_index(article)
            
            # Update article state
            article['article_id'] = storage_result['article_id']
            article['embedding_id'] = storage_result['embedding_id']
            article['processing_stage'] = 'completed'
            
            stored_count += 1
            if storage_result['embedding_id']:
                indexed_count += 1
        
        except Exception as e:
            logger.error(f"Storage/indexing failed for article: {e}")
            article['errors'].append(f"Storage error: {str(e)}")
    
    logger.info(
        f"✅ Storage complete: {stored_count} stored, {indexed_count} indexed"
    )
    
    return {
        'articles': articles,
        'stored_count': stored_count,
        'indexed_count': indexed_count
    }
