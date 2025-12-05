"""
Entity Extraction Tools - LangGraph Tool Definitions
"""

from typing import List, Dict, Any
from langchain_core.tools import tool
from loguru import logger

from src.agents.entity_extraction.agent import EntityExtractionAgent


@tool("extract_entities")
def extract_entities_tool(articles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Extract named entities (companies, people, organizations) from news articles.
    
    Uses spaCy NER and custom patterns to identify entities in article text.
    Maps company names to stock symbols using the stock database.
    
    Args:
        articles: List of article dictionaries with title and content
    
    Returns:
        Dictionary with:
        - articles: Updated list with extracted entities
        - total_entities: Total number of entities extracted
    """
    agent = EntityExtractionAgent()
    
    total_entities = 0
    
    for article in articles:
        try:
            # Extract entities
            extraction_result = agent.extract_entities(article)
            
            # Update article state
            article['entities'] = extraction_result['all_entities']
            article['extraction_confidence'] = extraction_result['confidence']
            article['processing_stage'] = 'entities_extracted'
            
            total_entities += len(extraction_result['all_entities'])
        
        except Exception as e:
            logger.error(f"Entity extraction failed for article: {e}")
            article['errors'].append(f"Entity extraction error: {str(e)}")
    
    logger.info(f"✅ Entity extraction complete: {total_entities} entities extracted")
    
    return {
        'articles': articles,
        'total_entities': total_entities
    }
