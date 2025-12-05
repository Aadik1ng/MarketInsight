"""
Query Processing Tools - LangGraph Tool Definitions
"""

from typing import Dict, Any, Optional
from langchain_core.tools import tool
from loguru import logger

from src.agents.query_processing.agent import QueryProcessingAgent


@tool("process_query")
def process_query_tool(query_text: str, user_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Process natural language query and retrieve relevant news articles.
    
    Parses query, extracts entities, expands context, retrieves articles
    from vector database, ranks results, and generates response.
    
    Args:
        query_text: User's natural language query
        user_id: Optional user ID for logging
    
    Returns:
        Dictionary with:
        - query_text: Original query
        - query_type: Detected query type (company, sector, etc.)
        - ranked_results: List of relevant articles
        - response_text: Generated response
        - execution_time_ms: Query execution time
    """
    agent = QueryProcessingAgent()
    
    try:
        # Process query
        result = agent.process_query(query_text, user_id=user_id)
        
        logger.info(
            f"✅ Query processed: {len(result.get('ranked_results', []))} results "
            f"in {result.get('execution_time_ms', 0):.0f}ms"
        )
        
        return result
    
    except Exception as e:
        logger.error(f"Query processing failed: {e}")
        return {
            'query_text': query_text,
            'query_type': 'unknown',
            'ranked_results': [],
            'response_text': f"Error processing query: {str(e)}",
            'execution_time_ms': 0,
            'errors': [str(e)]
        }
