"""
Stock Impact Analysis Tools - LangGraph Tool Definitions
"""

from typing import List, Dict, Any
from langchain_core.tools import tool
from loguru import logger

from src.agents.stock_impact.agent import StockImpactAnalysisAgent


@tool("analyze_stock_impact")
def analyze_stock_impact_tool(articles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze potential stock market impact of news articles.
    
    Identifies which stocks are mentioned and analyzes the potential impact
    (direct, sector-wide, regulatory, supply chain) with confidence scores.
    
    Args:
        articles: List of article dictionaries with entities extracted
    
    Returns:
        Dictionary with:
        - articles: Updated list with stock impact analysis
        - total_impacts: Total number of stock impacts identified
    """
    agent = StockImpactAnalysisAgent()
    
    total_impacts = 0
    
    for article in articles:
        try:
            # Analyze stock impact
            impact_result = agent.analyze_impact(article)
            
            # Update article state
            article['stock_impacts'] = impact_result['all_impacts']
            article['processing_stage'] = 'impact_analyzed'
            
            total_impacts += len(impact_result['all_impacts'])
        
        except Exception as e:
            logger.error(f"Stock impact analysis failed for article: {e}")
            article['errors'].append(f"Stock impact error: {str(e)}")
    
    logger.info(f"✅ Stock impact analysis complete: {total_impacts} impacts identified")
    
    return {
        'articles': articles,
        'total_impacts': total_impacts
    }
