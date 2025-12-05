"""
Agents Module
LangGraph-compatible agents with proper tool definitions
"""

# Import all agents
from src.agents.deduplication import DeduplicationAgent, deduplicate_articles_tool
from src.agents.ingestion import NewsIngestionAgent, ingest_news_tool
from src.agents.entity_extraction import EntityExtractionAgent, extract_entities_tool
from src.agents.stock_impact import StockImpactAnalysisAgent, analyze_stock_impact_tool
from src.agents.storage_indexing import StorageIndexingAgent, store_and_index_tool
from src.agents.query_processing import QueryProcessingAgent, process_query_tool

# Import state definitions
from src.agents.state import (
    NewsArticleState,
    DeduplicationState,
    EntityExtractionState,
    StockImpactState,
    QueryState,
    NewsProcessingState
)

__all__ = [
    # Agent classes
    'DeduplicationAgent',
    'NewsIngestionAgent',
    'EntityExtractionAgent',
    'StockImpactAnalysisAgent',
    'StorageIndexingAgent',
    'QueryProcessingAgent',
    # LangGraph tools
    'deduplicate_articles_tool',
    'ingest_news_tool',
    'extract_entities_tool',
    'analyze_stock_impact_tool',
    'store_and_index_tool',
    'process_query_tool',
    # State types
    'NewsArticleState',
    'DeduplicationState',
    'EntityExtractionState',
    'StockImpactState',
    'QueryState',
    'NewsProcessingState'
]
