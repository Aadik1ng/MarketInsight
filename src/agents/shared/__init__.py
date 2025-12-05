"""
Shared Utilities Module
Common infrastructure used across multiple agents
"""

# Vector store (ChromaDB)
from src.agents.shared.vector_store.chroma_client import chroma_client

# Finance API (Perplexity)
from src.agents.shared.finance.perplexity_finance import (
    fetch_stock_data,
    compare_stocks,
    get_financial_statements,
    PerplexityNewsFetcher
)

__all__ = [
    # Vector store
    'chroma_client',
    # Finance
    'fetch_stock_data',
    'compare_stocks',
    'get_financial_statements',
    'PerplexityNewsFetcher'
]
