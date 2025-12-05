"""
Ingestion Agent Module
LangGraph-compatible agent with tools
"""

from src.agents.ingestion.agent import NewsIngestionAgent
from src.agents.ingestion.tools import ingest_news_tool

__all__ = [
    'NewsIngestionAgent',
    'ingest_news_tool'
]
