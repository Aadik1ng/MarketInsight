"""
Deduplication Agent Module
LangGraph-compatible deduplication agent with tools
"""

from src.agents.deduplication.agent import DeduplicationAgent
from src.agents.deduplication.tools import (
    deduplicate_articles_tool,
    get_deduplication_stats_tool
)

__all__ = [
    'DeduplicationAgent',
    'deduplicate_articles_tool',
    'get_deduplication_stats_tool'
]
