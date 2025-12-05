"""
Workflows Module
LangGraph multi-agent workflows with LLM-based agents
"""

from src.workflows.news_workflows import (
    MultiAgentRunner,
    process_news_multi_agent as process_news,
    query_news_multi_agent as query_news
)

__all__ = [
    'MultiAgentRunner',
    'process_news',
    'query_news'
]
