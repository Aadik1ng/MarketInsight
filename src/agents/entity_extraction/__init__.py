"""
Entity Extraction Agent Module
LangGraph-compatible agent with tools
"""

from src.agents.entity_extraction.agent import EntityExtractionAgent
from src.agents.entity_extraction.tools import extract_entities_tool

__all__ = [
    'EntityExtractionAgent',
    'extract_entities_tool'
]
