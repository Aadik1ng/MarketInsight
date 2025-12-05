"""
Stock Impact Agent Module
LangGraph-compatible agent with tools
"""

from src.agents.stock_impact.agent import StockImpactAnalysisAgent
from src.agents.stock_impact.tools import analyze_stock_impact_tool

__all__ = [
    'StockImpactAnalysisAgent',
    'analyze_stock_impact_tool'
]
