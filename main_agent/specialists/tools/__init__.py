"""Tools package - All research and analysis tools."""

# Financial Data
from .perplexity_finance import fetch_stock_data, compare_stocks, get_financial_statements
from .calculator import (
    calculate_yoy_growth,
    calculate_cagr,
    calculate_profit_margin,
    calculate_pe_ratio,
    calculate_roe,
    calculate_rule_of_40,
    calculate_rd_intensity,
    calculate_fcf,
)

# Web Search (Gemini-powered)
from .web_search import search_web, iterative_search, parse_search_results

# RAG & Documents
from .qdrant_client import connect_qdrant, search_documents, retrieve_context, ingest_text
from .pdf_ingest import ingest_pdf, ingest_directory, extract_text_from_pdf

# Research Planning
from .research_planner import (
    generate_research_plan,
    estimate_research_depth,
    format_plan_for_approval,
)

# Deep Research
from .research_engine import DeepResearchEngine, ResearchState, ResearchStep

# Report Generation
from .report_generator import (
    generate_executive_summary,
    create_financial_table,
    format_comparative_analysis,
    generate_comprehensive_report,
    generate_company_report,
    generate_sector_report,
    generate_comparative_report,
    export_report_to_markdown,
)

__all__ = [
    # Financial
    "fetch_stock_data",
    "compare_stocks",
    "get_financial_statements",
    "calculate_yoy_growth",
    "calculate_cagr",
    "calculate_profit_margin",
    "calculate_pe_ratio",
    "calculate_roe",
    "calculate_rule_of_40",
    "calculate_rd_intensity",
    "calculate_fcf",
    # Web Search (Gemini)
    "search_web",
    "iterative_search",
    "parse_search_results",
    # RAG
    "connect_qdrant",
    "search_documents",
    "retrieve_context",
    "ingest_pdf",
    "ingest_directory",
    "extract_text_from_pdf",
    "ingest_text",
    # Planning
    "generate_research_plan",
    "estimate_research_depth",
    "format_plan_for_approval",
    # Research
    "DeepResearchEngine",
    "ResearchState",
    "ResearchStep",
    # Reports
    "generate_executive_summary",
    "create_financial_table",
    "format_comparative_analysis",
    "generate_comprehensive_report",
    "generate_company_report",
    "generate_sector_report",
    "generate_comparative_report",
    "export_report_to_markdown",
]
