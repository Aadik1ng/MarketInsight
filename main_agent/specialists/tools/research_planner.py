"""
Research Planner - Generate detailed research plans before execution.
Creates structured plans showing what will be investigated and how.
"""

from typing import Dict, List, Any, Optional, Union
import json
import re


from litellm import completion

def _contains_ticker_symbol(query: str) -> bool:
    """Check if query contains a stock ticker symbol (1-5 capital letters)."""
    ticker_pattern = r'\b[A-Z]{1,5}\b'
    return bool(re.search(ticker_pattern, query))


def analyze_query_with_llm(query: str) -> Dict[str, Any]:
    """
    Use LLM to classify query and extract company info.
    """
    prompt = f"""
    Analyze the following financial research query and extract structured information.
    
    Query: "{query}"
    
    Determine:
    1. Research Type: "company_analysis", "sector_analysis", "comparative", or "general".
    2. Company Name: The main company being researched (if any).
    3. Ticker: The stock ticker if explicitly mentioned or commonly known (e.g., "Reliance" -> "RELIANCE.NS").
    
    Return ONLY a JSON object with keys: "research_type", "company_name", "ticker".
    """
    
    try:
        response = completion(
            model="groq/llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a financial query analyzer. Return ONLY JSON."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            response_format={"type": "json_object"}
        )
        
        if response and response.choices and response.choices[0].message.content:
            return json.loads(response.choices[0].message.content)
        return {"research_type": "general"}
            
    except Exception as e:
        print(f"LLM Analysis failed: {e}")
        return {"research_type": "general"}


def generate_research_plan(query: str) -> Dict[str, Any]:
    """
    Generate a detailed research plan for a given query.
    
    Args:
        query: User's research query
    
    Returns:
        Structured research plan with specific tool execution steps
    """
    # Analyze query using LLM for dynamic classification
    try:
        analysis = analyze_query_with_llm(query)
        research_type = analysis.get("research_type", "general")
        ticker = analysis.get("ticker")
        company_name = analysis.get("company_name")
        
        # If LLM found a ticker/company but type is general, upgrade it
        if (ticker or company_name) and research_type == "general":
            research_type = "company_analysis"
            
    except Exception as e:
        print(f"LLM Analysis failed: {e}. Falling back to heuristics.")
        # Fallback to heuristics
        query_lower = query.lower()
        research_type = "general"
        ticker = None
        
        if any(word in query_lower for word in ["compare", "vs", "versus", "comparison"]):
            research_type = "comparative"
        elif any(word in query_lower for word in ["sector", "industry analysis", "market overview"]):
            research_type = "sector_analysis"
        elif (any(word in query_lower for word in ["stock", "company", "ticker", "shares"]) or 
              _contains_ticker_symbol(query)):
            research_type = "company_analysis"
            
        # Try to extract ticker via regex
        from .research_engine import extract_ticker_from_query
        ticker = extract_ticker_from_query(query)
        if ticker and research_type == "general":
            research_type = "company_analysis"
    
    # Estimate depth based on complexity
    estimated_depth = estimate_research_depth(query)
    
    # Build research plan with SPECIFIC TOOL STEPS
    plan = {
        "query": query,
        "research_type": research_type,
        "estimated_depth": estimated_depth,
        "ticker": ticker,
        "tool_steps": [],  # NEW: Specific tool execution steps
        "research_aspects": [],
        "data_sources": [],
        "expected_output": "",
        "approval_required": True
    }
    
    # Define SPECIFIC TOOL EXECUTION STEPS based on type
    if research_type == "company_analysis":
        plan["tool_steps"] = [
            {"tool": "fetch_stock_data", "ticker": ticker, "description": "Get current stock price, financials, valuation metrics"},
            {"tool": "get_financial_statements", "ticker": ticker, "description": "Pull latest quarterly/annual financial statements"},
            {"tool": "search_web", "query": f"{query} latest news 2024", "description": "Scrape recent news and developments"},
            {"tool": "search_web", "query": f"{ticker} analyst ratings price target 2024", "description": "Get analyst opinions and forecasts"},
            {"tool": "search_web", "query": f"{ticker} competitive analysis market share", "description": "Research competitive positioning"},
            {"tool": "search_documents", "query": query, "description": "Search knowledge base for stored reports"},
            {"tool": "calculate_pe_ratio", "description": "Compute P/E ratio from financials"},
            {"tool": "calculate_roe", "description": "Compute return on equity"},
            {"tool": "calculate_profit_margin", "description": "Compute profit margins"},
        ]
        plan["research_aspects"] = [
            "Company overview and history",
            "Financial performance (revenue, profitability, cash flow)",
            "Stock price and valuation metrics",
            "Competitive position in market",
            "Recent news and developments",
            "Future outlook and analyst opinions"
        ]
        plan["data_sources"] = ["Perplexity Finance API", "Google Search", "RAG Documents"]
        plan["expected_output"] = "Comprehensive company analysis report with financials and insights"
        
    elif research_type == "sector_analysis":
        plan["tool_steps"] = [
            {"tool": "search_web", "query": f"{query} market size trends 2024", "description": "Get sector overview"},
            {"tool": "search_web", "query": f"{query} major companies market share", "description": "Identify key players"},
            {"tool": "search_web", "query": f"{query} regulatory changes 2024", "description": "Check regulatory environment"},
            {"tool": "search_documents", "query": query, "description": "Search stored sector reports"},
        ]
        plan["research_aspects"] = [
            "Sector overview and market size",
            "Key trends and drivers",
            "Major players and market share",
            "Regulatory environment",
            "Growth opportunities and risks",
            "Recent developments and news"
        ]
        plan["data_sources"] = ["Google Search", "Perplexity Finance API", "RAG Documents"]
        plan["expected_output"] = "Sector analysis report with trends and investment opportunities"
        
    elif research_type == "comparative":
        plan["tool_steps"] = [
            {"tool": "compare_stocks", "description": "Compare financial metrics across companies"},
            {"tool": "search_web", "query": f"{query} comparison 2024", "description": "Get comparative analysis"},
            {"tool": "search_documents", "query": query, "description": "Search comparative reports"},
        ]
        plan["research_aspects"] = [
            "Individual entity analysis for each",
            "Financial metrics comparison",
            "Business model differences",
            "Market position comparison",
            "Strengths and weaknesses",
            "Investment recommendation"
        ]
        plan["data_sources"] = ["Perplexity Finance API", "Google Search", "RAG Documents"]
        plan["expected_output"] = "Comparative analysis with side-by-side metrics and insights"
        
    else:
        plan["tool_steps"] = [
            {"tool": "search_web", "query": query, "description": "General web search"},
            {"tool": "search_documents", "query": query, "description": "Search knowledge base"},
        ]
        plan["research_aspects"] = [
            "Background and context",
            "Key information gathering",
            "Data analysis",
            "Synthesis and insights"
        ]
        plan["data_sources"] = ["Google Search", "RAG Documents"]
        plan["expected_output"] = "Research report addressing the query"
    
    return plan


def estimate_research_depth(query: str) -> int:
    """
    Estimate how many research steps will be needed.
    
    Args:
        query: Research query
    
    Returns:
        Estimated number of research steps (5-20)
    """
    query_lower = query.lower()
    
    # Base depth
    depth = 5
    
    # Increase for complex queries
    if any(word in query_lower for word in ["comprehensive", "deep", "detailed", "thorough"]):
        depth += 5
    
    if any(word in query_lower for word in ["compare", "analysis", "trends", "sector"]):
        depth += 3
    
    if "and" in query_lower or "," in query:
        # Multiple aspects
        depth += 2
    
    # Cap at 20
    return min(depth, 20)


def format_plan_for_approval(plan: str) -> str:
    """
    Format research plan for user approval.
    
    Args:
        plan: Research plan dictionary as a JSON string
    
    Returns:
        Formatted markdown string
    """
    # Parse plan string
    plan_data = {}
    try:
        if isinstance(plan, str):
            # Clean up potential markdown code blocks if present
            cleaned_plan = plan.strip()
            if cleaned_plan.startswith("```json"):
                cleaned_plan = cleaned_plan[7:]
            if cleaned_plan.startswith("```"):
                cleaned_plan = cleaned_plan[3:]
            if cleaned_plan.endswith("```"):
                cleaned_plan = cleaned_plan[:-3]
            
            plan_data = json.loads(cleaned_plan.strip())
        elif isinstance(plan, dict):
             plan_data = plan
    except Exception as e:
        return f"Error parsing research plan: {str(e)}"

    output = ["# Research Plan\n"]
    
    output.append(f"**Query:** {plan_data.get('query', 'Unknown Query')}\n")
    output.append(f"**Type:** {plan_data.get('research_type', 'General').replace('_', ' ').title()}\n")
    output.append(f"**Estimated Research Steps:** {plan_data.get('estimated_depth', 5)}\n")
    
    output.append("\n## Research Aspects")
    for aspect in plan_data.get('research_aspects', []):
        output.append(f"- {aspect}")
    
    output.append("\n## Data Sources")
    for source in plan_data.get('data_sources', []):
        output.append(f"- {source}")
    
    output.append(f"\n## Expected Output")
    output.append(plan_data.get('expected_output', 'Research Report'))
    
    output.append("\n---")
    output.append("*Review this plan and approve to proceed with research.*")
    
    return "\n".join(output)


def validate_plan_approval(approval: str) -> bool:
    """
    Validate user's approval response.
    
    Args:
        approval: User's response (yes/no/modify)
    
    Returns:
        True if approved, False otherwise
    """
    approval_lower = approval.lower().strip()
    return approval_lower in ["yes", "y", "approve", "approved", "ok", "proceed"]


if __name__ == "__main__":
    print("Research Planner - Import Test")
    
    # Test plan generation
    plan = generate_research_plan("Analyze Microsoft's cloud business")
    print(f"Plan type: {plan['research_type']}")
    print(f"Estimated depth: {plan['estimated_depth']}")
