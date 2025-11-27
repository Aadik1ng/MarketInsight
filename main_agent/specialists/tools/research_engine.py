"""
Deep Research Engine - Iterative research with 5-20+ steps.
Performs adaptive, multi-step research based on findings.
"""

from typing import Dict, List, Any, Optional, Callable
import json
import re
from dataclasses import dataclass, field
from .firecrawl_client import crawl_financial_docs
from .qdrant_client import ingest_text
from .web_search import search_web


# Common stock ticker mappings (US and major international companies)
COMPANY_TICKER_MAP = {
    # Tech Giants
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "facebook": "META",
    "tesla": "TSLA",
    "nvidia": "NVDA",
    "netflix": "NFLX",
    "intel": "INTC",
    "amd": "AMD",
    "qualcomm": "QCOM",
    
    # Enterprise Software
    "salesforce": "CRM",
    "oracle": "ORCL",
    "adobe": "ADBE",
    "servicenow": "NOW",
    "snowflake": "SNOW",
    "palantir": "PLTR",
    "mongodb": "MDB",
    
    # Indian IT Services
    "infosys": "INFY",
    "tcs": "TCS",
    "wipro": "WIT",
    "hcl": "HCL",
    "tech mahindra": "TECHM",
    
    # Pharma/Biotech
    "pfizer": "PFE",
    "moderna": "MRNA",
    "johnson": "JNJ",
    "merck": "MRK",
    "abbvie": "ABBV",
    "eli lilly": "LLY",
    "lilly": "LLY",
    "novartis": "NVS",
    "roche": "RHHBY",
    
    # Indian Pharma
    "cipla": "CIPLA.NS",
    "sun pharma": "SUNPHARMA.NS",
    "dr reddy": "DRREDDY.NS",
    "divis": "DIVISLAB.NS",
    "biocon": "BIOCON.NS",
    
    # E-commerce & Retail
    "shopify": "SHOP",
    "walmart": "WMT",
    "target": "TGT",
    "costco": "COST",
    
    # Finance
    "visa": "V",
    "mastercard": "MA",
    "paypal": "PYPL",
    "square": "SQ",
    "block": "SQ",
}


def extract_ticker_from_query(query: str) -> Optional[str]:
    """
    Extract stock ticker from research query.
    
    Args:
        query: Research query like "deep research on Tesla" or "analyze AAPL"
    
    Returns:
        Ticker symbol or None
    """
    query_lower = query.lower()
    
    # Check if ticker already in query (e.g., "AAPL", "TSLA")
    ticker_pattern = r'\b([A-Z]{1,5})\b'
    ticker_match = re.search(ticker_pattern, query)
    if ticker_match:
        return ticker_match.group(1)
    
    # Check company name mappings
    for company, ticker in COMPANY_TICKER_MAP.items():
        if company in query_lower:
            return ticker
    
    return None


@dataclass
class ResearchStep:
    """Single research step."""
    step_number: int
    action: str  # "web_search", "fetch_financial", "search_documents"
    query: str
    results: Any = None
    insights: List[str] = field(default_factory=list)


@dataclass
class ResearchState:
    """Tracks research progress."""
    query: str
    plan: Dict[str, Any]
    steps: List[ResearchStep] = field(default_factory=list)
    findings: Dict[str, Any] = field(default_factory=dict)
    coverage_score: float = 0.0
    completed: bool = False


class DeepResearchEngine:
    """
    Orchestrates deep, iterative research with adaptive depth.
    Performs 5-20+ research steps based on query complexity.
    """
    
    def __init__(self, min_depth: int = 5, max_depth: int = 20):
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.tools = {}
    
    def register_tool(self, name: str, func: Callable):
        """Register a research tool (web_search, fetch_stock_data, etc.)."""
        self.tools[name] = func
    
    def execute_research(self, plan: Dict[str, Any]) -> ResearchState:
        """
        Execute deep research based on plan with SPECIFIC TOOL STEPS.
        
        Args:
            plan: Research plan from research_planner with tool_steps
        
        Returns:
            ResearchState with all findings
        """
        state = ResearchState(
            query=plan["query"],
            plan=plan
        )
        
        print(f"\n{'='*80}")
        print(f"[Research Engine] Executing Research Plan")
        print(f"{'='*80}")
        print(f"Query: {plan['query']}")
        print(f"Type: {plan.get('research_type', 'general')}")
        print(f"Planned Steps: {len(plan.get('tool_steps', []))}")
        
        # Execute planned tool steps
        if "tool_steps" in plan and plan["tool_steps"]:
            self._execute_planned_steps(state, plan["tool_steps"])
        else:
            # Fallback to old exploration method
            self._initial_exploration(state)
        
        # Additional iterative deepening if needed
        if len(state.steps) < plan.get("estimated_depth", 10):
            self._iterative_deepening(state)
        
        state.completed = True
        state.coverage_score = self._calculate_coverage(state)
        
        return state
    
    def _execute_planned_steps(self, state: ResearchState, tool_steps: List[Dict[str, Any]]):
        """Execute specific tool steps from the research plan."""
        from .perplexity_finance import fetch_stock_data, get_financial_statements, compare_stocks
        from .calculator import (calculate_pe_ratio, calculate_roe, calculate_profit_margin,
                                calculate_yoy_growth, calculate_cagr, calculate_rd_intensity)
        from .qdrant_client import search_documents
        
        for i, tool_step in enumerate(tool_steps):
            tool_name = tool_step.get("tool")
            description = tool_step.get("description", "")
            
            step = ResearchStep(
                step_number=len(state.steps) + 1,
                action=tool_name,
                query=tool_step.get("query", state.query)
            )
            
            print(f"\n[STEP {step.step_number}] {tool_name.upper()}")
            print(f"  Description: {description}")
            
            try:
                # Execute the specific tool
                if tool_name == "fetch_stock_data":
                    ticker = tool_step.get("ticker") or extract_ticker_from_query(state.query)
                    if ticker:
                        print(f"  Ticker: {ticker}")
                        step.results = fetch_stock_data(ticker)
                        if step.results and not step.results.startswith("Error"):
                            print(f"  ✓ SUCCESS: Retrieved {len(step.results)} characters of financial data")
                            state.findings["financial_data"] = step.results
                            step.insights.append("Retrieved financial data successfully")
                        else:
                            print(f"  ✗ ERROR: {step.results}")
                            step.insights.append("Financial data fetch failed")
                    else:
                        print(f"  ✗ ERROR: Could not extract ticker")
                        step.insights.append("Could not extract ticker")
                
                elif tool_name == "get_financial_statements":
                    ticker = tool_step.get("ticker") or extract_ticker_from_query(state.query)
                    if ticker:
                        print(f"  Ticker: {ticker}")
                        step.results = get_financial_statements(ticker)
                        if step.results and not step.results.startswith("Error"):
                            print(f"  ✓ SUCCESS: Retrieved financial statements")
                            state.findings["financial_statements"] = step.results
                            step.insights.append("Retrieved financial statements")
                        else:
                            print(f"  ✗ ERROR: {step.results}")
                            step.insights.append("Financial statements fetch failed")
                    else:
                        print(f"  ✗ ERROR: Could not extract ticker")
                
                elif tool_name == "search_web":
                    query = tool_step.get("query", state.query)
                    print(f"  Query: {query}")
                    step.results = search_web(query, num_results=5)
                    if step.results:
                        print(f"  ✓ SUCCESS: Found {len(step.results)} results")
                        print(f"  ✓ Sample: {step.results[0].get('title', 'N/A')[:60]}...")
                        state.findings[f"web_search_{i}"] = step.results
                        step.insights.append(f"Found {len(step.results)} web results")
                    else:
                        print(f"  ✗ WARNING: No results found")
                        step.insights.append("No web results found")
                
                elif tool_name == "search_documents":
                    query = tool_step.get("query", state.query)
                    print(f"  Query: {query}")
                    step.results = search_documents(query, top_k=5, filters_json="{}")
                    if step.results and "results" in step.results:
                        print(f"  ✓ SUCCESS: Found {len(step.results['results'])} documents")
                        state.findings["document_results"] = step.results
                        step.insights.append(f"Found {len(step.results['results'])} documents")
                    else:
                        print(f"  ℹ INFO: No documents in knowledge base")
                        step.insights.append("No documents found")
                
                elif tool_name == "compare_stocks":
                    # Extract tickers from query
                    tickers = tool_step.get("tickers", [])
                    if tickers:
                        print(f"  Tickers: {', '.join(tickers)}")
                        step.results = compare_stocks(tickers)
                        if step.results:
                            print(f"  ✓ SUCCESS: Compared {len(tickers)} stocks")
                            state.findings["stock_comparison"] = step.results
                            step.insights.append("Stock comparison completed")
                        else:
                            print(f"  ✗ ERROR: Comparison failed")
                
                elif tool_name in ["calculate_pe_ratio", "calculate_roe", "calculate_profit_margin",
                                  "calculate_yoy_growth", "calculate_cagr", "calculate_rd_intensity"]:
                    # Get financial data first if not already retrieved
                    if "financial_data" not in state.findings:
                        print(f"  ℹ INFO: Skipping {tool_name} - no financial data available yet")
                        step.insights.append("Skipped - missing financial data")
                    else:
                        print(f"  ✓ Calculation tool ready (will be used in report generation)")
                        step.insights.append(f"{tool_name} ready")
                
                else:
                    print(f"  ℹ INFO: Tool '{tool_name}' not yet implemented")
                    step.insights.append(f"Tool {tool_name} not implemented")
                    
            except Exception as e:
                print(f"  ✗ ERROR: {str(e)}")
                import traceback
                traceback.print_exc()
                step.insights.append(f"Error: {str(e)}")
            
            state.steps.append(step)
    
    def _initial_exploration(self, state: ResearchState):
        """Perform initial broad research steps."""
        query = state.query
        print(f"\n{'='*80}")
        print(f"[Research Engine] Starting Initial Exploration")
        print(f"{'='*80}")
        print(f"Query: {query}")
        research_type = state.plan.get("research_type", "general")
        print(f"Type: {research_type}")
        
        # Step 1: Web search for latest info - ACTUALLY EXECUTE IT
        step = ResearchStep(
            step_number=len(state.steps) + 1,
            action="web_search",
            query=f"{query} latest news 2024"
        )
        try:
            print(f"\n[STEP {step.step_number}] Executing web_search")
            print(f"  Query: {step.query}")
            step.results = search_web(step.query, num_results=5)
            if step.results:
                print(f"  ✓ Success: Found {len(step.results)} web results")
                print(f"  ✓ Sample: {step.results[0].get('title', 'N/A')[:60]}...")
                step.insights.append(f"Found {len(step.results)} web results")
                # Store findings
                state.findings["web_search_results"] = step.results
            else:
                print(f"  ✗ Warning: search_web returned empty results")
        except Exception as e:
            print(f"  ✗ Error: Web search failed - {e}")
            import traceback
            traceback.print_exc()
            step.insights.append(f"Web search failed: {e}")
        state.steps.append(step)
        
        # Step 2: Financial data if company-related - ACTUALLY EXECUTE IT
        if research_type in ["company_analysis", "comparative"]:
            from .perplexity_finance import fetch_stock_data
            step = ResearchStep(
                step_number=len(state.steps) + 1,
                action="fetch_financial",
                query=query
            )
            try:
                # Extract ticker from query
                ticker = extract_ticker_from_query(query)
                print(f"\n[STEP {step.step_number}] Executing fetch_stock_data")
                print(f"  Query: {query}")
                print(f"  Extracted ticker: {ticker}")
                
                if ticker:
                    step.results = fetch_stock_data(ticker)
                    if step.results and not step.results.startswith("Error"):
                        print(f"  ✓ Success: Retrieved {len(step.results)} characters of financial data")
                        print(f"  ✓ Preview: {step.results[:150]}...")
                        step.insights.append("Successfully retrieved financial data")
                        state.findings["financial_data"] = step.results
                    else:
                        print(f"  ✗ Warning: Financial data not available or returned error")
                        step.insights.append("Financial data not available")
                else:
                    print(f"  ✗ Warning: Could not extract ticker from query")
                    step.insights.append("Could not extract ticker from query")
            except Exception as e:
                print(f"  ✗ Error: Financial fetch failed - {e}")
                import traceback
                traceback.print_exc()
                step.insights.append(f"Financial fetch failed: {e}")
            state.steps.append(step)
        
        # Step 3: Document search via RAG
        from .qdrant_client import search_documents
        step = ResearchStep(
            step_number=len(state.steps) + 1,
            action="search_documents",
            query=query
        )
        try:
            print(f"\n[STEP {step.step_number}] Executing search_documents")
            print(f"  Query: {query}")
            step.results = search_documents(query, top_k=5, filters_json="{}")
            if step.results and "results" in step.results:
                print(f"  ✓ Success: Found {len(step.results['results'])} relevant documents")
                step.insights.append(f"Found {len(step.results['results'])} relevant documents")
                state.findings["document_results"] = step.results
            else:
                print(f"  ℹ Info: No documents found in knowledge base")
                step.insights.append("No documents found in knowledge base")
        except Exception as e:
            print(f"  ℹ Info: Document search skipped - {e}")
            step.insights.append(f"Document search failed: {e}")
        state.steps.append(step)

        if research_type == "company_analysis":
             # Active Fetching: Crawl -> Ingest
             crawl_step = ResearchStep(
                step_number=len(state.steps) + 1,
                action="crawl_web_docs",
                query=f"{query} investor relations"
            )
             
             # 1. Crawl
             try:
                 # Find the Investor Relations page URL
                 search_query = f"{query} investor relations annual report 2024"
                 search_results = search_web(search_query, num_results=1)
                 
                 if search_results and "url" in search_results[0]:
                     url = search_results[0]["url"]
                     crawl_step.insights.append(f"Found IR page: {url}")
                     
                     # Crawl the page
                     content = crawl_financial_docs(url)
                     
                     if content and not content.startswith("Error"):
                         # Ingest to Qdrant
                         metadata = {"source": url, "query": query, "type": "crawled_web_doc"}
                         ingest_result = ingest_text(content, metadata_json=json.dumps(metadata))
                         
                         if "error" not in ingest_result:
                             chunks_count = ingest_result.get('chunks', 0)
                             crawl_step.insights.append(f"Successfully crawled and ingested {chunks_count} chunks from {url}")
                         else:
                             crawl_step.insights.append(f"Ingestion failed: {ingest_result.get('error')}")
                     else:
                         crawl_step.insights.append(f"Crawl failed or returned empty content for {url}")
                 else:
                     crawl_step.insights.append("Could not find Investor Relations URL via web search")
                 
             except Exception as e:
                 crawl_step.insights.append(f"Crawl process failed: {e}")
                 
             state.steps.append(crawl_step)
    
    def _iterative_deepening(self, state: ResearchState):
        """
        Generate and execute follow-up searches based on findings.
        This is where deep research happens (5-20+ steps).
        """
        max_iterations = self.max_depth - len(state.steps)
        
        for i in range(max_iterations):
            print(f"\n[Research Engine] Iteration {i+1}/{max_iterations} of iterative deepening.")
            # Analyze current findings to determine next query
            next_query = self._generate_next_query(state)
            
            if not next_query:
                print("[Research Engine] No further queries generated. Stopping iterative deepening.")
                break
            
            # Execute next research step - ACTUALLY RUN IT
            step = ResearchStep(
                step_number=len(state.steps) + 1,
                action="web_search",
                query=next_query
            )
            try:
                print(f"[Research Engine] Executing iterative step {step.step_number}: {next_query}")
                step.results = search_web(next_query, num_results=3)
                if step.results:
                    step.insights.append(f"Follow-up search yielded {len(step.results)} results")
                    # Store in findings with unique key
                    state.findings[f"iteration_{i}_results"] = step.results
            except Exception as e:
                step.insights.append(f"Follow-up search failed: {e}")
            state.steps.append(step)
            
            # Check if we have sufficient coverage
            if len(state.steps) >= self.min_depth:
                coverage = self._calculate_coverage(state)
                if coverage > 0.8:  # 80% coverage threshold
                    print(f"[Research Engine] Sufficient coverage achieved: {coverage:.1%}")
                    break
    
    def _adaptive_search(self, state: ResearchState):
        """Add adaptive search steps to reach minimum depth."""
        aspects = state.plan.get("research_aspects", [])
        covered_aspects = set()
        
        # Determine which aspects haven't been thoroughly covered
        for aspect in aspects:
            if aspect not in covered_aspects:
                step = ResearchStep(
                    step_number=len(state.steps) + 1,
                    action="web_search",
                    query=f"{state.query} {aspect}"
                )
                step.insights.append(f"Deep dive into: {aspect}")
                state.steps.append(step)
                covered_aspects.add(aspect)
                break
    
    def _generate_next_query(self, state: ResearchState) -> Optional[str]:
        """
        Generate next research query based on current findings.
        
        In production, this would use LLM to analyze findings intelligently.
        For now, returns predefined follow-up patterns.
        """
        query = state.query.lower()
        step_count = len(state.steps)
        
        # Example adaptive query generation (simplified)
        if step_count == 3 and "company" in state.plan.get("research_type", ""):
            return f"{query} competitive analysis"
        elif step_count == 4:
            return f"{query} market trends 2024"
        elif step_count == 5:
            return f"{query} financial performance metrics"
        elif step_count == 6:
            return f"{query} future outlook analyst opinions"
        elif step_count == 7:
            return f"{query} risks and challenges"
        elif step_count == 8:
            return f"{query} growth opportunities"
        
        return None
    
    def _calculate_coverage(self, state: ResearchState) -> float:
        """
        Calculate research coverage score (0.0 to 1.0).
        
        Based on:
        - Number of aspects covered
        - Depth of investigation
        - Data source diversity
        """
        aspects = state.plan.get("research_aspects", [])
        if not aspects:
            return 0.5
        
        # Simple coverage calculation
        steps_count = len(state.steps)
        aspects_count = len(aspects)
        
        # Each aspect should have ~2 steps
        ideal_steps = aspects_count * 2
        coverage = min(steps_count / ideal_steps, 1.0)
        
        return coverage
    
    def format_research_summary(self, state: ResearchState) -> str:
        """
        Format research summary for review.
        
        Args:
            state: Completed research state
        
        Returns:
            Markdown summary
        """
        output = [f"# Research Summary: {state.query}\n"]
        output.append(f"**Total Steps:** {len(state.steps)}")
        output.append(f"**Coverage Score:** {state.coverage_score:.1%}\n")
        
        output.append("## Research Steps Executed\n")
        for step in state.steps:
            output.append(f"{step.step_number}. **{step.action}**: {step.query}")
            for insight in step.insights:
                output.append(f"   - {insight}")
        
        return "\n".join(output)


if __name__ == "__main__":
    print("Deep Research Engine - Import Test")
    
    # Test engine initialization
    engine = DeepResearchEngine(min_depth=5, max_depth=15)
    print(f"Min depth: {engine.min_depth}, Max depth: {engine.max_depth}")
