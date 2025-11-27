"""
Orchestrator Tools - High-level tools for the root agent to manage deep research flow.
Routes to specialist agents and coordinates vector DB storage.
"""

from .research_planner import generate_research_plan, format_plan_for_approval
from .research_engine import DeepResearchEngine
from .report_generator import generate_comprehensive_report
from .qdrant_client import ingest_text, search_documents


def create_research_plan_tool(query: str) -> str:
    """
    Analyze a complex query and create a detailed research plan for user approval.
    Use this for broad, deep, or complex financial research requests.
    
    Args:
        query: The user's research query (e.g., "Deep research on Microsoft")
        
    Returns:
        Formatted research plan requiring user approval
    """
    # Generate structured plan
    print(f"\n[Orchestrator] Creating Research Plan for: '{query}'")
    plan = generate_research_plan(query)
    
    # Format for presentation
    formatted_plan = format_plan_for_approval(plan)
    
    # Append strict instruction for the LLM
    return formatted_plan + "\n\n[SYSTEM INSTRUCTION: Plan created. STOP. Present this plan to the user and WAIT for their explicit 'Approved' or 'Yes' response before proceeding. Do NOT call execute_deep_research_after_approval yet.]"


def execute_deep_research_after_approval(query: str) -> str:
    """
    Execute deep research by routing to specialist agents and saving to vector DB.
    Use this ONLY after the user has explicitly approved the research plan.
    
    Flow:
    1. Check vector DB for existing context
    2. Route to IT or Pharma specialist agent to execute tools
    3. Specialist uses: web_search, firecrawl, calculators, perplexity_finance
    4. Save all findings to vector DB
    5. Generate comprehensive report
    
    Args:
        query: The original research query
        
    Returns:
        Comprehensive research report
    """
    print(f"\n[Orchestrator] Executing Deep Research for: '{query}'")
    
    # 1. Generate research plan
    plan = generate_research_plan(query)
    research_type = plan.get('research_type', 'general')
    ticker = plan.get('ticker')
    
    # 2. Check vector DB for existing context
    print(f"\n[Orchestrator] Checking vector DB for existing research on '{query}'...")
    existing_context = search_documents(query, top_k=5, filters_json="{}")
    
    has_existing_context = False
    if existing_context and "results" in existing_context and len(existing_context["results"]) > 0:
        print(f"  ✓ Found {len(existing_context['results'])} existing documents in vector DB")
        has_existing_context = True
    else:
        print(f"  ℹ No existing context found in vector DB")
    
    # 3. Route to appropriate specialist agent
    specialist_findings = None
    
    if research_type == "company_analysis":
        query_lower = query.lower()
        
        # Determine if pharma/biotech company
        pharma_keywords = ["pfizer", "moderna", "johnson", "merck", "abbvie", "lilly", 
                          "novartis", "pharma", "biotech", "drug", "vaccine", "clinical"]
        is_pharma = any(keyword in query_lower for keyword in pharma_keywords)
        
        if is_pharma:
            print(f"\n[Orchestrator] Routing to PHARMA SPECIALIST...")
            specialist_findings = _execute_pharma_specialist(query, plan, ticker)
        else:
            print(f"\n[Orchestrator] Routing to IT SPECIALIST...")
            specialist_findings = _execute_it_specialist(query, plan, ticker)
    else:
        # General research - use research engine directly
        print(f"\n[Orchestrator] Using general research engine...")
        engine = DeepResearchEngine(min_depth=plan.get('estimated_depth', 5), max_depth=20)
        research_state = engine.execute_research(plan)
        specialist_findings = research_state.findings
    
    # 4. Save all findings to vector DB for future retrieval
    print(f"\n[Orchestrator] Saving findings to vector DB...")
    _save_to_vector_db(query, specialist_findings, ticker)
    
    # 5. Merge existing context with new findings (flatten structure)
    all_findings = specialist_findings.copy()  # Start with new findings
    
    # Add existing context to findings if available
    if has_existing_context and existing_context.get("results"):
        all_findings["existing_documents"] = existing_context["results"]
    
    # 6. Generate comprehensive report
    print(f"\n[Orchestrator] Generating Comprehensive Report...")
    
    # Calculate actual coverage score based on findings
    expected_sources = 6  # stock_data, financial_statements, web_news, analyst_ratings, ir_content, existing_docs
    actual_sources = sum([
        1 if "stock_data" in all_findings and all_findings["stock_data"] else 0,
        1 if "financial_statements" in all_findings and all_findings["financial_statements"] else 0,
        1 if "web_news" in all_findings and all_findings["web_news"] else 0,
        1 if "analyst_ratings" in all_findings and all_findings["analyst_ratings"] else 0,
        1 if "ir_content" in all_findings and all_findings["ir_content"] and not all_findings["ir_content"].startswith("Error") else 0,
        1 if "existing_documents" in all_findings and all_findings["existing_documents"] else 0,
    ])
    coverage_score = actual_sources / expected_sources
    
    # Count actual research steps
    research_steps_count = sum([
        len(all_findings.get("web_news", [])),
        len(all_findings.get("analyst_ratings", [])),
        1 if "stock_data" in all_findings else 0,
        1 if "financial_statements" in all_findings else 0,
        1 if "ir_content" in all_findings else 0,
    ])
    
    # Create research_state for report generation
    from .research_engine import ResearchState, ResearchStep
    
    # If we already have a research_state from the engine (General path), use it but update findings
    if 'engine' in locals() and 'research_state' in locals():
        # Update findings with any merged context
        research_state.findings = all_findings
    else:
        # Create new state for Specialist path
        research_state = ResearchState(
            query=query,
            plan=plan,
            findings=all_findings
        )
        
        # Add pseudo steps for proper counting based on specialist actions
        for i in range(research_steps_count):
            research_state.steps.append(ResearchStep(
                step_number=i+1,
                action="specialist_research",
                query=query
            ))
    
    research_state.completed = True
    research_state.coverage_score = coverage_score
    
    report = generate_comprehensive_report(
        research_state=research_state,
        report_type="auto"
    )
    
    # Also save the final report to vector DB
    print(f"\n[Orchestrator] Saving final report to vector DB...")
    import json
    ingest_text(
        report,
        metadata_json=json.dumps({
            "query": query,
            "type": "final_report",
            "ticker": ticker or "",
            "research_type": research_type
        })
    )
    
    return report


def _execute_it_specialist(query: str, plan: dict, ticker: str) -> dict:
    """Execute IT specialist to gather tech company analysis using all tools."""
    
    findings = {}
    
    from .perplexity_finance import fetch_stock_data, get_financial_statements
    from .web_search import search_web
    from .firecrawl_client import crawl_financial_docs
    
    # If ticker available, fetch financial data
    if ticker:
        print(f"  [IT Specialist] Starting research on {ticker}...")
        
        print(f"  [IT Specialist] Fetching stock data for {ticker}...")
        findings["stock_data"] = fetch_stock_data(ticker)
        
        print(f"  [IT Specialist] Getting financial statements for {ticker}...")
        findings["financial_statements"] = get_financial_statements(ticker)
    else:
        print(f"  [IT Specialist] Starting research (no ticker found for '{query}')...")
        print(f"  [IT Specialist] Skipping stock data fetch - ticker not available")
        findings["stock_data"] = None
        findings["financial_statements"] = None
    
    print(f"  [IT Specialist] Searching web for {query} news...")
    findings["web_news"] = search_web(f"{query} latest news 2024", num_results=5)
    
    # Use ticker for analyst ratings if available, otherwise use company name
    search_term = ticker if ticker else query
    print(f"  [IT Specialist] Searching for analyst ratings...")
    findings["analyst_ratings"] = search_web(f"{search_term} analyst ratings price target 2024", num_results=3)
    
    print(f"  [IT Specialist] Finding investor relations page...")
    ir_search = search_web(f"{query} investor relations annual report", num_results=1)
    if ir_search and len(ir_search) > 0:
        ir_url = ir_search[0].get("url")
        print(f"    Found IR URL: {ir_url}")
        print(f"  [IT Specialist] Crawling {ir_url}...")
        findings["ir_content"] = crawl_financial_docs(ir_url)
    
    # Calculate financial metrics if we have stock data
    if ticker and findings.get("stock_data"):
        print(f"  [IT Specialist] Computing financial ratios...")
        findings["calculated_metrics"] = _calculate_financial_metrics(findings["stock_data"], findings.get("financial_statements"))
    
    print(f"  ✓ IT Specialist completed research")
    return findings


def _execute_pharma_specialist(query: str, plan: dict, ticker: str) -> dict:
    """Execute Pharma specialist to gather pharma/biotech analysis using all tools."""
    
    findings = {}
    
    from .perplexity_finance import fetch_stock_data, get_financial_statements
    from .web_search import search_web
    from .firecrawl_client import crawl_financial_docs
    
    # If ticker available, fetch financial data
    if ticker:
        print(f"  [Pharma Specialist] Starting research on {ticker}...")
        
        print(f"  [Pharma Specialist] Fetching stock data for {ticker}...")
        findings["stock_data"] = fetch_stock_data(ticker)
        
        print(f"  [Pharma Specialist] Getting financial statements for {ticker}...")
        findings["financial_statements"] = get_financial_statements(ticker)
    else:
        print(f"  [Pharma Specialist] Starting research (no ticker found for '{query}')...")
        print(f"  [Pharma Specialist] Skipping stock data fetch - ticker not available")
        findings["stock_data"] = None
        findings["financial_statements"] = None
    
    print(f"  [Pharma Specialist] Searching for drug pipeline info...")
    findings["pipeline"] = search_web(f"{query} drug pipeline products 2024", num_results=5)
    
    print(f"  [Pharma Specialist] Searching for clinical trials...")
    findings["clinical_trials"] = search_web(f"{query} clinical trials FDA approval", num_results=3)
    
    print(f"  [Pharma Specialist] Searching for R&D and financial news...")
    findings["rd_news"] = search_web(f"{query} research development investment 2024", num_results=3)
    
    print(f"  [Pharma Specialist] Finding investor relations page...")
    ir_search = search_web(f"{query} investor relations annual report", num_results=1)
    if ir_search and len(ir_search) > 0:
        ir_url = ir_search[0].get("url")
        print(f"    Found IR URL: {ir_url}")
        print(f"  [Pharma Specialist] Crawling {ir_url}...")
        findings["ir_content"] = crawl_financial_docs(ir_url)
    
    # Calculate financial metrics if we have stock data
    if ticker and findings.get("stock_data"):
        print(f"  [Pharma Specialist] Computing financial ratios and R&D intensity...")
        findings["calculated_metrics"] = _calculate_financial_metrics(findings["stock_data"], findings.get("financial_statements"), is_pharma=True)
    
    print(f"  ✓ Pharma Specialist completed research")
    return findings


def _calculate_financial_metrics(stock_data: str, financial_statements: str = None, is_pharma: bool = False) -> dict:
    """
    Extract financial data and calculate key metrics using calculator tools.
    
    Args:
        stock_data: Raw stock data from Perplexity API
        financial_statements: Financial statements data
        is_pharma: Whether this is a pharma company (enables R&D intensity)
    
    Returns:
        Dictionary of calculated metrics
    """
    import re
    from .calculator import (
        calculate_profit_margin, calculate_pe_ratio, calculate_roe,
        calculate_rd_intensity, calculate_rule_of_40
    )
    
    metrics = {}
    
    try:
        # Extract numerical values from the text using regex
        def extract_number(text: str, pattern: str) -> float:
            """Extract a number from text using a pattern."""
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                value_str = match.group(1).replace(',', '').replace('$', '').replace('%', '').strip()
                # Handle billions/millions
                if 'B' in match.group(0) or 'billion' in match.group(0).lower():
                    return float(value_str) * 1_000_000_000
                elif 'M' in match.group(0) or 'million' in match.group(0).lower():
                    return float(value_str) * 1_000_000
                return float(value_str)
            return None
        
        # Extract key financial data
        revenue = extract_number(stock_data, r'revenue[:\s]+\$?([\d,.]+)\s*([BM]?illion)?')
        net_income = extract_number(stock_data, r'net income[:\s]+\$?([\d,.]+)\s*([BM]?illion)?')
        price = extract_number(stock_data, r'(?:stock price|current price)[:\s]+\$?([\d,.]+)')
        eps = extract_number(stock_data, r'EPS[:\s]+\$?([\d,.]+)')
        equity = extract_number(stock_data, r'(?:shareholders[\'\']?\s*equity|equity)[:\s]+\$?([\d,.]+)\s*([BM]?illion)?')
        rd_expense = extract_number(stock_data, r'R&D[:\s]+\$?([\d,.]+)\s*([BM]?illion)?')
        
        # Calculate metrics (only if data available)
        if revenue and net_income:
            profit_margin = calculate_profit_margin(revenue, net_income)
            if profit_margin is not None:
                metrics["profit_margin"] = profit_margin
                print(f"    ✓ Calculated Profit Margin: {profit_margin}%")
        else:
            print(f"    ℹ Skipping profit margin - missing revenue or net income")
        
        if price and eps:
            pe_ratio = calculate_pe_ratio(price, eps)
            if pe_ratio is not None:
                metrics["pe_ratio"] = pe_ratio
                print(f"    ✓ Calculated P/E Ratio: {pe_ratio}")
        else:
            print(f"    ℹ Skipping P/E ratio - missing price or EPS")
        
        if net_income and equity:
            roe = calculate_roe(net_income, equity)
            if roe is not None:
                metrics["roe"] = roe
                print(f"    ✓ Calculated ROE: {roe}%")
        else:
            print(f"    ℹ Skipping ROE - missing net income or equity")
        
        # Pharma-specific: R&D Intensity
        if is_pharma and rd_expense and revenue:
            rd_intensity = calculate_rd_intensity(rd_expense, revenue)
            if rd_intensity is not None:
                metrics["rd_intensity"] = rd_intensity
                print(f"    ✓ Calculated R&D Intensity: {rd_intensity}%")
        elif is_pharma:
            print(f"    ℹ Skipping R&D intensity - missing R&D expense or revenue")
        
        # SaaS-specific: Rule of 40 (for tech companies with growth data)
        # Would need historical data for revenue growth
        
    except Exception as e:
        print(f"    ℹ Info: Could not calculate all metrics - {str(e)}")
    
    return metrics


def _save_to_vector_db(query: str, findings: dict, ticker: str = None):
    """Save all research findings to vector DB for future retrieval."""
    import json
    
    try:
        # Prepare comprehensive text for embedding
        findings_text = f"# Research Findings for: {query}\n\n"
        
        for key, value in findings.items():
            if value:
                findings_text += f"\n## {key.replace('_', ' ').title()}\n"
                
                if isinstance(value, str):
                    findings_text += value + "\n"
                elif isinstance(value, list):
                    for item in value[:10]:  # Limit to first 10 items
                        if isinstance(item, dict):
                            findings_text += f"- {item.get('title', '')}: {item.get('snippet', '')}\n"
                        else:
                            findings_text += f"- {str(item)}\n"
                elif isinstance(value, dict):
                    findings_text += str(value) + "\n"
        
        # Ingest to Qdrant with metadata as JSON string
        metadata = {
            "query": query,
            "type": "research_findings",
            "ticker": ticker or "",
            "timestamp": "2025-11-27"
        }
        
        result = ingest_text(findings_text, metadata_json=json.dumps(metadata))
        
        if "error" not in result:
            chunks = result.get("chunks", 0)
            print(f"  ✓ Saved {chunks} chunks to vector DB")
        else:
            print(f"  ✗ Error saving to vector DB: {result.get('error')}")
            
    except Exception as e:
        print(f"  ✗ Failed to save to vector DB: {str(e)}")
        import traceback
        traceback.print_exc()
