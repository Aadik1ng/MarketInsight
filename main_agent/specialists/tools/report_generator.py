"""
Report Generator - Create comprehensive, structured financial reports.
Supports multiple report types with flexible templates.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime


class ReportTemplate:
    """Base class for report templates."""
    
    def __init__(self, title: str):
        self.title = title
        self.sections = []
        self.metadata = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "agent": "Financial Deep Research Agent"
        }
    
    def add_section(self, heading: str, content: str):
        """Add a section to the report."""
        self.sections.append({"heading": heading, "content": content})
    
    def generate(self) -> str:
        """Generate final report as markdown."""
        output = [f"# {self.title}\n"]
        output.append(f"*Generated: {self.metadata['generated_at']}*\n")
        output.append("---\n")
        
        for section in self.sections:
            output.append(f"## {section['heading']}\n")
            output.append(f"{section['content']}\n")
        
        return "\n".join(output)


def generate_executive_summary(findings: Dict[str, Any]) -> str:
    """
    Generate executive summary from research findings.
    
    Args:
        findings: Research findings dictionary
    
    Returns:
        2-3 sentence executive summary
    """
    query = findings.get("query", "Research Query")
    research_type = findings.get("research_type", "general")
    
    # Placeholder - in production, use LLM to generate from actual findings
    if research_type == "company_analysis":
        return f"Analysis of {query} covering financial performance, market position, and future outlook. " \
               f"Research included {findings.get('steps_count', 0)} detailed investigation steps across " \
               f"financial data, web sources, and documents."
    elif research_type == "sector_analysis":
        return f"Comprehensive sector analysis for {query} including market trends, key players, and investment opportunities. " \
               f"Research synthesized information from {findings.get('steps_count', 0)} sources."
    else:
        return f"Research report for: {query}. Findings compiled from {findings.get('steps_count', 0)} research steps."


def create_financial_table(metrics: List[Dict[str, Any]]) -> str:
    """
    Create formatted markdown table for financial metrics.
    
    Args:
        metrics: List of metric dictionaries with 'name' and 'value' keys
    
    Returns:
        Markdown table string
    """
    if not metrics:
        return "*No metrics available*"
    
    table = ["| Metric | Value |", "|--------|-------|"]
    
    for metric in metrics:
        name = metric.get("name", "Unknown")
        value = metric.get("value", "N/A")
        table.append(f"| {name} | {value} |")
    
    return "\n".join(table)


def format_comparative_analysis(companies: List[Dict[str, Any]], metrics: List[str]) -> str:
    """
    Create side-by-side comparison table.
    
    Args:
        companies: List of company data dictionaries
        metrics: List of metric names to compare
    
    Returns:
        Markdown comparison table
    """
    if not companies:
        return "*No companies to compare*"
    
    # Build header
    company_names = [c.get("name", "Unknown") for c in companies]
    header = ["| Metric | " + " | ".join(company_names) + " |"]
    separator = ["|--------|" + "|".join(["--------"] * len(companies)) + "|"]
    
    # Build rows
    rows = []
    for metric in metrics:
        values = []
        for company in companies:
            value = company.get(metric, "N/A")
            values.append(str(value))
        rows.append(f"| {metric} | " + " | ".join(values) + " |")
    
    return "\n".join(header + separator + rows)


def generate_company_report(findings: Dict[str, Any]) -> str:
    """
    Generate comprehensive company analysis report.
    
    Args:
        findings: Research findings including financial data, news, etc.
    
    Returns:
        Formatted markdown report
    """
    report = ReportTemplate(f"{findings.get('company_name', 'Company')} - Financial Analysis")
    
    # Executive Summary
    summary = generate_executive_summary(findings)
    report.add_section("Executive Summary", summary)
    
    # Company Overview
    overview = findings.get("overview", "*Company overview not available*")
    report.add_section("Company Overview", overview)
    
    # Financial Analysis
    financial_metrics = findings.get("financial_metrics", [])
    financial_table = create_financial_table(financial_metrics)
    report.add_section("Financial Metrics", financial_table)
    
    # Competitive Position
    competitive = findings.get("competitive_analysis", "*Competitive analysis pending*")
    report.add_section("Competitive Position", competitive)
    
    # Future Outlook
    outlook = findings.get("outlook", "*Outlook analysis pending*")
    report.add_section("Future Outlook", outlook)
    
    # Sources
    sources = findings.get("sources", [])
    if sources:
        sources_list = "\n".join([f"- {s}" for s in sources])
        report.add_section("Sources", sources_list)
    
    return report.generate()


def generate_sector_report(findings: Dict[str, Any]) -> str:
    """
    Generate sector analysis report.
    
    Args:
        findings: Sector research findings
    
    Returns:
        Formatted markdown report
    """
    report = ReportTemplate(f"{findings.get('sector_name', 'Sector')} - Analysis Report")
    
    # Executive Summary
    summary = generate_executive_summary(findings)
    report.add_section("Executive Summary", summary)
    
    # Market Overview
    overview = findings.get("market_overview", "*Market overview pending*")
    report.add_section("Market Overview", overview)
    
    # Key Players
    players = findings.get("key_players", "*Key players analysis pending*")
    report.add_section("Key Players", players)
    
    # Trend Analysis
    trends = findings.get("trends", "*Trend analysis pending*")
    report.add_section("Trend Analysis", trends)
    
    # Investment Opportunities
    opportunities = findings.get("opportunities", "*Opportunities analysis pending*")
    report.add_section("Investment Opportunities", opportunities)
    
    # Risk Factors
    risks = findings.get("risks", "*Risk analysis pending*")
    report.add_section("Risk Factors", risks)
    
    return report.generate()


def generate_comparative_report(findings: Dict[str, Any]) -> str:
    """
    Generate comparative analysis report.
    
    Args:
        findings: Comparative research findings
    
    Returns:
        Formatted markdown report
    """
    report = ReportTemplate("Comparative Analysis")
    
    # Executive Summary
    summary = generate_executive_summary(findings)
    report.add_section("Executive Summary", summary)
    
    # Comparison Criteria
    criteria = findings.get("criteria", "*Comparison criteria pending*")
    report.add_section("Comparison Criteria", criteria)
    
    # Comparative Table
    companies = findings.get("companies", [])
    metrics = findings.get("metrics", ["Revenue", "Profit Margin", "P/E Ratio", "Market Cap"])
    comparison_table = format_comparative_analysis(companies, metrics)
    report.add_section("Comparative Metrics", comparison_table)
    
    # Insights
    insights = findings.get("insights", "*Insights pending*")
    report.add_section("Key Insights", insights)
    
    return report.generate()


def generate_comprehensive_report(research_state, report_type: str = "auto") -> str:
    """
    Generate comprehensive report from research state.
    
    Args:
        research_state: ResearchState from deep research engine
        report_type: 'company', 'sector', 'comparative', or 'auto'
    
    Returns:
        Formatted markdown report
    """
    # Determine report type if auto
    if report_type == "auto":
        research_type = research_state.plan.get("research_type", "general")
        if research_type == "company_analysis":
            report_type = "company"
        elif research_type == "sector_analysis":
            report_type = "sector"
        elif research_type == "comparative":
            report_type = "comparative"
    
    # Route to appropriate report generator
    if report_type == "company":
        return _generate_company_deep_report(research_state)
    elif report_type == "sector":
        return _generate_sector_deep_report(research_state)
    elif report_type == "comparative":
        return _generate_comparative_deep_report(research_state)
    else:
        return _generate_generic_deep_report(research_state)


def _generate_company_deep_report(research_state) -> str:
    """Generate comprehensive company analysis report using AI synthesis with Pydantic schema."""
    from ..report_specialist.agent import synthesize_research_findings
    
    report = ReportTemplate(f"Company Analysis: {research_state.query}")
    
    # Extract company name from query (handle "deep research on Tesla" format)
    ticker = research_state.plan.get('ticker')
    if ticker:
        company_name = ticker  # Use ticker as fallback
    else:
        # Try to extract from query
        query_lower = research_state.query.lower()
        if " on " in query_lower:
            company_name = research_state.query.split(" on ")[-1].strip().title()
        elif " about " in query_lower:
            company_name = research_state.query.split(" about ")[-1].strip().title()
        else:
            query_parts = research_state.query.split()
            company_name = query_parts[-1] if query_parts else "the company"
    
    # Synthesize all findings using AI with structured Pydantic output
    try:
        synthesized = synthesize_research_findings(research_state.findings, research_state.query)
        
        # 1. Executive Summary
        exec_summary = f"""This comprehensive analysis of {company_name} is based on {len(research_state.steps)} research steps across multiple data sources, achieving a {research_state.coverage_score:.1%} coverage score.

{synthesized.executive_summary}
"""
        report.add_section("Executive Summary", exec_summary)
        
        # 2. Company Overview
        report.add_section("Company Overview and History", synthesized.company_overview)
        
        # 3. Financial Analysis
        report.add_section("Financial Analysis", synthesized.financial_analysis)
        
        # 4. Market Position
        report.add_section("Competitive Positioning", synthesized.market_position)
        
        # 5. Recent Developments
        report.add_section("Recent News and Developments", synthesized.recent_developments)
        
        # 6. Future Outlook
        report.add_section("Future Outlook", synthesized.future_outlook)
        
    except Exception as e:
        print(f"Error synthesizing report: {e}")
        import traceback
        traceback.print_exc()
        # Fallback to basic report
        exec_summary = f"""This comprehensive analysis of {company_name} is based on {len(research_state.steps)} research steps across multiple data sources, achieving a {research_state.coverage_score:.1%} coverage score.

Analysis covers {company_name}'s business operations, market position, and recent developments.
"""
        report.add_section("Executive Summary", exec_summary)
        report.add_section("Company Overview and History", f"{company_name} is a prominent company in its sector with significant market presence.")
        report.add_section("Financial Analysis", "Financial data analysis pending.")
        report.add_section("Competitive Positioning", f"{company_name} operates in a competitive market environment.")
        report.add_section("Recent News and Developments", "Recent developments include ongoing business operations.")
        report.add_section("Future Outlook", f"{company_name} continues to focus on strategic initiatives.")

    
    # 8. Sources and Methodology
    sources = "**Research Sources:**\n\n"
    
    # Count all web sources
    web_count = 0
    if "web_news" in research_state.findings:
        web_count += len(research_state.findings.get("web_news", []))
    if "analyst_ratings" in research_state.findings:
        web_count += len(research_state.findings.get("analyst_ratings", []))
    if "web_search_results" in research_state.findings:
        web_count += len(research_state.findings.get("web_search_results", []))
    if "pipeline" in research_state.findings:
        web_count += len(research_state.findings.get("pipeline", []))
    if "clinical_trials" in research_state.findings:
        web_count += len(research_state.findings.get("clinical_trials", []))
    if "rd_news" in research_state.findings:
        web_count += len(research_state.findings.get("rd_news", []))
    
    if web_count > 0:
        sources += f"- **Web Search**: {web_count} sources analyzed\n"
    
    # Financial data sources
    if "stock_data" in research_state.findings or "financial_statements" in research_state.findings:
        sources += "- **Financial Data**: Perplexity Finance API (sonar-pro)\n"
    if "financial_data" in research_state.findings:
        sources += "- **Financial Data**: Yahoo Finance API\n"
    
    # Document sources
    if "ir_content" in research_state.findings:
        sources += "- **Investor Relations**: Firecrawl document extraction\n"
    if "document_results" in research_state.findings:
        sources += "- **Knowledge Base**: Qdrant vector database\n"
    if "existing_documents" in research_state.findings:
        doc_count = len(research_state.findings.get("existing_documents", []))
        sources += f"- **Stored Research**: {doc_count} previously saved documents\n"
    
    sources += f"\n*Total research steps: {len(research_state.steps)}*\n"
    sources += f"*Coverage score: {research_state.coverage_score:.1%}*"
    
    report.add_section("Sources and Methodology", sources)
    
    return report.generate()


def _generate_sector_deep_report(research_state) -> str:
    """Generate sector analysis report."""
    report = ReportTemplate(f"Sector Analysis: {research_state.query}")
    
    # Executive Summary
    summary = f"Sector analysis based on {len(research_state.steps)} research steps. Coverage: {research_state.coverage_score:.1%}."
    report.add_section("Executive Summary", summary)
    
    # Market Overview
    overview = "**Market Landscape:**\n\n"
    if "web_search_results" in research_state.findings:
        for result in research_state.findings["web_search_results"][:3]:
            snippet = result.get("snippet", result.get("description", ""))
            if snippet:
                overview += f"- {snippet}\n\n"
    report.add_section("Market Overview", overview)
    
    # Key Players
    players = "**Major Market Participants:**\n\n"
    for result in research_state.findings.get("web_search_results", [])[:4]:
        title = result.get("title", "")
        if any(word in title.lower() for word in ["company", "leader", "top"]):
            players += f"- {title}: {result.get('snippet', '')}\n\n"
    report.add_section("Key Players and Market Share", players)
    
    # Trends
    trends = "**Emerging Trends:**\n\n"
    for key in research_state.findings:
        if key.startswith("iteration_"):
            for result in research_state.findings[key][:2]:
                snippet = result.get("snippet", "")
                if "trend" in snippet.lower():
                    trends += f"- {snippet}\n\n"
    report.add_section("Trend Analysis", trends)
    
    # Investment Opportunities
    opportunities = "**Investment Considerations:**\n\nBased on research findings, key opportunities include market growth drivers and emerging technologies."
    report.add_section("Investment Opportunities", opportunities)
    
    # Risk Factors
    risks = "**Risk Considerations:**\n\nMarket volatility, regulatory changes, and competitive dynamics present ongoing risk factors."
    report.add_section("Risk Factors", risks)
    
    return report.generate()


def _generate_comparative_deep_report(research_state) -> str:
    """Generate comparative analysis report."""
    report = ReportTemplate(f"Comparative Analysis: {research_state.query}")
    
    summary = f"Comparative analysis across multiple entities based on {len(research_state.steps)} research steps."
    report.add_section("Executive Summary", summary)
    
    # Comparison criteria
    report.add_section("Comparison Criteria", "Analysis covers market position, financial metrics, and competitive advantages.")
    
    # Findings
    findings = "**Comparative Findings:**\n\n"
    for result in research_state.findings.get("web_search_results", [])[:5]:
        findings += f"- {result.get('title', '')}: {result.get('snippet', '')}\n\n"
    report.add_section("Detailed Analysis", findings)
    
    return report.generate()


def _generate_generic_deep_report(research_state) -> str:
    """Generate generic research report."""
    report = ReportTemplate(f"Research Report: {research_state.query}")
    
    summary = f"Research findings from {len(research_state.steps)} investigation steps."
    report.add_section("Summary", summary)
    
    # Key findings
    findings = "**Research Findings:**\n\n"
    for i, result in enumerate(research_state.findings.get("web_search_results", [])[:5], 1):
        findings += f"{i}. **{result.get('title', 'Finding')}**\n   {result.get('snippet', '')}\n\n"
    report.add_section("Key Findings", findings)
    
    return report.generate()


if __name__ == "__main__":
    print("Report Generator - Import Test")
    
    # Test executive summary
    test_findings = {
        "query": "Microsoft analysis",
        "research_type": "company_analysis",
        "steps_count": 12
    }
    summary = generate_executive_summary(test_findings)
    print(f"Summary length: {len(summary)} chars")


def export_report_to_markdown(report_content: str, filename: Optional[str] = None, base_dir: str = "reports", company_name: Optional[str] = None) -> str:
    """
    Export generated report to a Markdown file.
    
    Args:
        report_content: The markdown content of the report
        filename: Optional filename (e.g., "microsoft_analysis.md"). 
                  If provided, takes precedence.
        base_dir: Directory to save the report in (default: "reports")
        company_name: Optional company name to generate filename from (e.g., "Microsoft")
        
    Returns:
        Absolute path to the saved file
    """
    import os
    import re
    
    # Create directory if it doesn't exist
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        
    # Generate filename if not provided
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d")
        
        if company_name:
            # Sanitize company name (remove special chars, replace spaces with underscores)
            clean_name = re.sub(r'[^\w\s-]', '', company_name).strip().replace(' ', '_')
            filename = f"{clean_name}_Analysis_{timestamp}.md"
        else:
            filename = f"research_report_{timestamp}.md"
    
    # Ensure .md extension
    if not filename.endswith(".md"):
        filename += ".md"
        
    # Full path
    file_path = os.path.join(base_dir, filename)
    absolute_path = os.path.abspath(file_path)
    
    try:
        with open(absolute_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        print(f"Report saved to: {absolute_path}")
        return absolute_path
    except Exception as e:
        print(f"Error saving report: {e}")
        return ""
