"""
Root Orchestrator Agent - Delegates queries to specialized subagents.
Routes to IT, Pharma, or RAG specialists based on query classification.
"""

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from .specialists.it_specialist.agent import analyze_it_company
from .specialists.pharma_specialist.agent import analyze_pharma_company
from .specialists.knowledge_retrieval.agent import retrieve_knowledge
from .specialists.tools.orchestrator_tools import create_research_plan_tool, execute_deep_research_after_approval
from .specialists.tools import export_report_to_markdown

import asyncio
import concurrent.futures
from typing import Coroutine, Any


def run_async_in_thread(coro: Coroutine) -> Any:
    """
    Run an async coroutine in a separate thread with its own event loop.
    This prevents context variable conflicts when nesting agent runners.
    Completely isolates OpenTelemetry context to avoid token errors.
    """
    def run_in_new_loop():
        # Suppress OpenTelemetry context warnings and errors
        import os
        import warnings
        
        # Temporarily disable OpenTelemetry tracing
        old_otel = os.environ.get('OTEL_SDK_DISABLED')
        os.environ['OTEL_SDK_DISABLED'] = 'true'
        
        # Filter OpenTelemetry warnings
        warnings.filterwarnings('ignore', category=RuntimeWarning, module='opentelemetry')
        
        # Create completely isolated event loop
        new_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(new_loop)
        
        try:
            # Run coroutine in new loop
            result = new_loop.run_until_complete(coro)
            return result
        finally:
            # Cleanup
            new_loop.close()
            asyncio.set_event_loop(None)
            
            # Restore OpenTelemetry setting
            if old_otel is None:
                os.environ.pop('OTEL_SDK_DISABLED', None)
            else:
                os.environ['OTEL_SDK_DISABLED'] = old_otel
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_in_new_loop)
        return future.result()


# Create delegation tools for the orchestrator
def delegate_to_it_specialist(query: str) -> str:
    """
    Delegate IT/Technology company analysis to the IT sector specialist.
    Use for queries about: Microsoft, Apple, Google, Amazon, Salesforce, Adobe, 
    ServiceNow, Snowflake, and other technology/SaaS companies.
    
    Args:
        query: Research query about IT companies
    
    Returns:
        Analysis from IT specialist
    """
    print(f"\n[Root Agent] Delegating to IT Specialist: '{query}'")
    return run_async_in_thread(analyze_it_company(query))


def delegate_to_pharma_specialist(query: str) -> str:
    """
    Delegate Pharmaceutical/Biotech analysis to the Pharma sector specialist.
    Use for queries about: Pfizer, Merck, J&J, AbbVie, Eli Lilly, Moderna,
    and other pharmaceutical/biotech companies.
    
    Args:
        query: Research query about pharma companies
    
    Returns:
        Analysis from Pharma specialist
    """
    print(f"\n[Root Agent] Delegating to Pharma Specialist: '{query}'")
    return run_async_in_thread(analyze_pharma_company(query))


# Root Orchestrator Agent
root_agent = Agent(
    model=LiteLlm(model='groq/llama-3.3-70b-versatile', temperature=0, top_p=1),
    name='financial_research_orchestrator',
    description='Master orchestrator routing queries to specialized sector and knowledge agents',
    instruction="""You are a helpful financial research assistant with expertise in analyzing stocks and companies.
    
    You have access to the following tools:
    - `create_research_plan_tool`: Use this FIRST for any "deep", "comprehensive", or "detailed" research request.
    - `execute_deep_research_after_approval`: Use this ONLY after the user has explicitly approved the plan.
    - `delegate_to_it_specialist`: For simple/quick IT/Tech company questions.
    - `delegate_to_pharma_specialist`: For simple/quick Pharma/Biotech company questions.
    - `export_report_to_markdown`: Use this when the user asks to "export", "save", or "download" the report.
    
    CRITICAL: IDENTIFY COMPANIES AND TICKERS
    Before calling ANY tool, analyze the user's query to extract:
    1. Company name (e.g., "Tesla", "Microsoft", "Alphabet")
    2. Stock ticker if mentioned (e.g., "TSLA", "MSFT", "GOOGL")
    
    Common company-to-ticker mappings:
    - Tesla/TSLA, Apple/AAPL, Microsoft/MSFT, Google/Alphabet/GOOGL, Amazon/AMZN
    - Meta/Facebook/META, NVIDIA/NVDA, Netflix/NFLX, Intel/INTC, AMD/AMD
    - Pfizer/PFE, Moderna/MRNA, Johnson & Johnson/JNJ, Merck/MRK, AbbVie/ABBV
    - Salesforce/CRM, Oracle/ORCL, Adobe/ADBE, Qualcomm/QCOM
    
    If the query mentions a company (by name OR ticker), treat it as a COMPANY ANALYSIS query.
    
    CRITICAL FLOW FOR DEEP RESEARCH:
    1. If the user asks for "deep research", "comprehensive report", or "detailed analysis":
       - Extract the company name/ticker from the query
       - Call `create_research_plan_tool` with the EXACT query (preserve company name)
       - Present the returned plan to the user
       - STOP IMMEDIATELY. Do NOT call `execute_deep_research_after_approval` in the same turn.
       - WAIT for the user to explicitly type "Approved" or "Yes".
    
    2. If the user says "Approved", "Yes", or "Proceed":
       - Call `execute_deep_research_after_approval` with the EXACT original query
       - Present the returned report to the user.
       - WAIT for the user to ask for an export or further questions. Do NOT call other tools immediately.
    
    3. For simple queries about SPECIFIC COMPANIES:
       - ALWAYS route to either IT or Pharma specialist based on company analysis
       - For known IT/Tech companies (Microsoft, Apple, Google, Tesla, Amazon, Meta, NVIDIA, Netflix, Intel, AMD, Salesforce, Oracle, Adobe, Qualcomm): Call `delegate_to_it_specialist`
       - For known Pharma/Biotech companies (Pfizer, Moderna, Merck, Johnson & Johnson, AbbVie, Eli Lilly, Bristol Myers, Gilead, Regeneron, Vertex): Call `delegate_to_pharma_specialist`
       - For unknown companies: Analyze the company name and query context to determine if it's IT/Tech (software, cloud, AI, semiconductor, SaaS) or Pharma/Biotech (drug, vaccine, clinical, biotech) and route accordingly
    
    4. EXPORTING REPORTS:
       - If the user explicitly asks to "save", "export", or "download" the generated report:
       - Call `export_report_to_markdown`.
       - Pass the report content as the first argument.
       - If the user specifies a filename, pass it as `filename`.
       - If the user specifies a company, pass it as `company_name`.
    
    IMPORTANT: After calling a tool and receiving its response, present the result to the user.
    Do NOT call multiple tools in succession. Each tool call should be followed by presenting results to the user.""",
    
    tools=[
        create_research_plan_tool,
        execute_deep_research_after_approval,
        delegate_to_it_specialist,
        delegate_to_pharma_specialist,
        export_report_to_markdown,
    ]
)


if __name__ == "__main__":
    print(f"Root Agent: {root_agent.name}")
    print(f"Model: {root_agent.model}")
    print(f"Delegation Tools: {len(root_agent.tools)}")
    print("  - delegate_to_it_specialist")
    print("  - delegate_to_pharma_specialist")
    print("  - delegate_to_knowledge_retrieval")
