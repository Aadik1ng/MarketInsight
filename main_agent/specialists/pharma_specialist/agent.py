"""
Pharma Sector Subagent - Specialized in Pharmaceutical/Biotech companies.
Now with deep research capabilities via web search and research planning.
"""

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from ..tools import (
    fetch_stock_data,
    compare_stocks,
    get_financial_statements,
    calculate_yoy_growth,
    calculate_cagr,
    calculate_profit_margin,
    calculate_pe_ratio,
    calculate_roe,
    calculate_rd_intensity,
    calculate_fcf,
    search_web,
)
from ..tools.orchestrator_tools import create_research_plan_tool


pharma_agent = Agent(
    model=LiteLlm(
        model='groq/llama-3.3-70b-versatile',
        temperature=0,
        top_p=1,
        drop_params=True,
        parallel_tool_calls=False,
        tool_choice='auto'
    ),
    name='pharma_sector_specialist',
    description='Expert financial analyst for Pharmaceutical and Biotech companies',
    instruction="""You are a Pharmaceutical/Biotech sector specialist.

When calling tools, always output your tool call as a JSON object with the function name and parameters as key-value pairs, like this:

{"tool": "search_web", "parameters": {"query": "Pfizer company overview", "num_results": 5}}

Do NOT use XML tags or any other format.

Only provide the tool call JSON object when invoking a tool, without extra markup.

Always ensure parameter names and types match the tool signature exactly.

Available tools:
- search_web: Requires 'query' (string) and 'num_results' (integer)
- fetch_stock_data: Requires 'ticker' (string)
- get_financial_statements: Requires 'ticker' (string)

For company overview questions:
1. Call search_web with company name and num_results=5
2. Provide comprehensive overview based on results

For financial analysis:
1. Call fetch_stock_data with ticker symbol
2. Provide analysis focusing on R&D, pipeline, patents, trials

Limit to 1-2 tool calls, then provide detailed text analysis.""",
    
    tools=[
        search_web,
        fetch_stock_data,
        get_financial_statements,
        compare_stocks,
        calculate_yoy_growth,
        calculate_cagr,
        calculate_profit_margin,
        calculate_pe_ratio,
        calculate_roe,
        calculate_rd_intensity,
        calculate_fcf,
        create_research_plan_tool,
    ]
)


from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
import uuid

async def analyze_pharma_company(query: str) -> str:
    """
    Analyze a Pharmaceutical/Biotech company using the Pharma specialist agent.
    
    Args:
        query: Research query about pharma companies
    
    Returns:
        Detailed analysis from Pharma specialist
    """
    session_service = InMemorySessionService()
    app_name = "pharma_specialist"
    user_id = "user"
    session_id = str(uuid.uuid4())
    
    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id
    )
    
    runner = Runner(
        agent=pharma_agent,
        app_name=app_name,
        session_service=session_service
    )
    
    content = types.Content(role="user", parts=[types.Part(text=query)])
    
    response_text = ""
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    response_text += part.text
                    
    return response_text


if __name__ == "__main__":
    print(f"Pharma Agent: {pharma_agent.name}")
    print(f"Model: {pharma_agent.model}")
    print(f"Tools: {len(pharma_agent.tools)} (with deep research)")
