"""
Multi-Agent LangGraph System with LLM-Based Agents
Each agent is an autonomous LLM that can reason and call tools
"""

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent
from typing import Dict, Any, TypedDict, Annotated
from langchain_groq import ChatGroq
from loguru import logger
import operator
import json

from src.agents.ingestion import ingest_news_tool
from src.agents.deduplication import deduplicate_articles_tool
from src.agents.entity_extraction import extract_entities_tool
from src.agents.stock_impact import analyze_stock_impact_tool
from src.agents.storage_indexing import store_and_index_tool
from src.agents.query_processing import process_query_tool
from src.config import settings


# ============================================================================
# State Definition
# ============================================================================

class MultiAgentState(TypedDict):
    """State shared across all agents"""
    # Input
    source_name: str
    query_text: str
    user_id: str
    
    # Data
    articles: Annotated[list, operator.add]  # Accumulate articles
    
    # Metadata
    messages: Annotated[list, operator.add]  # Agent messages
    total_articles: int
    processed_articles: int
    duplicate_articles: int
    unique_stories: int
    
    # Results
    ranked_results: list
    response_text: str
    query_type: str
    execution_time_ms: float
    response_metadata: Dict[str, Any]
    
    # Control
    next_agent: str
    errors: Annotated[list, operator.add]


# ============================================================================
# Initialize LLM
# ============================================================================

def get_llm():
    """Get configured LLM from PRIMARY_LLM setting"""
    primary_llm = settings.primary_llm
    
    # Parse PRIMARY_LLM format: "provider/model"
    if "/" in primary_llm:
        provider, model = primary_llm.split("/", 1)
    else:
        provider = "groq"
        model = primary_llm
    
    if provider.lower() == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY not configured")
        return ChatGroq(
            model=model,
            temperature=0,
            api_key=settings.groq_api_key
        )
    elif provider.lower() == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY not configured")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=0,
            api_key=settings.openai_api_key
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


# ============================================================================
# Create LLM-Based Agents
# ============================================================================

llm = get_llm()

# Agent 1: Ingestion Agent
INGEST_AGENT = create_react_agent(
    model=llm,
    tools=[ingest_news_tool],
    prompt="You are a news ingestion agent. Fetch news from RSS feeds and prepare them for processing."
)

# Agent 2: Deduplication Agent
DEDUP_AGENT = create_react_agent(
    model=llm,
    tools=[deduplicate_articles_tool],
    prompt="You are a deduplication agent. Identify and mark duplicate articles using semantic similarity (≥95% accuracy target)."
)

# Agent 3: Entity Extraction Agent
ENTITY_AGENT = create_react_agent(
    model=llm,
    tools=[extract_entities_tool],
    prompt="You are an entity extraction agent. Extract companies, sectors, regulators, and other entities from articles (≥90% precision target)."
)

# Agent 4: Stock Impact Agent
IMPACT_AGENT = create_react_agent(
    model=llm,
    tools=[analyze_stock_impact_tool],
    prompt="You are a stock impact analysis agent. Analyze which stocks are affected by news articles and assign confidence scores."
)

# Agent 5: Storage Agent
STORE_AGENT = create_react_agent(
    model=llm,
    tools=[store_and_index_tool],
    prompt="You are a storage and indexing agent. Store articles in the database and index them in ChromaDB for semantic search."
)

# Agent 6: Query Agent
QUERY_AGENT = create_react_agent(
    model=llm,
    tools=[process_query_tool],
    prompt="You are a query processing agent. Call the process_query tool ONCE to retrieve results. When you receive the results, output a summary as your final answer. DO NOT call the tool again."
)

# Planner Agent (Coordinator)
PLANNER_AGENT = create_react_agent(
    model=llm,
    tools=[],  # Planner doesn't call tools, just coordinates
    prompt="""You are a planner agent that coordinates the news processing workflow.
    
Your job is to:
1. Decide which agent should run next
2. Determine if processing is complete
3. Handle errors and decide on retries

Available agents:
- ingest: Fetch news from RSS feeds
- deduplicate: Remove duplicate articles
- extract_entities: Extract companies and entities
- analyze_impact: Analyze stock market impact
- store: Save to database and vector store
- query: Process user queries

Respond with JSON: {"next_agent": "agent_name"} or {"next_agent": "END"}
"""
)


# ============================================================================
# Agent Node Functions
# ============================================================================

def ingest_node(state: MultiAgentState) -> Dict[str, Any]:
    """Ingestion agent node"""
    logger.info("🔵 Ingestion Agent starting...")
    
    # Prepare input for agent
    input_msg = f"Fetch news from source: {state.get('source_name', 'all')}"
    
    # Run agent
    result = INGEST_AGENT.invoke({"messages": [{"role": "user", "content": input_msg}]})
    
    logger.info("✅ Ingestion Agent complete")
    
    return {"messages": [{"agent": "ingest", "result": str(result)}]}


def dedup_node(state: MultiAgentState) -> Dict[str, Any]:
    """Deduplication agent node"""
    logger.info("🔵 Deduplication Agent starting...")
    
    input_msg = f"Deduplicate {len(state.get('articles', []))} articles using semantic similarity"
    
    result = DEDUP_AGENT.invoke({"messages": [{"role": "user", "content": input_msg}]})
    
    logger.info("✅ Deduplication Agent complete")
    
    return {"messages": [{"agent": "dedup", "result": str(result)}]}


def entity_node(state: MultiAgentState) -> Dict[str, Any]:
    """Entity extraction agent node"""
    logger.info("🔵 Entity Extraction Agent starting...")
    
    input_msg = f"Extract entities from {len(state.get('articles', []))} articles"
    
    result = ENTITY_AGENT.invoke({"messages": [{"role": "user", "content": input_msg}]})
    
    logger.info("✅ Entity Extraction Agent complete")
    
    return {"messages": [{"agent": "entity", "result": str(result)}]}


def impact_node(state: MultiAgentState) -> Dict[str, Any]:
    """Stock impact agent node"""
    logger.info("🔵 Stock Impact Agent starting...")
    
    input_msg = f"Analyze stock impact for {len(state.get('articles', []))} articles"
    
    result = IMPACT_AGENT.invoke({"messages": [{"role": "user", "content": input_msg}]})
    
    logger.info("✅ Stock Impact Agent complete")
    
    return {"messages": [{"agent": "impact", "result": str(result)}]}


def store_node(state: MultiAgentState) -> Dict[str, Any]:
    """Storage agent node"""
    logger.info("🔵 Storage Agent starting...")
    
    input_msg = f"Store {len(state.get('articles', []))} articles in database and ChromaDB"
    
    result = STORE_AGENT.invoke({"messages": [{"role": "user", "content": input_msg}]})
    
    logger.info("✅ Storage Agent complete")
    
    return {"messages": [{"agent": "store", "result": str(result)}]}


def query_node(state: MultiAgentState) -> Dict[str, Any]:
    """Query processing agent node"""
    logger.info("🔵 Query Agent starting...")
    
    query_text = state.get('query_text', '')
    input_msg = f"Process query: '{query_text}'"
    
    result = QUERY_AGENT.invoke({"messages": [{"role": "user", "content": input_msg}]})
    
    # Extract structured output from tool execution
    tool_output = {}
    messages = result.get("messages", [])
    
    for msg in reversed(messages):
        if msg.type == "tool":
             # This is a ToolMessage
             try:
                 # Try to parse content as JSON
                 content = msg.content
                 if isinstance(content, str):
                     tool_output = json.loads(content)
                 elif isinstance(content, dict):
                     tool_output = content
                 
                 # If we found the right tool output (check keys)
                 if "ranked_results" in tool_output:
                     break
             except Exception as e:
                 logger.warning(f"Failed to parse tool output: {e}")
    
    logger.info(f"✅ Query Agent complete. Results found: {len(tool_output.get('ranked_results', []))}")
    
    update = {"messages": [{"agent": "query", "result": str(result)}]}
    
    if tool_output:
        update.update({
            "query_type": tool_output.get("query_type", "unknown"),
            "ranked_results": tool_output.get("ranked_results", []),
            "response_text": tool_output.get("response_text", ""),
            "execution_time_ms": tool_output.get("execution_time_ms", 0),
            "response_metadata": tool_output.get("response_metadata", {})
        })
        
    return update


def planner_node(state: MultiAgentState) -> MultiAgentState:
    """Planner agent that decides next step"""
    logger.info("🧠 Planner Agent deciding next step...")
    
    # Check if this is a query-only workflow
    is_query_workflow = state.get('query_text') and not state.get('source_name')
    
    if is_query_workflow:
        # Query workflow - just run query agent once
        messages = state.get('messages', [])
        query_already_run = any(msg.get('agent') == 'query' for msg in messages)
        
        if not query_already_run:
            state['next_agent'] = 'query'
            logger.info("🧠 Planner decided: query (query-only workflow)")
            return state
        else:
            state['next_agent'] = 'END'
            logger.info(f"🧠 Planner decided: END (query complete, {len(messages)} messages)")
            return state

    
    # News processing workflow
    last_agent = state.get('messages', [{}])[-1].get('agent', 'none') if state.get('messages') else 'none'
    
    agent_sequence = ['ingest', 'dedup', 'entity', 'impact', 'store']
    
    if last_agent == 'none':
        state['next_agent'] = 'ingest'
    elif last_agent in agent_sequence:
        idx = agent_sequence.index(last_agent)
        if idx < len(agent_sequence) - 1:
            state['next_agent'] = agent_sequence[idx + 1]
        else:
            state['next_agent'] = 'END'
    else:
        state['next_agent'] = 'END'
    
    logger.info(f"🧠 Planner decided: {state['next_agent']}")
    
    return state


# ============================================================================
# Routing Function
# ============================================================================

def route_to_agent(state: MultiAgentState) -> str:
    """Route to next agent based on planner decision"""
    next_agent = state.get('next_agent', 'END')
    
    if next_agent == 'END':
        return END
    
    return next_agent


# ============================================================================
# Build Multi-Agent Workflow
# ============================================================================

def create_multi_agent_workflow():
    """
    Create multi-agent workflow with LLM-based agents
    
    Flow:
    Planner → Agent 1 → Planner → Agent 2 → ... → END
    """
    workflow = StateGraph(MultiAgentState)
    
    # Add agent nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("ingest", ingest_node)
    workflow.add_node("dedup", dedup_node)
    workflow.add_node("entity", entity_node)
    workflow.add_node("impact", impact_node)
    workflow.add_node("store", store_node)
    workflow.add_node("query", query_node)
    
    # Set entry point
    workflow.set_entry_point("planner")
    
    # Add conditional edges from planner
    workflow.add_conditional_edges(
        "planner",
        route_to_agent,
        {
            "ingest": "ingest",
            "dedup": "dedup",
            "entity": "entity",
            "impact": "impact",
            "store": "store",
            "query": "query",
            END: END
        }
    )
    
    # Each agent returns to planner
    for agent in ["ingest", "dedup", "entity", "impact", "store", "query"]:
        workflow.add_edge(agent, "planner")
    
    # Compile
    app = workflow.compile()
    
    logger.info("✅ Multi-Agent Workflow compiled (LLM-based agents)")
    
    return app


# ============================================================================
# Workflow Runner
# ============================================================================

class MultiAgentRunner:
    """Runner for multi-agent workflow"""
    
    def __init__(self):
        self.workflow = create_multi_agent_workflow()
    
    def run(self, initial_state: Dict[str, Any] = None) -> Dict[str, Any]:
        """Run multi-agent workflow"""
        from datetime import datetime
        
        if initial_state is None:
            initial_state = {
                "source_name": "all",
                "query_text": "",
                "user_id": None,
                "articles": [],
                "messages": [],
                "total_articles": 0,
                "processed_articles": 0,
                "duplicate_articles": 0,
                "unique_stories": 0,
                "ranked_results": [],
                "response_text": "",
                "next_agent": "",
                "errors": []
            }
        
        logger.info("🚀 Starting Multi-Agent Workflow (LLM-based)...")
        
        # Run workflow
        final_state = self.workflow.invoke(initial_state)
        
        logger.info("✅ Multi-Agent Workflow complete")
        
        return final_state


# Backward compatibility classes
class NewsProcessingRunner(MultiAgentRunner):
    """Alias for backward compatibility"""
    pass


class QueryRunner:
    """Runner for query processing workflow (backward compatible API)"""
    
    def __init__(self):
        self.workflow = create_multi_agent_workflow()
    
    def run(self, query_text: str, user_id: str = None) -> Dict[str, Any]:
        """
        Run query processing workflow
        
        Args:
            query_text: User's query
            user_id: Optional user ID
        
        Returns:
            Query results
        """
        initial_state = {
            "query_text": query_text,
            "user_id": user_id,
            "source_name": "",
            "articles": [],
            "messages": [],
            "total_articles": 0,
            "processed_articles": 0,
            "duplicate_articles": 0,
            "unique_stories": 0,
            "ranked_results": [],
            "response_text": "",
            "next_agent": "query",
            "errors": []
        }
        
        logger.info(f"🔍 Processing query (Multi-Agent LLM): '{query_text}'")
        
        # Run workflow
        final_state = self.workflow.invoke(initial_state)
        
        logger.info(
            f"✅ Query complete: {len(final_state.get('ranked_results', []))} results"
        )
        
        return final_state


# ============================================================================
# Convenience Functions
# ============================================================================

def process_news_multi_agent() -> Dict[str, Any]:
    """Process news using multi-agent system"""
    runner = MultiAgentRunner()
    return runner.run()


def query_news_multi_agent(query_text: str, user_id: str = None) -> Dict[str, Any]:
    """Query news using multi-agent system"""
    runner = MultiAgentRunner()
    return runner.run({
        "query_text": query_text,
        "user_id": user_id,
        "source_name": "",
        "articles": [],
        "messages": [],
        "total_articles": 0,
        "processed_articles": 0,
        "duplicate_articles": 0,
        "unique_stories": 0,
        "ranked_results": [],
        "response_text": "",
        "next_agent": "query",
        "errors": []
    })


if __name__ == "__main__":
    print("\n" + "="*60)
    print("Testing Multi-Agent System (LLM-based)")
    print("="*60)
    
    # Test
    result = process_news_multi_agent()
    
    print(f"\nResults:")
    print(f"  Messages: {len(result.get('messages', []))}")
    print(f"  Articles: {len(result.get('articles', []))}")
