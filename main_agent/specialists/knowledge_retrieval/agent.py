"""
RAG Subagent - Knowledge retrieval and document search specialist.
Now integrated with Qdrant vector database for document retrieval.
"""

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from ..tools import search_documents, retrieve_context, ingest_pdf, ingest_text, search_web


rag_agent = Agent(
    model=LiteLlm(
        model='groq/llama-3.3-70b-versatile',
        temperature=0,
        top_p=1,
        drop_params=True,
        parallel_tool_calls=False,
        tool_choice='auto'
    ),
    name='knowledge_retrieval_specialist',
    description='Retrieves and synthesizes information from knowledge base, documents, and web sources',
    instruction="""You are a Knowledge Retrieval specialist for financial research.

When calling tools, always output your tool call as a JSON object with the function name and parameters as key-value pairs, like this:

- search_documents: Requires 'query' (string), 'top_k' (integer), 'filters_json' (string)
- search_web: Requires 'query' (string) and 'num_results' (integer)
- ingest_text: Requires 'text' (string) and 'metadata_json' (string)

Do NOT use XML tags or any other format.

Only provide the tool call JSON object when invoking a tool, without extra markup.

Always ensure parameter names and types match the tool signature exactly.

Available tools:
- search_documents: Requires 'query' (string), 'top_k' (integer), 'filters_json' (string)
- search_web: Requires 'query' (string) and 'num_results' (integer)
- ingest_text: Requires 'text' (string) and 'metadata_json' (string)

RETRIEVAL APPROACH:
1. For background questions: Call search_documents with query, top_k=5, filters_json="{}"
2. If insufficient info: Call search_web with query and num_results=5
3. After retrieving (1-2 tool calls max), synthesize findings into clear summary

Provide well-structured summaries with source citations.""",
    
    tools=[
        search_documents,
        retrieve_context,
        ingest_pdf,
        ingest_text,
        search_web,
    ]
)


from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
import uuid

async def retrieve_knowledge(query: str) -> str:
    """
    Retrieve knowledge and context using the RAG specialist agent.
    
    Args:
        query: Information retrieval query
    
    Returns:
        Synthesized knowledge and context
    """
    session_service = InMemorySessionService()
    app_name = "rag_specialist"
    user_id = "user"
    session_id = str(uuid.uuid4())
    
    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id
    )
    
    runner = Runner(
        agent=rag_agent,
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
    print(f"RAG Agent: {rag_agent.name}")
    print(f"Model: {rag_agent.model}")
    print(f"Tools: {len(rag_agent.tools)} (Qdrant-enabled)")
