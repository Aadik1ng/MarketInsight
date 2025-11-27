# Financial Deep Research Agent 🔬

A powerful multi-agent financial research system built with **Google ADK**, featuring a **Deep Research Engine**, specialized sector agents, and RAG capabilities.

## 🚀 Key Features

- **Deep Research Engine**: Performs 5-20+ step iterative research loops to answer complex queries.
- **Multi-Agent Architecture**: Specialized agents for IT, Pharma, and Knowledge Retrieval.
- **RAG Integration**: Uses **Qdrant** vector database to search and synthesize information from documents (10-K, 10-Q, etc.).
- **Adaptive Research Flow**:
  - **Simple Queries**: Delegated directly to specialized agents.
  - **Complex Queries**: Triggers a **Plan -> Approve -> Execute** flow for deep analysis.
- **Groq Llama 3.3 70B**: Powered by high-performance open-source models via `LiteLLM`.

## ⚡ Quick Start

### Prerequisites

- Python 3.10+
- `groq` and `litellm` libraries
- `qdrant-client` (optional, for RAG)

### Installation

1.  **Clone and Install Dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

2.  **Configure Environment**:
    Create a `.env` file:

    ```env
    GOOGLE_API_KEY=your_google_key
    GROQ_API_KEY=your_groq_key
    QDRANT_URL=your_qdrant_url  # Optional
    QDRANT_API_KEY=your_qdrant_key # Optional
    ```

3.  **Run the Web UI**:
    ```bash
    adk web .
    ```

## 🧠 Deep Research Flow

For complex queries (e.g., _"Deep research on Microsoft's AI strategy"_), the system follows a strict 3-step process:

1.  **Planning Phase**:

    - The agent analyzes the request using an **LLM-based Planner** to identify the company and research type.
    - It generates a detailed **Research Plan** outlining the estimated depth (5-20 steps), aspects to cover, and data sources.
    - **User Action**: You must explicitly type "Approved" or "Yes" to proceed. The agent will **STOP** and wait for this.

2.  **Execution Phase**:

    - Once approved, the **Deep Research Engine** takes over.
    - It routes the task to the appropriate specialist (IT or Pharma) based on the plan.
    - It performs iterative research:
      - **Initial Exploration**: Broad searches to understand the landscape.
      - **Iterative Deepening**: Generates new queries based on previous findings.
      - **Adaptive Depth**: Continues until the topic is fully covered or max depth is reached.
    - **Final Output**: A comprehensive, structured report presented in the chat.

3.  **Export Phase**:
    - After reading the report, you can ask to save it.
    - Commands: "Export this", "Save as [Filename]", "Download report".
    - The system uses `export_report_to_markdown` to save the file to the `reports/` directory.

## 🤖 Specialized Agents

### Root Orchestrator (`agent.py`)

The entry point. It analyzes queries and decides whether to delegate to a specialist or initiate the Deep Research flow.

### IT Subagent (`subagents/it_agent.py`)

- **Focus**: Technology, SaaS, Cloud, Enterprise Software.
- **Expertise**: Rule of 40, ARR, Net Dollar Retention, Cloud metrics.
- **Companies**: MSFT, AAPL, GOOGL, AMZN, CRM, SNOW, etc.

### Pharma Subagent (`subagents/pharma_agent.py`)

- **Focus**: Pharmaceuticals, Biotech, Life Sciences.
- **Expertise**: Drug pipelines, Clinical trial phases, R&D intensity, Patent cliffs.
- **Companies**: PFE, JNJ, MRK, ABBV, LLY, MRNA, etc.

### RAG Subagent (`subagents/rag_agent.py`)

- **Focus**: Knowledge retrieval from documents.
- **Capabilities**: Semantic search over indexed PDFs (Annual Reports, Research Papers).
- **Tools**: `search_documents`, `retrieve_context`, `ingest_pdf`.

## �️ Tools & Components

The system utilizes a modular set of tools located in `main_agent/specialists/tools/`:

### 📊 Financial Data (`perplexity_finance.py`, `calculator.py`)

- `fetch_stock_data`: Retrieves real-time stock price, market cap, and key stats.
- `get_financial_statements`: Fetches income statement, balance sheet, and cash flow data.
- `calculate_fcf`: Computes Free Cash Flow (Operating Cash Flow - CapEx).
- `calculate_profit_margin`, `calculate_pe_ratio`, `calculate_roe`: Key financial ratios.
- `calculate_rule_of_40`: SaaS metric (Growth + Profit Margin).
- `calculate_rd_intensity`: Pharma metric (R&D Expense / Revenue).

### 🌐 Web Research (`web_search.py`, `firecrawl_client.py`)

- `search_web`: Performs Google searches (via Serper/SerpAPI) for news and analysis.
- `iterative_search`: Multi-step search that refines queries based on initial results.
- `crawl_financial_docs`: Scrapes and extracts text from Investor Relations pages and PDFs.

### 🧠 Planning & Orchestration (`research_planner.py`, `orchestrator_tools.py`)

- `generate_research_plan`: Uses LLM to create a step-by-step research strategy.
- `analyze_query_with_llm`: Dynamically classifies queries and extracts company info.
- `create_research_plan_tool`: Orchestrator tool to present plans for user approval.
- `execute_deep_research_after_approval`: Triggers the full research workflow.

### 📚 RAG & Vector DB (`qdrant_client.py`, `pdf_ingest.py`)

- `ingest_text`, `ingest_pdf`: Chunks and embeds text/PDFs into Qdrant.
- `search_documents`: Semantic search for relevant context in the vector DB.
- `retrieve_context`: Fetches specific document chunks for RAG.

### 📝 Reporting (`report_generator.py`)

- `generate_comprehensive_report`: Synthesizes all findings into a full Markdown report.
- `export_report_to_markdown`: Saves the generated report to a local file.
- `generate_executive_summary`: Creates a high-level summary for quick reading.

## �📁 Project Structure

```
Financial_Deep_Research/
├── agent.py                  # Root Orchestrator & Entry Point
├── requirements.txt          # Dependencies (litellm, groq, etc.)
├── subagents/                # Agent Package
│   ├── __init__.py           # Package exports & Root Agent definition
│   ├── it_agent.py           # IT Specialist Agent
│   ├── pharma_agent.py       # Pharma Specialist Agent
│   ├── rag_agent.py          # RAG Specialist Agent
│   └── tools/                # Shared Tools Module
│       ├── orchestrator_tools.py # Deep Research Flow Tools
│       ├── research_engine.py    # Deep Research Logic
│       ├── research_planner.py   # Planning Logic
│       ├── report_generator.py   # Report Creation
│       ├── web_search.py         # Web Search Tool
│       ├── qdrant_client.py      # Vector DB Client
│       └── ...
```

**Expected Output:**

```
✓ Web Search API
✓ Qdrant Connection
✓ Research Planning
✓ Deep Research Engine
✓ Report Generation
✓ Agent Tools
✅ All functional tests passed! System fully operational.
```
