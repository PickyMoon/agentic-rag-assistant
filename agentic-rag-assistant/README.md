# Agentic RAG Assistant

An Agentic RAG application built with FastAPI, LangGraph, Qdrant, DeepSeek, and BGE models.

The system combines document retrieval, tool calling, multi-step agent reasoning, persistent conversation memory, reranking, citation generation, and offline evaluation into a complete LLM application pipeline.

## Features

- PDF document upload and indexing
- Semantic retrieval with Qdrant
- BGE embedding and multilingual reranking
- Metadata filtering by document ID
- Source citation generation
- DeepSeek LLM integration
- Function Calling and Tool Calling
- Multi-step Agent Loop
- LangGraph workflow orchestration
- Persistent conversation memory with SQLite
- Conversation window management
- Conversation summarization
- Thread-based conversation isolation
- Document management APIs
- Retrieval, routing, and answer quality evaluation

## System Architecture

```mermaid
flowchart TD

    U[User] --> API[FastAPI]

    API --> LG[LangGraph Agent]

    LG --> LLM[DeepSeek LLM]

    LLM --> DEC{Tool Required?}

    DEC -->|No| ANS[Final Answer]

    DEC -->|Math| CAL[Calculator Tool]

    DEC -->|Time| TIME[Current Time Tool]

    DEC -->|Document Question| RAG[Document Search Tool]

    CAL --> LG
    TIME --> LG

    RAG --> QE[Query Embedding]
    QE --> QD[Qdrant Vector Search]
    QD --> RR[BGE Reranker]
    RR --> CTX[Top-K Context + Citation]
    CTX --> LG

    LG --> MEM[SQLite Checkpointer]

    MEM --> LG
```

## RAG Pipeline

The document retrieval pipeline contains two stages.

```text
PDF Upload
    ↓
PDF Parsing
    ↓
Chunking
    ↓
Embedding
    ↓
Qdrant Vector Database
    ↓
Metadata Storage
```

During query time:

```text
User Query
    ↓
Query Embedding
    ↓
Qdrant Top-K Retrieval
    ↓
BGE Reranker
    ↓
Top Relevant Chunks
    ↓
Context + Source Citation
    ↓
LLM Answer
```

The system first retrieves a larger candidate set from Qdrant and then applies a multilingual BGE reranker for more accurate semantic ranking.

## Agent Workflow

The system uses LangGraph to implement a multi-step Agent workflow.

Available tools:

- `calculator`
- `get_current_time`
- `search_documents`

The Agent dynamically decides whether a tool is required.

Example:

```text
User:
Find the undergraduate graduation year in this resume
and calculate how many years have passed until this year.

Agent
    ↓
search_documents
    ↓
Graduation year = 2025
    ↓
get_current_time
    ↓
Current year = 2026
    ↓
calculator
    ↓
2026 - 2025 = 1
    ↓
Final Answer
```

Independent tools can be called within the same Agent step, while dependent tools are executed across multiple steps.

A maximum step limit is used to prevent infinite Agent loops.

## Conversation Memory

LangGraph checkpoints are persisted using SQLite.

Each conversation is identified using a unique `thread_id`.

The memory system includes:

```text
Persistent SQLite History
        ↓
Conversation Window
        ↓
Conversation Summary
        ↓
Recent Context
        ↓
LLM
```

This allows the system to preserve conversation context while preventing the LLM prompt from growing indefinitely.

Conversation state can survive application restarts.

Different thread IDs remain isolated from each other.

## Document Management

The backend supports document lifecycle management.

### Upload document

```http
POST /documents/upload
```

The backend automatically performs:

```text
Upload PDF
    ↓
Save Document
    ↓
Parse Text
    ↓
Chunk
    ↓
Embedding
    ↓
Qdrant Index
    ↓
Return document_id
```

### List documents

```http
GET /documents
```

### Delete document

```http
DELETE /documents/{document_id}
```

Deleting a document removes all corresponding chunks from Qdrant.

## Conversation Management

### Create conversation

```http
POST /threads
```

Returns a unique `thread_id`.

### Send Agent message

```http
POST /agent
```

Example request:

```json
{
  "question": "What position is this resume applying for?",
  "thread_id": "your-thread-id",
  "document_id": "your-document-id"
}
```

### Delete conversation memory

```http
DELETE /threads/{thread_id}
```

## Other APIs

### Health Check

```http
GET /health
```

### Basic LLM Chat

```http
POST /chat
```

### Streaming Chat

```http
POST /chat/stream
```

### Standard RAG

```http
POST /rag
```

The `/rag` endpoint provides a fixed retrieval and generation pipeline.

The `/agent` endpoint allows the LLM to dynamically decide when document retrieval or other tools are required.

## Evaluation

The project includes offline evaluation for retrieval quality, Agent routing, and final answer quality.

### Retrieval Evaluation

Evaluation set size: 5 queries.

| Method | Hit@1 | Hit@3 | MRR@10 |
|---|---:|---:|---:|
| Qdrant Vector Search | 0.400 | 0.800 | 0.640 |
| Qdrant + BGE Reranker | 1.000 | 1.000 | 1.000 |

The multilingual BGE reranker improved ranking quality on the current small development evaluation set.

One representative case improved the relevant chunk from rank 5 to rank 1 after reranking.

### Agent Routing Evaluation

Evaluation set size: 5 scenarios.

Test scenarios include:

- Normal conversation
- Calculator Tool
- Current Time Tool
- RAG Tool
- Multi-step Tool Calling

Result:

```text
Tool Routing Accuracy: 1.000
```

### Answer Evaluation

Evaluation set size: 3 document QA scenarios.

An LLM Judge evaluates:

- Correctness
- Groundedness
- Citation Quality

Current development results:

```text
Correctness:      1.000
Groundedness:     1.000
Citation Quality: 1.000
```

These metrics are based on small manually constructed development evaluation sets and should be interpreted as project-level offline evaluation results.

## Evaluation-Driven Improvement

During development, evaluation exposed several real system issues.

### Reranker Model Selection

An English MS MARCO CrossEncoder produced poor ranking results on Chinese document queries.

After replacing it with a multilingual BGE reranker, retrieval ranking improved significantly.

### Tool-Aware Evaluation

The first answer evaluation pipeline only provided retrieved document context to the Judge.

As a result, facts returned by tools such as `get_current_time` and `calculator` could be incorrectly judged as unsupported.

The evaluation pipeline was updated to include complete tool observations.

### Citation Preservation

Multi-step Agent execution occasionally lost document citations after subsequent tool calls.

The Agent prompt was updated to require citation preservation whenever document information contributes to the final answer.

After these changes, the current small answer evaluation set reached:

```text
Correctness:      1.000
Groundedness:     1.000
Citation Quality: 1.000
```

## Technology Stack

### Backend

- Python 3.12
- FastAPI
- Uvicorn
- Pydantic

### LLM

- DeepSeek API
- OpenAI-compatible Python SDK

### Agent

- LangGraph
- Function Calling
- Multi-step Tool Calling

### Retrieval

- Sentence Transformers
- BGE Embedding
- BGE Reranker
- Qdrant

### Memory

- LangGraph Checkpointer
- SQLite

### Evaluation

- Hit@K
- MRR
- Tool Routing Accuracy
- LLM-as-a-Judge
- Groundedness Evaluation
- Citation Evaluation

## Project Structure

```text
agentic-rag-assistant/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── llm.py
│   ├── tools.py
│   ├── agent_graph.py
│   ├── evaluation.py
│   │
│   └── rag/
│       ├── loader.py
│       ├── chunker.py
│       ├── embedding.py
│       ├── reranker.py
│       ├── qdrant_store.py
│       └── rag_service.py
│
├── data/
│   ├── documents/
│   ├── qdrant/
│   └── agent_memory.db
│
├── tests/
│   ├── test_stream.py
│   ├── test_rag_loader.py
│   ├── test_retrieval.py
│   ├── test_rag_chat.py
│   ├── test_qdrant.py
│   ├── test_multi_document.py
│   ├── test_reranker.py
│   ├── test_retrieval_eval.py
│   ├── test_agent_eval.py
│   └── test_answer_eval.py
│
├── evaluation_results.json
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create a `.env` file:

```text
DEEPSEEK_API_KEY=your_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

Start the FastAPI server:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Open Swagger:

```text
http://127.0.0.1:8001/docs
```

## Example Workflow

1. Create a conversation using `POST /threads`.
2. Upload a PDF using `POST /documents/upload`.
3. Copy the returned `document_id`.
4. Send a message to `POST /agent`.
5. The Agent automatically determines whether document retrieval or another tool is required.
6. Continue using the same `thread_id` for multi-turn conversation.
7. Delete the document or conversation when necessary.

## Project Highlights

- Built an end-to-end Agentic RAG backend from scratch.
- Implemented two-stage retrieval using Qdrant and BGE reranking.
- Designed multi-step Agent tool execution with LangGraph.
- Added persistent conversation memory, context window management, and conversation summarization.
- Implemented document-level metadata filtering and source citation.
- Built offline evaluation across retrieval, tool routing, groundedness, correctness, and citation quality.
- Used evaluation results to identify and improve reranking, citation preservation, and tool-grounded answer generation.

## Future Improvements

- Docker deployment
- Larger evaluation dataset
- Hybrid sparse and dense retrieval
- Query rewriting
- Retrieval score thresholding
- PostgreSQL persistent storage
- Observability and tracing
- Authentication and user-level document isolation